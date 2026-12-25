"""
Dotted 3D lotus that blooms while rotating, in the same style as the rose

  pip install numpy opencv-python
  python lotus.py              -> live preview (Q or Esc quits, Space pauses)
  python lotus.py --save       -> writes lotus.mp4 using all CPU cores (needs ffmpeg)
  python lotus.py --fast       -> 720x900 instead of 1080x1350
  python lotus.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python lotus.py --png 200    -> save frame 200 as lotus_frame.png
  python lotus.py --save --workers 4
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from multiprocessing import Pool

import cv2
import numpy as np

# Read at module level so that worker processes get the same resolution.
FAST = "--fast" in sys.argv
K = 1.0 if FAST else 1.5                  # resolution factor
W, H = int(720 * K), int(900 * K)
FPS = 30
FRAMES = 390                              # 13 s at 30 fps
SCALE = 205 * K
CX, CY = W / 2, H * 0.53
rng = np.random.default_rng(5)


def smooth(t):
    return t * t * (3 - 2 * t)


# ======================================================================
# PETALS: pointed, cupped petals. Each one bends along a circular arc.
# ======================================================================
def build_petals():
    # rings from inner to outer: petals, length, width, open angle, bud angle, bend
    rings = [(7, 0.72, 0.17, 1.15, 1.30, 0.50),
             (9, 0.92, 0.23, 0.82, 1.15, 0.55),
             (11, 1.12, 0.27, 0.45, 1.00, 0.55),
             (12, 1.25, 0.29, 0.08, 0.85, 0.50)]
    cols = [[] for _ in range(10)]
    for i, (n, length, width, a_open, a_bud, bend) in enumerate(rings):
        for k in range(n):
            az = 2 * np.pi * (k + 0.5 * (i % 2)) / n + 0.05 * rng.standard_normal()
            npts = 650 + 220 * i
            u = rng.random(npts) ** 0.85
            v = rng.uniform(-1, 1, npts)
            e = rng.random(npts)
            side = e < 0.14                                   # bright outline
            vein = (e >= 0.14) & (e < 0.26)                   # lines along the petal
            v = np.where(side, np.sign(v), v)
            v = np.where(vein, rng.integers(-2, 3, npts) / 3, v)
            values = [i / 3, az, length, width, a_open, a_bud, bend]
            values = [np.full(npts, x) for x in values] + [u, v, (side + 0.4 * vein)]
            for column, value in zip(cols, values):
                column.append(value)
    return [np.concatenate(column) for column in cols]


T, AZ, LEN, WID, A_OPEN, A_BUD, BEND, U, V, EDGE = build_petals()
NPET = len(T)
COS_AZ, SIN_AZ = np.cos(AZ), np.sin(AZ)
HALF_W = WID * np.sin(np.pi * U ** 0.75) ** 0.85 * (1 - 0.15 * U)   # pointed tip
BRIGHT = 0.70 + 0.30 * rng.random(NPET)
SPARK = rng.random(NPET) < 0.025

# every petal gets its own character, like on a real flower
_, PID = np.unique(AZ, return_inverse=True)
_n = PID.max() + 1
DELAY = rng.uniform(0, 0.20, _n)[PID]                     # opens a bit early or late
P_ANGLE = rng.normal(0, 0.07, _n)[PID]                    # sits higher or lower
P_BEND = rng.normal(0, 0.16, _n)[PID]                     # curves more or less
P_TWIST = rng.normal(0, 0.16, _n)[PID]                    # slight twist at the tip
P_PHASE = rng.uniform(0, 6.28, _n)[PID]


def float_on_water(points, f):
    """Gentle bobbing and tilting, so the whole flower rides the water."""
    t = f / FPS
    out = points.copy()
    out[:, 2] += (0.022 * np.sin(1.6 * t)
                  + 0.028 * np.sin(1.1 * t) * points[:, 0]
                  + 0.022 * np.cos(0.9 * t) * points[:, 1])
    return out


def petals(b, f):
    t = f / FPS
    bl = smooth(np.clip(1.9 * b - 0.7 * (1 - T) - DELAY, 0, 1))  # outer petals open first
    a0 = A_BUD + (A_OPEN - A_BUD) * bl + P_ANGLE * bl         # angle at the base
    k = 1.05 + (BEND + P_BEND - 1.05) * bl                    # how much it curves up
    k = np.where(np.abs(k) < 0.05, 0.05, k)
    g = 0.70 + 0.30 * bl
    a = a0 + k * U
    s, c = np.sin(a), np.cos(a)
    cup = 0.45 * HALF_W * V ** 2
    rad = 0.12 + g * (LEN * (s - np.sin(a0)) / k - cup * s)
    z = g * (LEN * (np.cos(a0) - c) / k + cup * c)
    side = g * V * HALF_W * (0.75 + 0.25 * bl)

    # flexing: a breeze travels from base to tip, and the tips move the most
    wave = (0.050 * np.sin(2.6 * t - 2.8 * U + P_PHASE)
            + 0.028 * np.sin(1.3 * t + AZ))                   # gust across the flower
    flex = g * LEN * U ** 2 * wave * (0.35 + 0.65 * bl)
    flex += 0.012 * V ** 2 * np.sin(4.0 * t - 7.0 * U + P_PHASE) * np.sin(np.pi * U)  # edges ripple
    rad = rad - flex * s
    z = z + flex * c + g * P_TWIST * V * HALF_W * U * bl
    points = np.stack([rad * COS_AZ - side * SIN_AZ,
                       rad * SIN_AZ + side * COS_AZ, z], 1)
    normals = np.stack([-s * COS_AZ, -s * SIN_AZ, c], 1)
    return points, normals, g


# ======================================================================
# SEED POD, STAMENS, LILY PADS, WATER
# ======================================================================
def disc(n, radius, z):
    r = radius * np.sqrt(rng.random(n))
    a = rng.random(n) * 2 * np.pi
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], 1)


def ring(n, radius, z, centre=(0, 0)):
    a = np.arange(n) * 2.39996                                # even spacing, no flicker
    return np.stack([centre[0] + radius * np.cos(a),
                     centre[1] + radius * np.sin(a), np.full(n, z)], 1)


_seeds = [(0, 0)] + [(0.14 * np.cos(x), 0.14 * np.sin(x)) for x in np.arange(7) * 0.898]
POD = np.concatenate([disc(500, 0.23, 0.30), ring(350, 0.23, 0.30)]
                     + [ring(60, 0.035, 0.32, s) for s in _seeds])

NST = 90
ST_AZ = rng.random(NST) * 2 * np.pi
ST_LEN = rng.uniform(0.34, 0.50, NST)


def stamens(b, f):
    u = np.linspace(0, 1, 16)[None, :]
    lean = 0.10 + 0.22 * smooth(b)
    r = 0.22 + lean * u ** 1.5 + 0.025 * u ** 2 * np.sin(2.2 * f / FPS + 3 * ST_AZ)[:, None]
    z = 0.05 + ST_LEN[:, None] * u
    pts = np.stack([r * np.cos(ST_AZ)[:, None], r * np.sin(ST_AZ)[:, None], z], 2)
    tips = np.repeat(pts[:, -1], 6, axis=0) + 0.012 * np.sin(np.arange(NST * 18)).reshape(-1, 3)
    return np.concatenate([pts.reshape(-1, 3), tips])


def pad(cx, cy, radius, notch, n=3000):
    """Flat lily pad with a notch, a bright rim and veins."""
    a = notch + 0.22 + rng.random(n) * (2 * np.pi - 0.44)
    r = np.sqrt(rng.random(n))
    rim = rng.random(n) < 0.16
    vein = rng.random(n) < 0.18
    r = np.where(rim, 1.0, r)
    step = (2 * np.pi - 0.44) / 10
    a = np.where(vein, notch + 0.22 + step * (np.round((a - notch - 0.22) / step - 0.5) + 0.5), a)
    z = -0.20 + 0.06 * r ** 3
    points = np.stack([cx + radius * r * np.cos(a), cy + radius * r * np.sin(a), z], 1)
    return points, 0.30 + 0.20 * rng.random(n) + 0.55 * (rim | vein)


_pads = [pad(-1.15, 0.35, 0.80, 0.3), pad(1.05, 0.75, 0.70, 3.9),
         pad(0.75, -1.05, 0.65, 2.2), pad(-0.55, -1.15, 0.42, 1.0, 1500)]
PAD = np.concatenate([p[0] for p in _pads])
_pb = np.concatenate([p[1] for p in _pads])
PAD_COL = np.stack([0.08 * _pb, 0.85 * _pb, 0.30 * _pb], 1)

# floating dots
M = 280
D0 = np.stack([rng.uniform(-1.9, 1.9, M), rng.uniform(-1.9, 1.9, M),
               rng.uniform(-0.6, 2.6, M)], 1)
D_SPEED = rng.uniform(0.004, 0.012, M)
D_PH = rng.random(M) * 6.28
D_COL = np.where((rng.random(M) < 0.18)[:, None], [0.55, 0.55, 0.6], [1.0, 0.45, 0.70])

# ======================================================================
# RENDERING
# ======================================================================
LIGHT = np.array([-0.40, -0.55, 0.75])
LIGHT /= np.linalg.norm(LIGHT)

SIGMA = 0.95 * K
GLOW_SIGMA = 2.2 * K
DEPTH_KERNEL = np.ones((int(9 * K), int(9 * K)), np.uint8)


def blur(img, sigma):
    size = 2 * int(4 * sigma + 0.5) + 1
    return cv2.GaussianBlur(img, (size, size), sigma, borderType=cv2.BORDER_REFLECT)


def cam(P, yaw, elev):
    c, s = np.cos(yaw), np.sin(yaw)
    ce, se = np.cos(elev), np.sin(elev)
    x = P[:, 0] * c - P[:, 1] * s
    y = P[:, 0] * s + P[:, 1] * c
    return x, y * ce - P[:, 2] * se, y * se + P[:, 2] * ce        # right, depth, up


def project(P, yaw, elev):
    x, depth, up = cam(P, yaw, elev)
    scale = SCALE / (1 + 0.10 * depth)
    return (CX + x * scale).astype(np.intp), (CY - up * scale).astype(np.intp), depth


def deposit(acc, ix, iy, colors):
    """Add coloured dots into the float32 image, touching only the lit pixels."""
    ok = (ix >= 0) & (ix < W - 1) & (iy >= 0) & (iy < H - 1)
    idx = (iy[ok] * W + ix[ok]) * 3
    idx = (idx[:, None] + np.arange(3)).ravel()
    np.add.at(acc.reshape(-1), idx, colors[ok].astype(np.float32).ravel())


def frame(f):
    """Render frame f (may be fractional) as an RGB uint8 image."""
    r = np.random.default_rng(1000 + int(f))
    b = smooth(min(f / (FRAMES * 0.68), 1.0))
    elev = 0.34 + 0.30 * b                                   # camera tilts up
    yaw = 0.7 + f * 2 * np.pi * 0.80 / FRAMES

    # geometry and lighting
    Pp, Np, gp = petals(b, f)
    Pp += 0.003 * r.standard_normal(Pp.shape)
    nx, nd, nu = cam(Np, yaw, elev)
    diff = np.abs(nx * LIGHT[0] + nd * LIGHT[1] + nu * LIGHT[2])
    pb = BRIGHT * (0.28 + 0.62 * diff) + 0.40 * EDGE
    white = (1 - U) ** 2                                      # pale base, pink tip
    pcol = np.stack([pb, pb * (0.10 + 0.55 * white), pb * (0.42 + 0.30 * white)], 1)
    pcol[SPARK] += 0.3

    st = stamens(b, f)
    pod_col = np.tile([0.75, 0.68, 0.08], (len(POD), 1))
    st_col = np.tile([1.0, 0.62, 0.05], (len(st), 1))

    # expanding ripples on the water
    water, water_col = [], []
    for j in range(4):
        phase = (f / 130 + j / 4) % 1
        water.append(ring(500, 0.5 + 1.6 * phase, -0.24))
        water_col.append(np.tile(np.array([0.10, 0.45, 1.0]) * 0.75 * (1 - phase), (500, 1)))

    pads = PAD.copy()                                         # waves pass under the pads
    pads[:, 2] += 0.030 * np.sin(2.0 * f / FPS - 2.4 * np.hypot(PAD[:, 0], PAD[:, 1]))
    P = np.concatenate([float_on_water(Pp, f), float_on_water(POD, f),
                        float_on_water(st, f), pads] + water)
    C = np.concatenate([pcol, pod_col, st_col * (0.35 + 0.45 * b), PAD_COL * 0.65] + water_col)
    ix, iy, depth = project(P, yaw, elev)

    # depth buffer: dots hidden behind nearer dots are dimmed (gives a solid look)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    zb = np.full(W * H, 1e3, np.float32)
    np.minimum.at(zb, iy[ok] * W + ix[ok], depth[ok].astype(np.float32))   # no sort needed
    zmin = cv2.erode(zb.reshape(H, W), DEPTH_KERNEL)                       # minimum filter
    occ = depth - zmin[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)]
    vis = np.clip(1.0 - (occ - 0.03) / 0.10, 0.12, 1.0)
    shade = (0.78 + 0.22 * np.clip(-depth / 1.2, -1, 1)) * vis

    acc = np.zeros((H, W, 3), np.float32)
    deposit(acc, ix, iy, C * shade[:, None])

    # floating dots
    d = D0.copy()
    d[:, 2] = (d[:, 2] + 0.6 + f * D_SPEED * 8) % 3.2 - 0.6
    d[:, 0] += 0.10 * np.sin(f * 0.03 + D_PH)
    dx, dy, _ = project(d, 0.3, elev)
    twinkle = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(f * 0.11 + D_PH * 3))
    deposit(acc, dx, dy, D_COL * (1.2 * twinkle)[:, None])

    # dots + glow
    dots = blur(acc, SIGMA) * np.float32(2 * np.pi * SIGMA ** 2 * 0.95)
    glow = blur(cv2.resize(acc, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST), GLOW_SIGMA)
    out = dots + 3.2 * cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
    out = 1 - cv2.exp(out * -1.25)
    return (out * 255).clip(0, 255).astype(np.uint8)


# ======================================================================
# OUTPUT
# ======================================================================
def timeline(speed):
    """Animation positions to render; speed > 1 gives a shorter, quicker clip."""
    return np.arange(0, FRAMES, speed)


def _init_worker():
    cv2.setNumThreads(1)                  # one core per worker, no oversubscription


def render_parallel(positions, workers):
    """Yield frames in order, keeping only a few in memory at once."""
    with Pool(workers, initializer=_init_worker) as pool:
        pending = deque()
        for f in positions:
            pending.append(pool.apply_async(frame, (f,)))
            if len(pending) >= workers * 2:
                yield pending.popleft().get()
        while pending:
            yield pending.popleft().get()


def save_video(path, speed, workers):
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found. Install it and make sure it is on your PATH.")
    positions = timeline(speed)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "17",
           "-pix_fmt", "yuv420p", path]
    frames = render_parallel(positions, workers) if workers > 1 else map(frame, positions)
    start = time.perf_counter()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, img in enumerate(frames, 1):
            proc.stdin.write(img.tobytes())
            print(f"\rframe {i}/{len(positions)}", end="", flush=True)
    if proc.returncode:
        sys.exit(f"\nffmpeg failed with code {proc.returncode}")
    print(f"\nsaved {path} in {time.perf_counter() - start:.1f} s")


def preview(speed):
    """Real-time preview: skips frames on slow machines instead of playing in slow motion."""
    title = "lotus"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 576, 720)
    position, last, paused = 0.0, time.perf_counter(), False
    while True:
        cv2.imshow(title, cv2.cvtColor(frame(position), cv2.COLOR_RGB2BGR))
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            paused = not paused
        now = time.perf_counter()
        if not paused:
            position = (position + (now - last) * FPS * speed) % FRAMES
        last = now
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Blooming dotted 3D lotus")
    ap.add_argument("--save", action="store_true", help="write lotus.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as lotus_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("lotus_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("lotus.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()