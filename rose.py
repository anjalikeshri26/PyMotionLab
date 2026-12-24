"""
Dotted 3D rose that blooms while rotating  (v7: same flower, faster renderer)

  pip install numpy opencv-python
  python rose_v7.py              -> live preview (Q or Esc quits, Space pauses)
  python rose_v7.py --save       -> writes rose.mp4 using all CPU cores (needs ffmpeg)
  python rose_v7.py --fast       -> 720x900 instead of 1080x1350
  python rose_v7.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python rose_v7.py --png 200    -> save frame 200 as rose_frame.png
  python rose_v7.py --save --workers 4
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
SCALE = 224 * K
CX, CY = W / 2, H * 0.355
rng = np.random.default_rng(5)


def smooth(t):
    return t * t * (3 - 2 * t)


# ======================================================================
# PETALS: every petal is a curved patch of a (stretched) spherical shell.
# Inner layers are small and tall, outer layers wide and low -> bowl shape.
# ======================================================================
def build_petals(layers=6):
    golden = np.deg2rad(137.5)
    specs, a0 = [], 0.0
    for layer in range(layers):
        t = layer / (layers - 1)
        n = 3 if layer < 2 else (4 if layer < 4 else 5)
        for k in range(n):
            alpha = a0 + 2 * np.pi * k / n + 0.18 * rng.standard_normal()
            specs.append((t, alpha, np.pi / n * 1.40, int(520 + 1150 * t ** 1.2)))
        a0 += golden

    cols = [[] for _ in range(6)]
    for t, alpha, beta, npts in specs:
        u = rng.random(npts) ** 0.8
        v = rng.uniform(-1, 1, npts)
        e = rng.random(npts)
        side = e < 0.07
        top = (e >= 0.07) & (e < 0.17)
        v = np.where(side, np.sign(rng.random(npts) - 0.5), v)
        u = np.where(top, 1.0, u)
        values = (np.full(npts, t), np.full(npts, alpha), np.full(npts, beta),
                  u, v, (side | top).astype(float))
        for column, value in zip(cols, values):
            column.append(value)
    return [np.concatenate(column) for column in cols]


T, AL, BE, U, V, EDGE = build_petals()
NPET = len(T)

UE = U * (1 - 0.18 * V ** 2)                      # rounded petal tips
PSI = AL + V * BE * (0.35 + 0.65 * np.sqrt(UE))   # petals narrow toward the base
R_L = 0.30 + 0.56 * T ** 0.9                      # shell radius
STRETCH = 0.88 + 0.90 * (1 - T) ** 1.2            # inner petals taller
PHI0 = 0.28
PHI_CLOSED = 2.55 - 0.30 * T                      # bud: petals wrap over the top
PHI_OPEN = 2.25 - 0.85 * T ** 0.8                 # open: outer petals lay back
FLARE = 0.34 * T ** 1.1                           # outer petal lips curl outward
RIPPLE = rng.uniform(0, 6.28, NPET)
BRIGHT = 0.55 + 0.45 * rng.random(NPET)
SPARK = rng.random(NPET) < 0.03

# Values that never change between frames are computed once here.
COS_PSI, SIN_PSI = np.cos(PSI), np.sin(PSI)
LIP = np.clip((UE - 0.72) / 0.28, 0, 1)
LIP_CURL = FLARE * LIP ** 1.6
LIP_WAVE = 0.035 * T * np.sin(4 * PSI + RIPPLE) * LIP
COS_PHI0 = np.cos(PHI0)


def petals(b):
    bl = smooth(np.clip(1.8 * b - 0.8 * (1 - T), 0, 1))     # outer petals open first
    phimax = PHI_CLOSED + (PHI_OPEN - PHI_CLOSED) * bl
    phi = PHI0 + UE * (phimax - PHI0)
    s, c = np.sin(phi), np.cos(phi)
    g = 0.40 + 0.60 * bl                                    # bud is small, flower is big
    st = STRETCH * (1.30 - 0.30 * bl)                       # bud is tall and slim
    rho = R_L * g * s + LIP_CURL * bl ** 1.5                # curled lip
    z = R_L * g * st * (COS_PHI0 - c) + 0.05 * T * bl * LIP + LIP_WAVE * bl ** 2
    points = np.stack([rho * COS_PSI, rho * SIN_PSI, z], 1)
    normals = np.stack([s * COS_PSI, s * SIN_PSI, -c / st], 1)
    normals /= np.sqrt(np.einsum("ij,ij->i", normals, normals))[:, None]
    return points, normals, g


# ======================================================================
# STEM, SEPALS, LEAVES
# ======================================================================
def stem_x(z):
    return 0.06 * np.sin(-z * 1.4)


NS = 3600
_sz = -0.10 - 1.95 * rng.random(NS)
_a = rng.random(NS) * 2 * np.pi
STEM = np.stack([stem_x(_sz) + 0.034 * np.cos(_a), 0.034 * np.sin(_a), _sz], 1)

_u, _v, _az = [], [], []
for k in range(5):
    _u.append(rng.random(260))
    _v.append(rng.uniform(-1, 1, 260))
    _az.append(np.full(260, 2 * np.pi * k / 5 + 0.3))
SEP_U, SEP_V, SEP_AZ = map(np.concatenate, (_u, _v, _az))
NSEP = len(SEP_U)
SEP_W = 0.11 * np.sin(np.pi * SEP_U ** 0.6) * SEP_V


def sepals(b):
    sb = smooth(np.clip((b - 0.10) * 2.0, 0, 1))              # sepals open early, fold down
    u = SEP_U
    rr = 0.09 + 0.72 * u * (0.28 + 0.72 * sb)
    ang = SEP_AZ + SEP_W / (rr + 0.05)
    z = -0.04 + 0.16 * u ** 2 * sb - 0.30 * u * sb + (0.10 + 0.55 * u) * (1 - sb)
    return np.stack([rr * np.cos(ang), rr * np.sin(ang), z], 1)


RECEPT = rng.standard_normal((700, 3)) * [0.10, 0.10, 0.06] + [0, 0, -0.08]


def leaf(az, z0, length, width, n=2600):
    u = rng.random(n)
    v = rng.uniform(-1, 1, n)
    edge = rng.random(n) < 0.12
    v = np.where(edge, np.sign(v), v)
    vein = rng.random(n) < 0.09
    side_vein = rng.random(n) < 0.12
    v = np.where(vein, 0.0, v)
    v = np.where(side_vein, np.sign(v) * np.clip(u * 1.1, 0, 1) * 0.85, v)
    shape = np.sin(np.pi * u ** 0.7) * (1 + 0.07 * np.sin(38 * u))
    d = np.array([np.cos(az), np.sin(az), 0])
    p = np.array([-np.sin(az), np.cos(az), 0])
    points = (np.array([stem_x(z0), 0, z0]) + (u * length)[:, None] * d
              + (v * width * shape)[:, None] * p)
    points[:, 2] += 0.55 * u - 0.85 * u ** 2 - 0.12 * np.abs(v) * shape
    brightness = 0.55 + 0.45 * rng.random(n) + 0.6 * (edge | vein)
    return points, brightness


_leaves = [leaf(2.85, -0.80, 1.05, 0.36), leaf(0.20, -1.20, 1.00, 0.34),
           leaf(2.35, -1.60, 0.85, 0.28), leaf(-0.55, -0.45, 0.60, 0.22, 1400)]
LEAF = np.concatenate([x[0] for x in _leaves])
LEAF_B = np.concatenate([x[1] for x in _leaves])

G_PTS = np.concatenate([STEM, RECEPT, LEAF])
_gb = np.concatenate([0.75 + 0.25 * rng.random(NS),
                      0.65 + 0.35 * rng.random(len(RECEPT)), LEAF_B])
G_COL = np.stack([0.10 * _gb, 1.0 * _gb, 0.20 * _gb], 1)

# floating dots
M = 280
D0 = np.stack([rng.uniform(-1.9, 1.9, M), rng.uniform(-1.9, 1.9, M),
               rng.uniform(-0.6, 2.6, M)], 1)
D_SPEED = rng.uniform(0.004, 0.012, M)
D_PH = rng.random(M) * 6.28
D_COL = np.where((rng.random(M) < 0.18)[:, None], [0.55, 0.55, 0.6], [1.0, 0.16, 0.22])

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
    elev = 0.20 + 0.22 * b                                   # camera tilts up
    yaw = 0.7 + f * 2 * np.pi * 0.80 / FRAMES

    # geometry and lighting
    Pp, Np, gp = petals(b)
    Pp += 0.004 * r.standard_normal(Pp.shape)
    nx, nd, nu = cam(Np, yaw, elev)
    diff = np.abs(nx * LIGHT[0] + nd * LIGHT[1] + nu * LIGHT[2])
    pb = (BRIGHT * (0.30 + 1.05 * diff) * (0.60 + 0.40 * UE) + 0.55 * EDGE) * (0.65 + 0.35 * gp)
    pcol = np.stack([0.95 * pb, 0.04 * pb + 0.10 * SPARK, 0.07 * pb + 0.10 * SPARK], 1)
    pcol[SPARK] += 0.35

    sc = np.array([0.09, 0.9, 0.18]) * (0.6 + 0.4 * r.random(NSEP))[:, None]
    points = [Pp, sepals(b), G_PTS]
    colors = [pcol, sc * (0.55 + 0.25 * b), G_COL * (0.55 + 0.20 * b)]
    P, C = np.concatenate(points), np.concatenate(colors)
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
    title = "rose"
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
    ap = argparse.ArgumentParser(description="Blooming dotted 3D rose")
    ap.add_argument("--save", action="store_true", help="write rose.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as rose_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("rose_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("rose.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()
