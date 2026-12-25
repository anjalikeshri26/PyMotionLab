"""
Dotted 3D rose bouquet that blooms while turning

  pip install numpy opencv-python
  python bouquet.py              -> live preview (Q or Esc quits, Space pauses)
  python bouquet.py --save       -> writes bouquet.mp4 using all CPU cores (needs ffmpeg)
  python bouquet.py --fast       -> 720x900 instead of 1080x1350
  python bouquet.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python bouquet.py --png 200    -> save frame 200 as bouquet_frame.png
  python bouquet.py --save --workers 4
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
SCALE = 196 * K
CX, CY = W / 2, H * 0.34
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
# BOUQUET: seven roses, stems, leaves, filler flowers, wrapping and ribbon
# ======================================================================
TIE = np.array([0.0, 0.0, -1.55])
RED, PINK, BLUSH = (0.95, 0.04, 0.07), (1.0, 0.22, 0.48), (1.0, 0.55, 0.62)


def head_rotation(azimuth, tilt, spin):
    """Turn a rose on its axis, then lean it outwards."""
    c, s = np.cos(spin), np.sin(spin)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    x, y = -np.sin(azimuth), np.cos(azimuth)                  # axis to lean around
    k = np.array([[0, 0, y], [0, 0, -x], [-y, x, 0]])
    lean = np.eye(3) + np.sin(tilt) * k + (1 - np.cos(tilt)) * k @ k
    return lean @ turn


ROSES = [dict(pos=np.array([0.0, 0.0, 0.40]), rot=head_rotation(0, 0.0, 0.3),
              size=0.58, colour=RED, delay=0.0)]
for i, colour in enumerate([RED, PINK, RED, BLUSH, RED, PINK]):
    az = 2 * np.pi * i / 6 - np.pi / 2 + 0.25
    ROSES.append(dict(pos=np.array([1.00 * np.cos(az), 1.00 * np.sin(az), -0.12 + 0.08 * (i % 2)]),
                      rot=head_rotation(az, 0.62, 2.1 * i),
                      size=0.50, colour=colour, delay=0.04 + 0.025 * i))


def line(start, end, n, bend=0.0, thick=0.022):
    u = rng.random(n)[:, None]
    p = start + u * (end - start) + bend * np.sin(np.pi * u) * np.array([end[0], end[1], 0])
    return p + thick * rng.standard_normal((n, 3)) * 0.6


_green = []
for r in ROSES:
    base = r["pos"] - r["rot"][:, 2] * 0.12
    _green.append(line(base, TIE, 800, 0.12))                 # stem above the ribbon
    _green.append(line(TIE, TIE + [-0.32 * r["pos"][0], -0.32 * r["pos"][1], -0.75], 260))
STEMS = np.concatenate(_green)


def leaf(az, z0, reach, width, n=1500):
    u = rng.random(n)
    v = rng.uniform(-1, 1, n)
    edge = rng.random(n) < 0.16
    vein = rng.random(n) < 0.10
    v = np.where(edge, np.sign(v), np.where(vein, 0, v))
    out = np.array([np.cos(az), np.sin(az), 0])
    side = np.array([-np.sin(az), np.cos(az), 0])
    p = (out * (0.55 + reach * u)[:, None]
         + side * (v * width * np.sin(np.pi * u ** 0.75))[:, None])
    p[:, 2] = z0 + 0.45 * u - 0.45 * u ** 2
    return p, 0.45 + 0.30 * rng.random(n) + 0.5 * (edge | vein)


_leaves = [leaf(2 * np.pi * i / 7 + 0.7, -0.42, 1.0, 0.24) for i in range(7)]
LEAVES = np.concatenate([x[0] for x in _leaves])
LEAF_COL = np.array([0.08, 0.80, 0.20]) * np.concatenate([x[1] for x in _leaves])[:, None]

# tiny white filler flowers between the roses
_buds = []
for i in range(46):
    az, rad = rng.random() * 6.28, rng.uniform(0.45, 1.38)
    c = np.array([rad * np.cos(az), rad * np.sin(az), 0.42 - 0.38 * rad ** 2 + rng.uniform(-0.05, 0.2)])
    _buds.append(c + 0.028 * rng.standard_normal((26, 3)))
FILLER = np.concatenate(_buds)


def wrapping(n=9000):
    """A paper cone with a wavy, pointed top edge and a short skirt below the tie."""
    a = rng.random(n) * 2 * np.pi
    u = rng.random(n) ** 0.7
    rim = rng.random(n) < 0.14
    fold = rng.random(n) < 0.14
    u = np.where(rim, 1.0, u)
    a = np.where(fold, np.round(a / (np.pi / 6)) * (np.pi / 6), a)
    point = np.abs(np.sin(3 * a))                             # six paper points
    r = 0.14 + u * (1.20 + 0.14 * point)
    z = TIE[2] + u * (1.02 + 0.30 * point)
    cone = np.stack([r * np.cos(a), r * np.sin(a), z], 1)
    m = 1800
    a2, u2 = rng.random(m) * 2 * np.pi, rng.random(m)
    rim2 = rng.random(m) < 0.2
    u2 = np.where(rim2, 1.0, u2)
    r2 = 0.14 + u2 * (0.40 + 0.08 * np.sin(8 * a2))
    skirt = np.stack([r2 * np.cos(a2), r2 * np.sin(a2), TIE[2] - 0.42 * u2], 1)
    bright = np.concatenate([np.where(rim, 0.95, np.where(fold, 0.55, 0.22)),
                             np.where(rim2, 0.9, 0.25)])
    return np.concatenate([cone, skirt]), np.array([0.80, 0.55, 0.95]) * bright[:, None]


PAPER, PAPER_COL = wrapping()


def ribbon():
    u = rng.random(900) * 2 * np.pi
    band = np.stack([0.19 * np.cos(u), 0.19 * np.sin(u), TIE[2] + rng.uniform(-0.06, 0.06, 900)], 1)
    parts = [band]
    front = -0.23
    for side in (-1, 1):
        t = rng.random(800) * np.pi
        w = rng.uniform(-1, 1, 800)
        w = np.where(rng.random(800) < 0.5, np.sign(w), w)
        x = side * 0.48 * np.sin(t)                           # bow loop
        z = TIE[2] + 0.17 * np.sin(2 * t) + 0.07 * w * np.sin(t)
        parts.append(np.stack([x, np.full(800, front), z], 1))
        t = rng.random(450)                                   # hanging tail
        w = rng.uniform(-1, 1, 450)
        parts.append(np.stack([side * (0.05 + 0.33 * t) + 0.05 * w, np.full(450, front),
                               TIE[2] - 0.70 * t + 0.04 * np.sin(9 * t)], 1))
    return np.concatenate(parts)


RIBBON = ribbon()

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
    elev = 0.42 + 0.14 * b                                    # looking into the flowers
    yaw = 0.55 * np.sin(2 * np.pi * f / FRAMES)               # gentle swing, ribbon stays in view
    sway = 0.025 * np.sin(2 * f / FPS)

    points, colors = [], []
    for i, rose in enumerate(ROSES):
        Pp, Np, gp = petals(float(np.clip(b * 1.2 - rose["delay"], 0, 1)))
        Pp, Np = Pp[::2], Np[::2]                         # half the dots, as the heads are small
        Pp = Pp @ rose["rot"].T * rose["size"] + rose["pos"]
        Pp += 0.003 * r.standard_normal(Pp.shape)
        Pp[:, 0] += sway * np.cos(i)
        nx, nd, nu = cam(Np @ rose["rot"].T, yaw, elev)
        diff = np.abs(nx * LIGHT[0] + nd * LIGHT[1] + nu * LIGHT[2])
        pb = ((BRIGHT[::2] * (0.30 + 1.05 * diff) * (0.60 + 0.40 * UE[::2]) + 0.55 * EDGE[::2])
              * (0.65 + 0.35 * gp[::2]))
        points.append(Pp)
        colors.append(pb[:, None] * np.array(rose["colour"]))

    twinkle = 0.55 + 0.45 * r.random(len(FILLER))
    points += [STEMS, LEAVES, FILLER, PAPER, RIBBON]
    colors += [np.tile([0.05, 0.36, 0.10], (len(STEMS), 1)), LEAF_COL * 0.75,
               np.array([0.90, 0.92, 1.0]) * (0.75 * twinkle)[:, None], PAPER_COL * 0.70,
               np.tile([1.0, 0.68, 0.15], (len(RIBBON), 1)) * 0.75]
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
    title = "bouquet"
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
    ap = argparse.ArgumentParser(description="Blooming dotted rose bouquet")
    ap.add_argument("--save", action="store_true", help="write bouquet.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as bouquet_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("bouquet_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("bouquet.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()