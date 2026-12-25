"""
Dotted 3D butterfly with flexible flapping wings

  pip install numpy opencv-python
  python butterfly.py              -> live preview (Q or Esc quits, Space pauses)
  python butterfly.py --save       -> writes butterfly.mp4 using all CPU cores (needs ffmpeg)
  python butterfly.py --fast       -> 720x900 instead of 1080x1350
  python butterfly.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python butterfly.py --png 200    -> save frame 200 as butterfly_frame.png
  python butterfly.py --save --workers 4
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
SCALE = 185 * K
CX, CY = W / 2, H * 0.52
rng = np.random.default_rng(5)


def smooth(t):
    return t * t * (3 - 2 * t)


# ======================================================================
# WINGS: each wing is an outline given as (angle, reach) from its root,
# filled with dots. Veins run from the root to the edge.
# ======================================================================
def wing(root_y, angles, reach, n, veins):
    angles = np.deg2rad(angles)
    th = rng.uniform(angles[0], angles[-1], n)
    s = np.sqrt(rng.random(n))
    kind = rng.random(n)
    rim = kind < 0.14
    vein = (kind >= 0.14) & (kind < 0.30)
    spot = (kind >= 0.30) & (kind < 0.36)                     # white dots near the edge
    th = np.where(vein, rng.choice(np.linspace(angles[0], angles[-1], veins + 2)[1:-1], n), th)
    spots = np.linspace(angles[0], angles[-1], 13)[1:-1]
    th = np.where(spot, rng.choice(spots, n) + rng.normal(0, 0.018, n), th)
    s = np.where(rim, 1 - 0.015 * rng.random(n), s)
    s = np.where(spot, 0.89 + rng.normal(0, 0.014, n), s)
    R = np.interp(th, angles, reach) * (1 + 0.018 * np.sin(22 * th))   # wavy edge
    x = 0.07 + s * R * np.cos(th)
    y = root_y + s * R * np.sin(th)

    # colours: electric blue inside, violet outside, dark band, white spots
    t = s[:, None]
    col = (1 - t) * np.array([0.05, 0.85, 1.0]) + t * np.array([0.30, 0.15, 1.0])
    col *= np.where((s > 0.78) & (s < 0.97), 0.30, 0.75)[:, None]
    col[vein] = col[vein] * 0.4 + [0.20, 0.65, 0.90]
    col[rim] = [0.65, 0.30, 1.0]
    col[spot] = [1.0, 1.0, 1.0]
    return x, y, col


_w = [wing(0.12, [-8, 10, 28, 45, 56, 72, 92],
           [0.75, 1.20, 1.65, 1.88, 1.66, 0.98, 0.30], 7000, 8),      # front wing
      wing(-0.06, [-95, -78, -60, -42, -20, 0, 14],
           [0.35, 1.05, 1.38, 1.36, 1.22, 0.96, 0.55], 5500, 7)]      # hind wing
WX = np.concatenate([w[0] for w in _w])
WY = np.concatenate([w[1] for w in _w])
WC = np.concatenate([w[2] for w in _w])


def wings(t, open_up):
    """Both wings at time t. The tips lag behind the root, so the wings bend."""
    reach = np.hypot(WX, WY)
    flap = 0.18 + 0.78 * np.sin(2 * np.pi * 1.25 * t - 0.75 * reach - 0.20 * (WY < 0))
    ang = (1 - open_up) * (1.40 - 0.04 * reach) + open_up * flap     # starts folded
    x, z = WX * np.cos(ang), WX * np.sin(ang)
    points = np.concatenate([np.stack([x, WY, z], 1), np.stack([-x, WY, z], 1)])
    nz, nx = np.cos(ang), np.sin(ang)
    zero = np.zeros_like(nx)
    normals = np.concatenate([np.stack([-nx, zero, nz], 1), np.stack([nx, zero, nz], 1)])
    return points, normals


# ======================================================================
# BODY AND ANTENNAE
# ======================================================================
def blob(n, centre, size):
    p = rng.standard_normal((n, 3))
    p /= np.linalg.norm(p, axis=1)[:, None]
    return p * size + centre


BODY = np.concatenate([blob(900, [0, -0.45, 0], [0.065, 0.46, 0.065]),     # abdomen
                       blob(700, [0, 0.08, 0], [0.11, 0.20, 0.11]),        # thorax
                       blob(350, [0, 0.36, 0], [0.085, 0.09, 0.085])])     # head
BODY_COL = np.tile([0.45, 0.30, 0.85], (len(BODY), 1))
BODY_COL[(BODY[:, 1] < -0.1) & (np.sin(34 * BODY[:, 1]) > 0.4)] = [0.2, 0.8, 1.0]   # stripes


def antennae(t):
    u = np.concatenate([np.linspace(0, 1, 260), 1 + 0.03 * np.sin(np.arange(60))])
    sway = 0.05 * np.sin(3.0 * t)
    sides = []
    for side in (-1, 1):
        x = side * (0.05 + (0.24 + sway) * u ** 1.6)
        y = 0.42 + 0.78 * u
        z = 0.08 + 0.75 * u ** 0.8
        p = np.stack([x, y, z], 1)
        p[260:] += 0.028 * np.stack([np.cos(np.arange(60) * 2.4),
                                    np.sin(np.arange(60) * 2.4), np.zeros(60)], 1)
        sides.append(p)
    return np.concatenate(sides)


# floating dots
M = 280
D0 = np.stack([rng.uniform(-1.9, 1.9, M), rng.uniform(-1.9, 1.9, M),
               rng.uniform(-0.6, 2.6, M)], 1)
D_SPEED = rng.uniform(0.004, 0.012, M)
D_PH = rng.random(M) * 6.28
D_COL = np.where((rng.random(M) < 0.18)[:, None], [0.55, 0.55, 0.6], [0.25, 0.55, 1.0])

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
    t = f / FPS
    open_up = smooth(np.clip((f - 30) / 75, 0, 1))           # rests, then takes off
    elev = 0.55 + 0.25 * smooth(min(f / (FRAMES * 0.6), 1.0))
    yaw = 0.60 * np.sin(2 * np.pi * f / FRAMES)

    Wp, Wn = wings(t, open_up)
    nx, nd, nu = cam(Wn, yaw, elev)
    diff = np.abs(nx * LIGHT[0] + nd * LIGHT[1] + nu * LIGHT[2])
    wcol = np.concatenate([WC, WC]) * (0.45 + 0.65 * diff)[:, None]

    ant = antennae(t)
    ant_col = np.tile([0.75, 0.55, 1.0], (len(ant), 1))
    P = np.concatenate([Wp, BODY, ant])
    C = np.concatenate([wcol, BODY_COL * 0.75, ant_col * 1.3])

    # light, airy flight
    P[:, 2] += open_up * (-0.16 * np.sin(2 * np.pi * 1.25 * t - 0.4) + 0.08 * np.sin(1.3 * t))
    P[:, 0] += open_up * 0.10 * np.sin(0.9 * t)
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
    title = "butterfly"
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
    ap = argparse.ArgumentParser(description="Flying dotted 3D butterfly")
    ap.add_argument("--save", action="store_true", help="write butterfly.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as butterfly_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("butterfly_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("butterfly.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()