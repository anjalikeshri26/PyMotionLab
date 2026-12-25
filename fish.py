"""
Dotted fish swimming under water

  pip install numpy opencv-python
  python fish.py              -> live preview (Q or Esc quits, Space pauses)
  python fish.py --save       -> writes fish.mp4 using all CPU cores (needs ffmpeg)
  python fish.py --fast       -> 720x900 instead of 1080x1350
  python fish.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python fish.py --png 200    -> save frame 200 as fish_frame.png
  python fish.py --save --workers 4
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
SCALE = 200 * K
CX, CY = W / 2, H * 0.50
rng = np.random.default_rng(5)


def smooth(t):
    return t * t * (3 - 2 * t)


# ======================================================================
# FISH: one dotted model, drawn many times. The head points towards +x.
# ======================================================================
def fish_model():
    n = 3200
    u = rng.random(n)                                         # 0 = tail end, 1 = nose
    a = rng.random(n) * 6.283
    half = 0.19 * np.sin(np.pi * u ** 0.85) ** 0.75 + 0.022
    body = np.stack([u - 0.5, 0.45 * half * np.cos(a), half * np.sin(a)], 1)
    stripe = (np.abs(u - 0.70) < 0.045) | (np.abs(u - 0.40) < 0.040)
    bright = 0.35 + 0.30 * np.clip(np.sin(a), 0, 1) + 0.15 * rng.random(n)
    outline = np.abs(np.sin(a)) > 0.985
    bright[outline] = 1.0

    def fin(m, points, value):
        edge = rng.random(m) < 0.25
        value = np.where(edge, 1.0, value)
        return points, value, edge

    m = 900                                                   # forked tail
    r = rng.random(m) ** 0.6
    v = rng.uniform(-1, 1, m)
    v = np.where(rng.random(m) < 0.20, np.sign(v), np.round(v * 6) / 6)
    tail = np.stack([-0.48 - 0.30 * r * (0.55 + 0.45 * v ** 2), 0 * r, 0.24 * r * v], 1)

    m = 350                                                   # top and belly fins
    s, h = rng.random(m), rng.random(m) ** 0.6
    top = np.stack([0.18 - 0.42 * s - 0.10 * h, 0 * s, 0.17 + 0.13 * h * np.sin(np.pi * s)], 1)
    low = np.stack([0.02 - 0.25 * s - 0.08 * h, 0 * s, -0.17 - 0.09 * h * np.sin(np.pi * s)], 1)

    pts = np.concatenate([body, tail, top, low])
    val = np.concatenate([bright, np.where(np.abs(v) > 0.99, 1.0, 0.45), np.full(2 * m, 0.45)])
    white = np.concatenate([stripe, np.zeros(len(pts) - n, bool)])
    e = rng.random((140, 2))
    ea, er = e[:, 0] * 6.283, 0.016 + 0.020 * e[:, 1]
    eye = np.stack([0.34 + er * np.cos(ea), np.full(140, -0.075), 0.045 + er * np.sin(ea)], 1)
    return pts, val, white, eye


FISH, FVAL, FWHITE, EYE_PTS = fish_model()
COLOURS = [(1.0, 0.35, 0.02), (1.0, 0.80, 0.05), (0.10, 0.60, 1.0),
           (1.0, 0.15, 0.45), (0.55, 0.30, 1.0), (0.10, 1.0, 0.65)]
# x start, depth, height, size, speed, direction, colour
SCHOOL = [(-0.4, -0.3, 0.55, 1.15, 0.34, 1, 0), (1.6, 0.6, 1.35, 0.70, 0.42, -1, 2),
          (-1.9, 0.9, 1.05, 0.55, 0.50, 1, 1), (-2.2, 1.0, 0.80, 0.50, 0.50, 1, 1),
          (-2.5, 0.8, 1.20, 0.48, 0.50, 1, 1), (0.9, 0.2, -0.35, 0.85, 0.30, -1, 3),
          (-1.2, 1.4, -0.10, 0.60, 0.38, 1, 4), (2.3, -0.2, -1.00, 0.75, 0.45, -1, 5),
          (0.2, 1.8, 0.20, 0.55, 0.26, -1, 2)]


def school(t):
    points, colours = [], []
    for i, (x0, depth, height, size, speed, way, c) in enumerate(SCHOOL):
        beat = 7.0 + 8.0 * speed
        def swim(p):
            back = 0.55 - p[:, 0]                             # the tail moves the most
            q = p.copy()
            q[:, 1] += 0.17 * back ** 2 * np.sin(beat * t + 5.5 * p[:, 0] + i)
            q = q * size
            q[:, 0] += 0.42 * q[:, 1]                         # turned a little, so the wiggle shows
            q[:, 0] *= way
            x = (x0 + way * speed * t + 2.8) % 5.6 - 2.8
            q += [x, depth, height + 0.09 * np.sin(1.1 * t + 2 * i)]
            return q
        col = np.array(COLOURS[c]) * FVAL[:, None]
        col[FWHITE] = 0.85
        points += [swim(FISH), swim(EYE_PTS)]
        colours += [col, np.tile([1.0, 1.0, 1.0], (len(EYE_PTS), 1))]
    return points, colours


# ======================================================================
# SEAWEED, SAND, BUBBLES, LIGHT RAYS, PLANKTON
# ======================================================================
def seaweed(t):
    points, colours = [], []
    u = np.linspace(0, 1, 330)
    for i, (x, y, tall) in enumerate(WEEDS):
        bend = 0.22 * u ** 1.5 * np.sin(1.4 * t - 3.5 * u + i)
        wid = 0.055 * (1 - u) + 0.008
        z = -2.05 + tall * u
        for side in (-1, 0, 1):
            points.append(np.stack([x + bend + side * wid, np.full(330, y), z], 1))
            colours.append(np.tile(np.array([0.05, 0.80, 0.30]) * (0.65 if side else 0.35), (330, 1)))
    return points, colours


WEEDS = [(rng.choice([-1, 1]) * rng.uniform(0.5, 1.8), rng.uniform(-0.2, 1.6),
          rng.uniform(0.6, 1.7)) for _ in range(16)]
SAND = np.stack([rng.uniform(-2.4, 2.4, 9000), rng.uniform(-0.8, 2.6, 9000), np.zeros(9000)], 1)
SAND[:, 2] = -2.05 + 0.08 * np.sin(3 * SAND[:, 0]) * np.sin(4 * SAND[:, 1])
SAND_COL = np.array([0.75, 0.55, 0.28]) * rng.uniform(0.2, 0.6, 9000)[:, None]

NB = 45
BX, BY = rng.uniform(-1.7, 1.7, NB), rng.uniform(-0.3, 1.5, NB)
BZ, BR = rng.random(NB) * 4.6, rng.uniform(0.018, 0.055, NB)


def bubbles(t):
    a = np.linspace(0, 6.283, 40)
    z = (BZ + t * (0.35 + 6 * BR)) % 4.6 - 2.1
    x = BX + 0.05 * np.sin(2.5 * t + BZ * 3)
    p = np.stack([(x[:, None] + BR[:, None] * np.cos(a)), np.repeat(BY[:, None], 40, 1),
                  (z[:, None] + BR[:, None] * np.sin(a))], 2)
    return p.reshape(-1, 3)


NR = 9000
RAY = rng.integers(0, 5, NR)
RU = rng.random(NR)
RV = rng.standard_normal(NR)


def rays(t):
    x = -1.8 + 0.85 * RAY + 0.9 * RU + RV * (0.03 + 0.10 * RU) + 0.10 * np.sin(0.7 * t + RAY)
    p = np.stack([x, np.full(NR, 2.4), 2.6 - 3.8 * RU], 1)
    glow = (1 - RU) * (0.6 + 0.4 * np.sin(1.2 * t + 2 * RAY))
    return p, np.array([0.10, 0.45, 0.60]) * (0.40 * glow)[:, None]


PL = np.stack([rng.uniform(-2.2, 2.2, 600), rng.uniform(-0.5, 2.5, 600), rng.uniform(-2, 2.4, 600)], 1)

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
    yaw, elev = 0.0, 0.06
    fish_p, fish_c = school(t)
    weed_p, weed_c = seaweed(t)
    ray_p, ray_c = rays(t)
    bub = bubbles(t)
    drift = PL + np.stack([0.06 * np.sin(0.5 * t + PL[:, 2] * 3), 0 * PL[:, 0],
                           0.05 * np.sin(0.7 * t + PL[:, 0] * 4)], 1)
    P = np.concatenate(fish_p + weed_p + [ray_p, SAND, bub, drift])
    C = np.concatenate(fish_c + weed_c + [ray_c, SAND_COL, np.tile([0.45, 0.75, 1.0], (len(bub), 1)),
                                          np.tile([0.15, 0.35, 0.50], (len(drift), 1))])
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

    # dots + glow
    dots = blur(acc, SIGMA) * np.float32(2 * np.pi * SIGMA ** 2 * 0.95)
    glow = blur(cv2.resize(acc, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST), GLOW_SIGMA)
    out = dots + 3.2 * cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
    out = 1 - cv2.exp(out * -1.25)
    water = np.linspace(1, 0, H, dtype=np.float32)[:, None, None]   # deep blue, lighter at the top
    out = out + (1 - out) * (np.float32([0.0, 0.03, 0.09]) + water * np.float32([0.0, 0.07, 0.12]))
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
    title = "fish"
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
    ap = argparse.ArgumentParser(description="Dotted underwater fish")
    ap.add_argument("--save", action="store_true", help="write fish.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as fish_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("fish_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("fish.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()