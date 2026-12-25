"""
Dotted sea waves under a moonlit sky

  pip install numpy opencv-python
  python sea.py              -> live preview (Q or Esc quits, Space pauses)
  python sea.py --save       -> writes sea.mp4 using all CPU cores (needs ffmpeg)
  python sea.py --fast       -> 720x900 instead of 1080x1350
  python sea.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python sea.py --png 200    -> save frame 200 as sea_frame.png
  python sea.py --save --workers 4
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
SCALE = 150 * K
CX, CY = W / 2, H * 0.50
rng = np.random.default_rng(5)


def smooth(t):
    return t * t * (3 - 2 * t)


# ======================================================================
# SEA AND MOON
# ======================================================================
HORIZON = H * 0.40
FOCAL = W * 0.90
EYE = 1.15                                                    # camera height above the water

N = 70000
DIST = 1 / rng.uniform(1 / 45, 1 / 1.15, N)                   # more dots close to the camera
SX = rng.uniform(-0.68, 0.68, N) * DIST
GRAIN = 0.65 + 0.35 * rng.random(N)

# waves: direction (degrees), wavelength, height, speed
WAVES = [(262, 5.2, 0.150, 1.5), (285, 3.1, 0.085, 1.9), (245, 1.9, 0.048, 2.4),
         (300, 1.05, 0.022, 3.2), (225, 0.62, 0.012, 4.1)]


def sea(t):
    """Water surface: dots move in circles, which gives sharp crests (Gerstner waves)."""
    x, y = SX.copy(), DIST.copy()
    z = np.zeros(N)
    slope = np.zeros(N)
    for deg, length, amp, speed in WAVES:
        dx, dy = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        k = 2 * np.pi / length
        phase = k * (dx * SX + dy * DIST) - speed * t * 1.6
        x -= 0.85 * amp * dx * np.sin(phase)
        y -= 0.85 * amp * dy * np.sin(phase)
        z += amp * np.cos(phase)
        slope += amp * k * np.sin(phase)
    return x, y, z, slope


MOON_X, MOON_Y, MOON_R = W * 0.62, H * 0.17, W * 0.075
_r = MOON_R * np.sqrt(rng.random(5200))
_a = rng.random(5200) * 6.283
MX = (MOON_X + _r * np.cos(_a)).astype(np.intp)
MY = (MOON_Y + _r * np.sin(_a)).astype(np.intp)
_mb = 0.35 + 0.20 * rng.random(5200)
for _ in range(9):                                            # soft craters
    cx, cy = rng.uniform(-0.6, 0.6, 2) * MOON_R
    _mb[np.hypot(MX - MOON_X - cx, MY - MOON_Y - cy) < rng.uniform(0.12, 0.3) * MOON_R] *= 0.6
MOON_COL = np.array([1.0, 0.95, 0.80]) * _mb[:, None]


# background stars (screen positions, so they never drift)
M = 700
STAR_X = rng.integers(0, W - 1, M)
STAR_Y = rng.integers(0, H - 1, M)
STAR_PH = rng.random(M) * 6.28
STAR_RATE = rng.uniform(1.5, 5.0, M)
STAR_COL = np.where((rng.random(M) < 0.25)[:, None], [1.0, 0.9, 0.7], [0.65, 0.75, 1.0])
STAR_COL *= np.where(rng.random(M) < 0.08, 2.0, 1.0)[:, None]      # a few brighter ones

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
    x, y, z, slope = sea(t)
    y = np.maximum(y, 0.9)
    ix = (W / 2 + FOCAL * x / y).astype(np.intp)
    iy = (HORIZON + FOCAL * (EYE - z) / y).astype(np.intp)

    height = np.clip((z + 0.20) / 0.45, 0, 1)[:, None]        # 0 = trough, 1 = crest
    col = (1 - height) * np.array([0.01, 0.09, 0.42]) + height * np.array([0.02, 0.70, 0.75])
    col *= (GRAIN * np.clip(0.60 + 0.90 * slope, 0.20, 1.35))[:, None]
    foam = np.clip((z - 0.15) / 0.10, 0, 1)[:, None] * GRAIN[:, None]
    col += foam * np.array([0.85, 0.95, 1.0])

    # moonlight glittering on the water, in a path below the moon
    path = np.exp(-((ix - MOON_X) / (W * 0.045 + 0.20 * np.maximum(iy - HORIZON, 0))) ** 2)
    spark = np.clip(np.sin(9 * x + 2.3 * np.sin(5 * y) + 3.1 * t) * np.sin(31 * y + 2.0 * np.sin(4 * x) - 4.3 * t) + 1.6 * slope, 0, 1)
    col += (path * (0.12 + 1.10 * spark))[:, None] * np.array([1.0, 0.82, 0.50])
    col *= np.clip(1.15 - y / 48, 0.15, 1.0)[:, None]         # fades into the distance

    acc = np.zeros((H, W, 3), np.float32)
    deposit(acc, ix, iy, col * 0.85)
    deposit(acc, MX, MY, MOON_COL)

    twinkle = 0.15 + 0.85 * (0.5 + 0.5 * np.sin(t * STAR_RATE + STAR_PH)) ** 2
    sky = (STAR_Y < HORIZON - 8) & (np.hypot(STAR_X - MOON_X, STAR_Y - MOON_Y) > MOON_R * 1.3)
    deposit(acc, STAR_X[sky], STAR_Y[sky], (STAR_COL * twinkle[:, None])[sky])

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
    title = "sea"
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
    ap = argparse.ArgumentParser(description="Dotted moonlit sea")
    ap.add_argument("--save", action="store_true", help="write sea.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as sea_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("sea_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("sea.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()