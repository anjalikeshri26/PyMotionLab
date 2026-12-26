"""
A galaxy that turns into a name

  pip install numpy opencv-python
  python cosmos.py              -> live preview (Q or Esc quits, Space pauses)
  python cosmos.py --save       -> writes cosmos.mp4 using all CPU cores (needs ffmpeg)
  python cosmos.py --fast       -> 720x900 instead of 1080x1350
  python cosmos.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python cosmos.py --png 200    -> save frame 200 as cosmos_frame.png
  python cosmos.py --save --workers 4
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
# A GALAXY THAT TURNS INTO A NAME
# ======================================================================
def option(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv[:-1] else default


NAME = option("--name", "ANJALI").upper()
TAGLINE = option("--tagline", "").upper()
FONT = cv2.FONT_HERSHEY_TRIPLEX
N = 24000
CY_ = H * 0.46


def letters(text, width, cy, n, scale=10, thick=24):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
    mask = np.zeros((th + 120, tw + 120), np.uint8)
    cv2.putText(mask, text, (60, th + 60), FONT, scale, 255, thick, cv2.LINE_AA)
    ys, xs = np.nonzero(mask > 128)
    edge = mask - cv2.erode(mask, np.ones((7, 7), np.uint8))
    ey, ex = np.nonzero(edge > 128)
    a, b_ = rng.integers(0, len(xs), n - n // 3), rng.integers(0, len(ex), n // 3)
    x = np.concatenate([xs[a], ex[b_]]) + rng.random(n)
    y = np.concatenate([ys[a], ey[b_]]) + rng.random(n)
    k = width / (xs.max() - xs.min())
    return (np.stack([W / 2 + (x - (xs.min() + xs.max()) / 2) * k,
                      cy + (y - (ys.min() + ys.max()) / 2) * k], 1),
            np.arange(n) >= n - n // 3)


TARGET, IS_EDGE = letters(NAME, W * 0.86, CY_, N)

# spiral galaxy, seen at a slant
_arm = rng.integers(0, 4, N)
G_R = 0.04 + 0.96 * rng.random(N) ** 1.35
G_A = _arm * np.pi / 2 + 4.2 * np.log(G_R + 0.12) + rng.standard_normal(N) * 0.22
_core = rng.random(N) < 0.18
G_R = np.where(_core, np.abs(rng.standard_normal(N)) * 0.09, G_R)
G_A = np.where(_core, rng.random(N) * 6.283, G_A)
G_COL = (np.clip(1 - G_R * 2.2, 0, 1)[:, None] * np.array([1.0, 0.75, 0.35])
         + np.clip(G_R * 2.2, 0, 1)[:, None] * np.array([0.35, 0.45, 1.0]))
G_COL[rng.random(N) < 0.05] = [1.0, 0.20, 0.65]
G_COL *= rng.uniform(0.15, 0.48, N)[:, None]
_u = np.clip((TARGET[:, 0] - W * 0.07) / (W * 0.86), 0, 1)[:, None]
_stops = np.array([[0.15, 0.85, 1.0], [0.60, 0.35, 1.0], [1.0, 0.25, 0.65], [1.0, 0.70, 0.20]])
N_COL = np.stack([np.interp(_u[:, 0], [0, 0.35, 0.7, 1], _stops[:, k]) for k in range(3)], 1)
LAG, PH = rng.random(N), rng.random(N) * 6.283

M = 900
STX, STY, STP = rng.random(M) * W, rng.random(M) * H, rng.random(M) * 6.283
STC = np.where((rng.random(M) < 0.2)[:, None], [1.0, 0.85, 0.6], [0.65, 0.75, 1.0])
# soft nebula clouds
_c = rng.integers(0, 4, 9000)
_centres = np.array([(0.20, 0.25), (0.80, 0.30), (0.25, 0.74), (0.75, 0.70)])
NEB_X = _centres[_c, 0] * W + rng.standard_normal(9000) * W * 0.11
NEB_Y = _centres[_c, 1] * H + rng.standard_normal(9000) * H * 0.055
NEB_C = np.array([[0.35, 0.08, 0.60], [0.05, 0.25, 0.60], [0.05, 0.35, 0.45], [0.55, 0.05, 0.35]])[_c] * 0.16

if TAGLINE:
    TAG, _ = letters(TAGLINE, min(W * 0.70, W * 0.055 * len(TAGLINE)), H * 0.60, 3500, 4, 6)

BURST, FORM = 3.5, 4.2                                        # galaxy bursts, then the name forms
LEAVE = 11.6                                                  # the name flows back into a galaxy


def cloud(t):
    spin = -0.5 * t - 0.5 * np.exp(2 * np.clip(t - 2.0, 0, 1.5))
    if t > LEAVE:
        spin = -0.5 * (t - FRAMES / FPS) - 0.5 * np.exp(0)    # ends where it began, so it loops
    a = G_A + spin * (1.25 - 0.55 * G_R)
    squeeze = 1 - 0.55 * smooth(np.clip((t - 2.0) / 1.5, 0, 1)) * (t < LEAVE)
    r = G_R * W * 0.49 * squeeze
    x, y = r * np.cos(a), r * np.sin(a) * 0.55
    tilt = -0.35
    galaxy = np.stack([W / 2 + x * np.cos(tilt) - y * np.sin(tilt), CY_ + x * np.sin(tilt) + y * np.cos(tilt)], 1)

    w = smooth(np.clip((t - FORM - 1.4 * LAG) / 1.8, 0, 1)) - smooth(np.clip((t - LEAVE - 0.6 * LAG) / 0.8, 0, 1))
    age = np.maximum(t - BURST, 0)
    fling = (1 - np.exp(-4 * age)) * (1 - w) * (t < LEAVE)
    p = galaxy * (1 - w[:, None]) + TARGET * w[:, None]
    p += (fling * W * (0.10 + 0.45 * LAG))[:, None] * np.stack([np.cos(PH), np.sin(PH)], 1)
    swirl = np.sin(np.pi * w) * 90 * K
    p += swirl[:, None] * np.stack([np.cos(PH + 3 * t), np.sin(PH + 3 * t)], 1)
    p += w[:, None] * 1.8 * K * np.stack([np.sin(PH + 4 * t), np.cos(1.7 * PH + 5 * t)], 1)

    name = N_COL * (0.13 + 0.12 * np.sin(PH * 3 + 4 * t))[:, None]
    name[IS_EDGE] = N_COL[IS_EDGE] * 0.34 + 0.07
    sweep = np.exp(-((TARGET[:, 0] - ((t - 7.0) % 2.8) * W * 0.7 + 0.2 * (TARGET[:, 1] - CY_)) / (W * 0.035)) ** 2)
    name *= (1 + 1.8 * sweep * (t > 7.0))[:, None]
    col = G_COL * (1 - w[:, None]) + name * w[:, None]
    return p, col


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


def deposit(acc, ix, iy, colors):
    """Add coloured dots into the float32 image, touching only the lit pixels."""
    ok = (ix >= 0) & (ix < W - 1) & (iy >= 0) & (iy < H - 1)
    idx = (iy[ok] * W + ix[ok]) * 3
    idx = (idx[:, None] + np.arange(3)).ravel()
    np.add.at(acc.reshape(-1), idx, colors[ok].astype(np.float32).ravel())


def frame(f):
    """Render frame f (may be fractional) as an RGB uint8 image."""
    t = f / FPS
    acc = np.zeros((H, W, 3), np.float32)

    def put(x, y, col):
        deposit(acc, np.asarray(x).astype(np.intp), np.asarray(y).astype(np.intp), col)

    put(NEB_X + 18 * K * np.sin(0.3 * t + NEB_Y * 0.01), NEB_Y, NEB_C)
    twinkle = 0.10 + 0.90 * (0.5 + 0.5 * np.sin(2.5 * t + STP * 3)) ** 3
    put(STX, STY, STC * twinkle[:, None])

    p, col = cloud(t)
    put(p[:, 0], p[:, 1], col)

    for start, x0, y0 in [(1.2, 0.95, 0.08), (6.4, 0.75, 0.12), (8.6, 0.98, 0.66), (10.3, 0.55, 0.05)]:
        age = t - start
        if 0 <= age < 0.9:                                    # shooting stars
            u = np.linspace(0, 1, 260)
            x = x0 * W - (age * 0.95 - 0.22 * u) * W
            y = y0 * H + (age * 0.95 - 0.22 * u) * W * 0.42
            put(x, y, np.array([0.85, 0.90, 1.0]) * ((1 - u) ** 2 * (1 - age / 0.9) * 1.5)[:, None])

    if 0 <= t - BURST < 1.2:                                  # ring of light
        a = np.linspace(0, 6.283, 4000)
        r = W * 1.0 * (1 - np.exp(-2.6 * (t - BURST)))
        put(W / 2 + r * np.cos(a), CY_ + r * np.sin(a),
            np.tile([0.8, 0.7, 1.0], (4000, 1)) * (1 - (t - BURST) / 1.2))
    if TAGLINE:
        fade = smooth(np.clip((t - 7.0) / 1.2, 0, 1)) - smooth(np.clip((t - LEAVE) / 0.6, 0, 1))
        put(TAG[:, 0], TAG[:, 1], np.tile([0.75, 0.85, 1.0], (len(TAG), 1)) * 0.40 * fade)

    dots = blur(acc, SIGMA) * np.float32(2 * np.pi * SIGMA ** 2 * 0.95)
    glow = blur(cv2.resize(acc, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST), GLOW_SIGMA)
    out = dots + 3.2 * cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
    out = 1 - cv2.exp(out * -1.25)
    if t >= BURST:
        out = out + (1 - out) * np.float32(0.6 * np.exp(-(t - BURST) / 0.12))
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
    title = "cosmos"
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
    ap = argparse.ArgumentParser(description="Your name in the cosmos")
    ap.add_argument("--save", action="store_true", help="write cosmos.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as cosmos_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    ap.add_argument("--name", default="", help="name to spell (default ANJALI)")
    ap.add_argument("--tagline", default="", help="small line under the name")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("cosmos_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("cosmos.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()