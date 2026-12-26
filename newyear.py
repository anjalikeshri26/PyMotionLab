"""
New Year transition: 2026 -> countdown -> 2027.  --name adds a name

  pip install numpy opencv-python
  python newyear.py              -> live preview (Q or Esc quits, Space pauses)
  python newyear.py --save       -> writes newyear.mp4 using all CPU cores (needs ffmpeg)
  python newyear.py --fast       -> 720x900 instead of 1080x1350
  python newyear.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python newyear.py --png 200    -> save frame 200 as newyear_frame.png
  python newyear.py --save --workers 4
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
FRAMES = 480                              # 16 s at 30 fps
SCALE = 224 * K
CX, CY = W / 2, H * 0.355
rng = np.random.default_rng(5)


def smooth(t):
    return t * t * (3 - 2 * t)


# ======================================================================
# NUMBERS MADE OF PARTICLES
# ======================================================================
NAME = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv[:-1] else ""
N = 16000
FONT = cv2.FONT_HERSHEY_TRIPLEX


def shape(text, width, cy):
    """N dot positions that spell the text, ordered left to right so morphs look tidy."""
    (tw, th), _ = cv2.getTextSize(text, FONT, 10, 30)
    canvas = np.zeros((th + 120, tw + 120), np.uint8)
    cv2.putText(canvas, text, (60, th + 60), FONT, 10, 255, 30, cv2.LINE_AA)
    ys, xs = np.nonzero(canvas > 128)
    pick = rng.integers(0, len(xs), N)
    x = xs[pick] + rng.random(N)
    y = ys[pick] + rng.random(N)
    k = width / (xs.max() - xs.min())
    x = W / 2 + (x - (xs.min() + xs.max()) / 2) * k
    y = cy + (y - (ys.min() + ys.max()) / 2) * k
    order = np.argsort(x + 0.02 * W * rng.random(N))
    return np.stack([x[order], y[order]], 1)


CY_ = H * 0.36
OLD = shape("2026", W * 0.80, CY_)
NEW = shape("2027", W * 0.80, CY_)
COUNT = [shape(str(n), W * (0.14 if n == 1 else 0.30), CY_) for n in (5, 4, 3, 2, 1)]

_a = rng.random(N) * 6.283
_r = np.sqrt(rng.random(N))
SPACE = np.stack([W / 2 + W * 1.1 * _r * np.cos(_a), CY_ + H * 0.65 * _r * np.sin(_a)], 1)
BOOM = np.stack([np.cos(_a), np.sin(_a)], 1) * (W * (0.15 + 0.75 * rng.random(N)))[:, None]
PHASE = rng.random(N) * 6.283
LAG = rng.random(N)

# (start time, shape): each shape takes over from the one before
PLAN = [(0.0, SPACE), (0.3, OLD), (3.0, COUNT[0]), (4.0, COUNT[1]), (5.0, COUNT[2]),
        (6.0, COUNT[3]), (7.0, COUNT[4])]
BANG = 8.0
GOLD = np.array([1.0, 0.68, 0.12])


def numbers(t):
    """Positions and colours of the main particle cloud."""
    if t < BANG:
        i = max(k for k, (start, _) in enumerate(PLAN) if start <= t)
        prev = PLAN[max(i - 1, 0)][1]
        dur = 1.6 if i == 1 else 0.55
        w = smooth(np.clip((t - PLAN[i][0]) / dur * 1.35 - 0.35 * LAG, 0, 1))[:, None]
        p = prev * (1 - w) + PLAN[i][1] * w
        swirl = (np.sin(np.pi * w[:, 0]) * 70 * K)
        p = p + swirl[:, None] * np.stack([np.cos(PHASE + 4 * t), np.sin(PHASE + 4 * t)], 1)
        col = np.tile([0.30, 0.65, 1.0] if i < 2 else [1.0, 0.35, 0.65], (N, 1))
        if i >= 2:
            col = np.tile([[0.2, 0.9, 1.0], [0.4, 1.0, 0.4], [1.0, 0.85, 0.2],
                           [1.0, 0.5, 0.1], [1.0, 0.2, 0.3]][i - 2], (N, 1))
    else:
        age = t - BANG
        out = COUNT[4] + BOOM * (1 - np.exp(-3.0 * age))
        out[:, 1] += 90 * K * age ** 2
        w = smooth(np.clip((age - 0.7 - 0.5 * LAG) / 1.1, 0, 1))[:, None]
        p = out * (1 - w) + NEW * w
        sweep = np.exp(-((NEW[:, 0] - ((age * 0.55) % 1.6 - 0.3) * W) / (W * 0.05)) ** 2)
        col = GOLD + (sweep[:, None] + (1 - w) * 0.3) * [0.2, 0.35, 0.8]
    jitter = 1.6 * K * np.stack([np.sin(PHASE + 6 * t), np.cos(1.3 * PHASE + 7 * t)], 1)
    shimmer = 0.55 + 0.45 * np.sin(PHASE * 3 + 5 * t)
    return p + jitter, col * (0.20 + 0.20 * shimmer)[:, None]


# ======================================================================
# SKY, CITY, FIREWORKS, CONFETTI, GREETING
# ======================================================================
PALETTE = np.array([[1.0, 0.15, 0.3], [1.0, 0.75, 0.1], [0.2, 1.0, 0.5],
                    [0.2, 0.6, 1.0], [0.8, 0.3, 1.0]])
NST = 600
STX, STY = rng.random(NST) * W, rng.random(NST) * H * 0.85
STP = rng.random(NST) * 6.283

_sx, _sy, _sc = [], [], []
x = 0.0
while x < W:
    bw = rng.uniform(40, 95) * K
    top = H - rng.uniform(70, 210) * K
    yy = np.arange(top, H, 3 * K)
    xx = np.arange(x, x + bw, 3 * K)
    for px, py in [(xx, np.full(len(xx), top)), (np.full(len(yy), x), yy), (np.full(len(yy), x + bw), yy)]:
        _sx.append(px)
        _sy.append(py)
        _sc.append(np.tile([0.10, 0.22, 0.55], (len(px), 1)))
    for wx in np.arange(x + 9 * K, x + bw - 7 * K, 13 * K):
        for wy in np.arange(top + 12 * K, H - 8 * K, 17 * K):
            if rng.random() < 0.35:
                _sx.append(wx + np.array([0, 2, 0, 2]) * K)
                _sy.append(wy + np.array([0, 0, 3, 3]) * K)
                _sc.append(np.tile([0.75, 0.55, 0.20], (4, 1)))
    x += bw + 6 * K
SKY_X, SKY_Y, SKY_C = map(np.concatenate, (_sx, _sy, _sc))

_r2 = np.random.default_rng(11)
SHOWS = [(BANG + 0.1 + 0.33 * i, _r2.uniform(0.10, 0.90), _r2.uniform(0.07, 0.62), i % 5)
         for i in range(21)]
FDIR = rng.random(520) * 6.283
FSPD = np.where(rng.random(520) < 0.55, 0.9 + 0.1 * rng.random(520), np.sqrt(rng.random(520)) * 0.7)


def fireworks(t):
    xs, ys, cs = [], [], []
    for start, fx, fy, c in SHOWS:
        rise = (t - (start - 0.8)) / 0.8
        if 0 <= rise < 1:                                     # rocket with a sparkling tail
            u = np.clip(rise - 0.25 * np.linspace(0, 1, 50), 0, 1)
            xs.append(fx * W + 3 * K * np.sin(40 * u))
            ys.append(H - (H - fy * H) * (1 - (1 - u) ** 2))
            cs.append(GOLD * np.linspace(1, 0, 50)[:, None])
        age = t - start
        if 0 <= age < 1.9:
            for lag in range(5):
                a = max(age - 0.045 * lag, 0)
                reach = W * 0.21 * (1 - np.exp(-3.4 * a))
                xs.append(fx * W + reach * FSPD * np.cos(FDIR))
                ys.append(fy * H + reach * FSPD * np.sin(FDIR) + 55 * K * a * a)
                fade = (1 - age / 1.9) ** 1.3 * (1 - 0.18 * lag)
                col = np.tile(PALETTE[c] * fade, (520, 1))
                if age < 0.12:
                    col += 0.6
                col[::9] *= (0.5 + 1.5 * (np.sin(40 * t + FDIR[::9] * 9) > 0))[:, None]   # crackle
                cs.append(col)
    return xs, ys, cs


NC = 420
CFX, CFY = rng.random(NC) * W, rng.random(NC) * H
CFS, CFP = rng.uniform(80, 210, NC) * K, rng.random(NC) * 6.283
CFC = PALETTE[rng.integers(0, 5, NC)]


def message(text, cy, size):
    size *= K
    size *= min(1.0, 0.90 * W / cv2.getTextSize(text, FONT, size, 2)[0][0])
    (tw, th), _ = cv2.getTextSize(text, FONT, size, 2)
    mask = np.zeros((H, W), np.uint8)
    cv2.putText(mask, text, ((W - tw) // 2, int(cy + th / 2)), FONT, size, 255, max(2, int(5 * K)), cv2.LINE_AA)
    ys, xs = np.nonzero(mask > 128)
    pick = rng.random(len(xs)) < 0.35
    return xs[pick].astype(float), ys[pick].astype(float)


HX, HY = message("HAPPY NEW YEAR", H * 0.54, 2.3)
if NAME:
    nx_, ny_ = message(NAME.upper(), H * 0.62, 1.7)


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

    tw = 0.15 + 0.85 * (0.5 + 0.5 * np.sin(3 * t + STP)) ** 2
    put(STX, STY, np.array([0.55, 0.65, 1.0]) * tw[:, None])
    put(SKY_X, SKY_Y, SKY_C)

    p, col = numbers(t)
    shake = 0.0
    if BANG <= t < BANG + 0.5:
        shake = 14 * K * (1 - (t - BANG) / 0.5) * np.sin(70 * t)
    put(p[:, 0] + shake, p[:, 1], col)

    if 3.0 <= t < BANG:                                       # ring that drains each second
        a = np.linspace(0, 6.283 * (1 - (t % 1)), 1500) - 1.571
        for rad in (0.27, 0.285):
            put(W / 2 + rad * W * np.cos(a), CY_ + rad * W * np.sin(a), np.tile(col[0] * 2, (1500, 1)))
    if BANG <= t < BANG + 1.3:                                # shockwaves
        a = np.linspace(0, 6.283, 4000)
        for k, c in enumerate([(1.0, 0.9, 0.6), (1.0, 0.3, 0.6), (0.3, 0.7, 1.0)]):
            age = t - BANG - 0.13 * k
            if age > 0:
                rad = W * 1.1 * (1 - np.exp(-2.4 * age))
                put(W / 2 + rad * np.cos(a), CY_ + rad * np.sin(a),
                    np.tile(np.array(c) * max(0, 1 - age / 1.1), (4000, 1)))

    for x, y, c in zip(*fireworks(t)):
        put(x, y, c)

    if t > BANG + 2.0:
        reveal = smooth(np.clip((t - BANG - 2.0) / 1.2, 0, 1))
        shown = HX < reveal * W                               # wipes in from the left
        wave = 0.55 + 0.45 * np.sin(0.012 / K * HX - 4 * t)
        put(HX[shown], HY[shown], np.stack([np.ones(len(HX)), 0.45 + 0.45 * wave, 0.20 + 0.6 * (1 - wave)], 1)[shown] * 0.9)
        if NAME:
            put(nx_, ny_, np.tile([0.45, 0.85, 1.0], (len(nx_), 1)) * reveal)
    if t > BANG + 0.4:
        cx = CFX + 28 * K * np.sin(2 * t + CFP)
        cy = (CFY + CFS * (t - BANG - 0.4)) % H
        flip = 0.3 + 0.7 * np.abs(np.sin(6 * t + CFP))
        for d in (0, 2, 4):
            put(cx + d, cy + d // 2, CFC * flip[:, None])

    dots = blur(acc, SIGMA) * np.float32(2 * np.pi * SIGMA ** 2 * 0.95)
    glow = blur(cv2.resize(acc, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST), GLOW_SIGMA)
    out = dots + 3.2 * cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
    out = 1 - cv2.exp(out * -1.25)
    if t >= BANG:
        flash = np.float32(0.75 * np.exp(-(t - BANG) / 0.12))
        out = out + (1 - out) * flash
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
    title = "newyear"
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
    ap = argparse.ArgumentParser(description="New Year 2027 transition")
    ap.add_argument("--save", action="store_true", help="write newyear.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as newyear_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    ap.add_argument("--name", default="", help="name under the greeting")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("newyear_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("newyear.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()