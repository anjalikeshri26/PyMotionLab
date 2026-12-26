"""
Dotted Holi festival.  --name adds a name

  pip install numpy opencv-python
  python holi.py              -> live preview (Q or Esc quits, Space pauses)
  python holi.py --save       -> writes holi.mp4 using all CPU cores (needs ffmpeg)
  python holi.py --fast       -> 720x900 instead of 1080x1350
  python holi.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python holi.py --png 200    -> save frame 200 as holi_frame.png
  python holi.py --save --workers 4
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
FRAMES = 420                              # 14 s at 30 fps
SCALE = 224 * K
CX, CY = W / 2, H * 0.355
rng = np.random.default_rng(5)


def smooth(t):
    return t * t * (3 - 2 * t)


# ======================================================================
# HOLI: gulal clouds, pichkaris, bowls of colour, people, greeting
# ======================================================================
NAME = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv[:-1] else ""
FONT = cv2.FONT_HERSHEY_TRIPLEX
GULAL = np.array([[1.0, 0.05, 0.45], [1.0, 0.45, 0.02], [1.0, 0.85, 0.05],
                  [0.10, 0.95, 0.30], [0.05, 0.60, 1.0], [0.65, 0.15, 1.0]])


def message(text, cy, size):
    size *= K
    size *= min(1.0, 0.88 * W / cv2.getTextSize(text, FONT, size, 2)[0][0])
    (tw, th), _ = cv2.getTextSize(text, FONT, size, 2)
    mask = np.zeros((H, W), np.uint8)
    cv2.putText(mask, text, ((W - tw) // 2, int(cy + th / 2)), FONT, size, 255, max(2, int(9 * K)), cv2.LINE_AA)
    ys, xs = np.nonzero(mask > 128)
    pick = rng.random(len(xs)) < 0.40
    return xs[pick].astype(float), ys[pick].astype(float)


HX, HY = message("HAPPY HOLI", H * 0.12, 4.0)
if NAME:
    nx_, ny_ = message(NAME.upper(), H * 0.20, 1.8)

# gulal bursts: start time, x, y, colour
_b = np.random.default_rng(8)
BURSTS = [(0.5 + 0.55 * i, _b.uniform(0.12, 0.88), _b.uniform(0.22, 0.62), i % 6) for i in range(22)]
NP = 2600
P_DIR = rng.random((len(BURSTS), NP)) * 6.283
P_RAD = np.abs(rng.standard_normal((len(BURSTS), NP))) * 0.55 + 0.08 * rng.random((len(BURSTS), NP))
P_B = rng.uniform(0.25, 0.85, NP)


def clouds(t):
    for i, (start, fx, fy, c) in enumerate(BURSTS):
        age = t - start
        if not 0 <= age < 3.2:
            continue
        a = P_DIR[i] + 0.35 * np.sin(3 * P_RAD[i] * 6 + i) * min(age, 1.5)          # billowing
        reach = W * 0.20 * P_RAD[i] * (1 - np.exp(-3.5 * age)) * (1 + 0.18 * age)
        x = fx * W + reach * np.cos(a)
        y = fy * H + reach * np.sin(a) * 0.85 + 28 * K * age ** 2 * (0.4 + P_RAD[i])
        yield x, y, GULAL[c] * (P_B * (1 - age / 3.2) ** 1.4)[:, None]


# people celebrating with their arms up
def limb(p0, p1, width, n):
    u = rng.random(n)[:, None]
    return np.array(p0) + u * (np.array(p1) - p0) + rng.standard_normal((n, 2)) * width


PEOPLE = []
for i, (x, size) in enumerate([(0.15, 0.95), (0.38, 1.08), (0.63, 1.0), (0.85, 0.92)]):
    body = np.concatenate([limb((0, -118), (0, -55), 9, 900), limb((-9, -55), (-25, 0), 4, 300),
                           limb((9, -55), (25, 0), 4, 300),
                           limb((0, -144), (0, -144), 10, 500)])
    arms = [limb((0, 0), (side * 30, -12), 3.5, 250) for side in (-1, 1)]
    fore = [limb((0, 0), (side * 6, -36), 3.0, 250) for side in (-1, 1)]
    splash = rng.integers(0, 6, len(body))
    splash = np.where(body[:, 1] < -90, (splash // 2 + i) % 6, (splash // 3 + i + 3) % 6)
    PEOPLE.append((x, size, body, arms, fore, splash))


def people(t):
    colour_on = smooth(np.clip((t - 1.0) / 7.0, 0, 1))        # they get covered in colour
    patch = None
    for i, (fx, size, body, arms, fore, splash) in enumerate(PEOPLE):
        jump = 14 * K * abs(np.sin(3.6 * t + 1.3 * i))
        sway = 9 * np.sin(3.6 * t + i)
        base = np.array([fx * W, H * 0.86 - jump])
        pts = [body + np.clip(-body[:, 1:2] / 140, 0, 1) * [sway, 0]]
        for side, arm, hand in zip((-1, 1), arms, fore):
            shoulder = np.array([side * 10 + sway * 0.8, -112])
            lift = 6 * np.sin(7.2 * t + i + side)
            pts.append(shoulder + arm + arm[:, :1] * [0, lift / 30])
            pts.append(shoulder + [side * 30, -12 + lift] + hand)
        p = np.concatenate(pts) * size * 1.35 * K + base
        col = np.tile([0.55, 0.55, 0.70], (len(p), 1))
        hit = (np.sin(0.11 * body[:, 0] + i) * np.sin(0.09 * body[:, 1] + 2 * i) + 1) / 2 < colour_on * 0.95
        col[:len(body)][hit] = GULAL[splash][hit]
        col[len(body):] = col[len(body):] * (1 - colour_on) + GULAL[(i + 1) % 6] * colour_on
        yield p[:, 0], p[:, 1], col * 0.50


# pichkaris squirting coloured water
NW = 1100
W_PH, W_J = rng.random(NW), rng.standard_normal((NW, 2))


def pichkaris(t):
    for i, (fx, fy, way, c) in enumerate([(0.07, 0.70, 1, 4), (0.93, 0.66, -1, 0)]):
        aim = 0.95 + 0.20 * np.sin(1.9 * t + 2 * i)           # up and inwards
        nozzle = np.array([fx * W, fy * H])
        d = np.array([way * np.cos(aim), -np.sin(aim)])
        side = np.array([-d[1], d[0]])
        u = np.linspace(-1, 0, 500)
        tube_ = [nozzle + u[:, None] * d * 110 * K + side * s * 15 * K for s in (-1, -0.33, 0.33, 1)]
        p = np.concatenate(tube_)
        yield p[:, 0], p[:, 1], np.tile(GULAL[(c + 2) % 6] * 0.6, (len(p), 1))
        age = (W_PH + 0.9 * t) % 1 * 1.15
        v = W * 0.95
        x = nozzle[0] + d[0] * v * age + W_J[:, 0] * (3 + 28 * age) * K
        y = nozzle[1] + d[1] * v * age + 0.75 * H * age ** 2 * 0.5 + W_J[:, 1] * (3 + 28 * age) * K
        yield x, y, GULAL[c] * (0.8 * (1 - age / 1.3))[:, None]


# brass plates heaped with gulal
_u = rng.random(1300)
_v = rng.uniform(-1, 1, 1300)


def bowls():
    for i, fx in enumerate((0.11, 0.30, 0.50, 0.70, 0.89)):
        c = GULAL[[0, 2, 3, 1, 5][i]]
        half = 62 * K * (1 - _u)
        yield fx * W + _v * half, H * 0.955 - _u * 58 * K, c * (0.25 + 0.45 * _u)[:, None]
        a = _u * 6.283
        yield (fx * W + 70 * K * np.cos(a), H * 0.958 + 14 * K * np.sin(a),
               np.tile([0.85, 0.65, 0.20], (1300, 1)))


NC = 260
CFX, CFY = rng.random(NC) * W, rng.random(NC) * H
CFS, CFP = rng.uniform(40, 120, NC) * K, rng.random(NC) * 6.283
CFC = GULAL[rng.integers(0, 6, NC)]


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

    for layer in (clouds(t), people(t), pichkaris(t), bowls()):
        for x, y, c in layer:
            put(x, y, c)

    # flower petals drifting down
    cx = CFX + 30 * K * np.sin(1.5 * t + CFP)
    cy = (CFY + CFS * t) % H
    for dx, dy in ((0, 0), (2, 0), (1, 2), (3, 2)):
        put(cx + dx * K, cy + dy * K, CFC * 0.7)

    # rainbow greeting, wiping in from the left
    reveal = smooth(np.clip((t - 1.5) / 1.8, 0, 1))
    shown = HX < reveal * W
    band = ((HX / W * 6 - 1.2 * t) % 6)
    i0 = band.astype(int) % 6
    mix = (band % 1)[:, None]
    colour = GULAL[i0] * (1 - mix) + GULAL[(i0 + 1) % 6] * mix
    put(HX[shown], HY[shown], (colour * 0.85 + 0.12)[shown])
    if NAME:
        put(nx_, ny_, np.tile([1.0, 0.90, 0.70], (len(nx_), 1)) * reveal * 0.8)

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
    title = "holi"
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
    ap = argparse.ArgumentParser(description="Dotted Holi festival")
    ap.add_argument("--save", action="store_true", help="write holi.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as holi_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    ap.add_argument("--name", default="", help="name under the greeting")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("holi_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("holi.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()