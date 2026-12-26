"""
Good morning sunrise.  --name adds a name

  pip install numpy opencv-python
  python goodmorning.py              -> live preview (Q or Esc quits, Space pauses)
  python goodmorning.py --save       -> writes goodmorning.mp4 using all CPU cores (needs ffmpeg)
  python goodmorning.py --fast       -> 720x900 instead of 1080x1350
  python goodmorning.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python goodmorning.py --png 200    -> save frame 200 as goodmorning_frame.png
  python goodmorning.py --save --workers 4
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
# GOOD MORNING: sunrise, hills, birds, flowers, butterflies and chai
# ======================================================================
NAME = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv[:-1] else ""
FONT = cv2.FONT_HERSHEY_TRIPLEX


def message(text, cy, size):
    size *= K
    size *= min(1.0, 0.88 * W / cv2.getTextSize(text, FONT, size, 2)[0][0])
    (tw, th), _ = cv2.getTextSize(text, FONT, size, 2)
    mask = np.zeros((H, W), np.uint8)
    cv2.putText(mask, text, ((W - tw) // 2, int(cy + th / 2)), FONT, size, 255, max(2, int(5 * K)), cv2.LINE_AA)
    ys, xs = np.nonzero(mask > 128)
    pick = rng.random(len(xs)) < 0.35
    return xs[pick].astype(float), ys[pick].astype(float)


TX, TY = message("GOOD MORNING", H * 0.12, 3.2)
if NAME:
    nx_, ny_ = message(NAME.upper(), H * 0.20, 1.7)

# sun
_a, _r = rng.random(12000) * 6.283, np.sqrt(rng.random(12000))
_r[:2000] = 0.97 + 0.03 * _r[:2000]
SUN = np.stack([_r * np.cos(_a), _r * np.sin(_a)], 1) * W * 0.17
SUN_C = np.array([1.0, 0.70, 0.12]) * rng.uniform(0.20, 0.50, 12000)[:, None]
RA, RU = rng.integers(0, 18, 9000), rng.random(9000)
RJ = rng.standard_normal(9000)


def hill(x, base, amp, ph):
    u = x / W
    return H * base - H * amp * (0.6 * np.sin(4.2 * u + ph) + 0.4 * np.sin(9.5 * u + 2 * ph))


HILLS = [(0.615, 0.035, 0.6, (0.30, 0.18, 0.55)), (0.665, 0.028, 2.4, (0.10, 0.35, 0.40)),
         (0.73, 0.022, 4.4, (0.08, 0.55, 0.18))]
_hx, _hy, _hc = [], [], []
for k, (base, amp, ph, colour) in enumerate(HILLS):
    n = 15000
    x = rng.random(n) * W
    top = hill(x, base, amp, ph)
    y = top + rng.random(n) ** 1.8 * H * 0.11
    edge = rng.random(n) < 0.12
    y = np.where(edge, top, y)
    keep = np.ones(n, bool)
    for nb, na, nph, _ in HILLS[k + 1:]:                      # nearer hills hide farther ones
        keep &= y < hill(x, nb, na, nph)
    col = np.array(colour) * np.where(edge, 1.1, rng.uniform(0.15, 0.55, n))[:, None]
    _hx.append(x[keep])
    _hy.append(y[keep])
    _hc.append(col[keep])
HX_, HY_, HC_ = map(np.concatenate, (_hx, _hy, _hc))

# flowers: x, y, size, colour
FLOWERS = [(0.07, 0.86, 46, (1.0, 0.20, 0.55)), (0.18, 0.93, 56, (1.0, 0.55, 0.05)),
           (0.32, 0.87, 34, (0.75, 0.30, 1.0)), (0.70, 0.89, 40, (1.0, 0.85, 0.10)),
           (0.83, 0.94, 58, (1.0, 0.15, 0.25)), (0.94, 0.85, 44, (0.95, 0.95, 1.0))]
_pu, _pv = rng.random(2200), rng.uniform(-1, 1, 2200)
_pk = rng.integers(0, 8, 2200)
_pv = np.where(rng.random(2200) < 0.3, np.sign(_pv), _pv)


def flowers(t):
    for i, (fx, fy, size, colour) in enumerate(FLOWERS):
        bloom = smooth(np.clip((t - 2.0 - 0.45 * i) / 3.0, 0, 1))
        sway = 7 * K * np.sin(1.7 * t + 1.9 * i)
        x, y = fx * W + sway, fy * H
        u = np.linspace(0, 1, 500)
        yield fx * W + sway * u ** 2, H - (H - y) * u, np.tile([0.10, 0.60, 0.15], (500, 1))
        a = _pk * 6.283 / 8 + 0.25 * i
        open_ = 0.12 + 0.88 * bloom
        a = -1.571 + (np.angle(np.exp(1j * (a + 1.571)))) * open_       # bud points up, then fans out
        r = _pu * size * K * (0.65 + 0.35 * bloom)
        w = _pv * 0.36 * size * K * np.sin(np.pi * _pu ** 0.8) * (0.5 + 0.5 * bloom)
        yield (x + r * np.cos(a) - w * np.sin(a), y + (r * np.sin(a) + w * np.cos(a)) * 0.85,
               np.array(colour) * (0.16 + 0.34 * (np.abs(_pv) == 1) + 0.20 * _pu)[:, None])
        b_, q = rng.random(1) * 0 + np.arange(300) * 2.39996, np.sqrt(np.arange(300) / 300)
        yield x + q * size * 0.20 * K * np.cos(b_), y + q * size * 0.17 * K * np.sin(b_), np.tile([1.2, 0.8, 0.1], (300, 1)) * 0.6


def curve(p0, p1, p2, n):
    u = np.linspace(0, 1, n)[:, None]
    return (1 - u) ** 2 * p0 + 2 * u * (1 - u) * p1 + u ** 2 * p2


def chai(t):
    """A cup and saucer with rising steam."""
    c = np.array([W * 0.50, H * 0.875])
    s = 1.0 * K
    P = lambda x, y: c + np.array([x, y]) * s
    a = np.linspace(0, 6.283, 700)[:, None]
    ring = lambda y, rx, ry: P(0, y) + np.hstack([np.cos(a) * rx, np.sin(a) * ry]) * s
    outline = np.concatenate([ring(-55, 68, 15), curve(P(-68, -55), P(-62, 50), P(0, 50), 400),
                              curve(P(68, -55), P(62, 50), P(0, 50), 400),
                              curve(P(64, -38), P(122, -28), P(50, 18), 300),
                              curve(P(60, -22), P(96, -18), P(54, 6), 250), ring(50, 108, 19), ring(52, 76, 11)])
    yield outline[:, 0], outline[:, 1], np.tile([0.90, 0.92, 1.0], (len(outline), 1)) * 0.75
    g_ = np.random.default_rng(6)
    q, th = np.sqrt(g_.random(1500)), g_.random(1500) * 6.283
    yield (c[0] + 60 * s * q * np.cos(th), c[1] + (-55 + 11 * q * np.sin(th)) * s,
           np.tile([0.95, 0.50, 0.18], (1500, 1)) * 0.55)    # the chai
    u, v = g_.random(3500), g_.random(3500)
    half = 67 - 22 * u ** 2
    yield (c[0] + (2 * v - 1) * half * s, c[1] + (-40 + 82 * u) * s,
           np.tile([0.15, 0.45, 0.80], (3500, 1)) * 0.28)
    for k in (-1, 0, 1):                                      # steam
        u = (g_.random(700) + 0.22 * t) % 1
        x = c[0] + (k * 28 + 20 * np.sin(8 * u - 2.5 * t + 2 * k) * u + g_.standard_normal(700) * (2 + 9 * u)) * s
        yield x, c[1] - (65 + 150 * u) * s, np.array([0.80, 0.82, 0.92]) * (0.45 * np.sin(np.pi * u))[:, None]


def birds(t):
    for i in range(11):
        x = (-0.25 * W + 75 * K * t - 46 * K * abs(i - 5) + W * 0.30) % (W * 1.3) - W * 0.1
        y = H * 0.30 + 30 * K * abs(i - 5) * 0.8 + 9 * K * np.sin(1.5 * t + i)
        u = np.linspace(-1, 1, 70)
        flap = 0.20 + 0.55 * np.sin(7 * t + 0.9 * i)
        yield x + u * 19 * K, y - np.abs(u) ** 0.8 * flap * 17 * K, np.tile([0.95, 0.85, 0.80], (70, 1)) * 0.6


_bu = rng.random(900) * 6.283
_bq = np.where(rng.random(900) < 0.4, 1.0, np.sqrt(rng.random(900)))


def butterflies(t):
    for i, (fx, fy, colour) in enumerate([(0.25, 0.75, (0.1, 0.8, 1.0)), (0.76, 0.77, (1.0, 0.4, 0.8))]):
        x = fx * W + 70 * K * np.sin(0.8 * t + 3 * i) + 14 * K * np.sin(3.1 * t)
        y = fy * H + 40 * K * np.sin(1.6 * t + i)
        flap = 0.20 + 0.80 * abs(np.sin(9 * t + i))
        r = (1 - np.sin(_bu)) * 0.25 + 0.75
        bx = _bq * np.abs(np.cos(_bu)) * r * 34 * K * flap
        by = -_bq * np.sin(_bu) * r * 26 * K
        side = np.where(np.arange(900) % 2, 1, -1)
        yield x + side * bx, y + by, np.tile(colour, (900, 1)) * np.where(_bq == 1, 0.8, 0.25)[:, None]


M = 500
STX, STY, STP = rng.random(M) * W, rng.random(M) * H * 0.5, rng.random(M) * 6.283
SKY_N = 16000
BX, _bh = rng.random(SKY_N) * W, rng.random(SKY_N)
BY = H * (0.28 + 0.36 * _bh)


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

    day = smooth(np.clip(t / 7.0, 0, 1))                      # night turns into morning
    put(STX, STY, np.array([0.8, 0.85, 1.0]) * ((1 - day) * (0.5 + 0.5 * np.sin(3 * t + STP)))[:, None])
    top = np.array([0.08, 0.05, 0.35]) * (1 - day) + np.array([0.10, 0.30, 0.75]) * day
    low = np.array([0.45, 0.05, 0.35]) * (1 - day) + np.array([1.0, 0.45, 0.08]) * day
    sky = (1 - _bh[:, None] ** 1.5) * top + _bh[:, None] ** 1.5 * low
    put((BX + 10 * K * t) % W, BY, sky * (0.08 + 0.16 * day) * np.clip(_bh * 3, 0, 1)[:, None])

    sun = np.array([W * 0.5, H * (0.74 - 0.30 * day)])
    ang = RA * 6.283 / 18 + 0.12 * t + 0.02 * RJ
    r = W * (0.19 + 0.34 * RU * (0.8 + 0.2 * np.sin(2 * t + RA)))
    rx, ry = sun[0] + r * np.cos(ang), sun[1] + r * np.sin(ang)
    vis = ry < hill(rx, *HILLS[0][:3])
    put(rx[vis], ry[vis], np.array([1.0, 0.65, 0.20]) * (0.30 * day * (1 - RU[vis]))[:, None])
    p = SUN + sun
    vis = p[:, 1] < hill(p[:, 0], *HILLS[0][:3])              # rises from behind the hills
    put(p[vis, 0], p[vis, 1], SUN_C[vis])

    put(HX_, HY_, HC_ * (0.35 + 0.65 * day))
    for layer in (birds(t), flowers(t), chai(t), butterflies(t)):
        for x, y, c in layer:
            put(x, y, c)

    reveal = smooth(np.clip((t - 3.5) / 2.0, 0, 1))
    on = TX < reveal * W
    wave = 0.55 + 0.45 * np.sin(0.012 / K * TX - 3 * t)
    put(TX[on], TY[on], np.stack([np.ones(len(TX)), 0.45 + 0.45 * wave, 0.10 + 0.35 * (1 - wave)], 1)[on] * 0.85)
    if NAME:
        put(nx_, ny_, np.tile([1.0, 0.90, 0.75], (len(nx_), 1)) * reveal * 0.7)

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
    title = "goodmorning"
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
    ap = argparse.ArgumentParser(description="Good morning sunrise")
    ap.add_argument("--save", action="store_true", help="write goodmorning.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as goodmorning_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    ap.add_argument("--name", default="", help="name under the greeting")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("goodmorning_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("goodmorning.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()