"""
Dotted kite festival.  --name adds a name

  pip install numpy opencv-python
  python kites.py              -> live preview (Q or Esc quits, Space pauses)
  python kites.py --save       -> writes kites.mp4 using all CPU cores (needs ffmpeg)
  python kites.py --fast       -> 720x900 instead of 1080x1350
  python kites.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python kites.py --png 200    -> save frame 200 as kites_frame.png
  python kites.py --save --workers 4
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
# KITE FESTIVAL: sunset, kites with strings and tails, rooftops, flyers
# ======================================================================
NAME = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv[:-1] else ""
FONT = cv2.FONT_HERSHEY_TRIPLEX
C = np.array([[1.0, 0.05, 0.40], [1.0, 0.45, 0.02], [1.0, 0.85, 0.05],
              [0.10, 0.95, 0.30], [0.05, 0.65, 1.0], [0.65, 0.20, 1.0]])


def message(text, cy, size):
    size *= K
    size *= min(1.0, 0.88 * W / cv2.getTextSize(text, FONT, size, 2)[0][0])
    (tw, th), _ = cv2.getTextSize(text, FONT, size, 2)
    mask = np.zeros((H, W), np.uint8)
    cv2.putText(mask, text, ((W - tw) // 2, int(cy + th / 2)), FONT, size, 255, max(2, int(5 * K)), cv2.LINE_AA)
    ys, xs = np.nonzero(mask > 128)
    pick = rng.random(len(xs)) < 0.35
    return xs[pick].astype(float), ys[pick].astype(float)


TX, TY = message("HAPPY MAKAR SANKRANTI", H * 0.075, 2.0)
if NAME:
    nx_, ny_ = message(NAME.upper(), H * 0.135, 1.5)

# one diamond kite: filled, bright border and two bamboo sticks
_u, _v = rng.uniform(-1, 1, 2600), rng.uniform(-1, 1, 2600)
_in = np.abs(_u) + np.abs(_v) <= 1
_s = rng.uniform(-1, 1, 500)
_edge_t = rng.random(700)
_q = rng.integers(0, 4, 700)
_ex = np.array([1, 1, -1, -1])[_q] * _edge_t
_ey = np.array([1, -1, -1, 1])[_q] * (1 - _edge_t)
KX = np.concatenate([_u[_in], _ex, _s, 0 * _s])
KY = np.concatenate([_v[_in], _ey, 0.0 - 0.28 * (1 - _s ** 2), _s])
NF, NEDGE = int(_in.sum()), 700

# x, y, size, colour, second colour, flyer's x
KITES = [(0.24, 0.27, 78, 0, 2, 0.14), (0.66, 0.23, 92, 4, 5, 0.83), (0.48, 0.42, 58, 3, 2, 0.42),
         (0.84, 0.40, 50, 1, 0, 0.66), (0.13, 0.47, 42, 5, 4, 0.14), (0.40, 0.18, 34, 2, 1, 0.42),
         (0.90, 0.17, 30, 3, 4, 0.83)]
CUT, CUT_T = 1, 7.0                                           # which kite loses its string, and when
FLYERS = {0.14: H * 0.815, 0.42: H * 0.855, 0.66: H * 0.835, 0.83: H * 0.80}


def kite_pos(i, t):
    fx, fy = KITES[i][0] * W, KITES[i][1] * H
    x = fx + W * 0.055 * np.sin(0.9 * t + 2.1 * i) + W * 0.02 * np.sin(2.7 * t + i)
    y = fy + H * 0.030 * np.sin(1.3 * t + 1.4 * i)
    tilt = 0.30 * np.sin(1.1 * t + 2.0 * i) + 0.08 * np.sin(5 * t + i)
    if i == CUT and t > CUT_T:                                # cut loose: drifts away, tumbling
        d = t - CUT_T
        x += -W * 0.085 * d + W * 0.05 * np.sin(3 * d)
        y += H * 0.022 * d ** 1.5
        tilt += 0.9 * np.sin(2.6 * d)
    return x, y, tilt


def line(p0, p1, sag, n):
    u = np.linspace(0, 1, n)
    return (p0[0] + (p1[0] - p0[0]) * u,
            p0[1] + (p1[1] - p0[1]) * u + sag * np.sin(np.pi * u))


def kites(t):
    for i, (_, _, size, c1, c2, flyer) in enumerate(KITES):
        x, y, tilt = kite_pos(i, t)
        s = size * K
        c, sn = np.cos(tilt), np.sin(tilt)
        px = KX * s * 0.82
        py = -KY * s
        flutter = 1 + 0.04 * np.sin(11 * t + 3 * KY + i)
        col = np.where(((KX > 0) ^ (KY > 0))[:, None], C[c1], C[c2]) * 0.42
        col[NF:NF + NEDGE] = col[NF:NF + NEDGE] * 1.6 + 0.20
        col[NF + NEDGE:] = [0.9, 0.7, 0.35]
        yield x + (px * c - py * sn) * flutter, y + px * sn + py * c, col

        u = np.linspace(0, 1, 160)                            # ribbon tail
        tx = x - sn * (s + u * 2.3 * s) + np.sin(9 * u - 7 * t + i) * u * 0.35 * s
        ty = y + c * (s + u * 2.3 * s)
        for off in (-2, 0, 2):
            yield tx + off * K, ty, C[c1] * (1 - 0.7 * u)[:, None]

        hand = (flyer * W, FLYERS[flyer] - 92 * K)
        thread = np.array([0.55, 0.55, 0.65])
        if i != CUT or t < CUT_T:
            lx, ly = line((x, y), hand, 55 * K, 900)
            yield lx, ly, np.tile(thread * 0.6, (900, 1))
        else:                                                 # the broken string falls
            drop = min((t - CUT_T) * 0.55, 1)
            start = kite_pos(i, CUT_T)
            mid = (start[0] * 0.5 + hand[0] * 0.5, (start[1] + hand[1]) * 0.5 + drop * H * 0.22)
            lx, ly = line(hand, mid, 60 * K * drop, 500)
            yield lx, ly, np.tile(thread * 0.6 * (1 - 0.6 * drop), (500, 1))
    if 0 <= t - CUT_T < 0.6:                                  # spark where the strings clashed
        x, y, _ = kite_pos(CUT, CUT_T)
        hx, hy = KITES[CUT][5] * W, FLYERS[KITES[CUT][5]] - 92 * K
        a = np.arange(300) * 2.39996
        r = (t - CUT_T) * 190 * K * ((np.arange(300) % 23) / 23)
        yield ((x + hx) / 2 + r * np.cos(a), (y + hy) / 2 + r * np.sin(a),
               np.tile([1.4, 1.0, 0.4], (300, 1)) * (1 - (t - CUT_T) / 0.6))


# sunset: a big low sun behind soft bands of colour
_a, _r = rng.random(9000) * 6.283, np.sqrt(rng.random(9000))
SUN_X, SUN_Y = W * 0.55 + W * 0.20 * _r * np.cos(_a), H * 0.70 + W * 0.20 * _r * np.sin(_a)
_g = np.clip((SUN_Y - H * 0.59) / (H * 0.18), 0, 1)[:, None]
SUN_C = ((1 - _g) * np.array([1.0, 0.75, 0.10]) + _g * np.array([1.0, 0.12, 0.20])) * 0.33
SKY_N = 14000
BX, _bh = rng.random(SKY_N) * W, rng.random(SKY_N) ** 0.6
BY = H * (0.45 + 0.40 * _bh)
BC = ((1 - _bh)[:, None] * np.array([0.30, 0.05, 0.55]) + _bh[:, None] * np.array([1.0, 0.30, 0.05])) * 0.20

# rooftops
_rx, _ry, _rc, ROOF = [], [], [], []
x = 0.0
for i in range(8):
    bw = W / 8
    cx = x + bw / 2
    near = [fy for fx, fy in FLYERS.items() if abs(fx * W - cx) < bw / 2 + 1]
    top = near[0] if near else H * rng.uniform(0.86, 0.90)
    ROOF.append((x, x + bw, top))
    xx, yy = np.arange(x + 3, x + bw - 3, 2.5 * K), np.arange(top, H, 2.5 * K)
    for px, py in [(xx, np.full(len(xx), top)), (np.full(len(yy), x + 3), yy), (np.full(len(yy), x + bw - 3), yy)]:
        _rx.append(px)
        _ry.append(py)
        _rc.append(np.tile([0.45, 0.22, 0.65], (len(px), 1)))
    for wx in np.arange(x + 16 * K, x + bw - 14 * K, 24 * K):
        for wy in np.arange(top + 22 * K, H - 12 * K, 34 * K):
            if rng.random() < 0.55:
                q = rng.random((45, 2))
                _rx.append(wx + q[:, 0] * 9 * K)
                _ry.append(wy + q[:, 1] * 13 * K)
                _rc.append(np.tile([0.85, 0.55, 0.15], (45, 1)))
    x += bw
RX, RY, RC = map(np.concatenate, (_rx, _ry, _rc))


def flyers(t):
    for i, (fx, roof) in enumerate(FLYERS.items()):
        g = np.random.default_rng(i)
        x = fx * W
        cheer = i == 0 and t > CUT_T + 0.3                    # the winner jumps with joy
        if cheer:
            roof -= 14 * K * abs(np.sin(7 * t))
        pull = 6 * np.sin(5 * t + i)
        parts = [((-12, 0), (0, -38), 260), ((12, 0), (0, -38), 260), ((0, -38), (0, -78), 500),
                 ((0, -94), (0, -94), 420),
                 ((0, -70), (-26, -112) if cheer else (-14, -86 + pull), 200),
                 ((0, -70), (26, -112) if cheer else (2, -92 - pull), 200)]
        for p0, p1, n in parts:
            u = g.random(n)[:, None]
            p = np.array(p0) + u * (np.array(p1) - p0) + g.standard_normal((n, 2)) * (7 if p0 == p1 else 2.6)
            yield x + p[:, 0] * K, roof + p[:, 1] * K, np.tile(C[[2, 4, 0, 3][i]] * 0.55, (n, 1))


def birds(t):
    for i in range(9):
        x = (W * 0.11 * i + 55 * K * t) % (W * 1.2) - W * 0.1
        y = H * (0.57 + 0.025 * (i % 3)) + 8 * K * np.sin(t + i)
        u = np.linspace(-1, 1, 60)
        flap = 0.25 + 0.55 * np.sin(8 * t + 1.7 * i)
        yield x + u * 15 * K, y - np.abs(u) ** 0.8 * flap * 13 * K, np.tile([0.75, 0.75, 0.90], (60, 1)) * 0.6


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

    drift = (BX + 14 * K * t) % W
    put(drift, BY + 3 * K * np.sin(0.02 * drift + t), BC)
    shown = np.ones(len(SUN_X), bool)
    for x0, x1, top in ROOF:                                  # the sun sets behind the buildings
        shown &= ~((SUN_X >= x0) & (SUN_X < x1) & (SUN_Y > top))
    put(SUN_X[shown], SUN_Y[shown], SUN_C[shown])
    put(RX, RY, RC)
    for layer in (birds(t), flyers(t), kites(t)):
        for x, y, c in layer:
            put(x, y, c)

    reveal = smooth(np.clip((t - 1.0) / 2.0, 0, 1))
    on = TX < reveal * W
    wave = 0.55 + 0.45 * np.sin(0.012 / K * TX - 3 * t)
    put(TX[on], TY[on], (np.array([1.0, 0.72, 0.18]) * wave[:, None])[on])
    if NAME:
        put(nx_, ny_, np.tile([0.60, 0.90, 1.0], (len(nx_), 1)) * reveal * 0.7)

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
    title = "kites"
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
    ap = argparse.ArgumentParser(description="Dotted kite festival")
    ap.add_argument("--save", action="store_true", help="write kites.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as kites_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    ap.add_argument("--name", default="", help="name under the greeting")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("kites_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("kites.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()