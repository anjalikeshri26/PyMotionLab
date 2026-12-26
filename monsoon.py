"""
Monsoon evening

  pip install numpy opencv-python
  python monsoon.py              -> live preview (Q or Esc quits, Space pauses)
  python monsoon.py --save       -> writes monsoon.mp4 using all CPU cores (needs ffmpeg)
  python monsoon.py --fast       -> 720x900 instead of 1080x1350
  python monsoon.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python monsoon.py --png 200    -> save frame 200 as monsoon_frame.png
  python monsoon.py --save --workers 4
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
FRAMES = 450                              # 15 s at 30 fps
SCALE = 224 * K
CX, CY = W / 2, H * 0.355
rng = np.random.default_rng(5)


def smooth(t):
    return t * t * (3 - 2 * t)


# ======================================================================
# MONSOON EVENING: rain, lightning, street lamp, umbrella, puddles, boats
# ======================================================================
GROUND = H * 0.72


def ease(t):
    """Rain strength: heavy, then clearing from about 9 seconds."""
    return 1 - smooth(np.clip((t - 9.0) / 3.5, 0, 1))


# clouds
_c = rng.integers(0, 9, 12000)
_cen = np.stack([rng.uniform(0, 1, 9), rng.uniform(0.02, 0.17, 9)], 1)
CLX = _cen[_c, 0] * W + rng.standard_normal(12000) * W * 0.09
CLY = _cen[_c, 1] * H + rng.standard_normal(12000) * H * 0.022
CLC = np.array([0.20, 0.26, 0.45]) * rng.uniform(0.10, 0.45, 12000)[:, None]

NR = 1500
RX0, RPH = rng.random(NR) * W * 1.25, rng.random(NR)
RSP, RLEN = rng.uniform(0.9, 1.5, NR), rng.uniform(18, 42, NR) * K
RB = rng.uniform(0.20, 0.65, NR)


def rain(t):
    count = int(NR * (0.04 + 0.96 * ease(t)))
    y = ((RPH[:count] + RSP[:count] * t) % 1) * H * 0.93
    x = RX0[:count] - 0.18 * y
    u = np.linspace(0, 1, 22)
    return ((x[:, None] + 0.18 * RLEN[:count, None] * (1 - u)).ravel(),
            (y[:, None] - RLEN[:count, None] * (1 - u)).ravel(),
            (np.array([0.50, 0.70, 1.0]) * (RB[:count, None] * u)[:, :, None]).reshape(-1, 3))


# ripples in the puddles
NRP = 60
PX, PY = rng.random(NRP) * W, GROUND + 30 * K + rng.random(NRP) * (H - GROUND - 30 * K)
PPH = rng.random(NRP)


def ripples(t):
    age = (PPH + 1.1 * t) % 1
    strength = ease(t) * 0.9 + 0.08
    a = np.linspace(0, 6.283, 90)
    size = (6 + 46 * age)[:, None] * K * (0.6 + 0.8 * (PY - GROUND) / (H - GROUND))[:, None]
    col = np.array([0.30, 0.55, 0.90]) * ((1 - age) ** 1.5 * strength * 0.8)[:, None]
    return ((PX[:, None] + size * np.cos(a)).ravel(), (PY[:, None] + 0.28 * size * np.sin(a)).ravel(),
            np.repeat(col, 90, axis=0))


def segment(p0, p1, width, n, colour):
    u = rng.random(n)[:, None]
    p = np.array(p0) * K * (1 - u) + np.array(p1) * K * u + rng.standard_normal((n, 2)) * width * K
    return p, np.tile(colour, (n, 1))


def disc(c, r, n, colour):
    a, q = rng.random(n) * 6.283, np.sqrt(rng.random(n))
    return (np.array(c) + np.stack([r * q * np.cos(a), r * q * np.sin(a)], 1)) * K, np.tile(colour, (n, 1))


w, g = W / K, GROUND / K
_s = []
# street lamp
_lx = w * 0.82
_s += [segment((_lx, g + 40), (_lx, g - 420), 3, 1800, [0.20, 0.35, 0.55]),
       segment((_lx, g - 420), (_lx - 75, g - 440), 3, 400, [0.20, 0.35, 0.55]),
       disc((_lx - 75, g - 428), 17, 900, [1.2, 0.85, 0.30])]
# a big tree
_tx = w * 0.10
_s += [segment((_tx, g + 30), (_tx + 8, g - 260), 11, 2200, [0.28, 0.14, 0.07])]
for dx, dy, r in [(-45, -300, 90), (55, -330, 95), (10, -415, 85), (-30, -370, 80), (95, -270, 55)]:
    _s.append(disc((_tx + dx, g + dy), r, 2400, [0.02, 0.26, 0.13]))
STILL = np.concatenate([p for p, c in _s])
STILL_C = np.concatenate([c for p, c in _s])

# two people sharing one umbrella
_p = []
_ux, _uy = w * 0.45, g + 45
for dx, h, colour in [(-24, 150, [0.95, 0.30, 0.45]), (30, 168, [0.20, 0.60, 0.95])]:
    x = _ux + dx
    _p += [segment((x - 9, _uy), (x, _uy - h * 0.38), 3, 350, colour),
           segment((x + 9, _uy), (x, _uy - h * 0.38), 3, 350, colour),
           segment((x, _uy - h * 0.38), (x, _uy - h * 0.72), 10, 1100, colour),
           disc((x, _uy - h * 0.85), 17, 650, [0.80, 0.55, 0.45])]
_p.append(segment((_ux, _uy - 100), (_ux, _uy - 250), 1.5, 500, [0.80, 0.80, 0.90]))
_th = rng.uniform(np.pi, 2 * np.pi, 5200)
_q = np.sqrt(rng.random(5200))
_rim = rng.random(5200) < 0.12
_q = np.where(_rim, 1.0, _q)
_th = np.where(rng.random(5200) < 0.14, np.pi + np.round((_th - np.pi) / (np.pi / 6)) * (np.pi / 6), _th)
_base = rng.random(5200) < 0.06                               # straight bottom edge
_ex = np.where(_base, rng.uniform(-1, 1, 5200), _q * np.cos(_th))
_ey = np.where(_base, 0.0, _q * np.sin(_th))                  # same radius both ways = semicircle
_ue = np.stack([_ux + 115 * _ex, _uy - 225 + 115 * _ey], 1) * K
_rim = _rim | _base
_p.append((_ue, np.where((_rim | (_q > 0.97))[:, None], [1.3, 0.90, 0.25], [0.85, 0.08, 0.20])
           * np.where(_rim, 0.9, 0.45)[:, None]))
PEOPLE = np.concatenate([p for p, c in _p])
PEOPLE_C = np.concatenate([c for p, c in _p]) * 0.80


def boat(t, start, y, speed, colour):
    x = ((start + speed * t) % 1.3 - 0.15) * W
    bob = 5 * K * np.sin(3 * t + 9 * start)
    lines = [((-42, -14), (42, -14)), ((-42, -14), (-20, 6)), ((42, -14), (20, 6)), ((-20, 6), (20, 6)),
             ((-22, -14), (0, -48)), ((0, -48), (22, -14)), ((0, -48), (0, -14))]
    g_ = np.random.default_rng(4)
    pts = []
    for p0, p1 in lines:
        u = g_.random(160)[:, None]
        pts.append(np.array(p0) * (1 - u) + np.array(p1) * u)
    p = np.concatenate(pts) * K + [x, y * H + bob]
    return p[:, 0], p[:, 1], np.tile(colour, (len(p), 1))


NFL = 70
FX, FY = rng.random(NFL) * W, H * (0.45 + 0.45 * rng.random(NFL))
FPH = rng.random(NFL) * 6.283


def bolt(seed, x0):
    g_ = np.random.default_rng(seed)
    pts = [np.array([x0 * W, H * 0.08])]
    for _ in range(11):
        pts.append(pts[-1] + [g_.uniform(-60, 60) * K, g_.uniform(30, 55) * K])
    lines = list(zip(pts[:-1], pts[1:]))
    for i in (3, 6):                                          # side branches
        lines.append((pts[i], pts[i] + [g_.uniform(-110, 110) * K, 90 * K]))
    u = np.linspace(0, 1, 160)[:, None]
    p = np.concatenate([a_ * (1 - u) + b_ * u for a_, b_ in lines])
    return p[:, 0], p[:, 1], np.tile([0.80, 0.85, 1.4], (len(p), 1))


STRIKES = [(2.6, 5, 0.62), (6.4, 12, 0.30)]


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

    light, strike = 0.0, None
    for start, seed, x0 in STRIKES:
        age = t - start
        if 0 <= age < 0.5:
            light = np.exp(-age / 0.12) * (0.6 + 0.4 * (np.sin(70 * age) > 0))
            strike = bolt(seed, x0)

    put(CLX + 12 * K * t, CLY, CLC * (1 + 3 * light))
    if strike:
        put(strike[0], strike[1], strike[2] * (0.4 + light))

    after = 1 - ease(t)                                       # rainbow once the rain clears
    if after > 0:
        a = np.linspace(np.pi, 2 * np.pi, 2200)
        for k, c in enumerate([(1.0, 0.1, 0.1), (1.0, 0.5, 0.0), (1.0, 0.9, 0.0), (0.1, 0.9, 0.2),
                               (0.1, 0.5, 1.0), (0.3, 0.2, 0.9), (0.7, 0.2, 0.9)]):
            r = W * (0.56 - 0.012 * k)
            put(W * 0.5 + r * np.cos(a), H * 0.55 + r * np.sin(a), np.tile(np.array(c) * 0.30 * after, (2200, 1)))

    tree = 1 + 1.5 * light
    put(STILL[:, 0], STILL[:, 1], STILL_C * tree)
    u_ = np.random.default_rng(9).random((2500, 2))           # cone of lamplight
    lx, ly = (W / K * 0.82 - 75) * K, (GROUND / K - 428) * K
    drop = u_[:, 0] * (GROUND + 60 * K - ly)
    put(lx + (u_[:, 1] - 0.5) * (30 * K + drop * 0.55), ly + drop,
        np.array([1.0, 0.75, 0.30]) * (0.20 * (1 - u_[:, 0]))[:, None])
    put(PEOPLE[:, 0], PEOPLE[:, 1], PEOPLE_C)

    put(*ripples(t))
    for sx, sy, sc in [(STILL[:, 0], STILL[:, 1], STILL_C), (PEOPLE[:, 0], PEOPLE[:, 1], PEOPLE_C)]:
        my = 2 * (GROUND + 48 * K) - sy                       # wet road reflections
        show = (my > GROUND + 48 * K) & (my < H)
        put(sx[show] + 5 * K * np.sin(my[show] / (4 * K) + 5 * t), my[show], sc[show] * 0.28)
    line_x = np.arange(0, W, 2.0)
    put(line_x, np.full(len(line_x), GROUND + 50 * K), np.tile([0.12, 0.20, 0.40], (len(line_x), 1)))

    for start, y, speed, colour in [(0.15, 0.88, 0.055, (0.95, 0.95, 1.0)), (0.55, 0.94, 0.075, (1.0, 0.75, 0.20)),
                                    (0.95, 0.84, 0.040, (0.20, 0.90, 0.90))]:
        x, by, c = boat(t, start, y, speed, colour)
        put(x, by, c * 0.75)
    put(*rain(t))

    if after > 0:                                             # fireflies come out
        x = FX + 40 * K * np.sin(0.7 * t + FPH)
        y = FY + 30 * K * np.sin(1.1 * t + 2 * FPH)
        blink = after * np.clip(np.sin(2.5 * t + 3 * FPH), 0, 1)
        for dx, dy in ((0, 0), (2, 0), (0, 2), (2, 2)):
            put(x + dx * K, y + dy * K, np.array([0.75, 1.0, 0.25]) * (1.1 * blink)[:, None])

    dots = blur(acc, SIGMA) * np.float32(2 * np.pi * SIGMA ** 2 * 0.95)
    glow = blur(cv2.resize(acc, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST), GLOW_SIGMA)
    out = dots + 3.2 * cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
    out = 1 - cv2.exp(out * -1.25)
    out = out + (1 - out) * np.float32(0.22 * light)          # sky flash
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
    title = "monsoon"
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
    ap = argparse.ArgumentParser(description="Monsoon evening")
    ap.add_argument("--save", action="store_true", help="write monsoon.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as monsoon_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("monsoon_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("monsoon.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()