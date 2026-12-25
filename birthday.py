"""
Dotted birthday cake with candles and celebration.  --name Riya adds a name

  pip install numpy opencv-python
  python cake.py              -> live preview (Q or Esc quits, Space pauses)
  python cake.py --save       -> writes cake.mp4 using all CPU cores (needs ffmpeg)
  python cake.py --fast       -> 720x900 instead of 1080x1350
  python cake.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python cake.py --png 200    -> save frame 200 as cake_frame.png
  python cake.py --save --workers 4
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
CX, CY = W / 2, H * 0.59
rng = np.random.default_rng(5)


def smooth(t):
    return t * t * (3 - 2 * t)


# ======================================================================
# CAKE
# ======================================================================
# read at module level so worker processes get the same name
NAME = sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv[:-1] else ""


def circle(n, radius, z):
    a = rng.random(n) * 6.283
    radius = np.broadcast_to(radius, n)
    return np.stack([radius * np.cos(a), radius * np.sin(a), np.broadcast_to(z, n)], 1)


_cake, _col = [], []


def add(points, colour, low=0.6, high=1.0):
    _cake.append(points)
    _col.append(np.array(colour) * rng.uniform(low, high, len(points))[:, None])


for radius, bottom, height, colour in [(1.30, -1.25, 0.62, (0.95, 0.20, 0.45)),
                                       (0.95, -0.63, 0.55, (0.55, 0.25, 0.95)),
                                       (0.62, -0.08, 0.50, (0.10, 0.60, 0.95))]:
    top = bottom + height
    add(circle(int(5200 * radius), radius, bottom + height * rng.random(int(5200 * radius))), colour, 0.25, 0.55)
    add(circle(int(2600 * radius), radius * np.sqrt(rng.random(int(2600 * radius))), top), (1.0, 0.75, 0.80), 0.20, 0.45)
    add(circle(700, radius + 0.01, top), (1.0, 0.92, 0.90), 0.8, 1.0)          # icing rim
    a = rng.random(2200) * 6.283                                              # dripping icing
    drip = 0.07 + 0.15 * np.abs(np.sin(8 * a) * np.sin(3.5 * a + 1))
    add(np.stack([(radius + 0.012) * np.cos(a), (radius + 0.012) * np.sin(a),
                  top - drip * rng.random(2200)], 1), (1.0, 0.88, 0.90), 0.45, 0.85)
    for k in range(int(18 * radius)):                                         # pearls
        a = 6.283 * k / int(18 * radius)
        add(np.array([radius * np.cos(a), radius * np.sin(a), bottom + 0.06])
            + 0.022 * rng.standard_normal((45, 3)), (1.0, 0.85, 0.35), 0.8, 1.0)
for radius in (1.55, 1.48):                                                   # plate
    add(circle(1500, radius, -1.28), (0.65, 0.70, 0.90), 0.3, 0.7)

WICKS = []
for k in range(7):
    a = 6.283 * k / 7
    x, y = (0.40 * np.cos(a), 0.40 * np.sin(a)) if k else (0, 0)
    if k == 0:
        x = y = 0.0
    n, h = 420, 0.34 if k else 0.44
    z = 0.42 + h * rng.random(n)
    ang = rng.random(n) * 6.283
    p = np.stack([x + 0.030 * np.cos(ang), y + 0.030 * np.sin(ang), z], 1)
    c = np.where((np.sin(3 * ang + 40 * z) > 0)[:, None], [1.0, 1.0, 1.0],
                 [[1.0, 0.75, 0.15], [0.2, 1.0, 0.6], [1.0, 0.3, 0.6]][k % 3])
    _cake.append(p)
    _col.append(c * 0.65)
    WICKS.append((x, y, 0.42 + h + 0.03))
CAKE, CAKE_COL = np.concatenate(_cake), np.concatenate(_col)


def flames(t, f):
    """Candles light one after another, then flicker."""
    points, colours = [], []
    r = np.random.default_rng(int(f))
    for i, (x, y, z) in enumerate(WICKS):
        lit = smooth(np.clip((t - 0.5 - 0.3 * i) / 0.35, 0, 1))
        if lit <= 0:
            continue
        n = 300
        u = r.random(n) ** 1.3
        a = r.random(n) * 6.283
        wid = 0.05 * np.sin(np.pi * np.minimum(u * 0.85 + 0.12, 1)) * np.sqrt(r.random(n))
        lean = 0.035 * np.sin(9 * t + 2 * i) * u ** 2
        points.append(np.stack([x + wid * np.cos(a) + lean, y + wid * np.sin(a),
                                z + 0.20 * u * lit * (1 + 0.12 * np.sin(13 * t + i))], 1))
        colours.append(np.stack([1.2 * np.ones(n), 0.95 - 0.75 * u, 0.40 * (1 - u) ** 2], 1) * 0.8 * lit)
    return points, colours


# ======================================================================
# CELEBRATION (drawn directly on the screen)
# ======================================================================
def message(text, centre_y, size):
    """Turn words into dot positions."""
    font = cv2.FONT_HERSHEY_TRIPLEX
    (tw, th), _ = cv2.getTextSize(text, font, size, 2)
    size *= min(1.0, 0.90 * W / tw)
    (tw, th), _ = cv2.getTextSize(text, font, size, 2)
    mask = np.zeros((H, W), np.uint8)
    cv2.putText(mask, text, ((W - tw) // 2, int(centre_y + th / 2)), font, size, 255,
                max(2, int(5 * K)), cv2.LINE_AA)
    ys, xs = np.nonzero(mask > 128)
    pick = rng.random(len(xs)) < 0.30
    return xs[pick], ys[pick]


TX, TY = message("HAPPY BIRTHDAY", H * 0.11, 2.3 * K)
if NAME:
    nx_, ny_ = message(NAME.upper(), H * 0.19, 2.0 * K)
    TX, TY = np.concatenate([TX, nx_]), np.concatenate([TY, ny_])

PALETTE = np.array([[1.0, 0.2, 0.3], [1.0, 0.8, 0.1], [0.2, 1.0, 0.5],
                    [0.2, 0.6, 1.0], [0.85, 0.3, 1.0]])
NC = 500
CFX, CFY = rng.random(NC) * W, rng.random(NC) * H
CFS, CFP = rng.uniform(70, 190, NC) * K, rng.random(NC) * 6.283
CFC = PALETTE[rng.integers(0, 5, NC)]

FW = [(0.16, 0.30), (0.83, 0.27), (0.24, 0.45), (0.78, 0.43), (0.52, 0.27)]
FDIR = rng.random(420) * 6.283
FSPD = np.sqrt(rng.random(420)) * 0.35 + 0.65 * (rng.random(420) < 0.5)


def fireworks(t):
    xs, ys, cs = [], [], []
    for i, (fx, fy) in enumerate(FW):
        age = (t - 2.6 - 0.75 * i) % 3.75
        if t < 2.6 + 0.75 * i or age > 1.6:
            continue
        for lag in (0.0, 0.07, 0.14):                         # short trails
            a = max(age - lag, 0)
            reach = W * 0.17 * (1 - np.exp(-3.2 * a))
            xs.append(fx * W + reach * FSPD * np.cos(FDIR))
            ys.append(fy * H + reach * FSPD * np.sin(FDIR) + 40 * K * a * a)
            cs.append(np.tile(PALETTE[i] * (1 - age / 1.6) * (1 - 4 * lag), (420, 1)))
    if not xs:
        return None
    return np.concatenate(xs).astype(np.intp), np.concatenate(ys).astype(np.intp), np.concatenate(cs)


def balloons(t):
    xs, ys, cs = [], [], []
    g = np.random.default_rng(3)
    for i, (bx, by) in enumerate([(0.11, 0.55), (0.21, 0.63), (0.89, 0.54), (0.80, 0.64)]):
        x0 = bx * W + 12 * K * np.sin(1.1 * t + i)
        y0 = by * H + 10 * K * np.sin(1.7 * t + 2 * i) + H * 0.6 * (1 - smooth(min(t / 4, 1)))
        a = g.random(1500) * 6.283
        r = np.where(g.random(1500) < 0.25, 1.0, np.sqrt(g.random(1500)))
        x = x0 + 46 * K * r * np.cos(a)
        y = y0 + 58 * K * r * np.sin(a)
        shine = 0.25 + 0.45 * r ** 3 + 1.0 * (np.hypot(x - x0 + 16 * K, y - y0 + 22 * K) < 10 * K)
        u = g.random(150)
        xs += [x, x0 + 10 * K * np.sin(9 * u + 2 * t) * u]
        ys += [y, y0 + 58 * K + 170 * K * u]
        cs += [PALETTE[i] * shine[:, None], np.full((150, 3), 0.35)]
    return np.concatenate(xs).astype(np.intp), np.concatenate(ys).astype(np.intp), np.concatenate(cs)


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
    yaw = f * 6.283 / FRAMES * 0.5                            # cake turns slowly
    elev = 0.40
    fp, fc = flames(t, f)
    P = np.concatenate([CAKE] + fp)
    C = np.concatenate([CAKE_COL] + fc)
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

    # message, balloons, fireworks and confetti
    wave = 0.55 + 0.45 * np.sin(0.012 / K * TX - 3 * t)
    gold = np.array([1.0, 0.72, 0.18]) * (wave * smooth(np.clip((t - 2.0) / 1.0, 0, 1)))[:, None]
    deposit(acc, TX, TY, gold)
    deposit(acc, *balloons(t))
    burst = fireworks(t)
    if burst:
        deposit(acc, *burst)
    if t > 2.5:
        cx = (CFX + 25 * K * np.sin(2 * t + CFP)).astype(np.intp)
        cy = ((CFY + CFS * (t - 2.5)) % H).astype(np.intp)
        flip = 0.35 + 0.65 * np.abs(np.sin(6 * t + CFP))
        for dx in (0, 2, 4):                                  # little paper strips
            deposit(acc, cx + dx, cy + dx // 2, CFC * flip[:, None])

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
    title = "cake"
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
    ap = argparse.ArgumentParser(description="Dotted birthday cake celebration")
    ap.add_argument("--save", action="store_true", help="write cake.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as cake_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    ap.add_argument("--name", default="", help="name to show under the greeting")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("cake_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("cake.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()