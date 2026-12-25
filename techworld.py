"""
Dotted IT world with robots

  pip install numpy opencv-python
  python techworld.py              -> live preview (Q or Esc quits, Space pauses)
  python techworld.py --save       -> writes techworld.mp4 using all CPU cores (needs ffmpeg)
  python techworld.py --fast       -> 720x900 instead of 1080x1350
  python techworld.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python techworld.py --png 200    -> save frame 200 as techworld_frame.png
  python techworld.py --save --workers 4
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
SCALE = 190 * K
CX, CY = W / 2, H * 0.50
rng = np.random.default_rng(5)


def smooth(t):
    return t * t * (3 - 2 * t)


# ======================================================================
# BUILDING BLOCKS
# ======================================================================
CYAN, BLUE, WHITE = (0.10, 0.90, 1.0), (0.15, 0.35, 1.0), (0.85, 0.92, 1.0)
ORANGE, GREEN, PINK = (1.0, 0.55, 0.05), (0.10, 1.0, 0.35), (1.0, 0.20, 0.60)


def box(centre, size, colour, n=1800, fill=0.30):
    """A box made of faint faces and bright edges."""
    half = np.array(size) / 2
    face = rng.uniform(-1, 1, (n, 3))
    axis = rng.integers(0, 3, n)
    face[np.arange(n), axis] = rng.choice([-1, 1], n)
    edge = rng.uniform(-1, 1, (n, 3))
    keep = rng.integers(0, 3, n)
    corners = rng.choice([-1, 1], (n, 3))
    corners[np.arange(n), keep] = 1
    mask = np.arange(3)[None, :] == keep[:, None]
    edge = np.where(mask, edge, corners)
    pts = np.concatenate([face, edge]) * half + centre
    bright = np.concatenate([np.full(n, fill), np.full(n, 0.85)])
    return pts, np.array(colour) * bright[:, None]


def ball(centre, radius, colour, n=400, bright=0.8):
    p = rng.standard_normal((n, 3))
    p /= np.linalg.norm(p, axis=1)[:, None]
    return p * radius + centre, np.tile(np.array(colour) * bright, (n, 1))


def tube(start, end, radius, colour, n=500, bright=0.7):
    u = rng.random(n)[:, None]
    p = np.array(start) + u * (np.array(end) - np.array(start))
    return p + radius * rng.standard_normal((n, 3)) * 0.6, np.tile(np.array(colour) * bright, (n, 1))


# ======================================================================
# THE SCENE
# ======================================================================
FIXED = [box((0, 0, -0.15), (0.80, 0.45, 0.85), BLUE, 2600),          # body
         box((0, 0, 0.36), (0.20, 0.18, 0.14), WHITE, 300),           # neck
         box((0, -0.235, -0.08), (0.46, 0.02, 0.40), WHITE, 500, 0.0)]
for side in (-1, 1):
    FIXED += [tube((0.22 * side, 0, -0.60), (0.24 * side, 0, -1.30), 0.075, WHITE, 800, 0.5),
              ball((0.23 * side, 0, -0.95), 0.11, CYAN, 350),
              box((0.25 * side, -0.07, -1.42), (0.34, 0.48, 0.20), BLUE, 700),
              ball((0.50 * side, 0, 0.14), 0.12, CYAN, 400)]
    for k, x in enumerate([1.50]):                                    # server racks
        FIXED.append(box((x * side, 0.90, -0.55), (0.52, 0.45, 2.0), (0.25, 0.45, 0.90), 2200, 0.12))
        for z in np.arange(-1.38, 0.35, 0.17):
            FIXED.append(tube((x * side - 0.21, 0.66, z), (x * side + 0.21, 0.66, z), 0.004, BLUE, 80, 0.6))
FIXED_P = np.concatenate([p for p, c in FIXED])
FIXED_C = np.concatenate([c for p, c in FIXED])

LEDS = np.array([(s * 1.50 + dx, 0.64, z + 0.07) for s in (-1, 1)
                 for z in np.arange(-1.38, 0.35, 0.17) for dx in (-0.15, -0.07, 0.01)])
LED_P = np.repeat(LEDS, 14, axis=0) + 0.010 * rng.standard_normal((len(LEDS) * 14, 3))
LED_PH = np.repeat(rng.random(len(LEDS)) * 20, 14)
LED_COL = np.repeat(np.where((rng.random(len(LEDS)) < 0.8)[:, None], GREEN, ORANGE), 14, axis=0)

HEAD = [box((0, 0, 0.72), (0.82, 0.55, 0.56), WHITE, 1900, 0.18),
        box((0, -0.285, 0.73), (0.62, 0.02, 0.32), CYAN, 500, 0.0),
        tube((0, 0, 1.00), (0, 0, 1.24), 0.012, WHITE, 150),
        ball((-0.46, 0, 0.72), 0.09, BLUE, 250), ball((0.46, 0, 0.72), 0.09, BLUE, 250)]
HEAD_P = np.concatenate([p for p, c in HEAD])
HEAD_C = np.concatenate([c for p, c in HEAD])
_u = rng.uniform(-1, 1, 160)
SMILE = np.stack([0.14 * _u, np.full(160, -0.30), 0.63 + 0.045 * _u ** 2], 1)


def robot(t):
    parts = []
    # head turns a little, eyes blink
    turn = 0.22 * np.sin(0.9 * t)
    c, s = np.cos(turn), np.sin(turn)
    spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    blink = 0.12 if (t % 3.1) < 0.14 else 1.0
    head = [(HEAD_P, HEAD_C), (SMILE, np.tile(CYAN, (len(SMILE), 1)))]
    for x in (-0.16, 0.16):
        p, col = ball((0, 0, 0), 0.065, CYAN, 260, 1.0)
        head.append((p * [1, 0.2, blink] + [x, -0.30, 0.76], col))
    parts += [(p @ spin.T, col) for p, col in head]
    parts.append(ball((0, 0, 1.28), 0.055, PINK, 250, 0.6 + 0.4 * np.sin(6 * t)))
    parts.append(ball((0, -0.26, -0.08), 0.085 + 0.015 * np.sin(4 * t), ORANGE, 500, 0.9))

    # right arm waves hello
    wave = 0.45 * np.sin(5 * t)
    elbow = np.array([0.82, -0.05, 0.02])
    hand = elbow + 0.48 * np.array([np.sin(0.35 + wave), 0, np.cos(0.35 + wave)])
    parts += [tube((0.50, 0, 0.14), elbow, 0.055, WHITE), ball(elbow, 0.085, CYAN, 260),
              tube(elbow, hand, 0.055, WHITE), ball(hand, 0.12, BLUE, 500)]
    # left arm holds up the network globe
    elbow, hand = np.array([-0.80, -0.10, -0.22]), np.array([-0.98, -0.28, 0.02])
    parts += [tube((-0.50, 0, 0.14), elbow, 0.055, WHITE), ball(elbow, 0.085, CYAN, 260),
              tube(elbow, hand, 0.055, WHITE), ball(hand, 0.11, BLUE, 450)]
    return parts


_n = rng.standard_normal((34, 3))
NODES = _n / np.linalg.norm(_n, axis=1)[:, None]
_near = np.argsort(-NODES @ NODES.T, axis=1)[:, 1:4]
_s = np.linspace(0, 1, 40)[:, None]
LINKS = np.concatenate([NODES[i] * (1 - _s) + NODES[j] * _s for i in range(34) for j in _near[i]])
LINKS /= np.linalg.norm(LINKS, axis=1)[:, None]


def globe(t):
    c, s = np.cos(1.1 * t), np.sin(1.1 * t)
    spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    centre = np.array([-1.05, -0.30, 0.50 + 0.04 * np.sin(2 * t)])
    dots = np.repeat(NODES @ spin.T, 22, axis=0) * 0.34
    dots += 0.012 * np.sin(np.arange(len(dots) * 3)).reshape(-1, 3)
    return [(LINKS @ spin.T * 0.34 + centre, np.tile(np.array(CYAN) * 0.30, (len(LINKS), 1))),
            (dots + centre, np.tile(WHITE, (len(dots), 1)))]


def drone(t):
    """A small flying helper bot."""
    c = np.array([0.98 + 0.12 * np.sin(1.3 * t), -0.30, 1.20 + 0.08 * np.sin(2.7 * t)])
    parts = [ball(c, 0.17, PINK, 900, 0.5), ball(c + [0, -0.17, 0], 0.055, WHITE, 200, 1.0)]
    a = np.arange(180) * 0.349 + 25 * t
    for side in (-1, 1):
        hub = c + [0.27 * side, 0, 0.12]
        rad = 0.15 * np.sqrt(np.arange(180) / 180)
        parts.append(tube(c, hub, 0.008, WHITE, 100))
        parts.append((hub + np.stack([rad * np.cos(a), rad * np.sin(a), 0 * a], 1),
                      np.tile(np.array(CYAN) * 0.45, (180, 1))))
    return parts


# circuit floor with pulses of data running along it
LANES = np.linspace(-2.0, 2.0, 11)
FX = np.repeat(LANES, 260)
FY = np.tile(np.linspace(-1.1, 2.3, 260), 11)


def floor(t):
    pulse = np.exp(-(((FY * 0.55 + FX * 1.7 - 0.8 * t) % 1.6) - 0.8) ** 2 / 0.006)
    pts = np.stack([FX, FY, np.full(len(FX), -1.55)], 1)
    col = np.array([0.02, 0.30, 0.45]) + pulse[:, None] * np.array([0.3, 1.0, 0.7])
    cross = np.stack([np.tile(np.linspace(-2.0, 2.0, 300), 6),
                      np.repeat(np.linspace(-1.1, 2.3, 6), 300), np.full(1800, -1.55)], 1)
    return [(pts, col), (cross, np.tile([0.02, 0.18, 0.35], (1800, 1)))]


# ======================================================================
# FALLING BINARY CODE (screen space)
# ======================================================================
def glyph(char):
    mask = np.zeros((int(30 * K), int(22 * K)), np.uint8)
    cv2.putText(mask, char, (int(3 * K), int(24 * K)), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * K, 255, 1)
    ys, xs = np.nonzero(mask)
    return xs, ys


GLYPHS = [glyph("0"), glyph("1")]
COLS = np.arange(int(10 * K), W - int(30 * K), int(38 * K))
C_SPEED = rng.uniform(90, 230, len(COLS)) * K
C_OFF = rng.random(len(COLS)) * H
STEP = int(32 * K)


def code_rain(t):
    xs, ys, cs = [], [], []
    for i, x in enumerate(COLS):
        head = (C_OFF[i] + C_SPEED[i] * t) % (H + 12 * STEP)
        for k in range(12):
            gx, gy = GLYPHS[(i * 7 + k * 3 + int(t * 4 + k)) % 5 % 2]
            y = int(head) - k * STEP
            if 0 <= y < H - STEP:
                fade = (1 - k / 12) ** 1.6
                xs.append(x + gx)
                ys.append(y + gy)
                cs.append(np.tile(np.array(WHITE if k == 0 else GREEN) * 0.45 * fade, (len(gx), 1)))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(cs)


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
    yaw = 0.30 * np.sin(6.283 * f / FRAMES)
    elev = 0.22
    blink = 0.25 + 0.75 * (np.sin(5 * t + LED_PH) > -0.2)
    parts = ([(FIXED_P, FIXED_C), (LED_P, LED_COL * blink[:, None])]
             + robot(t) + globe(t) + drone(t) + floor(t))
    P = np.concatenate([p for p, c in parts])
    C = np.concatenate([c for p, c in parts])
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

    # code falls behind everything
    rx, ry, rc = code_rain(t)
    clear = zmin[ry, rx] > 999
    deposit(acc, rx[clear], ry[clear], rc[clear])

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
    title = "techworld"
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
    ap = argparse.ArgumentParser(description="Dotted IT world with robots")
    ap.add_argument("--save", action="store_true", help="write techworld.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as techworld_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("techworld_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("techworld.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()