"""
Dotted 3D tulip: from sprout to full bloom to withering

  pip install numpy opencv-python
  python tulip.py              -> live preview (Q or Esc quits, Space pauses)
  python tulip.py --save       -> writes tulip.mp4 using all CPU cores (needs ffmpeg)
  python tulip.py --fast       -> 720x900 instead of 1080x1350
  python tulip.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python tulip.py --png 200    -> save frame 200 as tulip_frame.png
  python tulip.py --save --workers 4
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
FRAMES = 750                              # 25 s at 30 fps
SCALE = 235 * K
CX, CY = W / 2, H * 0.77
rng = np.random.default_rng(5)


def smooth(t):
    return t * t * (3 - 2 * t)


# ======================================================================
# TULIP LIFE CYCLE: bulb -> sprout -> leaves and stem -> bud -> bloom -> wither
# ======================================================================
def ramp(p, start, end):
    """0 before start, 1 after end, smooth in between."""
    return smooth(np.clip((p - start) / (end - start), 0, 1))


# six petals: three inner, three outer
NP = 2600
PU = np.tile(rng.random(NP) ** 0.85, 6)
PV = rng.uniform(-1, 1, 6 * NP)
_kind = rng.random(6 * NP)
EDGE = _kind < 0.12
VEIN = (_kind >= 0.12) & (_kind < 0.22)
PV = np.where(EDGE, np.sign(PV), np.where(VEIN, np.round(PV * 2) / 3, PV))
PID = np.repeat(np.arange(6), NP)
P_AZ = (2 * np.pi * PID / 3 + (PID >= 3) * np.pi / 3)
P_R = np.where(PID < 3, 0.93, 1.05)
P_DROP = np.array([0.55, 0.30, 0.45, 0.05, 0.20, 0.12])[PID]      # order the petals fall in
BROWN = np.array([0.40, 0.20, 0.06])


def petals(p, head, lean, t):
    bud, bloom = ramp(p, 0.30, 0.47), ramp(p, 0.48, 0.64)
    old = ramp(p, 0.68, 0.86)
    fall = np.clip((ramp(p, 0.74, 0.97) - P_DROP) / 0.42, 0, 1)

    width = 1.10 * (1 - 0.85 * PU ** 3.5) * (0.55 + 0.45 * np.sin(np.pi * np.minimum(PU, 0.5)))
    ang = P_AZ + PV * width * (1 - 0.35 * fall)
    r = 0.37 * P_R * np.sin(0.12 + 2.45 * PU) ** 0.7 + bloom * 0.26 * PU ** 2.2 - 0.05 * PV ** 2 * PU
    r = r * (0.80 + 0.20 * bloom)
    z = 0.80 * PU - 0.07 * bloom * PU ** 3
    z = z + 0.012 * np.sin(14 * PU + 9 * PV) * old                  # wrinkles
    r, z = r * bud * (1 - 0.15 * old * PU), z * bud

    # petals hinge outwards as they tire, and lie flat once fallen
    droop = 1.35 * old * (1 - P_DROP)
    tip = droop + (np.pi / 2 - droop) * fall
    r, z = r * np.cos(tip) + z * np.sin(tip), z * np.cos(tip) - r * np.sin(tip) * (1 - fall)
    local = np.stack([r * np.cos(ang), r * np.sin(ang), z], 1)

    c, s = np.cos(lean), np.sin(lean)
    on_stem = np.stack([local[:, 0] * c + local[:, 2] * s, local[:, 1],
                        local[:, 2] * c - local[:, 0] * s], 1) + head
    ground = local + np.stack([0.55 * np.cos(P_AZ) + 0.25, 0.55 * np.sin(P_AZ),
                               np.full(len(PU), 0.04)], 1)
    q = fall[:, None]
    pts = on_stem * (1 - q) + ground * q
    pts[:, 0] += 0.20 * np.sin(np.pi * fall) * np.sin(7 * fall + P_AZ)   # flutter down
    pts[:, 2] = np.maximum(pts[:, 2], 0.02)

    mix = np.clip(PU * 2.4, 0, 1)[:, None]
    col = (1 - mix) * np.array([1.0, 0.70, 0.05]) + mix * np.array([1.0, 0.06, 0.28])
    col = col * (0.40 + 0.20 * np.cos(ang - 2.2) + 0.45 * EDGE + 0.20 * VEIN)[:, None]
    green = 1 - ramp(p, 0.40, 0.52)                                  # young buds are green
    col = col * (1 - green) + green * np.array([0.25, 0.75, 0.15]) * 0.6
    col = col * (1 - 0.85 * old) + 0.85 * old * BROWN * (0.6 + 0.8 * EDGE)[:, None]
    return pts, col


SU = rng.random(3200)
SA = rng.random(3200) * 6.283


def stem(p, t):
    """Grows upwards, then bends over as the plant dies."""
    height = 0.05 + 0.10 * ramp(p, 0.04, 0.12) + 1.55 * ramp(p, 0.14, 0.47)
    bend = 1.70 * ramp(p, 0.76, 0.98)
    u = np.linspace(0, 1, 200)
    theta = bend * u ** 3 + 0.04 * np.sin(1.3 * t) * u * (1 - bend / 2)     # sways in the breeze
    step = height / 199
    x = np.cumsum(np.sin(theta)) * step
    z = np.cumsum(np.cos(theta)) * step
    rad = (0.020 + 0.022 * ramp(p, 0.05, 0.40)) * (1 - 0.35 * SU)
    pts = np.stack([np.interp(SU, u, x) + rad * np.cos(SA), rad * np.sin(SA),
                    np.interp(SU, u, z)], 1)
    return pts, np.array([x[-1], 0, z[-1]]), theta[-1]


LU = [rng.random(3000) for _ in range(3)]
LV = []
for _ in range(3):
    v = rng.uniform(-1, 1, 3000)
    k = rng.random(3000)
    LV.append(np.where(k < 0.16, np.sign(v), np.where(k < 0.28, np.round(v * 2) / 3, v)))


def leaves(p, t):
    pts, shade_ = [], []
    old = ramp(p, 0.72, 0.97)
    for i, (az, start, length, width) in enumerate(
            [(2.9, 0.06, 1.35, 0.20), (0.3, 0.11, 1.20, 0.19), (4.7, 0.19, 0.95, 0.15)]):
        g = ramp(p, start, start + 0.28)
        u, v = LU[i], LV[i]
        a0 = 0.10 + 0.22 * g + 0.45 * old
        k = 0.10 + 0.75 * g + 1.45 * old
        a = a0 + k * u
        L = length * g
        r = L * (np.cos(a0) - np.cos(a)) / k
        z = L * (np.sin(a) - np.sin(a0)) / k
        side = v * width * g * np.sin(np.pi * u ** 0.6) * (1 - 0.45 * old)
        z = z + 0.35 * np.abs(side) + 0.015 * np.sin(2 * t + 5 * u + i) * u * g
        x = r * np.cos(az) - side * np.sin(az)
        y = r * np.sin(az) + side * np.cos(az)
        pts.append(np.stack([x, y, np.maximum(z, 0.02)], 1))
        shade_.append(0.35 + 0.55 * (np.abs(v) == 1) + 0.25 * u)
    b = np.concatenate(shade_)[:, None]
    col = b * ((1 - old) * np.array([0.08, 0.85, 0.22]) + old * np.array([0.55, 0.34, 0.05]))
    return np.concatenate(pts), col


_r, _a = 1.35 * np.sqrt(rng.random(5000)), rng.random(5000) * 6.283
SOIL = np.stack([_r * np.cos(_a), _r * np.sin(_a), -0.02 - 0.09 * (_r / 1.35) ** 2], 1)
SOIL_COL = np.array([0.55, 0.28, 0.10]) * rng.uniform(0.25, 0.65, 5000)[:, None]
_q = rng.standard_normal((900, 3))
_q /= np.linalg.norm(_q, axis=1)[:, None]
BULB = _q * [0.15, 0.15, 0.17] + [0, 0, -0.24]

# floating dots
M = 280
D0 = np.stack([rng.uniform(-1.9, 1.9, M), rng.uniform(-1.9, 1.9, M),
               rng.uniform(-0.6, 2.6, M)], 1)
D_SPEED = rng.uniform(0.004, 0.012, M)
D_PH = rng.random(M) * 6.28
D_COL = np.where((rng.random(M) < 0.18)[:, None], [0.55, 0.55, 0.6], [0.95, 0.75, 0.25])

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
    p = f / FRAMES                                            # 0 = bulb, 1 = withered
    elev = 0.30
    yaw = 0.35 * np.sin(2 * np.pi * p)

    st, head, lean = stem(p, t)
    fl, fl_col = petals(p, head, lean, t)
    lf, lf_col = leaves(p, t)
    old = ramp(p, 0.76, 0.97)
    st_col = (1 - old) * np.array([0.10, 0.65, 0.15]) + old * np.array([0.42, 0.26, 0.06])

    P = [SOIL, BULB, st, lf]
    C = [SOIL_COL, np.tile([0.85, 0.65, 0.30], (len(BULB), 1)) * (0.65 - 0.4 * old),
         np.tile(st_col, (len(st), 1)), lf_col]
    if p > 0.30:                                              # the bud appears
        P.append(fl)
        C.append(fl_col)
    P, C = np.concatenate(P), np.concatenate(C)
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

    # floating dots
    d = D0.copy()
    d[:, 2] = (d[:, 2] + 0.6 + f * D_SPEED * 8) % 3.2 - 0.6
    d[:, 0] += 0.10 * np.sin(f * 0.03 + D_PH)
    dx, dy, _ = project(d, 0.3, elev)
    twinkle = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(f * 0.11 + D_PH * 3))
    deposit(acc, dx, dy, D_COL * (1.2 * twinkle)[:, None])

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
    title = "tulip"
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
    ap = argparse.ArgumentParser(description="Life of a dotted tulip")
    ap.add_argument("--save", action="store_true", help="write tulip.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as tulip_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("tulip_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("tulip.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()