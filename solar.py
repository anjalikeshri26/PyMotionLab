"""
Dotted 3D Sun, Earth and Moon in motion

  pip install numpy opencv-python
  python solar.py              -> live preview (Q or Esc quits, Space pauses)
  python solar.py --save       -> writes solar.mp4 using all CPU cores (needs ffmpeg)
  python solar.py --fast       -> 720x900 instead of 1080x1350
  python solar.py --speed 1.5  -> animation plays 1.5x faster (preview or save)
  python solar.py --png 200    -> save frame 200 as solar_frame.png
  python solar.py --save --workers 4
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
# SUN, EARTH, MOON  (sizes and distances are NOT to scale, so all are visible)
# ======================================================================
def sphere(n):
    p = rng.standard_normal((n, 3))
    return p / np.linalg.norm(p, axis=1)[:, None]


def rot_z(p, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c, p[:, 2]], 1)


def tilt(p, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([p[:, 0] * c + p[:, 2] * s, p[:, 1], p[:, 2] * c - p[:, 0] * s], 1)


SUN = sphere(14000)
SUN_PH = rng.random(len(SUN)) * 6.28
FL = sphere(2600)                                             # corona flames
FL_H = rng.random(len(FL))

EARTH = sphere(11000)
LAT = np.degrees(np.arcsin(EARTH[:, 2]))
LON = np.degrees(np.arctan2(EARTH[:, 1], EARTH[:, 0]))
# rough continents as ellipses: latitude, longitude, half-height, half-width
LAND_SHAPES = [(52, -105, 20, 38), (35, -97, 16, 22), (18, -95, 12, 10),      # N. America
               (-8, -60, 18, 22), (-28, -63, 24, 12),                         # S. America
               (10, 10, 22, 27), (-14, 25, 22, 17),                           # Africa
               (50, 25, 14, 30), (55, 90, 20, 70), (30, 90, 18, 35),          # Europe, Asia
               (21, 78, 13, 9), (24, 46, 11, 13),                             # India, Arabia
               (-25, 134, 13, 21), (73, -42, 10, 18)]                         # Australia, Greenland
LAND = np.zeros(len(EARTH), bool)
_coast = 0.22 * np.sin(LAT * 0.31 + LON * 0.17) + 0.16 * np.sin(LON * 0.41 - LAT * 0.23)
for lat, lon, h, w in LAND_SHAPES:
    dlon = (LON - lon + 180) % 360 - 180
    LAND |= ((LAT - lat) / h) ** 2 + (dlon / w) ** 2 < 1 + _coast
ICE = np.abs(LAT) > 76
E_COL = np.where(LAND[:, None], [0.15, 0.85, 0.22], [0.04, 0.30, 0.95])
E_COL[ICE] = [0.85, 0.95, 1.0]
CITY = LAND & ~ICE & (rng.random(len(EARTH)) < 0.10)          # night lights

MOON = sphere(2600)
M_B = 0.75 + 0.25 * rng.random(len(MOON))
for c in sphere(22):                                          # craters
    dist = np.linalg.norm(MOON - c, axis=1)
    size = rng.uniform(0.15, 0.40)
    M_B[dist < size] *= 0.55
    M_B[np.abs(dist - size) < 0.035] = 1.25

E_ORBIT, M_ORBIT = 1.75, 0.55


def orbit(n, radius, centre=(0, 0, 0)):
    a = np.arange(n) * 2.39996
    return np.stack([radius * np.cos(a), radius * np.sin(a), np.zeros(n)], 1) + centre


def sunlit(normals, to_sun, yaw, elev):
    """Sunlight on a globe, with the side facing away from the camera hidden."""
    day = np.clip(normals @ to_sun * 2.2 + 0.25, 0, 1)
    facing = cam(normals, yaw, elev)[1] < 0.08
    return day, facing


# background stars (screen positions, so they never drift)
M = 450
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
    year = 2 * np.pi * f / FRAMES                             # one Earth orbit per clip
    elev = 0.52 + 0.08 * np.sin(year)
    yaw = 0.18 * np.sin(year)

    earth_c = E_ORBIT * np.array([np.cos(year - 2.0), np.sin(year - 2.0), 0])
    month = 4 * year                                          # slowed so you can follow it
    inc = np.deg2rad(12)                                      # exaggerated orbit tilt
    moon_c = earth_c + M_ORBIT * np.array(
        [np.cos(month), np.sin(month) * np.cos(inc), np.sin(month) * np.sin(inc)])

    # sun: boiling surface and flickering corona
    sun = rot_z(SUN, 0.25 * t)
    boil = 0.55 + 0.45 * np.sin(9 * SUN[:, 0] + 2 * t) * np.sin(11 * SUN[:, 1] - 1.6 * t + SUN_PH * 0.3)
    s_col = np.stack([0.75 + 0.0 * boil, 0.22 + 0.38 * boil, 0.02 + 0.08 * boil], 1) * 1.35
    s_col[cam(sun, yaw, elev)[1] > 0.05] *= 0.08
    life = (FL_H + 0.35 * t) % 1
    flame = rot_z(FL, 0.25 * t) * (0.56 + 0.22 * life)[:, None]
    f_col = np.array([1.0, 0.35, 0.02]) * (0.55 * (1 - life))[:, None]

    # earth: spins on a tilted axis, lit only from the sun
    en = tilt(rot_z(EARTH, 2.2 * t), np.deg2rad(23.4))
    to_sun = -earth_c / np.linalg.norm(earth_c)
    day, facing = sunlit(en, to_sun, yaw, elev)
    e_col = E_COL * (0.16 + 0.80 * day)[:, None]
    e_col[CITY & (day < 0.15)] = [0.90, 0.65, 0.15]
    e_col[~facing] *= 0.04
    halo = tilt(rot_z(EARTH[::7], 0.5 * t), 0.3)

    # moon: always shows the Earth the same face
    mn = rot_z(MOON, month)
    to_sun_m = -moon_c / np.linalg.norm(moon_c)
    m_day, m_facing = sunlit(mn, to_sun_m, yaw, elev)
    m_col = np.array([0.78, 0.78, 0.84]) * (M_B * (0.14 + 0.72 * m_day))[:, None]
    m_col[~m_facing] *= 0.04

    o1, o2 = orbit(1300, E_ORBIT), orbit(260, M_ORBIT)
    o2 = np.stack([o2[:, 0], o2[:, 1] * np.cos(inc), o2[:, 1] * np.sin(inc)], 1) + earth_c

    P = np.concatenate([sun * 0.55, flame, earth_c + 0.29 * en, earth_c + 0.315 * halo,
                        moon_c + 0.10 * mn, o1, o2])
    C = np.concatenate([s_col, f_col, e_col,
                        np.tile([0.05, 0.14, 0.30], (len(halo), 1)), m_col,
                        np.tile([0.22, 0.30, 0.60], (len(o1), 1)),
                        np.tile([0.30, 0.30, 0.36], (len(o2), 1))])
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

    # stars: fixed places over the whole screen, each twinkling at its own pace
    twinkle = 0.15 + 0.85 * (0.5 + 0.5 * np.sin(t * STAR_RATE + STAR_PH)) ** 2
    clear = zmin[STAR_Y, STAR_X] > 999                        # no star shines through a planet
    deposit(acc, STAR_X[clear], STAR_Y[clear], (STAR_COL * twinkle[:, None])[clear])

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
    title = "solar"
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
    ap = argparse.ArgumentParser(description="Dotted 3D Sun, Earth and Moon")
    ap.add_argument("--save", action="store_true", help="write solar.mp4")
    ap.add_argument("--png", type=int, metavar="N", help="save frame N as solar_frame.png")
    ap.add_argument("--fast", action="store_true", help="render at 720x900")
    ap.add_argument("--speed", type=float, default=1.0, help="animation speed multiplier")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --save")
    args = ap.parse_args()
    if args.speed <= 0 or args.workers < 1:
        ap.error("--speed must be above 0 and --workers at least 1")

    if args.png is not None:
        cv2.imwrite("solar_frame.png", cv2.cvtColor(frame(args.png), cv2.COLOR_RGB2BGR))
    elif args.save:
        save_video("solar.mp4", args.speed, args.workers)
    else:
        preview(args.speed)


if __name__ == "__main__":
    main()