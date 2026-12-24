"""Japanese-style aerial firework shell over a harbour bridge.

Install :  pip install numpy opencv-python
Run     :  python fireworks.py                 (click to launch, Space = centre shot, A = auto, Q = quit)
Export  :  python fireworks.py --save out.mp4  (one full 18 s show)
"""
import argparse
import time

import cv2
import numpy as np

W, H = 506, 528          # design size (all coordinates below use it)
SCALE = 1.5              # output resolution multiplier (lower it if playback is slow)
OW, OH = int(W * SCALE), int(H * SCALE)
FPS = 30
HORIZON = 463
LIFE = 18.0              # seconds from launch until the last ember dies
BURST = 3.4              # seconds the shell takes to climb


def rgb(r, g, b):
    return np.array([b, g, r], np.float32) / 255.0      # OpenCV uses BGR


WHITE, CREAM = rgb(255, 252, 240), rgb(255, 228, 170)
GOLD, AMBER, EMBER = rgb(235, 170, 60), rgb(200, 115, 35), rgb(170, 60, 20)
PALETTE = [rgb(230, 30, 90), rgb(40, 210, 130), rgb(40, 190, 230), rgb(70, 120, 255),
           rgb(170, 60, 210), rgb(255, 190, 30), rgb(255, 70, 160)]


# ---------------------------------------------------------------- drawing
class Layer:
    """Collects points, then draws them all in one pass (much faster than one by one)."""

    def __init__(self):
        self.x, self.y, self.c = [], [], []

    def image(self):
        img = np.zeros((OH, OW, 3), np.float32)
        if not self.x:
            return img
        x = np.concatenate(self.x) * SCALE
        y = np.concatenate(self.y) * SCALE
        color = np.concatenate(self.c)
        ok = (x >= 0) & (x < OW - 1) & (y >= 0) & (y < OH - 1)
        x, y, color = x[ok], y[ok], color[ok]
        xi, yi = x.astype(np.int64), y.astype(np.int64)
        fx, fy = x - xi, y - yi
        base = yi * OW + xi
        idx = np.concatenate((base, base + 1, base + OW, base + OW + 1))
        w = np.concatenate(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy))
        for c in range(3):
            img[..., c] = np.bincount(idx, np.tile(color[:, c], 4) * w, OW * OH).reshape(OH, OW)
        return img


def splat(layer, x, y, color):
    """Add many anti-aliased points to a layer. color is (3,) or (N, 3)."""
    x = np.asarray(x, np.float32).ravel()
    layer.x.append(x)
    layer.y.append(np.asarray(y, np.float32).ravel())
    layer.c.append(np.broadcast_to(np.asarray(color, np.float32), (x.size, 3)))


def smooth(a, b, t):
    """0 before a, 1 after b, smooth in between."""
    k = np.clip((t - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)


def disc(rng, n, radius):
    """n random points spread evenly over a disc."""
    a = rng.uniform(0, 2 * np.pi, n)
    r = radius * np.sqrt(rng.random(n))
    return r * np.cos(a), r * np.sin(a)


# ---------------------------------------------------------------- one firework
class Firework:
    def __init__(self, x=256, y=228, start=0.0, seed=None):
        rng = np.random.default_rng(seed)
        self.x, self.y, self.start = x, y, start

        # 1. outer chrysanthemum
        n = 330
        self.a = rng.uniform(0, 2 * np.pi, n)
        self.r = 168 * np.where(rng.random(n) < .65, rng.uniform(.9, 1, n), rng.uniform(.5, .9, n))

        # 2. coloured inner balls
        cx, cy, col = [], [], []
        for i in range(13):
            ang = i * 2.4 + rng.uniform(-.3, .3)
            d = 68 * np.sqrt((i + .5) / 13)
            px, py = disc(rng, 85, rng.uniform(15, 24))
            cx.append(d * np.cos(ang) + px)
            cy.append(d * np.sin(ang) + py)
            col.append(np.tile(PALETTE[i % len(PALETTE)], (85, 1)))
        self.cx, self.cy = np.concatenate(cx), np.concatenate(cy)
        self.ccol = np.concatenate(col)

        # 3. crackling mini-bursts
        m = 130
        self.kx, self.ky = disc(rng, m, 150)
        self.kt = rng.uniform(1.9, 5.3, m)                      # time after main burst
        self.ka = rng.uniform(0, 2 * np.pi, (m, 22))
        self.kr = rng.uniform(10, 34, (m, 22))

        # 4. golden glitter cloud
        g = 5200
        self.gx, self.gy = disc(rng, g, 205)
        edge = 1 + .05 * np.sin(np.arctan2(self.gy, self.gx) * 9)
        self.gx, self.gy = self.gx * edge, self.gy * edge * .93
        self.gt = rng.uniform(2.3, 4.2, g)
        self.gl = rng.uniform(3.0, 5.6, g)
        self.gv = rng.uniform(5, 15, g)
        self.gp = rng.uniform(0, 2 * np.pi, g)

        # 5. long falling streaks (willow)
        s = 190
        self.sx = rng.uniform(-200, 200, s)
        half = np.sqrt(1 - (self.sx / 225) ** 2)
        self.sy = rng.uniform(-95, 85, s) * half
        self.sv = rng.uniform(5, 9, s)
        self.send = rng.uniform(11.0, 17.6, s)
        self.sp = rng.uniform(0, 2 * np.pi, s)

        # 6. drifting white pearls under the streaks
        p = 125
        self.px = rng.uniform(-200, 200, p)
        self.py = rng.uniform(80, 165, p) * np.sqrt(1 - (self.px / 260) ** 2)
        self.pend = rng.uniform(10.0, 17.0, p)
        self.pp = rng.uniform(0, 2 * np.pi, p)

    def draw(self, sky, glow, now):
        """sky = sharp sparks, glow = bright heads that get a halo."""
        t = now - self.start
        if t < 0 or t > LIFE:
            return
        if t < BURST:
            self._rocket(sky, glow, t)
            return
        u = t - BURST
        tw = lambda p, f=11: .65 + .35 * np.sin(t * f + p * 7)   # twinkle

        # flash + outer stars with trails
        if u < 4.0:
            fade = 1 - smooth(2.2, 4.0, u)
            for k in range(34):
                v = u - k * .012
                if v <= 0:
                    break
                e = (1 - np.exp(-1.7 * v)) * (1 - k * .011)
                px = self.x + np.cos(self.a) * self.r * e
                py = self.y + np.sin(self.a) * self.r * e + 3.5 * v * v
                if k == 0:
                    splat(glow, px, py, WHITE * 1.5 * fade)
                else:
                    color = CREAM if k < 7 else AMBER
                    splat(sky, px, py, color * fade * .75 * (1 - k / 34))

        # coloured balls
        ca = smooth(.3, 1.0, u) * (1 - smooth(2.2, 3.3, u))
        if ca > 0:
            e = .35 + .65 * (1 - np.exp(-2.2 * u))
            splat(glow, self.x + self.cx * e, self.y + self.cy * e + 2 * u * u,
                  self.ccol * ca * .75)

        # crackle
        age = u - self.kt
        for i in np.flatnonzero((age > 0) & (age < .8)):
            a, fade = age[i], (1 - age[i] / .8) ** 1.3
            ox, oy = self.x + self.kx[i], self.y + self.ky[i]
            for k in range(9):
                e = (1 - np.exp(-6 * a)) * (1 - k * .09)
                splat(sky, ox + np.cos(self.ka[i]) * self.kr[i] * e,
                      oy + np.sin(self.ka[i]) * self.kr[i] * e + 6 * a * a,
                      WHITE * fade * 1.3 * (1 - k / 11))
            if a < .35:
                splat(glow, [ox], [oy], WHITE * 9 * (1 - a / .35))

        # golden glitter
        age = u - self.gt
        live = (age > 0) & (age < self.gl)
        if live.any():
            a = age[live]
            fade = smooth(0, .25, a) * (1 - smooth(.45, 1, a / self.gl[live]))
            flick = tw(self.gp[live], 14) ** 3
            x = self.x + self.gx[live]
            y = self.y + self.gy[live] + self.gv[live] * a + 1.2 * a * a
            for k, color in enumerate((CREAM, GOLD, GOLD, AMBER, AMBER)):
                splat(sky, x, y - k * 2.1,
                      color * (fade * flick * (1.15 - k * .2))[:, None])
            spark = flick > .8
            splat(glow, x[spark], y[spark], CREAM * (fade[spark] * .5)[:, None])

        # falling streaks
        on = smooth(4.4, 6.0, u)
        if on > 0:
            a = u - 4.4
            fade = on * (1 - smooth(-3.0, 0, t - self.send))
            y = self.y + self.sy + self.sv * a + .25 * a * a
            x = self.x + self.sx * (1 + .006 * a)
            tail = smooth(4.4, 8.0, u)                           # tails grow
            for k in range(30):
                length = k * 3.3 * (.3 + .7 * tail)
                color = WHITE if k < 6 else CREAM if k < 11 else AMBER if k < 19 else EMBER
                amp = fade * (1 - k / 31) * tw(self.sp + k * 1.3, 9)
                splat(sky, x - self.sx * length * .0009, y - length, color * amp[:, None] * 1.1)
            splat(glow, x, y, WHITE * (fade * tw(self.sp) * 1.5)[:, None])

            # pearls
            fade = on * (1 - smooth(-2.0, 0, t - self.pend))
            splat(glow, self.x + self.px + 2 * np.sin(t + self.pp),
                  self.y + self.py + 4.5 * a, WHITE * (fade * tw(self.pp, 6) * 2.4)[:, None])

    def _rocket(self, sky, glow, t):
        for k in range(26):
            v = t - k * .012
            if v < 0:
                break
            h = 1 - (1 - v / BURST) ** 1.6
            y = HORIZON + (self.y - HORIZON) * h
            x = self.x + 1.3 * np.sin(v * 9)
            splat(glow if k == 0 else sky, [x], [y],
                  (WHITE * 2 if k < 3 else GOLD * (1 - k / 26)))


# ---------------------------------------------------------------- scenery
def make_scene():
    """Returns the static background and the water-glint mask."""
    rng = np.random.default_rng(7)
    bg = np.zeros((OH, OW, 3), np.float32)
    bg[:] = rgb(2, 4, 9)
    dots = Layer()
    n = 230
    splat(dots, rng.uniform(0, W, n), rng.uniform(0, 390, n),
          rgb(140, 160, 190) * rng.uniform(.08, .5, n)[:, None])

    steel, lamp = rgb(70, 105, 145), rgb(150, 190, 235)
    p = lambda x, y: (int(x * SCALE * 16), int(y * SCALE * 16))
    line = lambda a, b, c: cv2.line(bg, p(*a), p(*b), c.tolist(), 1, cv2.LINE_AA, 4)
    for tx in (80, 427):
        for d in range(1, 10):
            for side in (-1, 1):
                line((tx, 414 + d * 1.5), (tx + side * d * 9, HORIZON - 3), steel * .6)
        line((tx - 3, HORIZON), (tx, 410), steel)
        line((tx + 3, HORIZON), (tx, 410), steel)
        splat(dots, [tx, tx + 1], [409, 409], rgb(255, 60, 40) * 2)
    line((0, HORIZON - 2), (W, HORIZON - 2), steel * .7)
    splat(dots, np.arange(0, W, 6), np.full(len(range(0, W, 6)), HORIZON - 4), lamp)

    for _ in range(150):                                     # city lights
        x, y = rng.uniform(0, W), HORIZON - rng.exponential(4)
        color = (lamp, CREAM, GOLD)[rng.integers(3)]
        splat(dots, [x, x], [y, y + 1], color * rng.uniform(.2, .8))

    water = Layer()
    n = 4200
    x, y = rng.uniform(0, W, n), HORIZON + 2 + 60 * rng.random(n) ** 1.1
    a = rng.uniform(.15, 1, n) * (1 - (y - HORIZON) / 90)
    for dx in (0, .8, 1.6):
        splat(water, x + dx, y, a[:, None] * np.ones(3, np.float32))
    water = water.image()
    bg += dots.image() * 1.8 + water * rgb(80, 105, 135) * .8
    return bg, water


# ---------------------------------------------------------------- frame
def render(bg, water, shows, now):
    sky_pts, glow_pts = Layer(), Layer()
    for fw in shows:
        fw.draw(sky_pts, glow_pts, now)
    sky, glow = sky_pts.image(), glow_pts.image()

    sky = sky * 1.7 + cv2.GaussianBlur(sky, (0, 0), .8 * SCALE) * 3.0      # fatter sparks
    glow = glow * 1.6 + cv2.GaussianBlur(glow, (0, 0), .9 * SCALE) * 3.5    # fatter heads
    light = sky + glow
    near = cv2.GaussianBlur(glow, (0, 0), 2.0 * SCALE)
    small = cv2.resize(light, (OW // 4, OH // 4), interpolation=cv2.INTER_AREA)
    halo = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3 * SCALE), (OW, OH))
    img = bg + light + near * .9 + halo * .8

    # reflection: each column of water picks up the colour of the sky above it
    column = cv2.GaussianBlur(light[: int(HORIZON * SCALE)].sum(axis=0)[None], (0, 0), 28 * SCALE)
    column = 2.4 * np.tanh(column / (90 * SCALE))
    shimmer = .75 + .25 * np.sin(np.arange(OH) * .9 + now * 5)[:, None, None]
    img += water * column * shimmer.astype(np.float32)

    return (255 * (1 - np.exp(-1.35 * img))).astype(np.uint8)


def export(path):
    bg, water = make_scene()
    shows = [Firework(seed=3)]
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OW, OH))
    for i in range(int(LIFE * FPS)):
        out.write(render(bg, water, shows, i / FPS))
    out.release()
    print("saved", path)


def play():
    bg, water = make_scene()
    shows, auto, t0 = [Firework()], True, time.time()
    name = "Hanabi"

    def click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            height = min(max(y / SCALE, 120), 330)
            shows.append(Firework(x / SCALE, height, time.time() - t0))

    cv2.namedWindow(name)
    cv2.setMouseCallback(name, click)
    while True:
        tick = time.time()
        now = tick - t0
        shows[:] = [f for f in shows if now - f.start < LIFE]
        if auto and not shows:
            shows.append(Firework(start=now))
        cv2.imshow(name, render(bg, water, shows, now))
        wait = max(1, int(1000 * (1 / FPS - (time.time() - tick))))
        key = cv2.waitKey(wait) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            shows.append(Firework(start=now))
        if key == ord("a"):
            auto = not auto
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", metavar="FILE.mp4", help="render a video instead of opening a window")
    args = ap.parse_args()
    export(args.save) if args.save else play()