"""Christmas tree light show: comet -> splash -> golden swirl -> tree -> garland -> baubles -> fireworks.

Install :  pip install numpy opencv-python
Run     :  python christmas_tree.py                  (Space = replay, click = firework, Q = quit)
Export  :  python christmas_tree.py --save out.mp4
"""
import argparse
import time

import cv2
import numpy as np

W, H = 434, 414                  # design size (all coordinates use it)
SCALE = 1.5                      # output resolution (use 1.0 if playback is slow)
OW, OH = int(W * SCALE), int(H * SCALE)
FPS, LENGTH = 30, 24.0
CX, TOP, BASE, WATER = 217, 66, 345, 350
HALF = 132                       # half-width of the tree at its base


def rgb(r, g, b):
    return np.array([b, g, r], np.float32) / 255.0     # OpenCV uses BGR


WHITE, CREAM = rgb(255, 250, 235), rgb(255, 225, 150)
GOLD, AMBER = rgb(240, 180, 70), rgb(190, 110, 30)
BAUBLES = np.array([rgb(255, 60, 60), rgb(60, 150, 255), rgb(255, 200, 60),
                    rgb(255, 90, 170), rgb(255, 235, 180)])


class Layer:
    """Collects points, then draws them all in one pass."""

    def __init__(self):
        self.x, self.y, self.c = [], [], []

    def add(self, x, y, color):
        x = np.asarray(x, np.float32).ravel()
        self.x.append(x)
        self.y.append(np.asarray(y, np.float32).ravel())
        self.c.append(np.broadcast_to(np.asarray(color, np.float32), (x.size, 3)))

    def image(self):
        img = np.zeros((OH, OW, 3), np.float32)
        if not self.x:
            return img
        x, y = np.concatenate(self.x) * SCALE, np.concatenate(self.y) * SCALE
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


def smooth(a, b, t):
    k = np.clip((t - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)


def halfwidth(h):
    """Tree half-width at height h (0 = base, 1 = tip), with layered branches."""
    tier = (h * 12) % 1
    return HALF * (1 - h) ** .93 * (1.06 - .16 * tier) + 2


class Show:
    def __init__(self, seed=5):
        rng = self.rng = np.random.default_rng(seed)

        # tree needles (more of them low down, where the cone is wider)
        n = 15000
        h = 1 - np.sqrt(rng.random(n))
        u = rng.uniform(-1, 1, n)
        self.h = h
        self.x = CX + u * halfwidth(h) * rng.uniform(.9, 1.08, n)
        self.y = BASE - h * (BASE - TOP) + rng.normal(0, 2.2, n) + 7 * u * u * (1 - h)
        greens = np.array([rgb(20, 150, 80), rgb(40, 200, 110), rgb(10, 100, 70), rgb(130, 230, 160)])
        self.col = greens[rng.choice(4, n, p=[.4, .3, .22, .08])] * rng.uniform(.35, 1, (n, 1))
        self.dx, self.dy = rng.normal(0, 2.0, n), rng.uniform(0, 2.4, n)   # needle direction
        self.phase = rng.uniform(0, 6.28, n)

        # white tips on the branch edges
        m = 800
        self.eh = rng.random(m) ** 1.3 * .97
        side = rng.choice((-1, 1), m)
        self.ex = CX + side * halfwidth(self.eh) * rng.uniform(.9, 1.1, m)
        self.ey = BASE - self.eh * (BASE - TOP) + 7 * (1 - self.eh) + rng.normal(0, 2, m)
        self.ep = rng.uniform(0, 6.28, m)

        # baubles: evenly spaced using the golden angle
        b = 46
        self.bh = (np.arange(b) + .5) / b * .82 + .03
        u = np.sin(np.arange(b) * 2.39996)
        self.bx = CX + u * halfwidth(self.bh) * .85
        self.by = BASE - self.bh * (BASE - TOP) + rng.uniform(-5, 5, b)
        self.bc = BAUBLES[rng.integers(0, 5, b)]
        self.br = rng.uniform(4.2, 6.2, b)
        dx, dy = np.meshgrid(np.arange(-5, 5.1, .8), np.arange(-5, 5.1, .8))
        self.disc = np.stack((dx.ravel(), dy.ravel()), 1)

        # snow
        s = 150
        self.sx, self.sy = rng.uniform(0, W, s), rng.uniform(0, H, s)
        self.sv = rng.uniform(5, 18, s)
        self.sa = rng.uniform(.1, .6, s) ** 1.5

        # golden dust that follows the comet and the swirl
        self.dust = rng.normal(0, 1, (2600, 2))
        self.lag = rng.random(2600)

        # fireworks: (time, x, y, radius, colour)
        self.shells = [(12.0, CX, 56, 175, GOLD), (12.15, CX, 56, 110, CREAM)]
        colours = [rgb(220, 30, 60), rgb(40, 200, 90), GOLD, WHITE, rgb(70, 140, 220), rgb(255, 130, 160)]
        for i, t in enumerate(np.arange(13.4, 22.5, .9)):
            x = rng.uniform(30, 95) if i % 2 == 0 else rng.uniform(340, 405)
            self.shells.append((t, x, rng.uniform(60, 190), rng.uniform(35, 58), colours[i % 6]))

        self.background = self._background()

    # ---------------- scenery
    def _background(self):
        rng = np.random.default_rng(2)
        y = np.linspace(0, H, OH)
        stops = [0, 230, 320, 365, H]
        cols = [rgb(5, 8, 18), rgb(10, 18, 38), rgb(20, 36, 66), rgb(8, 14, 28), rgb(3, 5, 10)]
        bg = np.stack([np.interp(y, stops, [c[i] for c in cols]) for i in range(3)], 1)
        bg = np.repeat(bg[:, None], OW, 1).astype(np.float32)

        dots = Layer()
        dots.add(rng.uniform(0, W, 120), rng.uniform(0, 290, 120),
                 rgb(170, 190, 230) * rng.uniform(.1, .7, (120, 1)))

        def dotted(x0, y0, x1, y1, color):
            k = np.linspace(0, 1, max(2, int(np.hypot(x1 - x0, y1 - y0) / 2)))
            dots.add(x0 + (x1 - x0) * k, y0 + (y1 - y0) * k, color)

        blue = rgb(90, 140, 205) * 1.5
        x = 2.0
        while x < W:                                   # village of little houses
            w, wall = rng.uniform(17, 28), rng.uniform(13, 21)
            eave = WATER - 6 - wall
            for seg in ((x, WATER - 6, x, eave), (x + w, WATER - 6, x + w, eave),
                        (x - 2, eave, x + w / 2, eave - 10), (x + w / 2, eave - 10, x + w + 2, eave)):
                dotted(*seg, blue)
            for wx in np.arange(x + 4, x + w - 3, 6):
                for wy in np.arange(eave + 4, WATER - 9, 7):
                    if rng.random() < .55:
                        dots.add([wx, wx + 1.2, wx, wx + 1.2], [wy, wy, wy + 1.5, wy + 1.5], GOLD * 1.1)
            x += w + rng.uniform(3, 9)
        return bg + dots.image()

    # ---------------- animation
    def draw(self, t, extra=()):
        sharp, glow = Layer(), Layer()
        self._snow(sharp, t)
        self._comet(sharp, glow, t)
        self._splash(sharp, glow, t)
        for shell in list(self.shells) + list(extra):
            self._shell(sharp, glow, t, *shell)
        sky_light = sharp.image() + glow.image()

        tree, lights = Layer(), Layer()
        reveal = smooth(3.7, 6.6, t) * 1.04
        self._tree(tree, lights, t, reveal)
        self._swirl(tree, lights, t, reveal)
        self._garland(tree, lights, t)
        self._baubles(tree, lights, t)
        self._star(tree, lights, t)
        return sky_light, tree.image(), lights.image(), reveal

    def _snow(self, layer, t):
        x = (self.sx + 6 * np.sin(t * .8 + self.sy)) % W
        y = (self.sy + self.sv * t) % H
        a = (rgb(190, 210, 255) * self.sa[:, None])
        for ox, oy in ((0, 0), (.8, 0), (0, .8)):
            layer.add(x + ox, y + oy, a)

    def _comet(self, sharp, glow, t):
        if t > 3.6:
            return
        def path(k):                                  # curved flight into the water
            p0, p1, p2 = np.array([350, 20]), np.array([215, 120]), np.array([CX, WATER - 8])
            k = np.clip(k, 0, 1)[..., None]
            return (1 - k) ** 2 * p0 + 2 * k * (1 - k) * p1 + k ** 2 * p2
        k = (np.clip(t / 3.0, 0, 1)) ** 2.2
        lag = self.lag[:700]
        tail = path(k - lag * (.1 + .12 * k)) + self.dust[:700] * (1 + lag[:, None] * 6)
        tail[:, 0] += lag * 45 * (1 - k)              # visible tail while nearly still
        tail[:, 1] -= lag * 35 * (1 - k)
        fade = 1 - smooth(3.0, 3.6, t)
        sharp.add(tail[:, 0], tail[:, 1], CREAM * ((1 - lag) * fade * .7)[:, None])
        if t < 3.05:
            hx, hy = path(np.array(k))
            d = self.dust[:500]
            glow.add(hx + d[:, 0] * 4, hy + d[:, 1] * 4, WHITE * .6)
            r = np.linspace(-13, 13, 40)
            glow.add(hx + r, np.full(40, hy), CREAM * (1 - np.abs(r) / 13)[:, None])
            glow.add(np.full(40, hx), hy + r, CREAM * (1 - np.abs(r) / 13)[:, None])

    def _splash(self, sharp, glow, t):
        a = t - 3.0
        if not 0 < a < 2.0:
            return
        fade = (1 - a / 2.0) ** 1.6
        ang = np.linspace(0, 6.2832, 500)
        for delay in (0, .22, .5):
            if a > delay:
                r = 165 * (1 - np.exp(-1.8 * (a - delay)))
                sharp.add(CX + r * np.cos(ang), WATER - 6 + r * .16 * np.sin(ang), rgb(150, 200, 255) * fade)
        d = self.dust[:900]
        if a < .5:
            glow.add(CX + d[:, 0] * 14, WATER - 10 + d[:, 1] * 9, WHITE * (1 - a / .5))
        spread = 8 + 55 * (1 - np.exp(-3 * a))
        glow.add(CX + d[:, 0] * spread, WATER - 10 - np.abs(d[:, 1]) * 16 * np.exp(-a) + 4 * a * a,
                 CREAM * max(0, 1 - a) * .8)

    def _tree(self, tree, lights, t, reveal):
        if reveal <= 0:
            return
        on = self.h < reveal
        tw = .7 + .3 * np.sin(t * 5 + self.phase[on])
        color = self.col[on] * tw[:, None]
        for k in (0, .5, 1):                          # each needle is a short stroke
            tree.add(self.x[on] + self.dx[on] * k, self.y[on] + self.dy[on] * k, color * np.float32([.8, 1.15, .75]) * .7)
        sparkle = tw > .985
        lights.add(self.x[on][sparkle], self.y[on][sparkle], rgb(200, 255, 220) * .8)
        on = self.eh < reveal
        a = .25 + .75 * np.maximum(0, np.sin(t * 3 + self.ep[on])) ** 4
        lights.add(self.ex[on], self.ey[on], rgb(215, 235, 255) * a[:, None])

    def _swirl(self, tree, lights, t, reveal):
        fade = smooth(3.3, 3.8, t) * (1 - smooth(6.3, 6.9, t))
        if fade <= 0:
            return
        lag, d = np.tile(self.lag, 2), np.concatenate((self.dust, self.dust[::-1] * 1.7))
        h = np.clip(smooth(3.7, 6.6, t - lag * .8) * 1.02, 0, 1)
        ang = (t - lag * .8) * 6.5
        r = halfwidth(h) * 1.05 + 6
        x = CX + r * np.cos(ang) + d[:, 0] * (4 + lag * 6)
        y = BASE - h * (BASE - TOP) + r * .2 * np.sin(ang) + d[:, 1] * (4 + lag * 5)
        lights.add(x, y, CREAM * (fade * (1 - lag) * .9)[:, None])

    def _garland(self, tree, lights, t):
        done = smooth(7.4, 10.0, t)
        if done <= 0:
            return
        h = np.linspace(.04, .93, 2600)
        h = h[h <= .04 + .89 * done]
        ang = h * 9 * 2 * np.pi
        front = np.sin(ang) > -.15                    # hide the far side of the spiral
        x = CX + halfwidth(h) * .97 * np.cos(ang)
        y = BASE - h * (BASE - TOP) + 6 * np.sin(ang) * (1 - h) + 1.5 * np.sin(ang * 7)
        lights.add(x[front], y[front], CREAM * .38)
        bead = np.arange(0, h.size, 37)
        bead = bead[front[bead]]
        hue = BAUBLES[(bead // 37) % 5]
        a = (.7 + .5 * np.sin(t * 6 + bead))[:, None]
        for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            lights.add(x[bead] + ox, y[bead] + oy, hue * a)
        if done < 1:                                  # spark drawing the garland
            d = self.dust[:220]
            lights.add(x[-1] + d[:, 0] * 3, y[-1] + d[:, 1] * 3, CREAM * .8)

    def _baubles(self, tree, lights, t):
        start = 9.3 + self.bh * 3.0
        for i in np.flatnonzero(t > start):
            age = t - start[i]
            r = self.br[i] * (1 + .9 * np.exp(-4 * age))          # little pop
            p = self.disc * (r / 5)
            inside = (p ** 2).sum(1) <= r * r
            p = p[inside]
            shade = np.clip(1 - np.hypot(p[:, 0] + r * .3, p[:, 1] + r * .3) / (1.8 * r), .15, 1)
            pulse = .8 + .2 * np.sin(t * 3 + i)
            lights.add(self.bx[i] + p[:, 0], self.by[i] + p[:, 1],
                       (self.bc[i] * shade[:, None] + shade[:, None] ** 4 * .35) * .8 * pulse)
            d = self.dust[i * 20:i * 20 + 60]
            lights.add(self.bx[i] + d[:, 0] * r * .9, self.by[i] + d[:, 1] * r * .9, self.bc[i] * .16)

    def _star(self, tree, lights, t):
        show = smooth(6.4, 7.2, t)
        if show <= 0:
            return
        lit = smooth(11.9, 12.4, t)
        cy = TOP - 13
        ang = -np.pi / 2 + np.arange(11) * np.pi / 5
        rad = np.where(np.arange(11) % 2, 6.5, 15)
        px, py = CX + rad * np.cos(ang), cy + rad * np.sin(ang)
        for s in np.linspace(.1, 1, 9):               # nested outlines fill the star
            for i in range(10):
                k = np.linspace(0, 1, 16)
                x = px[i] + (px[i + 1] - px[i]) * k
                y = py[i] + (py[i + 1] - py[i]) * k
                lights.add(CX + (x - CX) * s, cy + (y - cy) * s,
                           (GOLD * (1 - lit) * .3 + CREAM * lit * .9) * show)
        if lit > 0:
            beat = 1 + .15 * np.sin(t * 4)
            r = np.linspace(-32, 32, 120) * beat
            a = CREAM * ((1 - np.abs(r) / (32 * beat)) ** 2 * lit * 1.4)[:, None]
            lights.add(CX + r, np.full(120, cy), a)
            lights.add(np.full(120, CX), cy + r, a)
            d = self.dust[:700]
            lights.add(CX + d[:, 0] * 8, cy + d[:, 1] * 8, CREAM * .18 * lit)

    def _shell(self, sharp, glow, t, t0, x, y, radius, color):
        a = t - t0
        if not 0 < a < 2.6:
            return
        rng = np.random.default_rng(int(t0 * 100 + x))
        n = 340 if radius > 90 else 170
        ang = rng.uniform(0, 6.2832, n)
        r = radius * rng.uniform(.04, 1, n) ** .5
        fade = (1 - a / 2.6) ** 1.4
        for k in range(14):
            v = a - k * .025
            if v <= 0:
                break
            e = (1 - np.exp(-2.6 * v)) * (1 - k * .015)
            (glow if k == 0 else sharp).add(x + r * e * np.cos(ang), y + r * e * np.sin(ang) + 6 * v * v,
                                            color * fade * (1 - k / 15) * (1.3 if k == 0 else .65))
        if a < .3:
            d = self.dust[:400]
            glow.add(x + d[:, 0] * 6, y + d[:, 1] * 6, WHITE * (1 - a / .3))


def render(show, t, extra=()):
    sky, tree, lights, reveal = show.draw(t, extra)
    blur = lambda img, s: cv2.GaussianBlur(img, (0, 0), s * SCALE)

    sky = sky * 1.4 + blur(sky, .9) * 2.5
    tree = tree * .85 + blur(tree, 1.0) * .9
    lights = lights * 1.1 + blur(lights, 1.3) * 2.2
    light = sky + tree + lights

    small = cv2.resize(sky + lights + tree * .35, (OW // 4, OH // 4), interpolation=cv2.INTER_AREA)
    halo = cv2.resize(blur(small, 3.5), (OW, OH))
    cover = blur(tree, 2.0).sum(axis=2, keepdims=True)
    img = show.background * np.exp(-2.5 * cover) + light + halo * .7

    # rippling reflection in the water
    line = int(WATER * SCALE)
    depth = OH - line
    yy, xx = np.mgrid[0:depth, 0:OW].astype(np.float32)
    src_y = line - 1 - yy / .42
    src_x = xx + np.sin(yy * .9 + t * 4) * (1 + yy * .05) * SCALE
    mirror = cv2.remap(tree + lights + sky * .5, src_x, src_y, cv2.INTER_LINEAR)
    stripes = .65 + .35 * np.sin(yy * 2.1 - t * 3)
    img[line:] += mirror * (stripes * (1 - yy / depth) * .6)[..., None]

    fade = smooth(0, .5, t) * (1 - smooth(LENGTH - 1.2, LENGTH, t))
    return (255 * fade * (1 - np.exp(-1.3 * img))).astype(np.uint8)


def export(path):
    show = Show()
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OW, OH))
    for i in range(int(LENGTH * FPS)):
        out.write(render(show, i / FPS))
    out.release()
    print("saved", path)


def play():
    show, t0, extra, name = Show(), time.time(), [], "Merry Christmas"

    def click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            colour = BAUBLES[np.random.randint(len(BAUBLES))]
            extra.append((time.time() - t0, x / SCALE, y / SCALE, 55, colour))

    cv2.namedWindow(name)
    cv2.setMouseCallback(name, click)
    while True:
        tick = time.time()
        if tick - t0 >= LENGTH:
            t0, extra[:] = tick, []
        cv2.imshow(name, render(show, tick - t0, extra))
        key = cv2.waitKey(max(1, int(1000 * (1 / FPS - (time.time() - tick))))) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            t0, extra[:] = time.time(), []
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", metavar="FILE.mp4", help="render a video instead of opening a window")
    args = ap.parse_args()
    export(args.save) if args.save else play()