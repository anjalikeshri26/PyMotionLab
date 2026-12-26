"""A galloping horse made of light: particle-system animation with glow and water reflection.

Install :  pip install numpy opencv-python
Run     :  python horse_particles.py        (+/- = speed, Space = pause, Q = quit)
Export  :  python horse_particles.py --save out.mp4
"""
import argparse
import time

import cv2
import numpy as np

W, H = 520, 370               # design size
SCALE = 1.5                   # output resolution (use 1.1 if playback is slow)
OW, OH = int(W * SCALE), int(H * SCALE)
FPS, WATER = 60, 292
PLAY_SPEED = 1.0              # <-- animation speed: 0.5 = half, 1.5 = faster
CYCLE = .80                   # seconds per stride at normal speed
LOOP_STRIDES = 5              # length of the pre-drawn loop (more = longer loading)
SPEED = 430                   # how fast the world rushes past

# ------------------------------------------------------------------ traced poses
# muzzle, poll, withers, croup, chest, belly, buttock, tail tip
BODY = """
68,135 108,88 200,125 300,118 150,165 225,195 340,150 415,130
68,135 108,90 205,125 298,112 155,170 225,198 338,145 425,128
68,138 110,92 208,125 295,113 152,170 225,195 332,148 405,160
68,135 108,90 200,122 298,118 152,165 225,195 335,140 420,148
75,135 112,90 205,122 305,118 155,165 225,192 342,142 430,145
72,140 108,90 215,120 305,115 155,165 230,190 345,145 420,150
72,140 100,85 225,120 305,118 158,162 230,188 348,148 435,135
72,140 100,85 220,118 305,115 155,165 225,190 348,150 440,148
72,138 100,85 215,118 310,118 155,170 225,190 355,150 440,148
72,140 100,85 215,120 320,122 148,165 230,190 365,150 445,125
70,142 100,85 225,122 310,120 150,170 230,192 362,155 450,140
72,140 102,85 225,122 312,115 155,170 230,192 360,152 435,120
70,140 103,88 215,130 305,122 158,170 225,195 352,155 450,135
68,142 103,90 205,128 300,112 155,170 225,195 340,145 440,140
68,142 110,95 195,130 300,122 158,175 225,200 340,160 425,138
"""
# each leg: upper joint, knee/hock, hoof      (front far, front near, hind far, hind near)
LEGS = """
195,200 188,240 230,234 | 200,200 235,245 270,285 | 285,185 305,210 262,246 | 325,180 345,198 316,254
185,195 165,234 202,250 | 195,195 225,244 270,256 | 280,190 290,236 236,260 | 320,185 330,210 283,258
165,190 143,224 173,258 | 195,195 210,240 226,262 | 268,185 262,226 214,274 | 300,190 305,230 250,250
145,195 138,218 152,258 | 190,200 188,240 232,232 | 270,180 262,220 208,266 | 295,180 290,218 236,240
140,190 128,215 122,270 | 185,195 178,230 215,226 | 280,185 270,222 220,245 | 305,180 300,235 262,290
150,190 115,225 90,276  | 170,200 175,232 200,233 | 280,180 265,238 215,270 | 320,175 335,240 315,290
145,185 110,220 72,250  | 140,190 148,215 162,240 | 290,175 285,230 232,274 | 335,175 365,225 355,272
150,190 120,242 80,258  | 125,185 130,215 138,236 | 300,180 320,234 290,280 | 340,180 375,230 395,280
170,195 140,240 112,282 | 140,190 108,220 112,262 | 320,185 368,238 352,282 | 345,180 395,225 440,265
185,195 188,235 178,277 | 140,188 108,215 70,250  | 335,180 385,220 398,278 | 350,175 405,205 452,234
205,200 225,240 228,278 | 155,185 118,225 68,250  | 340,180 395,230 436,282 | 355,175 405,210 452,232
225,200 250,240 262,278 | 165,195 130,240 98,280  | 345,180 398,222 432,238 | 350,170 400,213 436,230
220,205 245,240 292,268 | 175,190 168,240 150,286 | 335,190 372,228 390,252 | 340,185 378,208 430,226
215,215 230,244 280,232 | 190,195 198,238 200,290 | 312,195 355,210 340,258 | 320,185 368,210 404,242
210,210 214,258 258,238 | 195,200 215,240 230,290 | 305,195 340,220 318,270 | 315,190 355,216 364,266
"""


def load(text):
    rows = [r.replace("|", " ").split() for r in text.strip().splitlines()]
    p = np.array([[[float(v) for v in xy.split(",")] for xy in r] for r in rows])
    # gentle circular smoothing removes tracing jitter
    return .2 * np.roll(p, 1, 0) + .6 * p + .2 * np.roll(p, -1, 0)


POSE = np.concatenate((load(BODY), load(LEGS)), axis=1)
# keep bone lengths steady so the legs never stretch like rubber
BONES = [(a, a + 1, np.median(np.linalg.norm(POSE[:, a + 1] - POSE[:, a], axis=1)))
         for leg in range(4) for a in (8 + leg * 3, 9 + leg * 3)]


def pose(phase):
    """Smooth periodic (Catmull-Rom) interpolation between the 15 traced poses."""
    n = len(POSE)
    f = (phase % 1) * n
    i, t = int(f), f % 1
    p0, p1, p2, p3 = (POSE[(i + k) % n] for k in (-1, 0, 1, 2))
    p = .5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
              + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)
    for a, b, length in BONES:
        d = p[b] - p[a]
        k = .3 + .7 * length / (np.linalg.norm(d) + 1e-6)
        p[b] = p[a] + d * k
    p[:, 0] += 28                                       # centre on the canvas
    return p



V = lambda x, y: np.array([x, y], np.float64)


def rgb(r, g, b):
    return np.array([b, g, r], np.float32) / 255.0      # OpenCV uses BGR


WHITE, CREAM = rgb(255, 250, 235), rgb(255, 222, 150)
GOLD, AMBER, EMBER = rgb(245, 172, 62), rgb(214, 112, 32), rgb(160, 55, 22)
BLUE = rgb(110, 175, 255)


# ------------------------------------------------------------------ particle drawing
class Layer:
    """Collects points, then draws them additively in one pass."""

    def __init__(self):
        self.p, self.c = [], []

    def add(self, points, color):
        points = np.asarray(points, np.float32).reshape(-1, 2)
        self.p.append(points)
        self.c.append(np.broadcast_to(np.asarray(color, np.float32), (len(points), 3)))

    def image(self):
        img = np.zeros((OH, OW, 3), np.float32)
        if not self.p:
            return img
        xy, color = np.concatenate(self.p) * SCALE, np.concatenate(self.c)
        ok = (xy[:, 0] >= 0) & (xy[:, 0] < OW - 1) & (xy[:, 1] >= 0) & (xy[:, 1] < OH - 1)
        xy, color = xy[ok], color[ok]
        i = xy.astype(np.int64)
        fx, fy = (xy - i).T
        base = i[:, 1] * OW + i[:, 0]
        idx = np.concatenate((base, base + 1, base + OW, base + OW + 1))
        w = np.concatenate(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy))
        for c in range(3):
            img[..., c] = np.bincount(idx, np.tile(color[:, c], 4) * w, OW * OH).reshape(OH, OW)
        return img


def curve(points, t):
    """Smooth Catmull-Rom curve through `points`, evaluated at t in 0..1."""
    p = np.array(points)
    p = np.concatenate(([2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]))
    f = np.clip(t, 0, 1) * (len(points) - 1)
    i = np.minimum(f.astype(int), len(points) - 2)
    u = (f - i)[:, None]
    p0, p1, p2, p3 = p[i], p[i + 1], p[i + 2], p[i + 3]
    return .5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                 + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)


def bezier(p0, p1, p2, p3, t):
    t = t[..., None]
    u = 1 - t
    return u ** 3 * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t ** 3 * p3


def unit(v):
    return v / (np.linalg.norm(v) + 1e-6)


def fill(mask, points):
    cv2.fillPoly(mask, [np.round(points * SCALE * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)


# ------------------------------------------------------------------ the horse
# limb profiles: (position along the bone, half-width)
FRONT = [[(0, 17), (.3, 15), (.7, 11), (1, 8)],          # shoulder to elbow
         [(0, 11.5), (.25, 10.5), (.7, 6), (.9, 5), (1, 6.6)],   # forearm, knee
         [(0, 6.4), (.14, 3.9), (.82, 3.6), (1, 5.4)],   # cannon, fetlock
         [(0, 5.2), (.45, 3.5), (1, 4.6)]]               # pastern
HIND = [[(0, 27), (.35, 23), (.75, 16), (1, 13)],        # thigh
        [(0, 15), (.25, 13), (.65, 7.5), (.88, 5.6), (1, 7.6)],  # gaskin, hock
        [(0, 7.4), (.14, 4.5), (.82, 4.1), (1, 5.8)],    # cannon, fetlock
        [(0, 5.5), (.45, 3.7), (1, 4.8)]]                # pastern


class Horse:
    def __init__(self):
        rng = np.random.default_rng(21)

        def cloud(n):
            # u along the part, v across it, plus random brightness and phase
            return rng.random(n), rng.random(n), rng.uniform(.35, 1, n), rng.uniform(0, 6.28, n)

        self.body = cloud(13000)
        self.head = cloud(1300)
        self.limb = [[cloud(n) for n in (420, 520, 250, 90)] for _ in range(4)]
        self.hoof = cloud(130)
        self.edge = rng.random((2, 1500))
        self.mane = rng.random((190, 4))
        self.tail = rng.random((300, 4))
        self.hair_t = np.linspace(0, 1, 34)
        self.shed = rng.random((420, 4))

    # ---- legs
    def joints(self, p, leg):
        upper, knee, hoof = p[8 + leg * 3: 11 + leg * 3]
        front = leg < 2
        chest, rear, croup = p[4], p[6], p[3]
        root = V(chest[0] + 34, chest[1] - 13) if front else V(rear[0] - 37, croup[1] + 31)
        d = hoof - knee
        # the pastern always angles forward and down into the hoof
        fetlock = knee + d * .80 + V(-d[1], d[0]) / (np.linalg.norm(d) + 1e-6) * 2.5
        coronet = hoof - unit(hoof - fetlock) * 7
        return [root, upper, knee, fetlock, coronet], hoof

    def leg(self, sharp, glow, mask, p, leg, t, dim, torso=None):
        pts, hoof = self.joints(p, leg)
        profile = FRONT if leg < 2 else HIND
        for s in range(4):
            a, b = pts[s], pts[s + 1]
            d = unit(b - a)
            n = V(d[1], -d[0])
            if n[0] < 0:
                n = -n                                       # +n faces the horse's rear
            xs, ws = np.array(profile[s]).T

            def point(u, v, a=a, b=b, n=n, xs=xs, ws=ws, s=s):
                w = np.interp(u, xs, ws)
                back = 1.0
                if s == 1:                                   # point of hock / back of knee
                    back = 1 + (.55 if leg >= 2 else .2) * np.exp(-((u - .97) / .09) ** 2) * (v > 0)
                return a + (b - a) * u[:, None] + n * (v * w * back)[:, None]

            u, v, bright, ph = self.limb[leg][s]
            v = v * 2 - 1
            twinkle = .75 + .25 * np.sin(t * 7 + ph)
            color = [GOLD, GOLD, AMBER, CREAM][s]
            if s == 2:
                color = EMBER * .5 + AMBER * .5
            light = (.3 + .7 * np.abs(v) ** 2) * bright * twinkle * dim
            sharp.add(point(u, v), color * (light * 1.3)[:, None])
            k = np.linspace(0, 1, 110)
            for side, col in ((-1, CREAM), (1, BLUE * .5 + CREAM * .5)):
                edge = point(k, np.full(110, side))
                if torso is not None:                        # no leg outlines across the body
                    q = np.clip((edge * SCALE).astype(int), 0, (OW - 1, OH - 1))
                    edge = edge[torso[q[:, 1], q[:, 0]] == 0]
                sharp.add(edge, col * .7 * dim)
            if s == 2:                                       # tendon / muscle line
                sharp.add(point(k, np.full(110, .3)), CREAM * .3 * dim)
            quad = np.concatenate((point(k[::11], np.full(10, -1)), point(k[::-11], np.full(10, 1))))
            fill(mask, quad)
        for j, r in ((2, 4.5), (3, 3.6)):                    # knee and fetlock joints
            ang = np.linspace(0, 6.28, 40)
            sharp.add(pts[j] + r * np.stack((np.cos(ang), np.sin(ang)), 1), CREAM * .3 * dim)
        # hoof: a flared wedge
        coronet = pts[4]
        d = unit(hoof - coronet)
        n = V(-d[1], d[0])
        shape = np.array([coronet + n * 4.6, hoof + n * 7.5, hoof - n * 7, coronet - n * 4.6])
        u, v = self.hoof[0][:, None], self.hoof[1][:, None]
        left = shape[0] + (shape[1] - shape[0]) * u
        right = shape[3] + (shape[2] - shape[3]) * u
        sharp.add(left + (right - left) * v, CREAM * .55 * dim)
        for i in range(4):
            k = np.linspace(0, 1, 45)[:, None]
            glow.add(shape[i] + (shape[(i + 1) % 4] - shape[i]) * k, WHITE * .3 * dim)
        fill(mask, shape)

    # ---- body and head
    def lines(self, p):
        muzzle, poll, withers, croup, chest, belly, rear = p[:7]
        d = muzzle - poll
        L = np.linalg.norm(d)
        d = d / L
        f = V(-d[1], d[0])
        head = lambda u, v: poll + d * u * L + f * v * L
        crest = withers - poll
        up = unit(V(crest[1], -crest[0]))
        back = (withers + croup) / 2
        # matching control points: the top line and the under line of the horse
        top = [head(.02, .08), poll + crest * .33 + up * 18, poll + crest * .68 + up * 16,
               withers + V(2, -2), back + V(2, 8), croup + V(-4, 0), V(rear[0] - 14, croup[1] + 8),
               rear + V(1, -6)]
        low = [head(.1, -.4), head(.1, -.4) * .45 + chest * .55 + V(7, -7), chest + V(-1, 0),
               chest + V(16, 22), V(chest[0] + 50, belly[1] + 3), belly + V(12, 0),
               V(croup[0] - 16, belly[1] - 17), V(rear[0] - 13, rear[1] + 29)]
        upper_head = [head(-.02, .1), head(.24, .2), head(.55, .12), head(.86, .15), head(1.04, .04)]
        lower_head = [head(.05, -.3), head(.28, -.38), head(.55, -.18), head(.82, -.11), head(.96, -.13)]
        return top, low, upper_head, lower_head, head

    def torso(self, sharp, glow, mask, p, t):
        top, low, uh, lh, head = self.lines(p)
        rear = p[6]
        k = np.linspace(0, 1, 90)
        topline, lowline = curve(top, k), curve(low, k)
        rump = bezier(topline[-1], rear + V(8, 8), rear + V(2, 24), lowline[-1], k)
        chest_end = bezier(topline[0], topline[0] * .7 + lowline[0] * .3, topline[0] * .3 + lowline[0] * .7,
                           lowline[0], k)
        outline = np.concatenate((topline, rump, lowline[::-1], chest_end[::-1]))
        fill(mask, outline)

        u, v, bright, ph = self.body
        a, b = curve(top, u), curve(low, u)
        xy = a + (b - a) * v[:, None]
        xy[:, 0] += np.maximum(0, (u - .86) / .14) * np.sin(np.pi * v) * 10      # round rump
        # light: rim at top and bottom, muscles bulging in shoulder, ribs and hindquarter
        chest, croup, belly = p[4], p[3], p[5]
        muscle = 0
        for c, rx, ry, amp in (((chest[0] + 34, chest[1] - 8), 22, 30, .8),
                               ((rear[0] - 33, croup[1] + 27), 31, 28, .9),
                               ((belly[0] + 15, belly[1] - 30), 44, 23, .45),
                               (tuple(p[1] * .4 + chest * .6 + V(22, -22)), 13, 34, .45)):
            q = ((xy[:, 0] - c[0]) / rx) ** 2 + ((xy[:, 1] - c[1]) / ry) ** 2
            muscle = muscle + amp * np.exp(-q * 1.4)
        twinkle = .72 + .28 * np.sin(t * 6 + ph)
        light = (.2 + .55 * (1 - v) ** 3 + .2 * v ** 8 + muscle * .75) * bright * twinkle
        warm = np.clip(1 - v * 1.1 + muscle * .5, 0, 1)[:, None]
        sharp.add(xy, (EMBER + (GOLD - EMBER) * warm) * (light * 1.3)[:, None])
        hot = (muscle > .55) & (bright > .82)
        glow.add(xy[hot], CREAM * (twinkle[hot] * .3)[:, None])

        # outline, drawn as a stream of bright sparks
        jitter = (self.edge.T - .5)
        e = self.edge[0]
        sharp.add(curve(top, e) + jitter * 1.3, CREAM * .5)
        sharp.add(curve(low, e) + jitter * 1.3, (BLUE * .4 + CREAM * .6) * .42)
        glow.add(topline, WHITE * .22)
        sharp.add(rump, CREAM * .8)

        # anatomy: shoulder blade, haunch, stifle, jugular groove
        def arc(points, strength):
            sharp.add(curve(points, np.linspace(0, 1, 170)), CREAM * strength)

        w, croup = p[2], p[3]
        arc([w + V(8, 4), V(chest[0] + 30, chest[1] - 24), V(chest[0] + 18, chest[1] + 2),
             V(chest[0] + 37, chest[1] + 17), V(chest[0] + 55, chest[1] + 4)], .42)
        arc([croup + V(-6, 6), V(rear[0] - 52, croup[1] + 26), V(rear[0] - 47, rear[1] + 16),
             V(rear[0] - 27, rear[1] + 27)], .42)
        arc([croup + V(12, 8), V(rear[0] - 10, rear[1] - 5), V(rear[0] - 15, rear[1] + 22)], .3)
        arc([head(.1, -.3), p[1] * .5 + chest * .5 + V(22, -9), chest + V(20, -10)], .28)

    def face(self, sharp, glow, mask, p, t):
        _, _, uh, lh, head = self.lines(p)
        k = np.linspace(0, 1, 70)
        outline = np.concatenate((curve(uh, k), curve(lh, k)[::-1]))
        fill(mask, outline)
        u, v, bright, ph = self.head
        a, b = curve(uh, u), curve(lh, u)
        twinkle = .72 + .28 * np.sin(t * 6 + ph)
        light = (.28 + .65 * (1 - v) ** 3 + .2 * v ** 6) * bright * twinkle
        sharp.add(a + (b - a) * v[:, None], GOLD * (light * 1.1)[:, None])
        sharp.add(np.concatenate((curve(uh, np.linspace(0, 1, 200)), curve(lh, np.linspace(0, 1, 200)))),
                  CREAM * .62)
        glow.add(curve(uh, k), WHITE * .25)
        sharp.add(curve([uh[-1], head(1.06, -.07), lh[-1]], np.linspace(0, 1, 40)), CREAM * .7)
        sharp.add(curve([head(.02, -.14), head(.22, -.36), head(.4, -.24), head(.44, -.04)],
                        np.linspace(0, 1, 90)), CREAM * .42)            # jaw bone
        sharp.add(curve([head(.4, .06), head(.66, .01), head(.84, .03)], np.linspace(0, 1, 60)), CREAM * .32)
        ang = np.linspace(0, 6.28, 45)
        ring = np.stack((np.cos(ang), np.sin(ang)), 1)
        eye = head(.29, .045)
        glow.add(eye + ring * 3, CREAM * .5)
        glow.add(eye + self.edge[:, :14].T * 1.6 - .8, WHITE * .7)
        sharp.add(head(.9, .045) + ring * V(2.6, 2.0), WHITE * .6)      # nostril
        sharp.add(curve([head(1.0, -.05), head(.9, -.07), head(.82, -.05)], np.linspace(0, 1, 30)), CREAM * .6)
        # ears
        for off, dim in ((V(9, 1), .45), (V(0, 0), 1.0)):
            base = head(.03, .08) + off
            tip = base + V(-4, -20) + V(0, 1.2 * np.sin(t * 5 + off[0]))
            for side in (V(-6, -1), V(6, 2)):
                sharp.add(curve([base + side, base + side * .8 + V(-2, -11), tip], np.linspace(0, 1, 50)),
                          CREAM * .75 * dim)
            f = self.edge[:, :120].T
            sharp.add(base + (tip - base) * f[:, :1] + V(8, 2) * (f[:, 1:] - .5) * (1 - f[:, :1]),
                      GOLD * .6 * dim)

    # ---- hair
    def hair(self, sharp, glow, p, phase, t):
        muzzle, poll, withers, croup, rear, tip = p[0], p[1], p[2], p[3], p[6], p[7]
        k = self.hair_t
        fade = ((1 - k) ** .7)[None, :, None]
        crest = withers - poll
        up = unit(V(crest[1], -crest[0]))

        def strands(root, c1, c2, end, strength):
            pts = bezier(root[:, None], c1[:, None], c2[:, None], end[:, None], k[None, :])
            near = WHITE * .6 + CREAM * .4
            color = near + (AMBER - near) * np.sqrt(k)[None, :, None]
            color = np.broadcast_to(color, pts.shape[:2] + (3,)) * fade * strength[:, None, None] * np.minimum(1, .35 + k * 3)[None, :, None]
            sharp.add(pts, color.reshape(-1, 3))
            sharp.add((pts[:, :-1] + pts[:, 1:]) / 2, color[:, :-1].reshape(-1, 3))
            glow.add(pts[::7, -1], CREAM * .35)

        a, b, c, e = self.mane.T
        root = poll + crest * (a * .95)[:, None] + up * (16 * np.sin(np.pi * np.minimum(a * 1.15, 1)) - 4 + b * 5)[:, None]
        length = 24 + 44 * c * (1 - .45 * np.abs(a - .4))
        wave = np.sin(2 * np.pi * (phase * 2 - a * 1.3) + e * 1.5)
        end = root + np.stack((length, -9 + 18 * b + 10 * wave), 1)
        c1 = root + np.stack((length * .3, -12 - 6 * c), 1)
        c2 = end - np.stack((length * .35, 7 - 6 * wave), 1)
        strands(root, c1, c2, end, .25 + .4 * e)

        a, b, c, e = self.tail.T
        dock = V(rear[0] - 9, croup[1] + 12)
        along = tip - dock
        wave = np.sin(2 * np.pi * (phase - c * .25) + e)
        root = dock + np.stack((b * 5 - 2, c * 9 - 4), 1)
        end = dock + along * (.7 + .65 * a)[:, None] + np.stack((8 * e, (b - .5) * 50 + 12 * wave), 1)
        c1 = dock + along * .3 + np.stack((0 * a, -22 + 15 * c + 5 * wave), 1)
        c2 = dock + along * .65 + np.stack((0 * a, (b - .5) * 30 - 13 * wave), 1)
        strands(root, c1, c2, end, .2 + .35 * e)

        # sparks shed from the mane and tail, drifting back with the wind
        a, b, c, d = self.shed.T
        age = (t * (.7 + c * .6) + a) % 1
        src = np.where((d < .55)[:, None], dock + along * .95, poll + crest * .7 + V(30, -8))
        xy = src + np.stack((age * (90 + 150 * b), (b - .5) * 60 * age + 14 * np.sin(age * 9 + d * 20)), 1)
        sharp.add(xy, CREAM * (((1 - age) ** 2) * .8)[:, None])

    def draw(self, phase, t):
        p = pose(phase)
        layers = []
        for near in (False, True):
            sharp, glow = Layer(), Layer()
            mask = np.zeros((OH, OW), np.uint8)
            if near:
                self.torso(sharp, glow, mask, p, t)
                torso = cv2.erode(mask, np.ones((5, 5), np.uint8))
                self.face(sharp, glow, mask, p, t)
                self.leg(sharp, glow, mask, p, 1, t, 1.0, torso)
                self.leg(sharp, glow, mask, p, 3, t, 1.0, torso)
                self.hair(sharp, glow, p, phase, t)
            else:
                self.leg(sharp, glow, mask, p, 0, t, .48)
                self.leg(sharp, glow, mask, p, 2, t, .48)
            layers.append((sharp.image(), glow.image(), mask))
        (s0, g0, _), (s1, g1, mask) = layers
        hide = 1 - mask.astype(np.float32)[..., None] / 255 * .92       # near side covers far legs
        return s0 * hide + s1, g0 * hide + g1, mask, p


# ------------------------------------------------------------------ scene
class Scene:
    def __init__(self):
        self.horse = Horse()
        rng = self.rng = np.random.default_rng(3)
        y = np.linspace(0, H, OH)
        stops = [0, 170, WATER - 4, WATER + 6, H]
        cols = [rgb(2, 3, 10), rgb(7, 12, 30), rgb(22, 32, 60), rgb(8, 13, 28), rgb(2, 3, 8)]
        sky = np.stack([np.interp(y, stops, [c[i] for c in cols]) for i in range(3)], 1)
        sky = np.repeat(sky[:, None], OW, 1).astype(np.float32)
        dots = Layer()
        stars = rng.uniform((0, 0), (W, 250), (230, 2))
        dots.add(stars, rgb(180, 200, 240) * (rng.random((230, 1)) ** 2 * .9))
        r = 24 * np.sqrt(rng.random(2600))                       # particle moon
        a = rng.uniform(0, 6.28, 2600)
        dots.add(V(452, 55) + np.stack((r * np.cos(a), r * np.sin(a)), 1), rgb(215, 225, 255) * .34)
        moon = dots.image()
        small = cv2.resize(moon, (OW // 4, OH // 4), interpolation=cv2.INTER_AREA)
        self.sky = sky + moon + cv2.resize(cv2.GaussianBlur(small, (0, 0), 3 * SCALE), (OW, OH)) * 1.2
        self.far = rng.random((1400, 2))
        self.drops = rng.random((360, 4))
        self.spray = rng.random((4, 130, 4))
        phases = np.linspace(0, 1, 300, endpoint=False)
        hoofs = np.array([[pose(ph)[10 + leg * 3] for leg in range(4)] for ph in phases])
        down = hoofs[..., 1] > 276
        self.strikes = [(phases[i], hoofs[i, leg, 0]) for leg in range(4) for i in range(300)
                        if down[i, leg] and not down[i - 1, leg]]

    def world(self, sharp, glow, t, phase, cycle):
        u, v = self.far.T                                        # dotted hills, two depths
        for base, amp, speed, color, sel in ((WATER - 8, 58, 8, BLUE * .3, slice(0, 700)),
                                             (WATER - 4, 28, 28, BLUE * .42, slice(700, None))):
            x = u[sel] * W
            q = x + t * speed
            ridge = base - amp * (.6 * np.abs(np.sin(q * .011 + amp)) + .4 * np.abs(np.sin(q * .027)))
            sharp.add(np.stack((x, ridge), 1), color)
            sharp.add(np.stack((x, ridge + v[sel] ** 2 * (WATER - ridge)), 1), color * .35)
        a, b, c, d = self.drops.T                                # ground lights rushing past
        y = WATER + 2 + b * b * (H - WATER)
        speed = SPEED * (.5 + (y - WATER) / 45)
        x = (a * (W + 100) + t * speed) % (W + 100) - 50
        for k in range(6):
            sharp.add(np.stack((x + k * speed * .004 * c, y), 1),
                      (BLUE * .5 + CREAM * .2) * ((.25 + .5 * d) * (1 - k / 6))[:, None])
        for (strike, hx), seed in zip(self.strikes, self.spray):  # splash of sparks on each hoofbeat
            age = ((phase - strike) % 1) * cycle
            life = max(0, 1 - age / (cycle * .75))
            if life <= 0:
                continue
            a, b, c, d = seed.T
            x = hx + 2 + age * (-40 + 360 * a)
            y = 292 - age * (40 + 220 * b) + age * age * (250 + 200 * c)
            keep = y < WATER + 2
            color = CREAM * (life ** 1.5) * 1.1
            glow.add(np.stack((x, y), 1)[keep], color * .6)
            sharp.add(np.stack((x - 2.5, y + 1.2), 1)[keep], color * .6)
            if age < .3:                                          # spreading ripple
                ang = np.linspace(0, 6.28, 130)
                radius = 6 + age * 120
                sharp.add(np.stack((hx + age * 200 + radius * np.cos(ang), WATER + 3 + radius * .13 * np.sin(ang)), 1),
                          BLUE * (1 - age / .3) * .8)

    def frame(self, t, phase, cycle=CYCLE):
        sharp, glow = Layer(), Layer()
        self.world(sharp, glow, t, phase, cycle)
        hs, hg, mask, _ = self.horse.draw(phase, t)
        ws, wg = sharp.image(), glow.image()
        cover = 1 - mask.astype(np.float32)[..., None] / 255 * .9
        sharp_img, glow_img = hs + ws * cover, hg + wg * cover

        blur = lambda img, s: cv2.GaussianBlur(img, (0, 0), s * SCALE)
        light = sharp_img * .95 + blur(sharp_img, .7) * 1.3 + glow_img * .9 + blur(glow_img, 1.6) * 2.2
        small = cv2.resize(light, (OW // 4, OH // 4), interpolation=cv2.INTER_AREA)
        halo = cv2.resize(blur(small, 3.0), (OW, OH))
        img = self.sky + light + halo * .55

        # rippling reflection
        line = int(WATER * SCALE)
        depth = OH - line
        yy, xx = np.mgrid[0:depth, 0:OW].astype(np.float32)
        mirror = cv2.remap(light, xx + np.sin(yy * .8 + t * 8) * (1 + yy * .07) * SCALE,
                           line - 1 - yy / .46, cv2.INTER_LINEAR)
        stripes = .6 + .4 * np.sin(yy * 1.9 - t * 6)
        img[line:] += mirror * (stripes * (1 - yy / depth) * .9)[..., None]
        return (255 * (1 - np.exp(-1.35 * img))).astype(np.uint8)


def export(path, seconds):
    scene = Scene()
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OW, OH))
    for i in range(int(seconds * FPS)):
        t = i / FPS * PLAY_SPEED
        out.write(scene.frame(t, t / CYCLE))
    out.release()
    print("saved", path)


def prerender(scene):
    """Draw a seamless loop in advance, so playback never waits for the drawing."""
    stride = int(round(CYCLE * FPS))                    # frames in one stride
    count, blend = stride * LOOP_STRIDES, FPS // 2
    duration = count / FPS
    frames = []
    for i in range(count):
        t, phase = i / FPS, i / stride
        img = scene.frame(t, phase)
        k = (i - (count - blend)) / blend
        if k > 0:                                       # cross-fade the scenery into the start
            img = cv2.addWeighted(img, 1 - k, scene.frame(t - duration, phase), k, 0)
        frames.append(img)
        if i % 20 == 0:
            print(f"\rPreparing frames: {100 * i // count}%", end="", flush=True)
    print("\rPreparing frames: done")
    return frames


def play():
    frames, name = prerender(Scene()), "Horse of light"
    speed, position, paused = PLAY_SPEED, 0.0, False
    cv2.namedWindow(name)
    last = time.perf_counter()
    due = last
    while True:
        now = time.perf_counter()
        if not paused:
            position += min(now - last, .1) * FPS * speed
        last = now
        cv2.imshow(name, frames[int(position) % len(frames)])
        due = max(due + 1 / FPS, now)
        key = cv2.waitKey(max(1, int(1000 * (due - time.perf_counter())))) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            paused = not paused
        if key in (ord("+"), ord("=")):
            speed = min(3.0, speed * 1.15)
        if key == ord("-"):
            speed = max(.25, speed / 1.15)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", metavar="FILE.mp4", help="render a video instead of opening a window")
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--speed", type=float, default=PLAY_SPEED, help="0.5 = half speed, 1.5 = faster")
    args = ap.parse_args()
    PLAY_SPEED = args.speed
    export(args.save, args.seconds) if args.save else play()