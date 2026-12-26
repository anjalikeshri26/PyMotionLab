"""Peacock light show: NumPy particle renderer with a clearcoat-flake shader. No Blender.
   pip install numpy opencv-python
   python peacock.py    -> plays in a window, saves no file"""
import sys, time, numpy as np, cv2
from multiprocessing import Pool

W, H, FPS, DUR = 1280, 720, 30, 12.0
rng = np.random.default_rng(7)
U = lambda n, a=0., b=1.: rng.uniform(a, b, n)
def norm(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
def smooth(a, b, t):
    x = np.clip((t - a) / (b - a), 0, 1); return x * x * (3 - 2 * x)
def keys(t, k):  # eased keyframes [(time, value...)]
    k = np.array(k, float); i = np.clip(np.searchsorted(k[:, 0], t) - 1, 0, len(k) - 2)
    s = smooth(k[i, 0], k[i + 1, 0], t); return k[i, 1:] * (1 - s) + k[i + 1, 1:] * s

def pal(x, stops):
    s = np.array(stops, float)
    return np.stack([np.interp(x, s[:, 0], s[:, c]) for c in (1, 2, 3)], -1)

# ---------- static particle sets ----------
def sphere(n):
    return norm(rng.normal(size=(n, 3)))
def scales(p, k):  # scalloped plumage pattern
    a = np.arctan2(p[:, 0], p[:, 1]) * k / 2; b = p[:, 2] * k
    row = np.floor(b); return .45 + .75 * np.abs(np.sin(a + row * 1.57)) * (1 - .5 * (b - row))

def plumage(nf, npf, length, width):
    """overlapping leaf-shaped feathers laid on a unit sphere, tips pointing to the tail"""
    c = sphere(nf)[:, None]
    back = np.array([0, -.25, -1.]); tu = norm(back - c * (c @ back)[..., None]); tv = np.cross(c, tu)
    u = U(nf * npf).reshape(nf, npf, 1)
    edge = rng.choice([-1., 1.], (nf, npf, 1)); inside = U(nf * npf).reshape(nf, npf, 1) > .55
    v = edge * np.where(inside, U(nf * npf).reshape(nf, npf, 1), 1) * np.sin(np.pi * u ** .8 * .97) ** .7
    p = norm(c + tu * u * length + tv * v * width) * (1 + .055 * u)
    tone = np.where(inside, .22 + .2 * u, .30 + 1.4 * u) * U(nf, .7, 1.25)[:, None, None]
    tone = np.where(np.abs(v) < .05, 1.3, tone)
    return p.reshape(-1, 3), tone.reshape(-1, 1), np.repeat(c[:, 0], npf, 0)

def taper(p):  # full breast, narrow rump
    k = np.interp(p[:, 2], [-1.1, -.4, .3, 1.1], [.45, .90, 1.06, .92]); q = p.copy(); q[:, :2] *= k[:, None]; return q

BODY, tone, c = plumage(420, 120, .42, .14)
body_col = pal(c[:, 2], [(-1, .03, .20, .12), (-.2, .02, .30, .38), (.3, .02, .16, .75), (1, .02, .10, .90)]) * tone
BODY = taper(BODY)
WING, tone, c = plumage(90, 140, .75, .16)
wing_col = pal(c[:, 2], [(-1, .25, .09, .03), (-.3, .50, .22, .07), (.2, .55, .42, .22), (1, .04, .22, .35)]) * tone
WING = taper(WING); WING[:, 1] += .25 * np.minimum(WING[:, 2], 0) ** 2
NS, NA = U(24000), U(24000, 0, 2 * np.pi)
neck_col = pal(NS, [(0, .02, .10, .80), (.6, .0, .22, 1.0), (1, .0, .45, .75)]) * (.55 + .6 * np.abs(np.sin(NS * 55 + np.sin(NA * 9) * 2)))[:, None]
HEAD = sphere(6000)
head_col = np.tile([.02, .22, .70], (6000, 1))
for s in (-1, 1):  # white face patches above and below each eye
    for y, r, z in ((.38, .22, .28), (-.22, .30, .12)):
        m = np.linalg.norm(HEAD - norm(np.array([s * .85, y, z])), axis=1) < r; head_col[m] = [.55, .62, .70]

# train feathers
NF, NP = 170, 1500
rank = U(NF)                                   # 0 short/front .. 1 long/back
ang = np.linspace(-1, 1, NF)[rng.permutation(NF)] * np.radians(112)
rank[:44] = U(44, .86, 1.0); ang[:44] = np.linspace(-1, 1, 44) * np.radians(112)
flen = 1.25 + 2.35 * rank
n1, n2, n3 = 190, 660, NP - 850                # shaft, barbs, eyespot
fu, fv = np.zeros((NF, NP)), np.zeros((NF, NP)); fc = np.zeros((NF, NP, 3))
for i in range(NF):
    s = U(n1) ** .8
    b = U(n2, .12, 1.0); j = np.floor(b * 55) / 55; side = rng.choice([-1, 1], n2); d = U(n2) ** .8
    bu = j + d * .085; bv = side * d * (.030 + .075 * np.sin(np.pi * j) ** .7)
    r = np.sqrt(U(n3)); a = U(n3, 0, 2 * np.pi)
    eu = .925 + r * np.cos(a) * .095; ev = r * np.sin(a) * .082 * (1 + .25 * np.cos(a))
    fu[i] = np.r_[s * .93, bu, eu]; fv[i] = np.r_[rng.normal(0, .0025, n1), bv, ev] * (3.0 / flen[i]) ** .5
    rr = np.hypot((eu - .925) / .095, ev / .082); rr = np.where((rr < .34) & (np.cos(a) < -.75), .9, rr)
    eye = pal(rr, [(0, .02, .0, .35), (.33, .03, .05, .60), (.37, .0, .95, .95), (.55, .0, .45, .75),
                   (.60, .90, .28, .02), (.76, 1.0, .55, .03), (.80, .05, .30, .10), (1, .25, .85, .20)])
    eye *= np.where((rr > .56) & (rr < .80), 1.6, 1.0)[:, None]
    barb = pal(d, [(0, .08, .30, .08), (.5, .03, .50, .22), (1, .35, .55, .06)]) * U(n2, .25, .65)[:, None]
    fc[i] = np.r_[np.tile([.55, .42, .14], (n1, 1)), barb, eye]
fphase = U(NF, 0, 6.28)

CREST = [(x, U(1, -.05, .05)[0]) for x in np.linspace(-.6, .6, 11)]
STARS = np.c_[U(2500, -7, 7), U(2500, -2, 5.5), U(2500, -6, 2)]
FLOOR = np.array([[r * np.cos(a), -1.62, r * np.sin(a)] for r in np.arange(.6, 4.6, .55)
                  for a in np.linspace(0, 6.283, int(90 * r), endpoint=False)])
# per-particle flake normals (fixed, so sparkles stay attached to the surface)
FLAKE = rng.normal(size=(NF * NP + 200000, 3)).astype(np.float32)

def ellipsoid(p, c, r, R=np.eye(3)):
    return (p * r) @ R.T + c, norm(p / r) @ R.T
def rot(yaw=0., pitch=0., roll=0.):
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    return (np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
            @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]))
def line(a, b, n, w, seed=0):
    g = np.random.default_rng(seed); s = g.random((n, 1))
    return np.asarray(a) * (1 - s) + np.asarray(b) * s + g.normal(0, w, (n, 3))

# ---------- animation ----------
def pose(t):
    spread = float(keys(t, [(0, 0), (3.0, 0), (4.0, .25), (4.6, .2), (6.6, 1.04), (7.1, 1), (12, 1)])[0])
    shake = float(smooth(6.4, 7.0, t) * (1 - smooth(9.4, 10.0, t)) + .6 * smooth(3.0, 3.4, t) * (1 - smooth(4.0, 4.4, t)))
    wob = shake * np.sin(t * 2 * np.pi * 7.3)
    sway = .05 * np.sin(t * 1.7) + .22 * np.sin((t - 8) * 1.6) * smooth(7.5, 8.5, t) * (1 - smooth(10.8, 11.6, t))
    origin = np.array([.035 * wob, .012 * np.sin(t * 3.1) + .02 * abs(wob), 0])
    R = rot(sway + .025 * wob, .03 * np.sin(t * 1.3), .045 * wob)
    # head: x,y,z targets with quick darts and holds, like a real bird
    hp = keys(t, [(0, 0, 1.12, .78), (.7, 0, 1.12, .78), (.88, .18, 1.16, .74), (1.5, .18, 1.16, .74),
        (1.68, -.20, 1.10, .80), (2.0, -.20, 1.10, .80), (2.45, 0, -.55, 1.30), (2.65, 0, -.38, 1.28), (2.82, 0, -.60, 1.32),
        (3.4, 0, 1.25, .68), (5.0, 0, 1.25, .68), (5.18, -.16, 1.30, .66), (6.0, -.16, 1.30, .66), (6.2, .10, 1.36, .62),
        (7.4, .10, 1.36, .62), (7.58, -.22, 1.30, .66), (8.5, -.22, 1.30, .66), (8.68, .24, 1.28, .68), (9.6, .24, 1.28, .68),
        (10.3, 0, .55, 1.15), (11.0, 0, 1.34, .66), (12, 0, 1.34, .66)])
    hp = hp + [0, .025 * np.sin(t * 9) * (1 - spread) + .012 * wob, .05 * np.sin(t * 4.5) * (1 - smooth(2, 3, t))]
    look = keys(t, [(0, 0, 0), (.7, 0, 0), (.82, .7, .2), (1.5, .7, .2), (1.62, -.8, -.15), (2.1, 0, 0), (2.45, 0, .9),
        (2.9, 0, .9), (3.3, 0, 0), (5.0, 0, 0), (5.12, -.6, .25), (6.0, -.6, .25), (6.12, .4, -.1), (7.4, .4, -.1),
        (7.52, -.75, 0), (8.5, -.75, 0), (8.62, .75, 0), (9.6, .75, 0), (9.9, 0, .5), (10.9, 0, -.1), (12, 0, 0)])
    return spread, shake, sway, origin, R, hp, rot(look[0], look[1], .1 * np.sin(t * 2.3))

def bird(t):
    spread, shake, sway, O, R, hp, HR = pose(t)
    # train: interpolate folded (trailing back) -> fanned (upright), inner feathers lead
    s = np.clip(spread * (1.15 - .15 * rank), 0, 1.04)[:, None]
    sa, ca = np.sin(ang), np.cos(ang)
    opened = np.c_[sa, ca, -.16 - .05 * rank]
    closed = np.c_[.13 * sa, -.27 + .06 * ca, -np.ones(NF)]
    d = norm(closed * (1 - s) + opened * s)
    buzz = shake * .028 * np.sin(t * 2 * np.pi * 9.5 + fphase)
    d = norm(d + buzz[:, None] * np.c_[ca, -sa, .6 * np.ones(NF)])
    side = norm(np.cross(d, [0, 0, 1.]) + np.cross([1., 0, 0], d) * (1 - s))
    face = norm(np.cross(side, d))
    base = np.c_[.16 * sa, -.02 + .12 * ca, -.55 - .25 * rank]
    L = (flen * (.82 + .18 * s[:, 0]))[:, None]
    u, v = fu[..., None], fv[..., None] * (.45 + .55 * s[:, None, :]) * L[:, None]
    wave = .035 * np.sin(5 * fu - t * 4 + fphase[:, None]) * fu * (.3 + shake)
    droop = (.55 * (1 - s) + .07)[:, None, :] * u ** 2
    P = base[:, None] + d[:, None] * u * L[:, None] + side[:, None] * v + face[:, None] * (wave[..., None] + .25 * np.abs(v))
    P[..., 1] -= droop[..., 0]; P[..., 1] = np.maximum(P[..., 1], -1.58 + .04 * fu)
    N = norm(face[:, None] + side[:, None] * np.sign(v) * .45 + d[:, None] * (u - .5) * .5)
    gain = (.22 + .40 * s[:, 0])[:, None, None] * (.8 + .4 * rank)[:, None, None]
    train = (P.reshape(-1, 3) @ R.T + O, np.broadcast_to(N, P.shape).reshape(-1, 3) @ R.T, (fc * gain).reshape(-1, 3))

    parts = []
    def add(p, n, c): parts.append((p, n, np.broadcast_to(c, p.shape)))
    W_ = lambda p: p @ R.T + O
    br = 1 + .018 * np.sin(t * 3.1)
    p, n = ellipsoid(BODY, [0, -.08, -.08], [.46 * br, .50 * br, .80], rot(0, -.30))
    add(W_(p), n @ R.T, body_col * .95)
    for sx in (-1, 1):
        flap = sx * (.06 * shake * np.sin(t * 2 * np.pi * 7.3) + .12 * spread)
        p, n = ellipsoid(WING, [sx * (.41 + .07 * spread), -.08 - .1 * spread, -.24], [.11, .33, .70], rot(sx * .08, -.34, flap))
        add(W_(p), n @ R.T, wing_col * .8)
    # neck: bezier from chest to head
    c0, c3 = np.array([0, .10, .50]), hp - [0, .08, .06]
    low = smooth(1.0, 0.0, hp[1])
    c1 = c0 + [0, .55 - .45 * low, .42 + .25 * low]; c2 = c3 + [0, -.42 + .75 * low, -.30]
    q = NS[:, None]
    C = (1-q)**3*c0 + 3*(1-q)**2*q*c1 + 3*(1-q)*q*q*c2 + q**3*c3
    T = norm((1-q)**2*(c1-c0) + 2*(1-q)*q*(c2-c1) + q*q*(c3-c2))
    a1 = norm(np.cross(T, [1., 0, 0])); a2 = np.cross(T, a1)
    nn = a1 * np.cos(NA)[:, None] + a2 * np.sin(NA)[:, None]
    rad = np.interp(NS, [0, .25, .6, 1], [.31, .17, .105, .11])[:, None]
    add(W_(C + nn * rad), nn @ R.T, neck_col * .85)
    # head, beak, eyes, crest
    H_ = lambda p: W_(p @ HR.T + hp)
    p, n = ellipsoid(HEAD, [0, 0, 0], [.13, .135, .18]); add(H_(p), n @ HR.T @ R.T, head_col * .7)
    g = np.random.default_rng(1); k = g.random(2200); a = g.random(2200) * 6.283
    beak = np.c_[(1-k) * .058 * np.cos(a), (1-k) * .050 * np.sin(a) - .02 - .045 * k * k, .15 + .19 * k]
    add(H_(beak), norm(np.c_[np.cos(a), np.sin(a), .4 + 0 * a]) @ HR.T @ R.T, [.85, .70, .45])
    blink = 0 if (t % 2.7) < .1 else 1
    for sx in (-1, 1):
        e = g.normal(0, 1, (260, 3)) * [.007, .013 * blink + .002, .013] + [sx * .132, .022, .07]
        add(H_(e), np.tile([sx, 0, .3], (260, 1)) @ HR.T @ R.T, [1.1, .65, .15])
    jit = .02 * np.sin(t * 11) * (.3 + shake)
    for i, (x, z) in enumerate(CREST):
        tip = np.array([x * .23 + jit * np.sin(i), .36 - .10 * x * x, -.02 + z])
        add(H_(line([x * .06, .12, 0], tip, 70, .002, i)), np.tile([0, 0, 1.], (70, 1)), [.15, .5, .45])
        add(H_(line(tip, tip, 110, .014, i + 30)), sphere_n, [.05, .65, 1.2])
    # legs with alternating steps while walking
    walk = 1 - smooth(1.9, 2.4, t)
    for j, sx in enumerate((-1, 1)):
        ph = t * 4.5 + j * np.pi
        foot = np.array([sx * .24, -1.60 + .16 * max(0, np.sin(ph)) * walk, .12 + .18 * np.cos(ph) * walk])
        hip = W_(np.array([sx * .19, -.45, -.05])); knee = (hip + foot) / 2 + [0, 0, -.17]
        legs = [(hip, knee, .030), (knee, foot, .016)] + [(foot, foot + [sx * a, -.02, b], .009) for a, b in ((-.1, .24), (.04, .28), (.17, .19), (0, -.14))]
        for m, (a, b, w) in enumerate(legs):
            p = line(a, b, 420, w, 50 + m + 10 * j); add(p, np.tile([0, 0, 1.], (len(p), 1)), [.55, .40, .28])
    body = tuple(np.concatenate([x[i] for x in parts]) for i in range(3))
    return train, body, spread, shake
sphere_n = sphere(110)

# ---------- shader + renderer ----------
def shade(P, N, base, eye, lights, t, offset):
    """Two-layer car-paint model: iridescent base with tilted metallic flakes under a smooth clearcoat."""
    N = N.astype(np.float32); V = norm(eye - P).astype(np.float32)
    N = N * np.sign((N * V).sum(1, keepdims=True) + 1e-6)            # two sided
    Nf = norm(N + .38 * FLAKE[offset:offset + len(P)])
    nv = np.clip((N * V).sum(1), 0, 1)
    irid = .5 + .5 * np.cos(6.283 * (nv[:, None] * 1.3 + np.array([.0, .67, .33], np.float32) + .05 * t))
    out = base * (.55 + .55 * nv[:, None]) * (.85 + .3 * irid)
    for Lp, Lc in lights:
        L = norm(Lp - P).astype(np.float32); Hf = norm(L + V)
        flake = np.clip((Nf * Hf).sum(1), 0, 1) ** 90                 # sharp glints
        coat = np.clip((N * Hf).sum(1), 0, 1) ** 220                  # clearcoat lobe
        fres = .04 + .96 * (1 - np.clip((V * Hf).sum(1), 0, 1)) ** 5
        diff = np.abs((N * L).sum(1))
        out += (base * (.22 * diff + 3.2 * flake)[:, None] + .12 * flake[:, None] * irid
                + (coat * (.12 + 2 * fres))[:, None]) * Lc
    return out + base * ((1 - nv) ** 3)[:, None] * .9                 # rim glow

def splat(img, P, C, cam, size=1):
    eye, M, f = cam
    q = (P - eye) @ M.T; z = q[:, 2]; ok = z > .3
    x = W / 2 + f * q[ok, 0] / z[ok]; y = H / 2 - f * q[ok, 1] / z[ok]; C = C[ok]
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx, fy = x - x0, y - y0
    for dx, dy, w in ((0, 0, (1-fx)*(1-fy)), (1, 0, fx*(1-fy)), (0, 1, (1-fx)*fy), (1, 1, fx*fy)):
        xi, yi = x0 + dx, y0 + dy; m = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        idx = yi[m] * W + xi[m]; wc = C[m] * (w[m] * size)[:, None]
        for c in range(3):
            img[..., c] += np.bincount(idx, wc[:, c], W * H).reshape(H, W)

def frame(i):
    t = i / FPS
    train, body, spread, shake = bird(t)
    yaw = float(keys(t, [(0, 1.15), (2.0, .85), (3.6, .55), (6.6, 0), (8.5, -.14), (10.5, .12), (12, 0)])[0])
    dist, ty, tz = keys(t, [(0, 8.2, -.25, -.7), (3.0, 8.0, -.15, -.6), (6.8, 9.6, .80, 0), (12, 9.1, .80, 0)])
    dist *= .82; target = np.array([0, ty, tz]); eye = target + dist * np.array([np.sin(yaw), .08, np.cos(yaw)])
    fwd = norm(target - eye); right = norm(np.cross(fwd, [0, 1., 0])); up = np.cross(right, fwd)
    cam = (eye, np.stack([right, up, fwd]), H * 1.45)
    lights = [(np.array([4.5 * np.sin(t * 1.4), 2.5, 4.]), np.array([1., .92, .8]) * .75),
              (np.array([-4., 1 + 2 * np.sin(t * 2.1), 2.5]), pal((t * .13) % 1, [(0, .1, .7, 1), (.5, 1, .15, .8), (1, .1, .7, 1)]) * .7),
              (np.array([3.5 * np.cos(t * 1.9), -.5, 3.]), np.array([.2, 1., .55]) * .45)]
    A = np.zeros((H, W, 3)); B = np.zeros((H, W, 3))
    P, N, C = train
    wave = 1 + 1.6 * shake * np.exp(-((np.linalg.norm(P - [0, 0, -.6], axis=1) - (t * 3.0) % 4.5) / .14) ** 2)  # light pulses
    Cs = shade(P, N, C, eye, lights, t, 0) * wave[:, None]
    tw = (np.sin(FLAKE[:len(P), 0] * 40 + t * 9) > .995)
    Cs[tw] *= 4
    splat(A, P, Cs * .50, cam)
    P, N, C = body
    Cb = shade(P, N, C, eye, lights, t, NF * NP); splat(B, P, Cb * .52, cam)
    cover = np.zeros((H, W, 3)); splat(cover, P, np.ones_like(P), cam)
    cover = cv2.GaussianBlur(np.clip(cover[..., 0] * 1.5, 0, 1), (0, 0), 1.2)
    img = A * (1 - .93 * cover[..., None]) + B
    # stage: floor rings, drifting sparks, reflection
    ring = .5 + .5 * np.sin(np.linalg.norm(FLOOR[:, [0, 2]], axis=1) * 4 - t * 5)
    splat(img, FLOOR, pal(ring, [(0, .02, .04, .12), (1, .08, .22, .35)]) * (.35 + .65 * spread), cam)
    S = STARS.copy(); S[:, 1] = (S[:, 1] + 2 + t * (.08 + .25 * (FLAKE[:2500, 1] > 1))) % 7.5 - 2
    splat(img, S, np.abs(np.sin(t * 2 + FLAKE[:2500, 0] * 9))[:, None] * np.array([.25, .4, .8]) * .8, cam)
    img = img.astype(np.float32)
    fy = int(H / 2 - cam[2] * ((np.array([0, -1.62, 0]) - eye) @ up) / ((np.array([0, -1.62, 0]) - eye) @ fwd))
    n = min(fy, H - fy)
    if n > 0:
        img[fy:fy + n] += cv2.GaussianBlur(img[fy - n:fy][::-1], (0, 0), 3) * np.linspace(.28, 0, n)[:, None, None]
    # bloom, background, filmic tone map
    glow = sum(cv2.resize(cv2.GaussianBlur(cv2.resize(img, (W // d, H // d), interpolation=cv2.INTER_AREA), (0, 0), 3), (W, H)) * w
               for d, w in ((2, .30), (4, .28), (10, .25)))
    yy, xx = np.mgrid[0:H, 0:W]
    bg = np.exp(-(((xx - W / 2) / 520) ** 2 + ((yy - H * .48) / 340) ** 2))[..., None] * np.array([.012, .016, .05])
    out = 1 - np.exp(-(img * 1.05 + glow + bg) * 1.25)
    out = np.clip(out * smooth(0, .6, t) * 255 + U((H, W, 1), -.5, .5), 0, 255).astype(np.uint8)
    return out[..., ::-1].tobytes()   # BGR

if __name__ == "__main__":
    import os
    total, workers = int(DUR * FPS), min(4, max(1, (os.cpu_count() or 2) // 2))
    title, clip = "Peacock (press q to quit)", []
    decode = lambda j: cv2.imdecode(j, cv2.IMREAD_COLOR)
    def show(img, ms):  # False once the user quits or closes the window
        cv2.imshow(title, img)
        return cv2.waitKey(ms) & 0xFF not in (ord("q"), 27) and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1
    print(f"Preparing {total} frames with {workers} workers...", flush=True)
    with Pool(workers) as pool:  # preview while rendering; frames stay in memory, nothing is saved
        for i, b in enumerate(pool.imap(frame, range(total)), 1):
            img = np.frombuffer(b, np.uint8).reshape(H, W, 3)
            clip.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
            print(f"\rframe {i}/{total}", end="", flush=True)
            if not show(img, 1): sys.exit()
    print("\nPlaying at full speed")
    next_t, i = time.perf_counter(), 0
    while True:
        next_t += 1 / FPS
        if not show(decode(clip[i % total]), max(1, int((next_t - time.perf_counter()) * 1000))): break
        i += 1
    cv2.destroyAllWindows()