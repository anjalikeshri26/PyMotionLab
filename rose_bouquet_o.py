"""Sparkling rose bouquet animation.
pip install numpy opencv-python
python rose_bouquet.py          -> live preview (Q or Esc to quit)
python rose_bouquet.py --save   -> writes rose_bouquet.mp4
"""
import sys
import numpy as np
import cv2

W, H = 720, 900
FPS, SECONDS = 60, 12
rng = np.random.default_rng(7)

def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

# ---------- surfaces: every petal, leaf and paper panel is a mesh of small quads ----------
def quads(grid):
    """(rows, cols, 3) point grid -> (n, 4, 3) quads."""
    return np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], 2).reshape(-1, 4, 3)

def frame_of(n):
    n = n / np.linalg.norm(n)
    a = np.cross(n, [0, 0, 1.0]); a /= np.linalg.norm(a)
    return a, np.cross(n, a), n

def make_roses(count=26):
    out = []
    for i in range(count):
        r = np.sqrt((i + 0.5) / count); ang = i * 2.39996
        x, z = 1.45 * r * np.cos(ang), 1.45 * r * np.sin(ang)
        centre = np.array([x, 0.45 + 0.8 * (1 - r * r), z])
        basis = frame_of(np.array([x * 0.5, 1.0, z * 0.5 + 0.25]))
        tone = rng.uniform(0.85, 1.12)
        petals = [(j / 17, j * 2.39996 + i + rng.uniform(-0.2, 0.2)) for j in range(18)]
        out.append((centre, basis, tone, petals, (i % 7) * 0.12))
    return out

ROSES = make_roses()
U = np.linspace(-1, 1, 7)[None, :]
V = np.linspace(0, 1, 6)[:, None]

def unfold(t):
    """Rose petal quads and their base colours (BGR)."""
    polys, cols = [], []
    for centre, (a, b, n), tone, petals, delay in ROSES:
        open_ = smooth((t - 2.2 - delay) / 2.3)
        grow = smooth((t - 1.2 - delay) / 1.2)
        if grow <= 0:
            continue
        for f, th0 in petals:
            width = (1.75 - 0.8 * f) * np.sin(np.pi * (0.18 + 0.68 * V)) ** 0.6
            theta = th0 + U * width + (1 - open_) * 1.4 + 0 * V
            curl = smooth((V - 0.75) / 0.25) * f * open_        # outer lips roll back
            rad = (0.035 + 0.31 * f * (0.3 + 0.7 * open_)) * (0.45 + 0.55 * np.sin(V * 1.9)) + 0.07 * curl
            hgt = (0.31 - 0.13 * f) * V * (1 - 0.12 * U * U) - 0.09 * f - 0.05 * curl + 0 * U
            rad = rad + 0 * U
            g = centre + grow * (a * (rad * np.cos(theta))[..., None]
                                 + b * (rad * np.sin(theta))[..., None] + n * hgt[..., None])
            v = (V[:-1] + V[1:]) / 2 + 0 * U[:, 1:]
            light = tone * (0.3 + 0.62 * v ** 1.3 + 0.2 * f)
            col = np.array([42, 14, 196.0]) * light[..., None]
            col += smooth((v - 0.8) / 0.2)[..., None] * np.array([55, 55, 60.0])
            polys.append(quads(g)); cols.append(col.reshape(-1, 3))
    if not polys:
        return np.zeros((0, 4, 3)), np.zeros((0, 3))
    return np.concatenate(polys), np.concatenate(cols)

def make_leaves(count=34):
    polys, cols = [], []
    for i in range(count):
        ang = i * 2 * np.pi / count + rng.uniform(-0.1, 0.1)
        out = np.array([np.cos(ang), 0, np.sin(ang)]); side = np.array([-np.sin(ang), 0, np.cos(ang)])
        base = out * 1.05 + [0, 0.3, 0]
        tip = out * rng.uniform(0.65, 0.85) + [0, rng.uniform(0.15, 0.55), 0]
        w = 0.21 * np.sin(np.pi * V) * U
        g = base + tip * V[..., None] + side * w[..., None]
        g[..., 1] += 0.09 * np.abs(U) * np.sin(np.pi * V)
        q = quads(g)
        shade = np.tile(0.7 + 0.5 * (np.arange(6) / 5), 5)[:, None] * rng.uniform(0.8, 1.15)
        polys.append(q); cols.append(np.array([42, 92, 40.0]) * shade)
    return np.concatenate(polys), np.concatenate(cols)

def make_wrap():
    a = np.linspace(0, 2 * np.pi, 97)[None, :]
    polys, cols = [], []
    for y0, y1, r0, r1, tint in ((-1.1, 0.45, 0.22, 1.82, 1.0), (-1.1, 0.2, 0.2, 1.55, 1.06), (-1.1, -1.8, 0.22, 0.68, 0.92)):
        v = np.linspace(0, 1, 14)[:, None]
        rad = (r0 + (r1 - r0) * v ** 1.1) * (1 + 0.09 * np.sin(a * 9 + tint * 20) * v)
        y = y0 + (y1 - y0) * v + 0.2 * np.sin(a * 5 + tint * 30) * v ** 3
        g = np.stack([rad * np.cos(a), y, rad * np.sin(a)], 2)
        fold = 0.82 + 0.17 * np.sin((a[:, 1:] + a[:, :-1]) * 4.5 + tint * 9) + 0 * v[1:]
        polys.append(quads(g)); cols.append((np.array([208, 222, 238.0]) * tint * fold[..., None]).reshape(-1, 3))
    s = np.linspace(0, 2 * np.pi, 90)                      # satin ribbon, bow and tails
    k = np.linspace(0, 1, 30)
    def strip(p, w=0.085, c=(95, 165, 215)):
        q = quads(np.stack([p, p - [0, w, 0]]))
        polys.append(q); cols.append(np.array(c, float) * (0.8 + 0.35 * np.abs(np.sin(np.arange(len(q)) * 0.17)))[:, None])
    strip(np.stack([0.3 * np.cos(s), np.full(90, -1.04), 0.3 * np.sin(s)], 1), 0.13)
    strip(np.stack([0.4 * np.sin(s), -1.08 + 0.17 * np.sin(2 * s), 0.37 + 0.07 * np.abs(np.sin(s))], 1))
    for d in (-1, 1):
        strip(np.stack([d * 0.28 * k, -1.1 - 0.6 * k, 0.37 + 0.35 * k], 1), 0.07)
    return np.concatenate(polys), np.concatenate(cols)

LEAVES, LEAF_COL = make_leaves()
WRAP, WRAP_COL = make_wrap()
# tiny white filler flowers between the roses
_a, _r = rng.uniform(0, 6.283, 900), np.sqrt(rng.uniform(0, 1, 900))
BREATH = np.stack([1.75 * _r * np.cos(_a), 0.55 + 0.75 * (1 - _r ** 2) + rng.uniform(-0.15, 0.2, 900), 1.75 * _r * np.sin(_a)], 1)
SCATTER = rng.normal(0, 1.6, (4000, 3))

def turn(t):
    return 0.55 * np.sin(2 * np.pi * t / SECONDS)

def arrange(pts, angle):
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    x, z = c * x + s * z, -s * x + c * z
    tilt = 0.42
    y, z = np.cos(tilt) * y - np.sin(tilt) * z, np.sin(tilt) * y + np.cos(tilt) * z
    p = 7.0 / (7.0 - z)                          # perspective
    return W / 2 + x * p * 172, H * 0.50 - y * p * 172, z

STARS = rng.uniform([0, 0], [W, H], (650, 2)).astype(int)
PHASE = rng.uniform(0, 6.28, len(STARS))

def starlight(img, t):
    for (x, y), ph in zip(STARS, PHASE):
        b = 0.5 + 0.5 * np.sin(ph + t * 2 * np.pi * 7 / SECONDS)
        c = (int(230 * b),) * 3
        cv2.circle(img, (int(x), int(y)), 1, c, -1, cv2.LINE_AA)
        if ph < 0.4:                             # a few four-point sparkles
            n = int(3 + 9 * b)
            cv2.line(img, (x - n, y), (x + n, y), c, 1, cv2.LINE_AA)
            cv2.line(img, (x, y - n), (x, y + n), c, 1, cv2.LINE_AA)
    return img

def bouquet(t):
    S = 2                                        # draw at 2x, then shrink for smooth edges
    gather = smooth(t / 1.8) * (1 - smooth((t - 11.2) / 0.8))
    petals, petal_col = unfold(t)
    polys = np.concatenate([WRAP, LEAVES, petals])
    col = np.concatenate([WRAP_COL, LEAF_COL, petal_col])
    paper = np.arange(len(polys)) < len(WRAP) - 300      # last wrap quads are ribbon
    if gather < 1:                               # pieces fly apart / come together
        polys = polys + SCATTER[(np.arange(len(polys)) // 6) % len(SCATTER)][:, None] * (1 - gather)
    x, y, z = arrange(polys.reshape(-1, 3), turn(t))
    pts = np.stack([x, y], 1).reshape(-1, 4, 2)
    z = z.reshape(-1, 4).mean(1)
    # lighting from each quad's surface direction
    nrm = np.cross(polys[:, 2] - polys[:, 0], polys[:, 3] - polys[:, 1])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    lit = 0.72 + 0.38 * np.abs(nrm @ np.array([-0.45, 0.65, 0.61]))
    col = np.clip(col * lit[:, None] * gather ** 0.5, 0, 255)

    sky = starlight(np.zeros((H, W, 3), np.uint8), t)
    img = cv2.resize(sky, (W * S, H * S))
    ipts = (pts * S * 16).astype(np.int32)       # 4 bits of sub-pixel precision
    for i in np.argsort(z):                      # far surfaces first
        cv2.fillConvexPoly(img, ipts[i], col[i].tolist(), cv2.LINE_8, 4)
        if paper[i] and i % 97 == 0:             # glitter threads on the paper
            cv2.line(img, ipts[i][0] // 16, ipts[i][1] // 16, (255, 255, 255), 1)
    bx, by, bz = arrange(BREATH, turn(t))
    front = (bz > 0.35) & (gather > 0.98) & (t > 3)
    for px, py in zip(bx[front], by[front]):
        cv2.circle(img, (int(px * S), int(py * S)), 3, (232, 240, 250), -1)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    bloom = cv2.GaussianBlur(img, (0, 0), 7)
    img = cv2.addWeighted(img, 1.0, bloom, 0.22, 0)
    for k in rng.integers(0, len(pts), 90):      # sparkle
        px, py = pts[k, 0].astype(int)
        cv2.circle(img, (int(px), int(py)), 1, (255, 250, 255), -1, cv2.LINE_AA)
    return img

def main():
    save = "--save" in sys.argv
    if save:
        out = cv2.VideoWriter("rose_bouquet.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    frame = 0
    while True:
        img = bouquet((frame % (FPS * SECONDS)) / FPS)
        if save:
            out.write(img)
            if frame + 1 == FPS * SECONDS:
                out.release()
                print("Saved rose_bouquet.mp4")
                break
        else:
            cv2.imshow("rose_bouquet", img)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        frame += 1
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()