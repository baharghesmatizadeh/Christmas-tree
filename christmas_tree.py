
"""
Big rotating 3D ASCII Christmas tree in a pygame window.
The lights switch on slowly, from the star at the top down to the presents.

Install:  pip install pygame numpy
Run:      python christmas_tree_pygame.py

Controls
  mouse drag  rotate / tilt        mouse wheel  zoom
  SPACE       pause auto-rotation  R  replay the lighting
  F           fullscreen           ESC / Q  quit
"""
import math
import sys
import time

import numpy as np
import pygame

rng = np.random.default_rng(3)

# ---------------------------------------------------------------- settings
TIERS, TIER_H, TIER_STEP, BASE_R = 4, 4.0, 2.4, 4.5
CENTER_Y = 5.2          # point the camera looks at
CAM = 45.0              # camera distance (perspective strength)
START_DELAY = 1.5       # seconds of darkness before the lights start
SWEEP_TIME = 18.0       # seconds for the lights to travel top -> bottom
SWEEP_TOP, SWEEP_BOTTOM = 14.5, -3.8
SOFT = 1.6              # height of the soft edge of the light wave

K_NEEDLE, K_TRUNK, K_GARLAND, K_BULB, K_BALL, K_STAR, K_GIFT, K_GROUND = range(8)
CHARS = ".:*%#@Oo~*+,`H="
C_O, C_o, C_TILDE, C_STAR, C_PLUS, C_COMMA, C_TICK, C_H, C_PCT = 6, 7, 8, 5, 10, 11, 12, 13, 3


# ---------------------------------------------------------------- geometry
def tree_radius(y):
    y = np.asarray(y, float)
    r = np.zeros_like(y)
    for i in range(TIERS):
        y0 = i * TIER_STEP
        m = (y >= y0) & (y <= y0 + TIER_H)
        r = np.where(m, np.maximum(r, (BASE_R - i) * (1 - (y - y0) / TIER_H)), r)
    return r


def sphere_offsets(n, radius):
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * radius


PALETTE = np.array([
    (255, 50, 50), (70, 120, 255), (255, 220, 60), (255, 80, 220),
    (60, 235, 235), (255, 140, 40), (255, 255, 255), (90, 255, 110),
], float)


def build_scene():
    chunks = []

    def add(P, kind, ch, rgb, ph=None):
        n = len(P)
        chunks.append((
            np.asarray(P, float),
            np.full(n, kind, np.int8),
            np.broadcast_to(np.asarray(ch), (n,)).astype(np.int8),
            np.broadcast_to(np.asarray(rgb, float), (n, 3)),
            rng.random(n) if ph is None else ph,
        ))

    # trunk
    n = 900
    a = rng.uniform(0, 2 * np.pi, n)
    y = rng.uniform(-2.0, 0.6, n)
    r = 0.85 + 0.08 * rng.random(n)
    add(np.stack([r * np.cos(a), y, r * np.sin(a)], 1), K_TRUNK, C_H, (0, 0, 0))

    # needles: four cone tiers with scalloped, drooping edges
    for i in range(TIERS):
        R = BASE_R - i
        L = math.hypot(R, TIER_H)
        n = int(math.pi * R * L / 0.0052)
        q = np.sqrt(rng.random(n))              # 0 = tip, 1 = base
        a = rng.uniform(0, 2 * np.pi, n)
        scallop = 0.5 + 0.5 * np.cos(9 * a + i * 1.3)
        r = R * q * (1 + 0.10 * q ** 2 * np.cos(9 * a + i * 1.3)) * rng.uniform(0.9, 1.0, n)
        y = i * TIER_STEP + (1 - q) * TIER_H - 0.30 * q ** 2 * scallop
        add(np.stack([r * np.cos(a), y, r * np.sin(a)], 1), K_NEEDLE, -1, (0, 0, 0))

    # golden garland (spiral)
    n = 3000
    t = np.sort(rng.random(n))
    y = 0.5 + t * 10.4
    r = tree_radius(y) * 1.05 + 0.10
    a = t * 2 * np.pi * 9
    add(np.stack([r * np.cos(a), y, r * np.sin(a)], 1), K_GARLAND, C_TILDE, (0, 0, 0))

    # small lights (bulbs) - more of them near the bottom
    nb = 170
    yb = 0.4 + 10.4 * (1 - np.sqrt(rng.random(nb)))
    rb = tree_radius(yb) * 1.04 + 0.05
    ab = rng.uniform(0, 2 * np.pi, nb)
    cen = np.stack([rb * np.cos(ab), yb, rb * np.sin(ab)], 1)
    col = PALETTE[rng.integers(0, len(PALETTE), nb)]
    ph = rng.random(nb)
    P = (cen[:, None, :] + sphere_offsets(4 * nb, 0.07).reshape(nb, 4, 3)).reshape(-1, 3)
    add(P, K_BULB, C_o, np.repeat(col, 4, 0), np.repeat(ph, 4))

    # big ornament balls
    nb = 46
    yb = 1.0 + 9.2 * (1 - np.sqrt(rng.random(nb)))
    rb = tree_radius(yb) * 1.02 + 0.10
    ab = rng.uniform(0, 2 * np.pi, nb)
    cen = np.stack([rb * np.cos(ab), yb, rb * np.sin(ab)], 1)
    col = PALETTE[rng.integers(0, 6, nb)]
    ph = rng.random(nb)
    P = (cen[:, None, :] + sphere_offsets(14 * nb, 0.20).reshape(nb, 14, 3)).reshape(-1, 3)
    add(P, K_BALL, C_O, np.repeat(col, 14, 0), np.repeat(ph, 14))

    # star on top (filled five-point star, a little thick)
    verts = []
    for k in range(10):
        rad = 1.15 if k % 2 == 0 else 0.5
        ang = np.pi / 2 + k * np.pi / 5
        verts.append((rad * math.cos(ang), rad * math.sin(ang)))
    verts = np.array(verts)
    n = 1400
    tri = rng.integers(0, 10, n)
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    p1, p2 = verts[tri], verts[(tri + 1) % 10]
    xy = u[:, None] * p1 + v[:, None] * p2
    zz = rng.uniform(-0.13, 0.13, n)
    add(np.stack([xy[:, 0], 12.1 + xy[:, 1], zz], 1), K_STAR, C_STAR, (0, 0, 0))

    # presents under the tree
    def gift(cx, cz, sx, sy, sz, rgb, ribbon, rot, n=1500):
        areas = np.array([sy * sz, sx * sz, sx * sy])
        ax = rng.choice(3, size=n, p=areas / areas.sum())
        sgn = rng.choice([-1.0, 1.0], n)
        size = np.array([sx, sy, sz])
        u = rng.uniform(-0.5, 0.5, (n, 3)) * size
        for k in range(3):
            m = ax == k
            u[m, k] = sgn[m] * 0.5 * size[k]
        rel = u / size
        rib = (np.abs(rel[:, 0]) < 0.09) | (np.abs(rel[:, 2]) < 0.09)
        c, s = math.cos(rot), math.sin(rot)
        x = u[:, 0] * c + u[:, 2] * s + cx
        z = -u[:, 0] * s + u[:, 2] * c + cz
        P = np.stack([x, -1.9 + sy / 2 + u[:, 1], z], 1)
        col = np.where(rib[:, None], np.array(ribbon, float), np.array(rgb, float))
        add(P, K_GIFT, np.where(rib, C_PLUS, C_PCT), col)

    gift(4.7, 1.6, 1.7, 1.3, 1.7, (210, 35, 45), (255, 210, 80), 0.4)
    gift(-4.9, 0.9, 1.4, 1.0, 1.4, (50, 100, 230), (240, 240, 255), -0.3)
    gift(2.2, 4.9, 1.2, 0.9, 1.2, (40, 160, 90), (255, 70, 70), 0.9)
    gift(-2.4, 4.8, 1.0, 1.5, 1.0, (160, 70, 200), (255, 210, 80), 0.2)
    gift(0.4, -5.2, 1.6, 1.1, 1.6, (235, 235, 245), (220, 40, 50), 0.6)
    gift(-4.2, -3.0, 1.1, 0.8, 1.1, (240, 150, 40), (60, 90, 220), -0.8)

    # snowy ground
    n = 9000
    rr = 8.8 * np.sqrt(rng.random(n))
    a = rng.uniform(0, 2 * np.pi, n)
    y = -2.0 + 0.22 * (1 - (rr / 8.8) ** 2)
    shade = (1 - 0.8 * (rr / 8.8) ** 2)[:, None]
    add(np.stack([rr * np.cos(a), y, rr * np.sin(a)], 1), K_GROUND,
        rng.choice([0, C_COMMA, C_TICK], n), np.array([195, 210, 240]) * shade)

    P = np.concatenate([c[0] for c in chunks])
    return dict(
        P=P,
        X=P[:, 0].copy(), Y=P[:, 1].copy(), Z=P[:, 2].copy(),
        kind=np.concatenate([c[1] for c in chunks]),
        ch=np.concatenate([c[2] for c in chunks]),
        rgb=np.concatenate([c[3] for c in chunks]),
        ph=np.concatenate([c[4] for c in chunks]),
        jit=rng.uniform(0.75, 1.15, len(P)),
    )


# ---------------------------------------------------------------- renderer
class Renderer:
    def __init__(self, screen):
        self.scene = build_scene()
        self.font = None
        self.glyphs = {}
        self.glows = {}
        self.snow = None
        self.title_font = pygame.font.SysFont("georgia,timesnewroman,serif", 56, italic=True)
        self.hint_font = pygame.font.SysFont("arial,helvetica,sans", 16)
        self.title = self.title_font.render("Merry Christmas", True, (255, 90, 90))
        self.hint = self.hint_font.render(
            "drag: rotate   wheel: zoom   space: pause   R: replay   F: fullscreen", True, (200, 210, 230))
        self.size = None
        self.resize(screen.get_size())

    # -- layout -------------------------------------------------------
    def resize(self, size):
        self.size = size
        W, H = size
        fsize = int(max(10, min(16, H / 62)))
        self.font = pygame.font.SysFont("dejavusansmono,consolas,menlo,couriernew,monospace", fsize, bold=True)
        self.CW = max(5, self.font.size("M")[0])
        self.CH = max(8, self.font.get_height() - 1)
        self.cols, self.rows = W // self.CW + 1, H // self.CH + 1
        self.glyphs.clear()
        # background: night sky with stars
        bg = pygame.Surface(size)
        ys = np.linspace(0, 1, H)[:, None, None]
        top, bot = np.array([4, 7, 18]), np.array([16, 34, 58])
        grad = (top * (1 - ys) + bot * ys).astype(np.uint8)
        arr = np.repeat(grad, W, axis=1)
        pygame.surfarray.blit_array(bg, np.transpose(arr, (1, 0, 2)))
        for _ in range(int(W * H / 5000)):
            x, y = int(rng.integers(0, W)), int(rng.integers(0, int(H * 0.8)))
            c = int(rng.integers(90, 230))
            bg.set_at((x, y), (c, c, min(255, c + 20)))
        self.bg = bg
        # warm ambient glow around the tree (alpha is faded in with the lights)
        yy, xx = np.mgrid[0:H, 0:W]
        cx, cy = W / 2, H * 0.48
        g = np.exp(-(((xx - cx) / (W * 0.30)) ** 2 + ((yy - cy) / (H * 0.42)) ** 2))
        amb = pygame.Surface(size, pygame.SRCALPHA)
        amb.fill((255, 190, 110, 0))
        pygame.surfarray.pixels_alpha(amb)[:] = (g * 70).astype(np.uint8).T
        self.amb = amb
        n = max(60, W // 7)
        self.snow = np.stack([rng.uniform(0, W, n), rng.uniform(0, H, n),
                              rng.uniform(25, 80, n), rng.uniform(0, 6.28, n)], 1)

    # -- cached bits --------------------------------------------------
    def glyph(self, ci, r, g, b):
        key = (ci, r >> 3, g >> 3, b >> 3)
        s = self.glyphs.get(key)
        if s is None:
            s = self.font.render(CHARS[ci], True, (min(255, (r >> 3 << 3) + 4), min(255, (g >> 3 << 3) + 4),
                                                   min(255, (b >> 3 << 3) + 4)))
            self.glyphs[key] = s
        return s

    def glow(self, big, r, g, b):
        key = (big, r >> 5, g >> 5, b >> 5)
        s = self.glows.get(key)
        if s is None:
            radius = int(self.CH * (4.2 if big else 1.7))
            rgb = ((r >> 5 << 5) + 16, (g >> 5 << 5) + 16, (b >> 5 << 5) + 16)
            s = pygame.Surface((radius * 2, radius * 2))
            for rr in range(radius, 0, -1):
                k = (1 - rr / radius) ** 2.3 * 0.75
                pygame.draw.circle(s, tuple(int(min(255, v * k)) for v in rgb), (radius, radius), rr)
            self.glows[key] = s
        return s

    # -- one frame ----------------------------------------------------
    def draw(self, screen, t, angle, tilt, zoom, dt):
        if screen.get_size() != self.size:
            self.resize(screen.get_size())
        S = self.scene
        W, H = self.size
        cols, rows, CW, CH = self.cols, self.rows, self.CW, self.CH

        # light wave: sweep_y falls from the star to the ground
        p = min(1.0, max(0.0, (t - START_DELAY) / SWEEP_TIME))
        e = p * p * (3 - 2 * p)
        sweep = SWEEP_TOP + (SWEEP_BOTTOM - SWEEP_TOP) * e
        if t < START_DELAY:
            sweep = 99.0

        screen.blit(self.bg, (0, 0))
        self.amb.set_alpha(int(255 * min(1.0, p * 1.4)))
        screen.blit(self.amb, (0, 0))

        # 3D -> screen
        unit = H * 0.80 / 14.6 * zoom
        cx, cy = W / 2, H * 0.46
        ca, sa, ct, st = math.cos(angle), math.sin(angle), math.cos(tilt), math.sin(tilt)
        yc = S["Y"] - CENTER_Y
        xr = S["X"] * ca + S["Z"] * sa
        zr = -S["X"] * sa + S["Z"] * ca
        yt = yc * ct - zr * st
        zt = yc * st + zr * ct
        f = CAM / (CAM - zt)
        gx = ((cx + xr * f * unit) // CW).astype(np.int32)
        gy = ((cy - yt * f * unit) // CH).astype(np.int32)
        vi = np.nonzero((gx >= 0) & (gx < cols) & (gy >= 0) & (gy < rows))[0]
        order = vi[np.argsort(zt[vi])]                     # far -> near, nearest wins
        buf = np.full(cols * rows, -1, np.int32)
        buf[gy[order] * cols + gx[order]] = order
        occ = np.nonzero(buf >= 0)[0]
        pid = buf[occ]

        kind = S["kind"][pid]
        base = S["rgb"][pid]
        ph = S["ph"][pid]
        L = np.clip((S["Y"][pid] - sweep) / SOFT, 0, 1)[:, None]
        d = np.clip((zt[pid] + 5.5) / 11.0, 0, 1)[:, None]
        tw = 0.72 + 0.28 * np.sin(t * 2.6 + ph * 6.283)[:, None]
        jit = S["jit"][pid][:, None]

        needle = (np.array([9, 24, 15]) * (0.4 + 0.6 * d)) * (1 - L) + \
                 np.concatenate([14 + 36 * d, 62 + 165 * d, 24 + 34 * d], 1) * jit * L
        trunk = np.array([64, 38, 18]) * (0.35 + 0.65 * L) * (0.5 + 0.5 * d)
        garland = np.array([60, 48, 14]) * (0.5 + 0.5 * d) * (1 - L) + \
                  np.array([255, 205, 70]) * (0.6 + 0.4 * d) * (0.8 + 0.2 * np.sin(t * 5 + ph[:, None] * 20)) * L
        bulb = np.array([42, 42, 48]) * (1 - L) + base * tw * 1.15 * L
        ball = base * 0.30 * (1 - L) + base * (0.45 + 0.55 * d) * (0.85 + 0.3 * tw) * L
        star = np.array([85, 75, 32]) * (1 - L) + np.array([255, 238, 140]) * (0.88 + 0.12 * np.sin(t * 3)) * L
        gift = base * (0.30 + 0.70 * L) * (0.55 + 0.45 * d)
        ground = base * (0.30 + 0.70 * L) * (0.65 + 0.35 * d)

        k = kind[:, None]
        col = np.select(
            [k == K_NEEDLE, k == K_TRUNK, k == K_GARLAND, k == K_BULB,
             k == K_BALL, k == K_STAR, k == K_GIFT],
            [needle, trunk, garland, bulb, ball, star, gift], default=ground)
        col = np.clip(col, 0, 255).astype(np.int32)

        chb = S["ch"][pid].astype(np.int32)
        ci = np.where(chb >= 0, chb, np.minimum((d[:, 0] * 6).astype(np.int32), 5))
        ci = np.where((kind == K_BULB) & (L[:, 0] > 0.5) & (tw[:, 0] > 0.93), C_O, ci)

        cxs = (occ % cols) * CW
        cys = (occ // cols) * CH
        glyph = self.glyph
        seq = [(glyph(c, r, g, b), (x, y)) for c, r, g, b, x, y in
               zip(ci.tolist(), col[:, 0].tolist(), col[:, 1].tolist(), col[:, 2].tolist(),
                   cxs.tolist(), cys.tolist())]

        # glow around lit lights, balls and the star
        gl = []
        light = np.nonzero(((kind == K_BULB) | (kind == K_BALL) | (kind == K_STAR)) & (L[:, 0] > 0.4))[0]
        if len(light) > 450:
            light = light[::len(light) // 450 + 1]
        for j in light.tolist():
            big = kind[j] == K_STAR
            r, g, b = col[j].tolist()
            s = self.glow(bool(big), r, g, b)
            gl.append((s, (cxs[j] + CW // 2 - s.get_width() // 2, cys[j] + CH // 2 - s.get_height() // 2),
                       None, pygame.BLEND_RGB_ADD))
        if gl:
            screen.blits(gl, False)
        screen.blits(seq, False)

        # falling snow (hidden behind the tree)
        sn = self.snow
        sn[:, 1] += sn[:, 2] * dt
        sn[:, 0] += np.sin(t * 0.9 + sn[:, 3]) * 12 * dt
        gone = sn[:, 1] > H
        sn[gone, 1] = -10
        sn[gone, 0] = rng.uniform(0, W, int(gone.sum()))
        for x, y, sp, _ in sn.tolist():
            cxn, cyn = int(x) // CW, int(y) // CH
            if 0 <= cxn < cols and 0 <= cyn < rows and buf[cyn * cols + cxn] < 0:
                screen.blit(glyph(2 if sp > 55 else 0, 235, 240, 255), (cxn * CW, cyn * CH))

        # title and hint
        if p > 0.85:
            a = min(1.0, (p - 0.85) / 0.15)
            self.title.set_alpha(int(255 * a))
            screen.blit(self.title, ((W - self.title.get_width()) // 2, H - self.title.get_height() - 22))
        if t < 8:
            self.hint.set_alpha(int(255 * min(1.0, (8 - t) / 2)))
            screen.blit(self.hint, (16, 12))


# ---------------------------------------------------------------- main
def main():
    pygame.init()
    info = pygame.display.Info()
    size = (min(1200, info.current_w - 80), min(940, info.current_h - 120))
    screen = pygame.display.set_mode(size, pygame.RESIZABLE)
    pygame.display.set_caption("Merry Christmas")
    rend = Renderer(screen)
    clock = pygame.time.Clock()

    t0 = time.time()
    angle, tilt, zoom = 0.0, 0.30, 1.0
    auto, drag = True, False
    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif ev.key == pygame.K_SPACE:
                    auto = not auto
                elif ev.key == pygame.K_r:
                    t0 = time.time()
                elif ev.key in (pygame.K_f, pygame.K_F11):
                    pygame.display.toggle_fullscreen()
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                drag = True
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                drag = False
            elif ev.type == pygame.MOUSEMOTION and drag:
                angle += ev.rel[0] * 0.010
                tilt = max(0.02, min(0.75, tilt + ev.rel[1] * 0.004))
            elif ev.type == pygame.MOUSEWHEEL:
                zoom = max(0.5, min(2.4, zoom * (1.08 if ev.y > 0 else 0.92)))
        if auto and not drag:
            angle += 0.35 * dt
        rend.draw(screen, time.time() - t0, angle, tilt, zoom, dt)
        pygame.display.flip()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()