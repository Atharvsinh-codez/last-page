"""The high library — painted exterior plates and weather."""

from functools import lru_cache
from math import cos, exp, pi, sin

import cairo
import cv2 as cv
import numpy as np

W, H = 2048, 1152


def _rgb(hexcolor):
    return tuple(bytes.fromhex(hexcolor))


def _ramp(v, steps, colors):
    palette = np.array([_rgb(c) for c in colors.split()], np.float32)
    out = np.empty(v.shape + (3,), np.float32)
    for j in range(3):
        out[..., j] = np.interp(v, steps, palette[:, j])
    return out


def _noise(r, shape, scales):
    h, w = shape
    out = np.zeros(shape, np.float32)
    for s, a in scales:
        z = r.standard_normal((int(h / s) + 2, int(w / s) + 2), dtype=np.float32)
        out += cv.resize(z, (w, h), interpolation=cv.INTER_CUBIC) * a
    return out


def _wash(a, color, opacity):
    a += (np.float32(color) - a) * np.clip(opacity, 0, 1)[..., None]


def _cumulus(im, r, y, radius, source, dark, distance, peaks=(), aspect=0.47):
    top = max(0, int(y - 4.8 * radius))
    bottom = min(H, int(y + 1.9 * radius))
    if bottom <= top:
        return
    dest = im[top:bottom]
    h, w = dest.shape[:2]
    field = np.full((h, w), -2 * radius, np.float32)
    v, u = np.mgrid[:h, :w].astype(np.float32)

    def plume(x, b, size, dy, z):
        a, c = max(0, int(x - 1.1 * size)), min(w, int(x + 1.1 * size) + 1)
        d, e = max(0, int(b - 1.1 * dy)), min(h, int(b + 1.1 * dy) + 1)
        if c <= a or e <= d:
            return
        box = np.s_[d:e, a:c]
        f = 1 - ((u[box] - x) / size) ** 2 - ((v[box] - b) / dy) ** 2
        p = np.sqrt(np.maximum(f, 0)) * dy + np.minimum(f, 0) * dy * 3
        patch = field[box]
        np.maximum(patch, np.where(f > 0, p + z, p), out=patch)

    heads = list(peaks)
    x = -radius
    while x < w + radius:
        size = radius * r.uniform(0.52, 1.63)
        heads.append((x, y + radius * r.uniform(-0.26, 0.30), size, size * aspect * r.uniform(0.5, 1.2)))
        x += r.uniform(0.57, 1.28) * radius
    for x, b, size, dy in heads:
        z = r.uniform(0, 0.2) * dy
        plume(x, b - top, size, dy, z)
        for _ in range(13):
            a = r.uniform(0, 2 * pi)
            k = r.uniform(0.10, 0.56)
            f = r.uniform(0.45, 1)
            p = x + size * cos(a) * f
            q = b - top + dy * sin(a) * f
            plume(p, q, size * k, dy * k * r.uniform(0.61, 1.61), z)
            for _ in range(3):
                a = r.uniform(0, 2 * pi)
                g = k * r.uniform(0.17, 0.67)
                plume(p + size * k * cos(a), q + dy * k * sin(a), size * g, dy * g, z * 0.6)
    scales = [
        (radius * 0.65, radius * 0.14),
        (radius * 0.23, radius * 0.065),
        (radius * 0.08, radius * 0.028),
        (radius * 0.035, radius * 0.013),
        (2, 0.73),
    ]
    dx, dy = (_noise(r, (h, w), scales) for _ in range(2))
    field = cv.remap(field, u + dx, v + dy * 0.60, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    alpha = np.clip(field / (0.04 * radius + 1.3), 0, 1)
    depth = cv.GaussianBlur(np.maximum(field, 0), (0, 0), max(0.78, radius * 0.019))
    L = (source - u) / 920
    shade = (cv.Sobel(depth, cv.CV_32F, 0, 1) - cv.Sobel(depth, cv.CV_32F, 1, 0) * L) * 0.125
    light = np.tanh(shade * 0.70) * 0.37 + 0.44 - np.tanh((v + top - y) / radius) * 0.39
    light += _noise(r, (h, w), [(radius * 0.39, 0.07), (11, 0.034), (4, 0.016)])
    if dark:
        colors = "151d44 222954 343b6c 474f83 706da3 9694be b5b2d4"
        fog = (185, 152, 184)
    else:
        colors = "494778 6e608e 9676a3 c78197 f6ab89 ffd990 fff4c6"
        fog = (255, 206, 140)
    cloud = _ramp(light, [-0.32, 0.13, 0.36, 0.52, 0.68, 0.92, 1.22], colors)
    rim = np.clip(1 - depth / (radius * 0.17), 0, 1) * np.clip(light * 0.9, 0, 1)
    _wash(cloud, (198, 183, 216) if dark else (255, 247, 188), rim * 1.36)
    _wash(cloud, fog, distance * (0.84 + 0.15 * np.cos((u - source) * 0.004)))
    _wash(dest, cloud, alpha * np.clip((y + 1.9 * radius - v - top) / (radius * 0.54), 0, 1))


def _skyline(im, r, horizon, sx, night):
    h, w = im.shape[:2]
    for i in range(3):
        mountain = _noise(r, (1, w), [(325, 37), (121, 18), (49, 9), (19, 4), (8, 1.6), (3, 0.8)])
        line = horizon - (62 - i * 47 + mountain) * np.minimum(1.1, np.abs(np.arange(w) - sx) * 0.0019)
        alpha = np.clip(np.arange(h)[:, None] - line, 0, 1)
        _wash(
            im,
            [(82, 71, 130), (58, 55, 109), (50, 47, 88)][i]
            if night
            else [(214, 130, 128), (164, 108, 140), (125, 90, 135)][i],
            alpha * 0.40,
        )


def _cirrus(im, r, hz, sx, night):
    w = im.shape[1]
    mask = np.zeros((hz, w), np.float32)
    for _ in range(65):
        x = r.uniform(-400, w + 400)
        y = r.uniform(-130, hz)
        f = 0.33 + (hz - y) / hz
        tilt = np.arctan2((y - hz) * 0.49, abs(x - sx) + 380) * np.sign(x - sx)
        size = r.uniform(39, 323) * f
        for _ in range(28):
            off = size * r.uniform(-1, 1)
            a = int(x + off * cos(tilt))
            b = int(y + off * sin(tilt) + r.normal(0, size * 0.054))
            s = r.uniform(0.04, 0.49) * size
            cv.ellipse(
                mask,
                (a, b),
                (int(s), int(s * r.uniform(0.027, 0.15)) + 1),
                tilt * 57.29 + r.normal(0, 2),
                0,
                360,
                r.uniform(0.59, 1),
                -1,
            )
    v, u = np.mgrid[:hz, :w].astype(np.float32)
    scales = [(166, 21), (48, 9), (17, 3.3), (5, 1.3), (2, 0.65)]
    m = cv.remap(
        mask, u + _noise(r, mask.shape, scales), v + _noise(r, mask.shape, scales) * 0.5, cv.INTER_LINEAR
    )
    sm = cv.GaussianBlur(m, (0, 0), 4)
    edge = np.clip(m - np.roll(sm, 5, axis=0), 0, 1)
    atmospheric = np.clip(abs(u - sx) * 0.0009 + (hz - v) * 0.0006, 0.15, 0.89)
    _wash(im[:hz], (97, 99, 167) if night else (242, 148, 128), (0.16 * m + 0.45 * sm) * atmospheric)
    _wash(im[:hz], (217, 149, 190) if night else (255, 236, 176), (0.29 * m + 0.51 * edge) * v / hz)


@lru_cache(maxsize=1)
def _heavens(shot):
    r = np.random.default_rng(3825 + shot)
    night = shot == 1
    hz, sx = {1: (617, 598), 7: (586, 1374), 8: (972, 1550), 9: (424, 1730)}[shot]
    v, u = np.mgrid[:H, :W].astype(np.float32)
    d = np.hypot(u - sx, v - hz)
    if night:
        colors = "0d1539 1c2857 374482 6a6da8 ab8fbc e79eaf 7068a1 263456"
    else:
        colors = "3e6c99 679aba a7bac9 ffc4a3 ffd987 fff0ac e7a38d 8e6987"
    im = _ramp(
        v / hz + _noise(r, (H, W), [(190, 0.013), (40, 0.004)]),
        [-0.1, 0.18, 0.45, 0.69, 0.88, 1, 1.14, 1.9],
        colors,
    )
    _cirrus(im, r, hz, sx, night)
    if night:
        for _ in range(960):
            x, y = r.integers(2, W - 2), r.integers(0, 500)
            b = r.power(0.51) * (1 - y / 530)
            im[y, x] += 195 * b
            if b > 0.43:
                cv.circle(im, (int(x), int(y)), 1, (139.0 * b + 87, 148.0 * b + 90, 208.0 * b + 60), -1)
                if y > 6:
                    im[y - 5 : y + 6, x] += np.linspace(2, 38, 11)[:, None] * b
                    im[y, x - 3 : x + 4] += np.linspace(2, 40, 7)[:, None] * b
    _skyline(im, r, hz, sx, night)
    sea = _noise(r, (H, W), [(98, 15), (34, 8), (10, 3), (4, 1.2)])
    _wash(im, (83, 83, 135) if night else (183, 126, 155), np.clip((v - hz - 43) / 159, 0, 0.68))
    im += (sea * np.clip((v - hz - 6) / 200, 0, 0.69))[..., None]
    for y, size, fog in [
        (hz + 14, 26, 0.83),
        (hz + 46, 46, 0.7),
        (hz + 102, 82, 0.59),
        (hz + 176, 120, 0.46),
        (hz + 277, 170, 0.33),
        (hz + 431, 225, 0.2),
        (hz + 630, 301, 0.07),
        (hz + 846, 330, 0.03),
    ]:
        if y - 1.45 * size > H:
            break
        peaks = []
        if size == 120:
            peaks = [(94, hz + 43, 165, 138), (183, hz + 110, 191, 125), (1970, hz + 17, 190, 145)]
        if size == 225 and shot == 8:
            peaks = [
                (218, hz - 124, 186, 190),
                (13, hz - 200, 166, 201),
                (2030, hz - 88, 165, 170),
                (181, hz - 243, 167, 172),
                (322, hz - 105, 145, 137),
            ]
        _cumulus(im, r, y, size, sx, night, fog, peaks)
    if night:
        _wash(im, (247, 153, 173), np.exp(-(((u - sx) / 850) ** 2) - ((v - hz) / 121) ** 2) * 0.48)
    else:
        ang = np.arctan2(u - sx, hz - v - 67)
        shafts = np.zeros_like(d)
        for a in r.uniform(-pi, pi, 69):
            shafts += np.maximum(1 - abs(a - ang) * r.uniform(9, 92), 0) * r.uniform(0.01, 0.18)
        _wash(im, (255, 239, 176), shafts * np.minimum(1, d / 361))
        _wash(im, (255, 215, 116), np.exp(-d / 624) * 0.51)
        _wash(im, (255, 250, 200), np.exp(-(((u - sx) / 409) ** 2) - ((v - hz + 38) / 229) ** 2) * 0.86)
        if shot != 7:
            im += (np.exp(-((u - sx) ** 2 + (v - hz + 97) ** 2) / 95500) * 66)[..., None]
    broken = _noise(r, (H, W), [(75, 1.35), (27, 1.1), (10, 0.9), (4, 0.71)])
    for _ in range(115):
        x, y = r.integers(0, W), r.integers(0, H)
        a = r.uniform(0.0, pi)
        b, c = r.uniform(9, 44), r.uniform(6, 18)
        corners = []
        for j in range(8):
            angle = j * pi * 0.25
            dx = b * cos(angle) * r.uniform(0.79, 1.19)
            dy = c * sin(angle) * r.uniform(0.79, 1.19)
            corners.append([x + dx * cos(a) - dy * sin(a), y + dx * sin(a) + dy * cos(a)])
        cv.fillConvexPoly(broken, np.int32(corners), r.uniform(-3, 3))
    im += cv.GaussianBlur(broken, (5, 5), 0.85)[..., None]
    return np.clip(im, 0, 255).astype(np.uint8)


class _Brush:
    def __init__(self, w=W, h=H, supersample=2):
        self.w, self.h = w, h
        self.surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, w * supersample, h * supersample)
        self.c = c = cairo.Context(self.surface)
        c.scale(supersample, supersample)
        c.set_line_cap(cairo.LINE_CAP_ROUND)
        c.set_line_join(cairo.LINE_JOIN_ROUND)

    def color(self, rgb, alpha=1):
        r, g, b = _rgb(rgb) if isinstance(rgb, str) else rgb
        self.c.set_source_rgba(b / 255, g / 255, r / 255, alpha)

    def path(self, pts, ink, width=0, alpha=1):
        c = self.c
        self.color(ink, alpha)
        c.move_to(*pts[0])
        for pt in pts[1:]:
            if len(pt) == 6:
                c.curve_to(*pt)
            else:
                c.line_to(*pt)
        if width:
            c.set_line_width(width)
            c.stroke()
        else:
            c.close_path()
            c.fill()

    def dot(self, x, y, size, ink, alpha=1):
        self.color(ink, alpha)
        self.c.arc(x, y, size, 0, 2 * pi)
        self.c.fill()

    def rgba(self):
        self.surface.flush()
        a = np.frombuffer(self.surface.get_data(), np.uint8).reshape(self.surface.get_height(), -1, 4)
        if a.shape[0] == self.h:
            return a
        return cv.resize(a, (self.w, self.h), interpolation=cv.INTER_LANCZOS4)


def _over(base, ink):
    k = cv.cvtColor(255 - ink[..., 3], cv.COLOR_GRAY2RGB)
    cv.add(ink[:, :, :3], cv.multiply(base, k, scale=1 / 255), dst=base)


class _ExteriorCamera:
    eye = np.array([0.0, 0.0, 21.8])
    forward = np.array([0.09, 1.0, 0.0])
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    f = 2048

    def __init__(self):
        self.center = self.forward * 214 + self.right * 39
        self.theta = np.arctan2(self.center[0], self.center[1])

    def pt(self, a, z, r=17):
        x = self.center[0] + r * sin(a - self.theta)
        y = self.center[1] - r * cos(a - self.theta)
        depth = self.forward[0] * x + self.forward[1] * y
        scale = self.f / max(0.05, depth)
        return 1024 + scale * (self.right[0] * x + self.right[1] * y), 590 + scale * (self.eye[2] - z)


def _stone(a, value=0):
    light = max(0, -sin(a + 0.20)) ** 1.6
    return (35 + light * 58 + value, 37 + light * 58 + value, 67 + light * 70 + value)


def _observatory(p, r):
    cam = _ExteriorCamera()
    point = cam.pt

    def band(z, h, radius, tone, edge=True):
        for j in range(82):
            a = j * pi / 82 - pi * 0.5
            b = a + pi / 82 + 0.004
            p.path(
                [point(a, z, radius), point(b, z, radius), point(b, z + h, radius), point(a, z + h, radius)],
                _stone(a, tone),
            )
        if edge:
            p.path([point(j * pi / 48 - pi * 0.5, z + h, radius) for j in range(49)], "a5a8c2", 0.86, 0.57)
            p.path([point(j * pi / 48 - pi * 0.5, z, radius) for j in range(49)], "0f1434", 1.3)

    band(-5, 52, 17, -13)
    z = -5
    while z < 46:
        h = r.uniform(0.59, 1.17)
        a = -1.59
        while a < 1.55:
            b = a + r.uniform(0.061, 0.163)
            col = _stone(a, r.normal(0, 7))
            q = [point(a, z), point(b - 0.003, z), point(b - 0.003, z + h - 0.071), point(a, z + h - 0.06)]
            p.path(q, col)
            if r.random() < 0.33:
                p.path(q[2:], _stone(a, 36), 0.79, 0.65)
            if r.random() < 0.51:
                p.path(
                    [q[0], point(b, z + r.random() * 0.46), q[2], point((a + b) * 0.5, z + h * 0.69)],
                    "666185",
                    0,
                    0.18,
                )
            a = b
        z += h
    for i in range(-5, 6):
        a = i * pi / 10 + 0.049
        for floor, height, span in [(5.9, 10.4, 0.086), (20.1, 8.5, 0.093), (32.6, 10.45, 0.101)]:
            arch = floor + height - span * 17

            def at(x, z, angle=a):
                return point(angle + x, z, 17.07)

            for width, offset, color in [
                (span + 0.031, -0.34, _stone(a, 17)),
                (span + 0.018, -0.2, "171b39"),
                (span, 0, "10142e"),
            ]:
                curve = [
                    at(-width * cos(m * pi / 18), arch + 17 * width * sin(m * pi / 18)) for m in range(19)
                ]
                p.path([at(-width, floor + offset), *curve, at(width, floor + offset)], color)
            for k in range(9):
                t = pi * k / 9

                def key(angle, rad, base=arch):
                    return at(-rad * cos(angle), base + rad * 17 * sin(angle))

                p.path(
                    [
                        key(t, span + 0.01),
                        key(t, span + 0.045),
                        key(t + 0.31, span + 0.045),
                        key(t + 0.31, span + 0.01),
                    ],
                    _stone(a, r.uniform(-5, 22)),
                )
            for dx in (-0.36, 0.36):
                p.path([at(dx * span, floor), at(dx * span, arch + 1.35)], _stone(a, -3), 1.64)
                if r.random() < 0.71:
                    p.path(
                        [
                            at((dx - 0.22) * span, floor),
                            at((dx + 0.11) * span, floor),
                            at((dx + 0.11) * span, arch),
                            at((dx - 0.22) * span, arch),
                        ],
                        "372f54",
                        0,
                        0.47,
                    )
            for y in np.arange(floor + 1.9, arch + 0.8, 2):
                p.path([at(-span, y), at(span, y)], _stone(a, -6), 1.5)
            p.path([at(-span - 0.036, floor), at(span + 0.036, floor)], _stone(a, 20), 2.7)
            for dx in (-0.5, 0.5):
                p.path([at(dx * span, arch + 0.56), at(0, arch), at(dx * span, arch - 0.73)], "58587a", 1.2)
        for rad, off, ink in [(17.23, 0, -15), (17.47, -0.008, 3), (17.59, -0.019, 15)]:
            b = a + pi / 20 + off
            p.path([point(b, -3, rad), point(b, 44.3, rad)], _stone(a, ink), 8 + off * 315)
        for z in (5, 17.1, 29.6, 43.8):
            p.path([point(a + 0.119, z, 17.67), point(a + 0.195, z, 17.67)], _stone(a, 15), 5)
    for z in (3.55, 17.55, 30.11, 44.85):
        band(z - 0.7, 0.7, 17.58, -19, False)
        band(z, 0.54, 18.08, 5)
        band(z + 0.64, 0.33, 18.29, -9)
        band(z + 0.98, 0.32, 18.36, 14)
    for i in range(55):
        theta = -pi / 2 + i * pi / 54
        p.path([point(theta, 18.67, 18.28), point(theta, 20.0, 18.28)], "14172e", 1.39)
    band(20, 0.14, 18.32, -7)
    band(46.3, 0.73, 18.12, -13)
    for y in range(2):
        for i in range(26):
            a = -pi / 2 + i * pi / 26
            b = a + 0.121
            p.path(
                [
                    point(a, 46.6 + y * 0.4, 18),
                    point(b, 46.6 + y * 0.4, 18),
                    point(b, 47 + y * 0.4, 18),
                    point(a, 47 + y * 0.4, 18),
                ],
                "685870",
                0,
                r.uniform(0.16, 0.58),
            )

    def dome(a, k, extra=0):
        return point(a, 47 + k * 16.6, 18.3 * max(0, 1 - k**2) ** 0.60 + extra)

    def copper(a, k, value=0):
        l = max(0, -sin(a + 0.09)) * 0.91 + 0.22 * k
        return (21 + l * 33 + value, 40 + l * 78 + value, 61 + l * 73 + value)

    p.path(
        [dome(-pi / 2, k / 60) for k in range(61)]
        + [dome(pi / 2, k / 60) for k in range(60, -1, -1)]
        + [dome(j * pi / 60 - pi / 2, 0) for j in range(60, -1, -1)],
        "315361",
    )
    for i in range(24):
        a = -pi / 2 + i * pi / 24
        b = a + pi / 24
        value = r.uniform(-8, 6)
        k = 0.0
        while k < 0.999:
            end = min(1, k + r.uniform(0.034, 0.083))
            x = [dome(a, k), dome(b, k), dome(b, end), dome(a, end)]
            p.path(x, copper(a, k, value + r.normal(0, 5)))
            p.path(x[:2], copper(a, k, value - 27), 0.68)
            if r.random() < 0.69:
                p.path([x[2], x[3], dome(a + r.uniform(0.02, 0.124), k)], "8db09a", 0, r.uniform(0.06, 0.23))
            k = end
        rib = [dome(a, k / 60, 0.08) for k in range(61)]
        p.path(rib, "112238", 2)
        p.path([(x - 0.96, y) for x, y in rib], copper(a, 0.55, 34), 1)
    for crack in [
        [
            (-0.54, 1),
            (-0.46, 0.87),
            (-0.4, 0.67),
            (-0.48, 0.53),
            (-0.41, 0.46),
            (-0.45, 0.25),
            (-0.39, 0.11),
            (-0.41, 0),
        ],
        [(-0.48, 0.53), (-0.56, 0.46), (-0.57, 0.39), (-0.67, 0.34)],
        [(0.63, 0.59), (0.46, 0.44), (0.51, 0.38), (0.41, 0.23), (0.44, 0)],
    ]:
        xy = [dome(a, k) for a, k in crack]
        p.path([(x - 2, y) for x, y in xy], "8eb8ae", 1.7, 0.66)
        p.path(xy, "0e1931", 3.3)
    band(46.92, 0.52, 18.88, -9)
    band(47.5, 0.27, 18.76, 11)
    x, y = point(0, 63.26, 0)
    p.path(
        [
            (x - 25, y + 5),
            (x - 16, y - 6),
            (x - 12, y - 28),
            (x + 12, y - 28),
            (x + 16, y - 6),
            (x + 25, y + 5),
        ],
        "162638",
    )
    for j in (0, 1, 2, 3):
        p.path([(x - 11 + j * 6, y - 7), (x - 9 + j * 6, y - 27)], "516880", 2)
    p.path(
        [
            (x - 20, y - 28),
            (x - 7, y - 31, x - 4, y - 47, x, y - 60),
            (x + 3, y - 47, x + 6, y - 31, x + 20, y - 28),
        ],
        "192d40",
    )
    p.path([(x - 20, y - 28), (x + 20, y - 28)], "759196", 1.6)
    p.path([(x, y - 33), (x, y - 104)], "191931", 2.4)
    p.dot(x, y - 62, 5, "8d735e")
    p.dot(x - 2, y - 63, 2.3, "e4b78b")
    p.path(
        [(x - 21, y - 79), (x + 20, y - 79), (x + 26, y - 84), (x + 26, y - 74), (x + 20, y - 79)], "171b36", 2
    )
    p.path([(x - 28, y - 79), (x - 16, y - 82), (x - 18, y - 79), (x - 16, y - 76)], "1f253e")


def _leaves(p, r, x, y, rx, ry, palette, density=1.0):
    for i in range(3):
        ink = palette[i]
        for _ in range(int(rx * ry * 0.069 * density / (1 + i)) + 5):
            a = r.uniform(0, 2 * pi)
            d = r.uniform(0.02, 1.02)
            u = x + cos(a) * rx * d - i * rx * 0.13
            v = y + sin(a) * ry * d - i * ry * 0.36
            length = r.uniform(2.2, 6.9)
            half = r.uniform(0.7, 3)
            p.path(
                [
                    (u + half, v),
                    (u, v + half),
                    (u - length, v + r.uniform(-6, 2)),
                    (u - 0.4 * length, v - half),
                ],
                ink,
            )


def _ivy(p, r, x, y, span, n, palette=("102034", "1a3642", "385859")):
    for _ in range(n):
        a = r.uniform(-1.5, 1.5)
        u, v = x + r.normal(0, span * 0.28), y + r.normal(0, 7)
        length = r.uniform(16, span * 1.42)
        end = u + a * length * 0.26
        p.path(
            [(u, v), (u + 12, v + length * 0.2, end - 16, v + length * 0.68, end, v + length)], "16162c", 1.5
        )
        for j in np.arange(0, length, 10):
            d = j / length
            xx = u + (end - u) * d + sin(d * pi * 2) * 8 + r.uniform(-4, 4)
            _leaves(p, r, xx, v + j + 4, 13 - 8 * d, 10 - 6 * d, palette, 0.8)


def _pine(p, r, x, y, h, lean):
    dark = "111629"
    b = r.uniform(-0.078, 0.078)

    def trunk(f):
        return x + lean * f + h * (b * sin(6 * f) + 0.022 * sin(13 * f)), y - h * f

    stem = [trunk(i / 30) for i in range(31)]
    p.path(
        [(u + h * (1.07 - i / 30) * 0.037, v) for i, (u, v) in enumerate(stem)]
        + [(u - h * (1.07 - i / 30) * 0.028, v) for i, (u, v) in enumerate(stem)][::-1],
        dark,
    )
    p.path([(u - h * (1.07 - i / 30) * 0.019, v) for i, (u, v) in enumerate(stem)], "53516a", 1.6)
    for j in range(15):
        f = (j + r.random()) / 20 + 0.24
        ax, ay = trunk(f)
        side = (-1) ** j
        s = h * (1.32 - f) * r.uniform(0.17, 0.35)
        x2 = ax + side * s + r.uniform(-0.055, 0.011) * h
        y2 = ay - r.uniform(0.03, 0.12) * h
        midx = ax + (x2 - ax) * 0.63
        midy = ay + (y2 - ay) * 0.18
        p.path(
            [
                (ax, ay + 0.019 * h),
                (ax, ay - 0.011 * h),
                (midx, midy),
                (x2, y2),
                (midx + 0.017 * h, midy + 0.013 * h),
            ],
            dark,
        )
        if j < 3 and r.random() < 0.67:
            continue
        for q in range(4):
            u = x2 + r.normal(0, 0.046 * h)
            v = y2 + r.normal(0, 0.036 * h)
            rx = r.uniform(0.031, 0.133) * h
            ry = r.uniform(0.019, 0.057) * h
            p.path([(midx, midy), (u, v)], dark, 1.84)
            p.path(
                [
                    (u - rx, v + 1),
                    (u - rx * 0.65, v - ry),
                    (u + 0.13 * rx, v - ry),
                    (u + rx, v),
                    (u + rx * 0.32, v + ry * 0.79),
                    (u - rx * 0.8, v + ry * 0.55),
                ],
                dark,
            )
            _leaves(p, r, u, v, rx * 1.17, ry * 1.31, ("111a2b", "16253a", "263b4c"))
            if r.random() < 0.32:
                _leaves(
                    p, r, u - 0.27 * rx, v - 0.96 * ry, rx * 0.73, ry * 0.41, ("1e3046", "2c4252", "4c5d70")
                )


def _turret(p, r, x, y, h, w):
    p.path([(x - w * 0.43, y), (x - w * 0.43, y - h), (x + w * 0.43, y - h), (x + w * 0.43, y)], "101329")
    for i in range(int(h / 9)):
        v = y - h + i * 9
        for j in range(5):
            a = x - w * 0.43 + j * w * 0.17
            p.path(
                [(a, v), (a + w * 0.16, v), (a + w * 0.16, v + 8), (a, v + 8)],
                _stone(j * 0.46 - 0.86, r.uniform(-10, 1)),
            )
    for j in (-1, 0, 1):
        a = x + j * w * 0.26
        for b in (y - h + 23, y - h + 98):
            p.path([(a - 7, b + 41), (a - 7, b), (a, b - 8), (a + 7, b), (a + 7, b + 41)], "0f162d")
            p.path([(a, b - 5), (a, b + 41)], "444668", 1.28)
    p.path([(x - w * 0.49, y - h + 4), (x + w * 0.49, y - h + 4)], "211f3b", 10)
    p.path(
        [
            (x - w * 0.55, y - h),
            (x - w * 0.19, y - h - w * 0.13, x - w * 0.13, y - h - w * 0.55, x, y - h - w * 0.87),
            (x + w * 0.17, y - h - w * 0.3, x + w * 0.21, y - h - 0.09 * w, x + w * 0.55, y - h),
        ],
        "17273a",
    )
    for j in range(10):
        p.path(
            [
                (x + w * (0.113 * j - 0.55), y - h),
                (x + w * (0.056 * j - 0.275), y - h - 0.14 * w, x, y - h - w * 0.87, x, y - h - w * 0.87),
            ],
            "547980" if j < 4 else "0c1829",
            2,
            0.63,
        )
    p.path([(x, y - h - w * 0.8), (x, y - h - w * 1.1)], "171834", 2)
    p.dot(x, y - h - w, 3, "6f7783")


def _crag(p, r):
    lip = [
        (960, 896),
        (1043, 853),
        (1060, 827),
        (1134, 825),
        (1216, 766),
        (1319, 785),
        (1430, 764),
        (1494, 782),
        (1586, 757),
        (1692, 723),
        (1732, 736),
        (1913, 661),
        (2058, 639),
    ]
    p.path(lip + [(2080, 1200), (1038, 1200), (1051, 1085), (988, 1026), (1017, 977)], "11162b")
    for i in range(len(lip) - 1, 0, -1):
        x, y = lip[i - 1]
        a, b = lip[i]
        end = int(r.uniform(1107, 1372))
        q = r.uniform(-55, 47)
        if i < 5:
            q += 68
        midx = (x + a) / 2
        midy = b + r.uniform(6, 40)
        ink = r.uniform(-7, 10)
        p.path(
            [(x, y), (a, b), (a + q, end), (x + q * 0.6, end), (x - 8, y + 44)], (27 + ink, 30 + ink, 53 + ink)
        )
        p.path([(x, y), (a, b), (midx, midy), (x - 8, y + 44)], (50 + ink, 53 + ink, 80 + ink))
        p.path(
            [(x - 8, y + 44), (midx, midy), (x + 12, y + r.uniform(85, 232))], (38 + ink, 43 + ink, 67 + ink)
        )
        for j in range(28):
            f = r.random()
            z = r.uniform(0, 1)
            u = x + (a - x) * f + q * z
            v = y + (b - y) * f + z * (end - y)
            s = r.uniform(5, 31)
            p.path(
                [
                    (u, v),
                    (u + s, v + r.uniform(-15, 11)),
                    (u + s * 0.3, v + s),
                    (u - 5, v + s * r.uniform(2, 5)),
                ],
                "090e24" if j % 3 else "414566",
                0,
                r.uniform(0.12, 0.71),
            )
        for j in range(8):
            f = r.random()
            _leaves(
                p,
                r,
                x + (a - x) * f,
                y + (b - y) * f,
                r.uniform(14, 45),
                r.uniform(8, 27),
                ("111b30", "1b2b3d", "2c4452"),
            )
        if i % 3:
            _ivy(p, r, x, y, 103, 5)


@lru_cache(maxsize=1)
def _before_dawn():
    r = np.random.default_rng(5892)
    im = _heavens(1).copy()
    p = _Brush()
    _pine(p, r, 1778, 755, 342, 26)
    _turret(p, r, 1617, 816, 291, 160)
    _turret(p, r, 1204, 864, 230, 117)
    _observatory(p, r)
    _ivy(p, r, 1264, 353, 116, 11)
    _ivy(p, r, 1483, 347, 80, 7)
    _ivy(p, r, 1544, 357, 85, 9)
    _ivy(p, r, 1276, 495, 96, 9)
    _ivy(p, r, 1490, 490, 112, 7)
    _ivy(p, r, 1392, 620, 76, 5)
    _ivy(p, r, 1309, 621, 124, 10)
    _ivy(p, r, 1220, 637, 94, 5)
    _ivy(p, r, 1610, 539, 123, 11)
    _pine(p, r, 1167, 827, 270, -103)
    _pine(p, r, 1102, 854, 133, -49)
    _pine(p, r, 1634, 771, 295, 39)
    _pine(p, r, 1838, 749, 226, 42)
    _pine(p, r, 1988, 735, 403, -49)
    _pine(p, r, 1333, 822, 148, -53)
    _crag(p, r)
    a = p.rgba()
    scuff = _noise(r, (H, W), [(64, 3.8), (18, 2.3), (6, 1.9), (2, 1.2)])
    v, u = np.mgrid[:H, :W].astype(np.float32)

    def distort():
        return _noise(r, (H, W), [(31, 0.64), (9, 0.48), (3, 0.26)])

    a = cv.remap(a, u + distort(), v + distort(), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    mask = a[..., 3:4] / np.float32(255)
    fog = np.clip((v - 865) / 380, 0, 1) ** 1.4 * np.clip((1920 - u) / 920, 0, 1)
    ink = a[..., :3].astype(np.float32)
    ink += scuff[..., None] * mask
    _wash(ink, np.float32([91, 90, 147]) * mask, 0.64 * fog)
    a[..., :3] = np.clip(ink, 0, 255)
    _over(im, a)
    return im


def _paving(r):
    pixels = 288
    h, w = 4 * pixels, 6 * pixels
    v, u = np.mgrid[:h, :w].astype(np.float32)
    x, y = u / pixels - 5, v / pixels + 5
    rough = _noise(r, (h, w), [(65, 3.4), (18, 2.1), (7, 0.93), (2, 0.52)])
    X, Y = (x + rough * 0.006) / 0.83, (y + np.roll(rough, 109, axis=1) * 0.008) / 0.83
    cx, cy = np.floor(X).astype(np.int32), np.floor(Y).astype(np.int32)
    seeds = r.uniform(0.19, 0.81, (27, 27, 2)).astype(np.float32)
    first, second = np.full_like(u, 99), np.full_like(u, 99)
    variation = np.zeros_like(u)
    for j in (-1, 0, 1):
        for k in (-1, 0, 1):
            i, l = cx + j, cy + k
            shift = seeds[i, l]
            d = (X - i.astype(np.float32) - shift[..., 0]) ** 2 + (
                Y - l.astype(np.float32) - shift[..., 1]
            ) ** 2
            variation = np.where(d < first, (shift[..., 0] - 0.5) * 25, variation)
            second = np.minimum(second, np.maximum(first, d))
            first = np.minimum(first, d)
    mortar = np.sqrt(second) - np.sqrt(first)
    radius = np.hypot((x + 4.65) / 3.78, (y - 6.8) / 1.58)
    edge = radius + rough * 0.0015
    mask = np.clip((1 - edge) * 371, 0, 1)
    pools = _noise(r, (h, w), [(77, 0.45), (26, 0.21), (10, 0.15), (4, 0.08)])
    illumination = 0.54 + 0.29 * (y - 6.2) + 0.12 * (x + 2.7) + pools * 0.14
    illumination -= np.exp(-(((x + 3.7) / 1.66) ** 2) - ((y - 6.37) / 0.24) ** 2) * 0.39
    light = _ramp(illumination, [0, 0.28, 0.52, 0.86, 1.12], "47445a 826472 c9896e fcc57e ffecaa")
    light += (rough * 1.5 + variation)[..., None]
    _wash(light, (255, 219, 141), np.clip(1 - abs(edge - 0.958) * 32, 0, 0.83))
    _wash(light, (254, 206, 134), np.clip(1 - mortar * 17, 0, 0.87))
    _wash(light, (77, 57, 66), np.clip(1 - mortar * 49, 0, 1.0))
    _wash(light, (122, 128, 65), np.clip((pools - 0.39 - mortar * 2) * 3, 0, 0.88))
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[..., 0:3] = np.clip(light * mask[..., None], 0, 255)
    rgba[..., 3] = mask * 255
    K = np.array([[1550, 0, 1024], [0, 1550, 586], [0, 0, 1.0]])
    R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    uv_to_plane = np.diag([1 / pixels, 1 / pixels, 1])
    matrix = K @ R @ np.array([[1.0, 0, -5], [0, 1.0, 5], [0, 0, -1.4]]) @ uv_to_plane
    top = cv.warpPerspective(rgba, matrix, (W, H), flags=cv.INTER_LINEAR)
    z = 1550 * 1.4 / np.maximum(np.arange(H) - 586, 1)
    top[(z < 0.05) | (np.arange(H) <= 586)] = 0
    return top


@lru_cache(maxsize=1)
def _balcony():
    r = np.random.default_rng(888)
    brush = _Brush(1024, 400)
    brush.c.translate(0, -752)

    def pt(a, z, offset=0):
        x = -4.65 + (3.78 + offset) * cos(a)
        y = 6.8 + (1.58 + offset) * sin(a)
        return 1024 + 1550 * x / y, 586 + 1550 * (1.4 + z) / y

    def band(a, b, z, d, color, offset=0):
        steps = np.linspace(a, b, 16)
        pts = [pt(i, z, offset) for i in steps] + [pt(i, d, offset) for i in steps[::-1]]
        brush.path(pts, color)

    for i in range(3):
        z, d = [(0.39, 1.98), (0.195, 0.49), (-0.025, 0.206)][i]
        offset = [-0.16, -0.055, 0][i]
        band(-1.97, 0.21, z, d, "422f3c", offset)
        a = -2.1
        while a < 0.18:
            b = a + r.uniform(0.12, 0.29)
            k = max(0.0, sin(a + 1.45))
            shine = r.uniform(-9, 5) + 68 * k**4
            color = (67 + 1.14 * shine, 52 + 0.65 * shine, 71 + 0.34 * shine)
            band(a, b - 0.003, z + 0.012, d, color, offset)
            if i == 2:
                band(a, b, z, z + 0.053, (153 + shine, 101 + shine, 72 + 0.7 * shine), offset)
                band(a, b, z + 0.053, z + 0.062, "df955f", offset)
                band(a + 0.005, a + 0.016, z, d, "765058", offset)
            if i == 1:
                band(a, b - 0.005, 0.296, 0.32, "c58b62", offset)
                band(a, b - 0.005, 0.32, 0.345, "583e47", offset)
                band(a, b, 0.465, 0.477, "9b6b55", offset)
            if not i:
                band(a, b, z, z + 0.21, "392b3b", offset)
                band(a + 0.01, b - 0.009, z + 0.23, d, "47334a", offset)
            for _ in range(7):
                q = r.uniform(a, b)
                e = r.uniform(z, d)
                brush.path(
                    [
                        pt(q, e, offset),
                        pt(q + 0.031, e + 0.021, offset),
                        pt(q + 0.012, e + 0.052, offset),
                        pt(q - 0.026, e + 0.087, offset),
                    ],
                    "352e43",
                    0,
                    0.32,
                )
            a = b
    for a in (-0.29, -0.80, -1.19):
        band(a, a + 0.18, 0.55, 1.9, "412e42", -0.06)
        band(a + 0.13, a + 0.18, 0.55, 1.9, "845650", -0.06)
        band(a - 0.02, a + 0.20, 0.42, 0.57, "765059", -0.03)
        band(a - 0.02, a + 0.20, 0.42, 0.44, "c68c6d", -0.03)
        band(a + 0.15, a + 0.20, 0.42, 0.56, "b57954", -0.03)
    rgba = brush.rgba()
    y, x = np.mgrid[:400, :1024].astype(np.float32)
    f = _noise(r, y.shape, [(68, 7.5), (29, 6.3), (11, 4.7), (4, 3.7), (1.5, 1.6)])
    rgba = cv.remap(
        rgba,
        x + f * 0.116,
        y + np.roll(f, 284, axis=1) * 0.071,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    rgba[..., :3] = np.clip(rgba[..., :3].astype(np.float32) + rgba[..., 3:4] * (f / 255)[..., None], 0, 255)
    cap = _paving(r)[752:, :1024]
    rgba = cv.add(cv.multiply(rgba, cv.merge([255 - cap[..., 3]] * 4), scale=1 / 255), cap)
    moss = _Brush(1024, 400)
    moss.c.translate(0, -752)
    for a in (-0.43, -0.34, -0.97, -1.48, -0.1):
        x, y = pt(a, 0)
        _ivy(moss, r, x, y, r.uniform(35, 101), 10, ("3c4041", "666339", "a49b44"))
    for a in np.arange(-1.92, 0.8, 0.033):
        if -0.81 < a < -0.56 or r.uniform() > 0.53:
            continue
        x, y = pt(a, 0)
        _leaves(moss, r, x, y, 24, 9, ("5e543e", "a19345", "ebbd5a"))
    for x, y in [(742, 895), (786, 928), (49, 900), (144, 885), (676, 951), (328, 977)]:
        for j in range(31):
            a = x + r.normal(0, 11)
            b = y + r.normal(0, 3)
            moss.path(
                [(a, b), (a - r.uniform(20, 93), b + r.uniform(4, 11)), (a - 4, b - 3)], "421f37", 0, 0.10
            )
    ink = moss.rgba()
    return cv.add(cv.multiply(rgba, cv.merge([255 - ink[..., 3]] * 4), scale=1 / 255), ink)


def _beacon(im, t):
    v, u = np.mgrid[437:681, 1268:1534].astype(np.float32)
    q = min(1, max(0, (t - 1.77) / 4.94))
    x = 1379 + 58 * q + 1.1 * sin(t * 3)
    y = 581 + 1.38 * sin(t * 5.6) + 0.54 * sin(t * 9)
    d = (u - x) ** 2 + (v - y) ** 2
    part = im[437:681, 1268:1534]
    aperture = (u >= 1390) & (u <= 1422) & (v >= 528) & (v < 605)
    occlusion = (abs(u - 1400) < 1.3) | (abs(u - 1412) < 1.31) | (abs(v - 586) < 1.45) | (abs(v - 567) < 1)
    intensity = 0.98 + 0.043 * sin(t * 8) + 0.019 * sin(t * 16 + 0.3)
    core = np.exp(-d / 17) + np.exp(-d / 81) * 0.58
    glow = np.exp(-d / 343) * 0.79 + np.exp(-d / 2065) * 0.36
    weight = aperture * (1 - 0.86 * occlusion.astype(np.float32))
    light = weight * core * intensity
    aura = (np.exp(-d / 695) + np.exp(-d / 3310) * 0.47) * (0.065 + 0.28 * exp(-(((x - 1406) / 15) ** 4)))
    exposure = light[..., None] * np.float32([431, 298, 154])
    exposure += (weight * glow * intensity + aura)[..., None] * np.float32([216, 93, 23])
    part[:] = np.clip(part.astype(np.float32) + exposure, 0, 255)


@lru_cache(maxsize=1)
def _cloud_front():
    r = np.random.default_rng(87)
    h, w = (H - 492) // 2, W // 2
    v, u = np.mgrid[:h, :w].astype(np.float32)
    v = v * 2 - 244
    u = u * 2 - 1244
    stretch = np.where(v > 0, v * 3.11, v * 7.7).astype(np.float32)
    wave = np.sqrt(u * u + stretch * stretch)
    turb = _noise(r, (h, w), [(34, 10), (12, 6), (5, 3), (2, 1.3)])
    detail = _noise(r, (h, w), [(62, 0.17), (21, 0.23), (8, 0.12), (2, 0.06)])
    fullv, fullu = np.mgrid[: h * 2, : w * 2].astype(np.float32)
    return fullu, fullv, wave + turb, np.clip(0.71 + detail, 0.1, 1.0) * np.clip((v + 242) / 43, 0, 1)


def _outflow(im, t):
    progress = (t - 39.85) / 3.88
    if not 0 < progress < 1:
        return
    radius = 44 + 1256 * progress + 680 * progress**2
    u, v, wave, detail = _cloud_front()
    envelope = min(1, progress * 8, (1 - progress) * 4.6)
    delta = (wave - radius) / (32 + progress * 68)
    front = np.maximum(1 - abs(delta), 0) ** 2
    trailing = np.maximum(1 - abs(delta + 1.57) * 1.36, 0) ** 2
    gust = np.maximum(1 - abs(delta + 0.75) * 0.46, 0) ** 2
    patch = im[492:]
    size = (W, H - 492)
    remap = cv.resize((front + gust * 0.66) * detail * envelope, size)
    moving = cv.remap(
        patch,
        u - remap * (u - 1244) * 0.031,
        v + remap * (14 - (v - 244) * 0.023),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    alpha = (front * 0.83 + trailing * 0.4 + gust * 0.34) * detail * envelope
    patch[:] = cv.add(moving, cv.resize((alpha[..., None] * np.float32([89, 80, 69])).astype(np.uint8), size))


@lru_cache(maxsize=1)
def _sunrise():
    r = np.random.default_rng(87)
    v, u = np.mgrid[38:1040, 960:1788].astype(np.float32)
    edge = _noise(r, (1, u.shape[1]), [(41, 5), (14, 1.9), (4, 1.1)])
    return np.clip((565 + edge - v) * 0.43, 0, 1), (u - 1374) ** 2, v


def _break_of_day(im, t):
    mask, x2, y = _sunrise()
    q = max(0, min(1, (t - 39) / 5))
    d = x2 + (y - 626 + 174 * (1 - (1 - q) ** 1.7)) ** 2
    bright = np.clip((72**2 - d) / 174, 0, 1) * mask
    halo = np.maximum(0, 1 - d / 169000) ** 4
    bloom = bright * 0.91 + halo * (0.26 + 0.55 * q)
    cv.multiply(im, (0.84 + q * 0.18, 0.76 + q * 0.24, 0.83 + q * 0.17, 0), dst=im)
    sun = im[38:1040, 960:1788]
    cv.add(sun, (bloom[..., None] * np.float32([139, 120, 109])).astype(np.uint8), dst=sun)


def _pampas(p, r, x, y, height, bend, ink, trim):
    direction = 1 if bend > 0 else -1
    end = x + bend
    top = y - height
    stem = [(x, y), (x + bend * 0.12, y - height * 0.59, x + 0.55 * bend, top + height * 0.17, end, top)]
    p.path(stem, "885c32" if ink == "e39848" else "272438", height * 0.011)
    p.path(stem, ink, height * 0.005)
    size = height * 0.41
    angle = np.arctan2(bend * 0.51, height * 0.18)
    for i in range(33):
        k = i / 34
        u = end + size * (sin(angle) * k + direction * 0.23 * k * k)
        v = top - size * (cos(angle) * k - 0.36 * k * k)
        width = size * r.uniform(0.031, 0.125) * (1 - 0.77 * k)
        length = size * r.uniform(0.09, 0.27)
        a = angle + direction * k * 0.45
        for sign in (-1, 1):
            tx, ty = u + sign * width * cos(a), v + sign * width * sin(a)
            p.path(
                [
                    (u, v),
                    (
                        tx,
                        ty,
                        tx + length * 0.28 * sin(a),
                        ty - length * 0.37 * cos(a),
                        tx + length * sin(a),
                        ty - length * cos(a),
                    ),
                    (u + length * 0.33 * sin(a), v - length * 0.33 * cos(a)),
                ],
                ink if r.uniform() < 0.62 else trim,
                0,
                r.uniform(0.54, 0.99),
            )
            if i % 3 == 1:
                p.path(
                    [
                        (u, v),
                        (
                            tx,
                            ty,
                            tx + length * 0.68 * sin(a),
                            ty - length * 0.68 * cos(a),
                            tx + length * 1.29 * sin(a),
                            ty - length * 1.26 * cos(a),
                        ),
                    ],
                    trim,
                    0.82,
                    0.83,
                )


def _tuft(p, r, x, y, h, bend, phase, count, palette):
    for _ in range(count):
        a = x + r.normal(0, h * 0.168)
        b = y + r.normal(0, h * 0.049)
        d = h * r.uniform(0.21, 1)
        slant = d * (r.uniform(-0.71, 0.61) + bend + 0.21 * sin(phase + a * 0.041))
        end = a + slant
        tip = b - d + abs(slant) * 0.43
        w = d * r.uniform(0.015, 0.066)
        col = palette[int(r.integers(len(palette)))]
        v = b - d * 0.84
        p.path(
            [
                (a, b),
                (a + slant * 0.23, b - d * 0.65, a + slant * 0.49, v, end, tip),
                (a + slant * 0.49 + w, v + w, a + slant * 0.23 + w * 1.47, b - d * 0.65, a + w, b),
            ],
            col,
        )


def grass(im, t):
    """Whipping foreground culms. Composite on the balcony after the fox."""
    if not 39 <= t < 44:
        return im
    t = int(t * 12) / 12
    r = np.random.default_rng(2279)
    p = _Brush(1184, 573, 1)
    p.c.translate(0, -579)
    gust = 0.26 * sin(3.8 * t) + 0.14 * sin(7.66 * t + 0.8) + 0.37 * exp(-(((t - 41.72) / 0.46) ** 2))
    pale = ("9b7e38", "bf9646", "e9b441", "f8d05a", "ffdf8b")
    rich = ("464235", "685336", "827240", "7a7433", "a1883c")
    for x, y, h in [
        (742, 895, 132),
        (786, 928, 96),
        (49, 900, 211),
        (144, 885, 156),
        (676, 964, 85),
        (328, 992, 92),
    ]:
        phase = t * 5 + x * 0.016
        bend = 0.62 + gust + 0.17 * sin(phase)
        _tuft(p, r, x, y, h, bend, phase, 48, pale)
        _tuft(p, r, x, y, h * 0.69, bend, phase, 36, rich)
        for dx in (-0.18, 0.08):
            _leaves(p, r, x + dx * h, y, h * 0.23, h * 0.094, ("52422c", "746434", "bc9145"))
    for x, y, h in [(765, 891, 127), (715, 904, 210), (90, 885, 173), (49, 907, 237)]:
        _pampas(p, r, x, y, h, h * (0.43 + gust * 0.46 + 0.19 * sin(x * 0.04 + t * 4)), "e39848", "ffe6a1")
    _over(im[579:, :1184], p.rgba())
    p = _Brush(576, 367, 1)
    p.c.translate(0, -785)
    for x in range(-20, 309, 38):
        h = 300 - x * 0.45
        _tuft(p, r, x, 1162, h, 0.37 + gust, t * 3, 48, rich)
    _over(im[785:, :576], _near_field(p.rgba()))
    return im


@lru_cache(maxsize=1)
def _aperture():
    y, x = np.mgrid[-8:9, -8:9].astype(np.float32)
    radius = np.hypot(y, x)
    k = np.clip(8.3 - radius, 0, 1) * (1 + 0.13 * np.exp(-(((radius - 7.2) / 0.58) ** 2)))
    return k / k.sum()


def _near_field(ink):
    def shift(channel, dx):
        return cv.warpAffine(
            channel, np.float32([[1, 0, dx], [0, 1, 0]]), channel.shape[::-1], borderMode=cv.BORDER_REFLECT_101
        )

    out = cv.filter2D(ink, -1, _aperture())
    out[:, :, 0] = shift(out[:, :, 0], 1)
    out[:, :, 2] = shift(out[:, :, 2], -1)
    return out


def _reeds(im, t):
    t = int(t * 12) / 12
    r = np.random.default_rng(9517)
    p = _Brush(W, 590, 1)
    p.c.translate(0, -562)
    for x, y, h in [
        (48, 1197, 325),
        (144, 1205, 245),
        (295, 1208, 210),
        (471, 1221, 203),
        (1958, 1204, 190),
        (1687, 1199, 128),
        (1861, 1203, 241),
    ]:
        _tuft(
            p,
            r,
            x,
            y,
            h,
            0.34 + 0.14 * sin(t * 1.9 + x * 0.005),
            t * 1.7,
            76,
            ("1b203a", "1a2037", "252b4a", "51446d"),
        )
    for x, y, h, a in [
        (32, 1172, 347, 0.23),
        (65, 1196, 297, 0.54),
        (143, 1235, 453, 0.34),
        (173, 1188, 276, 0.64),
        (325, 1198, 296, 0.18),
        (451, 1204, 243, 0.57),
        (544, 1191, 167, 0.52),
        (1810, 1205, 315, -0.47),
        (1960, 1203, 458, -0.31),
        (2001, 1213, 312, -0.59),
        (2066, 1193, 373, -0.17),
    ]:
        swing = 0.095 * sin(t * 1.89 - x * 0.004) + 0.038 * sin(t * 3.13 + x * 0.014)
        _pampas(p, r, x, y, h, h * (a + swing), "393856", "927fa1" if x > 1400 else "83749c")
    for x in (-15, 122, 255, 389, 561, 723, 1730, 1865, 2012):
        _tuft(
            p,
            r,
            x,
            1190,
            r.uniform(137, 314),
            0.37 + 0.19 * sin(t * 1.59 + x * 0.006),
            t * 2.2,
            88,
            ("0f1325", "111429", "151832", "1a1e39"),
        )
    layer = cv.GaussianBlur(p.rgba(), (7, 7), 1.34)
    _over(im[562:], layer)


def sky(t):
    """Return a new full-resolution, interleaved RGB frame at film time t."""
    if t < 39:
        im = _before_dawn().copy()
        _beacon(im, t)
        _reeds(im, t)
    elif t < 44:
        im = _heavens(7).copy()
        _break_of_day(im, t)
        _outflow(im, t)
        _over(im[752:, :1024], _balcony())
    elif t < 52:
        im = _heavens(8).copy()
    else:
        im = _heavens(9).copy()
    return im
