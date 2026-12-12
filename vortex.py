"""The Last Page, VI. The bindings give way."""

from functools import lru_cache
from math import atan2, cos, exp, hypot, pi, sin, tau

import cairo
import cv2 as cv
import numpy as np

W, H = 2048, 1152
AA = cv.LINE_AA


def _sat(x):
    return max(0.0, min(x, 1.0))


def _mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def _tone(c, s):
    return tuple(int(x * s) for x in c)


def _path(a, pts, c, w=1):
    cv.polylines(a, [np.asarray(pts, np.int32)], False, c, w, AA)


def _fill(a, pts, c, edge=None, w=1):
    pts = np.asarray(pts, np.int32)
    cv.fillPoly(a, [pts], c, AA)
    if edge is not None:
        cv.polylines(a, [pts], True, edge, w, AA)


def _paint(a, rng, strength=1.0):
    h, w = a.shape[:2]
    n = np.zeros((h, w), np.float32)
    for scale, amt in ((83, 6), (30, 4), (10, 3), (4, 2), (1, 1.9)):
        d = rng.standard_normal((h // scale, w // scale), dtype=np.float32)
        n += cv.resize(d, (w, h), interpolation=cv.INTER_CUBIC) * amt
    for _ in range(93):
        x, y = rng.integers(0, [w, h])
        cv.ellipse(
            n, (int(x), int(y)), (63, 13), float(rng.uniform(0, 180)), 0, 360, float(n[y, x] + rng.normal(0, 4)), -1
        )
    n = np.clip(n * strength + 64, 0, 255).astype("uint8")
    return cv.addWeighted(a, 1.0, cv.cvtColor(n, cv.COLOR_GRAY2RGB), 1.0, -64)


@lru_cache(1)
def _bindings():
    rng = np.random.default_rng(4622)
    rand = lambda a, b: int(rng.integers(a, b))
    w, h = 4200, 2240
    a = np.full((h, w, 3), (13, 15, 33), np.uint8)
    ink = (13, 12, 27)
    pigments = [
        (77, 44, 53),
        (48, 55, 76),
        (44, 68, 73),
        (91, 65, 57),
        (40, 36, 59),
        (63, 41, 59),
        (117, 58, 55),
        (67, 79, 83),
        (129, 110, 91),
        (36, 42, 64),
        (79, 91, 109),
        (81, 53, 51),
    ]
    for y in range(136, h, 160):
        for col in range(0, w, 600):
            x = col + 25
            while x < col + 558:
                b = min(rand(13, 44), col + 576 - x)
                top = y - rand(82, 133)
                bottom = y + rand(-2, 2)
                lean = rand(-3, 4) if rng.random() < 0.89 else rand(-16, 18)
                offset = x + lean
                c = _tone(pigments[rand(0, len(pigments))], rng.uniform(0.63, 1.26))
                hi = _mix(c, (195, 180, 148), rng.uniform(0.16, 0.44))
                gold = _mix(c, (244, 185, 107), rng.uniform(0.23, 0.81))
                dark = _tone(c, 0.46)

                def point(u, z, x=x, lean=lean, bottom=bottom, top=top):
                    return int(x + lean * (bottom - z) / (bottom - top) + u), z

                _fill(
                    a,
                    [(x, bottom), (offset, top), (offset + b // 2, top - 2), (offset + b, top), (x + b, bottom)],
                    c,
                    ink,
                    2,
                )
                _fill(
                    a,
                    [
                        point(u, z)
                        for u, z in ((b * 0.76, top), (b - 1, top + 2), (b - 2, bottom), (b * 0.7, bottom))
                    ],
                    _tone(c, 0.69),
                )
                _path(a, [point(3, top + 1), point(2, bottom - 3)], hi, rand(1, 3))
                _path(a, [point(b - 2, top), point(b - 2, bottom)], dark, 2)
                if rng.random() < 0.74:
                    for z in (top + 8, top + 14, bottom - 11, bottom - 7):
                        _path(a, [point(2, z + 1), point(b - 2, z + 2)], dark, 2)
                        _path(a, [point(3, z), point(b - 4, z + 1)], gold)
                z = top + rand(17, 27)
                if b > 19:
                    if rng.random() < 0.48:
                        _fill(
                            a,
                            [point(u, j) for u, j in ((4, z), (b - 5, z), (b - 5, z + 23), (4, z + 23))],
                            _tone(c, 0.71),
                            gold,
                        )
                    for j in range(z + 5, z + 20, 4):
                        _path(a, [point(rand(5, 8), j), point(b - rand(6, 10), j)], gold)
                m = b // 2
                if rng.random() < 0.66:
                    _path(
                        a,
                        [point(m + u, bottom + v) for u, v in [(0, -22), (-4, -28), (0, -34), (4, -28), (0, -22)]],
                        gold,
                    )
                for _ in range(rand(2, 12)):
                    i, j = rand(2, b - 2), rand(top + 1, bottom - 2)
                    _path(
                        a, [point(i, j), point(i + rand(-3, 3), j + rand(1, 5))], hi if rng.random() < 0.4 else dark
                    )
                x += b + 1 + max(0, lean - 3)
        for dy, color, thick in [
            (0, ink, 5),
            (4, (78, 47, 48), 11),
            (2, (152, 101, 75), 2),
            (7, (104, 71, 54), 3),
            (16, (43, 31, 44), 12),
            (13, (85, 54, 49), 2),
            (21, (97, 69, 61), 2),
            (23, ink, 3),
        ]:
            cv.line(a, (0, y + dy), (w, y + dy), color, thick)
        for j in range(180):
            x, z = rand(0, w), y + rand(3, 19)
            _path(a, [(x, z), (x + rand(8, 97), z + rand(-1, 2))], (rand(55, 130), 56, 52))
    for x in range(0, w + 1, 600):
        for dx, width, c in [
            (0, 47, ink),
            (0, 39, (65, 41, 44)),
            (-16, 4, (147, 96, 65)),
            (-5, 15, (34, 26, 40)),
            (5, 5, (106, 67, 53)),
            (13, 3, (125, 75, 54)),
        ]:
            cv.line(a, (x + dx, 0), (x + dx, h), c, width)
        for y in range(-16, h, 320):
            for j, width in [(-12, 43), (-6, 57), (5, 63), (12, 54), (19, 44)]:
                cv.line(a, (x - width // 2, y + j), (x + width // 2, y + j), (40, 29, 36), 8)
                cv.line(a, (x - width // 2, y + j), (x + width // 2, y + j), (159, 105, 66), 2)
    return _paint(a, rng, 0.73)


def _glazes(a, light, tint, fog):
    for ch in range(3):
        c = a[:, :, ch].astype(np.float32)
        c = c * light[ch] + tint[ch]
        a[:, :, ch] = np.clip(c * (1 - fog) + fog * (85, 141, 196)[ch], 0, 255).astype(np.uint8)


@lru_cache(1)
def _gallery():
    rng = np.random.default_rng(4938)
    a = np.full((H, W, 3), (23, 36, 62), np.uint8)
    shelves = _bindings()
    f = 1220.0
    k = np.array([[f, 1580, 0], [0, 674, -f], [0, 1.0, 0]])
    for side in (1, -1):
        p0 = np.array([1.25 * side, 0.58, 3.25])
        plane = np.column_stack(([0, 0.0026, 0], [0, 0, -0.0026], p0))
        m = k @ plane
        cv.warpPerspective(shelves, m, (W, H), dst=a, borderMode=cv.BORDER_TRANSPARENT)
    for x in (1456, 1693):
        for d, width, c in (
            (0, 34, (13, 17, 34)),
            (-4, 19, (51, 57, 77)),
            (4, 8, (85, 75, 80)),
            (7, 2, (175, 127, 83)),
        ):
            cv.line(a, (x + d, 0), (x + d, H), c, width)
    for y in (203, 224, 701, 711, 766, 988):
        for d, width, c in ((0, 16, (13, 17, 34)), (-3, 5, (82, 70, 70)), (-5, 2, (175, 127, 83))):
            cv.line(a, (1440, y + d), (1714, y + d), c, width)
    for x in range(1474, 1692, 31):
        _path(a, [(x, 764), (x, 724), (x + 15, 709), (x + 30, 724), (x + 30, 764)], (104, 100, 90), 4)
    for x in (1485, 1534, 1583, 1632):
        for d, c in ((0, (8, 12, 22)), (5, (56, 44, 41)), (10, (30, 28, 34))):
            _fill(
                a,
                [
                    (x + d, 970),
                    (x + d, 833),
                    (x + 9 + d, 803),
                    (x + 22, 787 + d),
                    (x + 35 - d, 803),
                    (x + 44 - d, 833),
                    (x + 44 - d, 970),
                ],
                c,
            )
    for i in range(4):
        _ivy(a, 637 + i, (340 + i * 11, 284 + i * 4), 1.47 + i * 0.16, 10 + i * 7, 1.18)
        _ivy(a, 932 + i, (969 + i * 6, 483 + i * 2), 1.13 + i * 0.23, 9 + i * 5, 0.70)
    for r, c, w in ((115, (14, 12, 29), 17), (108, (146, 123, 108), 4), (101, (8, 12, 30), 6)):
        cv.ellipse(a, (1575, 351), (r, r), 0, 180, 360, c, w, AA)
    for x in (1500, 1556, 1612):
        _fill(
            a,
            [(x, 687), (x, 323), (x + 6, 286), (x + 24, 258), (x + 41, 286), (x + 47, 323), (x + 47, 687)],
            (154, 207, 241),
            (39, 49, 77),
            5,
        )
        for y in range(295, 575, 55):
            _path(a, [(x + 1, y), (x + 46, y + 55), (x + 1, y + 110)], (82, 116, 158), 2)
            _path(a, [(x + 46, y), (x + 1, y + 55), (x + 46, y + 110)], (82, 116, 158), 2)
            _path(a, [(x, y), (x + 46, y)], (38, 62, 94), 3)
    y, x = np.mgrid[:H, :W].astype(np.float32)
    z = np.maximum(1.0, 1525 / np.maximum(1, abs(x - 1580)))
    fog = 1 - np.exp(-np.maximum(0, z - 0.8) * 0.098)
    fog = np.minimum(fog, 0.58)
    fog[(x > 1495) & (x < 1660) & (y < 688) & (y > 257)] *= 0.31
    warm = np.exp(-(((x - 602) / 559) ** 2) - ((y - 920) / 492) ** 2)
    shaft = np.clip(1 - abs((y - 412) + (x - 1520) * 0.48) / (125 + abs(x - 1520) * 0.17), 0, 1)
    shaft += np.exp(-(((x - 1580) / 346) ** 2) - ((y - 450) / 392) ** 2)
    _glazes(
        a,
        (0.70 + warm * 0.65, 0.82 + warm * 0.35, 1.05 + warm * 0.05),
        (4 + shaft * 30 + warm * 19, 9 + shaft * 64, 19 + shaft * 102),
        fog,
    )
    return _paint(a, rng, 0.44)


def _quill(a, left, right, c, seed, pressure=1):
    x, y = left
    u, v = right[0] - x, right[1] - y
    steps = max(3, int(hypot(u, v) * 0.4))
    line = []
    for i in range(steps):
        d = i / steps
        n = (0.54 * sin(seed * 3.7 + i * 5.38) + 0.48 * sin(i * 1.3) + 0.42 * sin(i * 0.3)) * 1.12
        line.append((x + u * d - v * n / steps, y + v * d + u * n / steps))
        if i % 10 == 7:
            _path(a, line, c, pressure)
            line = []
    if line:
        _path(a, line, c, pressure)


def _on_fold(a, tri, mark, key):
    x, y = tri[0]
    u, v = tri[1][0] - x, tri[1][1] - y
    s, t = tri[2][0] - x, tri[2][1] - y
    if abs(u * t - v * s) < 1300:
        return

    def at(i, j):
        return x + i * u + j * s, y + i * v + j * t

    for j in range(7):
        y0 = 0.21 + j * 0.061
        _quill(a, at(0.12, y0), at((0.85 - y0) * (0.87 + 0.16 * sin(j * 28 + key)), y0), mark, key + j)


def _paper(a, x, y, size, angle, flap, fold, key, sun=0.0, depth=0.0):
    if x < -size * 1.6 or y < -size * 1.6 or x > W + size * 1.6 or y > H + size * 1.6:
        return
    ca = cos(angle) * size * 0.01
    sa = sin(angle) * size * 0.01
    stretch = 0.79 + 0.21 * sin(key * 17.0)
    if fold < 0.85:
        stretch *= 0.76 + 0.36 * cos(flap * 0.62)

    def p(u, v):
        v *= stretch
        return int(x + ca * u - sa * v), int(y + sa * u + ca * v)

    shadow = _mix((110, 134, 167), (201, 123, 74), sun)
    paper = _mix((255, 237, 202), (187, 214, 230), 0.38 + 0.35 * sin(key * 9.0 + 0.7))
    paper = _mix(paper, (255, 250, 208), sun)
    paper = _mix(paper, (151, 187, 220), depth * 0.51 * (1 - sun))
    if key % 13 == 1:
        paper = _mix(paper, shadow, 0.46)
    light = _mix(paper, (255, 255, 239), 0.76)
    grey = _mix(paper, shadow, 0.57)
    ink = _mix((39, 41, 68), (131, 77, 43), sun) if size > 38 else None
    width = max(1, int(size * 0.011))
    tip = 6 * sin(key * 8.0)
    if fold < 0.85:
        curl = sin(flap) * 29
        bend = cos(flap + key) * 12
        f = fold
        plist = [
            p(-91, -49 + curl),
            p(-63, -72 + curl * 0.53),
            p(-21, -81 - bend),
            p(39, -73 - f * 36),
            p(86, -72 + curl * 0.51),
            p(79 - f * 24, 48 + curl),
            p(39, 53 + curl * 0.63),
            p(-18, 58 - bend),
            p(-58, 71),
            p(-86, 78 + curl),
        ]
        _fill(a, plist, paper, ink, width)
        _fill(a, [plist[0], plist[1], plist[2], p(-18, 58 - bend), plist[8], plist[9]], grey)
        _path(a, plist[:5], light, width)
        if size > 34:
            mark = _mix(shadow, (44, 33, 56), 0.44)
            for j in range(5 + key % 5):
                v = -51 + j * 10
                if size > 68:
                    _quill(a, p(-56, v + curl * 0.4), p(-18, v - bend * 0.73), mark, j + key)
                    _quill(a, p(-18, v - bend * 0.73), p(21 + 14 * sin(j + key), v - bend * 0.41), mark, j)
                    if size > 105:
                        _quill(a, p(41, v - 2), p(56 + 5 * sin(j * 13), v + curl * 0.22), mark, j)
                else:
                    _path(
                        a,
                        [p(-56, v + curl * 0.50), p(-18, v - bend * 0.73), p(14 + j % 3 * 9, v - bend * 0.56 + 1)],
                        mark,
                    )
            _fill(a, [plist[5], p(34, 53 + curl * 0.6), p(82 - f * 21, 11 + curl * 0.82)], light, shadow, width)
        if f > 0.08:
            _fill(a, [plist[9], p(44, 1), p(-59 * f, -38 * f)], shadow, ink, width)
            _fill(a, [plist[4], p(47, 9), p(-51, -94 * f)], light, ink, width)
        return
    beat = sin(flap)
    if size < 13:
        _fill(
            a,
            [
                p(-113, -96 * beat),
                p(8, -17),
                p(91, -20),
                p(31, 10),
                p(-25, 91 * beat + 28),
                p(-14, 20),
                p(-93, 12),
                p(-24, -3),
            ],
            paper,
        )
        return
    rear = 0.64 * sin(flap + 0.78) + 0.59
    far = [
        p(-47, 8),
        p(-83, -39 * rear),
        p(-64, -39 * rear),
        p(-90 + tip, -101 * rear),
        p(-32, -79 * rear),
        p(2, -58 * rear),
        p(22, -10),
        p(16, 2),
    ]
    _fill(a, far, grey, ink, width)
    _fill(a, [far[3], far[4], far[5], p(-35, -49 * rear)], light)
    _fill(a, [far[5], p(-38, -50 * rear), p(-3, -2)], shadow)
    lower = p(-6, 19)
    body = [
        p(-121, 31 + tip),
        p(-69, 2),
        p(-119, -5),
        p(-40, -7),
        p(12, -15),
        p(46, -29),
        p(62, -27),
        p(73, -18),
        p(98, -15),
        p(58, -6),
        p(30, 13),
        lower,
        p(-53, 8),
    ]
    _fill(a, body, paper, ink, width)
    _fill(a, [body[0], body[1], p(21, -4), lower, body[-1]], shadow)
    _fill(a, [p(12, -14), body[5], body[6], body[7], p(44, -18), p(19, 2)], light)
    _fill(a, [body[7], body[8], body[9]], (162, 95, 53))
    if size > 44:
        cv.circle(a, p(55, -19), max(1, int(size * 0.022)), (46, 30, 46), -1, AA)
        if size > 135:
            cv.circle(a, p(56, -20), max(1, int(size * 0.006)), light, -1, AA)
            _path(a, [p(37, -12), p(42, -8), p(47, -10)], grey, 2)
            _path(a, [p(-98, 18 + tip * 0.6), p(-53, 7), p(-16, 13)], grey)
            _path(a, [body[5], body[6], body[7]], light)
        _path(a, [body[1], p(-5, 4), p(18, 1)], ink)
    arm = 70 * beat
    wrist = 85 * sin(flap - 0.64)
    base = p(23, 0)
    elbow = p(26 + 15 * beat, -arm - 7)
    high = p(-14 + tip, -arm - wrist - 15)
    mid = p(-29, -arm + 3)
    notch = p(-61, -arm - wrist * 0.52 - 8)
    wing = [
        base,
        elbow,
        high,
        p(-33, -arm - wrist * 0.54 - 8),
        notch,
        p(-48, -arm - wrist * 0.25),
        p(-72, -arm - wrist * 0.32 + 9),
        p(-58, -arm + 14),
        p(-44, -arm * 0.32 + 7),
        p(-36, 5),
    ]
    if abs(beat) < 0.34:
        wing[4] = p(-72, -arm - 4)
        wing[6] = p(-95, -arm + 6)
    _fill(a, wing, light if beat > 0 else paper, ink, width)
    _fill(a, [wing[2], wing[3], wing[4], wing[5], mid, elbow], grey)
    _fill(a, [mid, wing[5], wing[6], wing[7], wing[8], wing[9], base], grey if beat > 0 else shadow)
    _path(a, [high, elbow, base], light, width)
    if size > 42:
        _path(a, [wing[4], mid, base], shadow)
        _path(a, [mid, elbow], shadow)
        if size > 94:
            mark = _mix(grey, (70, 47, 66), 0.59)
            _on_fold(a, [mid, base, wing[9]], mark, key)
            _on_fold(a, [wing[3], elbow, high], mark, key + 9)
            _path(a, [wing[7], mid, base], light)
            if size > 130:
                bx, by = elbow
                ax, ay = high
                _fill(
                    a, [high, (ax * 0.7 + bx * 0.30, ay * 0.7 + by * 0.30), wing[3]], _mix(grey, light, 0.7), grey
                )
                _path(a, [wing[7], wing[8], wing[9]], shadow)
                _path(a, [far[3], far[4], far[5]], light, width)
                _on_fold(a, [far[4], far[5], far[3]], mark, key)


_O = 1430
_LENS = 1250.0
_ROOF = 53.0
_EYE = (0.81, -0.35)
_CAP = (_O - round(_LENS * _EYE[0] / _ROOF), _O - round(_LENS * _EYE[1] / _ROOF))
_R = 138


def _project(r, theta, z):
    k = _LENS / z
    return _O + k * (r * cos(theta) - _EYE[0]), _O + k * (r * sin(theta) - _EYE[1])


def _copper(a, center, radius):
    x, y = center

    def pt(r, t):
        return round(x + r * cos(t)), round(y + r * sin(t))

    ink = (22, 27, 42)
    for i in range(32):
        t = i * pi / 16
        end = t + pi / 16
        c = _mix((43, 66, 86), (109, 144, 156), 0.48 + 0.32 * sin(t + 1.2) + 0.17 * sin(i * 1.76))
        _fill(a, [pt(radius - 2, t), pt(radius + 35, t), pt(radius + 35, end), pt(radius - 2, end)], c, ink)
        _path(a, [pt(radius + 5, t + 0.01), pt(radius + 34, t + 0.01)], (170, 193, 179))
        cv.circle(a, pt(radius + 13, t + 0.08), 2, (212, 167, 102), -1, AA)
    for r, c, w in [
        (36, ink, 7),
        (34, (181, 136, 90), 1),
        (26, ink, 4),
        (24, (249, 195, 131), 1),
        (4, ink, 6),
        (0, (213, 160, 104), 2),
        (-2, (43, 66, 85), 4),
    ]:
        cv.circle(a, center, radius + r, c, w, AA)


def _stairs(a):
    s = 2 * len(a)
    buf = np.zeros((s, s, 4), np.uint8)
    surf = cairo.ImageSurface.create_for_data(buf, cairo.FORMAT_ARGB32, s, s)
    ctx = cairo.Context(surf)
    ctx.scale(2, 2)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    rng = np.random.default_rng(39451)
    lights = []

    def color(c):
        ctx.set_source_rgb(c[0] / 255, c[1] / 255, c[2] / 255)

    def draw(pts, c, w=None):
        ctx.move_to(*pts[0])
        for v in pts[1:]:
            ctx.line_to(*v)
        if w is None:
            ctx.close_path()
            color(c)
            ctx.fill()
        else:
            color(c)
            ctx.set_line_width(w)
            ctx.stroke()

    ink = (12, 14, 29)
    da, dz = tau / 59, 0.177
    for i in range(272, -1, -1):
        t = -0.68 + da * i
        z = 4.6 + dz * i
        scale = _LENS / z
        lit = 0.57 + 0.25 * cos(t + 2) + 0.18 * sin(t * 5 + 0.6)
        gilt = _mix((93, 63, 52), (248, 186, 107), lit)
        cool = _mix((47, 57, 85), (135, 176, 209), lit)
        wood = _mix((29, 23, 43), (126, 82, 63), lit * rng.uniform(0.44, 0.85))

        def p(u, r, h=0, t=t, z=z):
            return _project(r, t + u * da, z + h)

        def band(start, end, c, h=0):
            draw([p(0, start, h), p(1.01, start, h), p(1.01, end, h), p(0, end, h)], c)

        band(4.28, 5.88, ink, -0.024)
        band(4.29, 5.87, wood)
        band(4.51, 5.58, _tone(wood, 0.78))
        band(4.38, 4.42, gilt)
        band(4.52, 4.55, ink)
        band(5.60, 5.66, ink)
        for _ in range(9):
            u, r = rng.uniform(0.03, 0.96), rng.uniform(4.45, 5.48)
            draw(
                [p(u, r), p(u + 0.018, r + 0.06), p(u, r + rng.uniform(0.07, 0.33))],
                _tone(wood, rng.uniform(0.52, 1.31)),
                scale * 0.005,
            )
        draw([p(0.02, 4.31), p(0.02, 5.88)], ink, scale * 0.036)
        draw([p(0.081, 4.46), p(0.081, 5.81)], _tone(gilt, 0.64), scale * 0.008)
        draw([p(0, 4.30), p(1, 4.30), p(1, 4.30, 0.24), p(0, 4.30, 0.24)], (28, 20, 35))
        for h, width, c in ((-0.025, 0.04, ink), (0.014, 0.015, gilt), (0.10, 0.045, wood), (0.18, 0.026, gilt)):
            draw([p(0, 4.28, h), p(1.03, 4.28, h)], c, scale * width)

        def rail(u, h, r=4.24):
            return p(u, r, h + u * dz)

        for u in (0, 0.5):
            thick = 0.044 if i % 4 or u else 0.097
            draw([rail(u, 0.16), rail(u, 1.3)], ink, thick * scale)
            draw([rail(u + 0.024, 0.14), rail(u + 0.024, 1.29)], _tone(gilt, 0.62), thick * 0.29 * scale)
            for h in (0.30, 0.94, 1.13):
                draw([rail(u - 0.069, h), rail(u + 0.063, h)], wood, scale * 0.063)
                draw([rail(u - 0.073, h - 0.025), rail(u + 0.065, h - 0.025)], gilt, scale * 0.011)
        for sign in (-1, 1):
            ctx.move_to(*rail(0.5, 0.32))
            ctx.curve_to(
                *rail(0.5 + sign * 0.6, 0.69), *rail(0.5 + sign * 0.59, 1.05), *rail(0.5 + sign * 0.23, 0.93)
            )
            ctx.curve_to(
                *rail(0.5 + sign * 0.03, 0.88), *rail(0.5 + sign * 0.2, 0.67), *rail(0.5 + sign * 0.24, 0.8)
            )
            color(_tone(gilt, 0.63))
            ctx.set_line_width(scale * 0.018)
            ctx.stroke()
        for h, width, c in (
            (1.07, 0.049, ink),
            (1.09, 0.012, gilt),
            (1.27, 0.14, ink),
            (1.29, 0.085, wood),
            (1.32, 0.016, gilt),
            (1.36, 0.012, cool),
        ):
            draw([rail(-0.008, h), rail(1.01, h)], c, scale * width)
        if i % 9 == 0:
            draw([rail(0, 1.28), rail(0, 1.89)], ink, 0.06 * scale)
            ctr = rail(0, 1.66)
            lights.append((*ctr, scale))
            for rad, h, c in ((0.108, 1.39, wood), (0.087, 1.89, gilt), (0.041, 2.02, gilt)):
                ctx.arc(*rail(0, h), rad * scale, 0, tau)
                color(c)
                ctx.fill()
            draw(
                [
                    rail(0, 1.98),
                    rail(-0.37, 1.79),
                    rail(-0.3, 1.52),
                    rail(0, 1.4),
                    rail(0.3, 1.52),
                    rail(0.37, 1.79),
                ],
                ink,
            )
            draw([rail(-0.27, 1.77), rail(-0.196, 1.54), rail(0.21, 1.54), rail(0.27, 1.77)], (255, 199, 108))
            draw([rail(0, 1.56), rail(0, 1.73)], (255, 251, 193), 0.078 * scale)
    surf.flush()
    tile = cv.resize(buf, (len(a), len(a)), interpolation=cv.INTER_LANCZOS4)
    mask = cv.cvtColor(255 - tile[:, :, 3], cv.COLOR_GRAY2RGB)
    cv.add(cv.multiply(a, mask, scale=1.0 / 255), tile[:, :, :3], dst=a)
    return lights


def _ivy(a, seed, anchor, delta, length, scale):
    rng = np.random.default_rng(seed)
    x, y = anchor
    k = max(1, round(scale * 1.5))
    d = delta
    for i in range(length):
        d += rng.uniform(-0.32, 0.32)
        v, u = cos(d) * scale, sin(d) * scale
        xx, yy = x + 14 * v, y + 14 * u
        _path(a, [(x, y), (xx, yy)], (18, 23, 38), k + 1)
        _path(a, [(x + scale, y), (xx + scale, yy)], (94, 81, 63), k)
        if rng.random() < 0.8:
            t = (1 - 2 * (i % 2)) * rng.uniform(0.84, 1.45) + d
            form = rng.uniform(0.51, 1.53) * scale

            def p(r, h, x=x, y=y, t=t, form=form):
                return x + (cos(t) * r - sin(t) * h) * form, y + (sin(t) * r + cos(t) * h) * form

            shade = _mix((13, 27, 43), (64, 109, 96), rng.uniform(0.3, 0.89))
            _fill(
                a,
                [p(0, 0), p(3, 9), p(9, 7), p(18, 10), p(15, 6), p(27, 0), p(13, -4), p(13, -8), p(6, -10)],
                shade,
                (16, 23, 37),
                k,
            )
            _fill(a, [p(2, 0), p(5, 6), p(16, 6), p(23, 0)], _tone(shade, 0.61))
            _path(a, [p(4, 0), p(16, 0), p(20, 1)], _mix(shade, (161, 167, 126), 0.36))
        x, y = xx, yy


@lru_cache(1)
def _tower():
    size = _O * 2
    a = np.empty((size, size, 3), np.uint8)
    books = _bindings()
    u = (np.arange(size, dtype=np.float32) - _O) / _LENS
    for start in range(0, size, 128):
        v = u[start : start + 128, None]
        b = _EYE[0] * u + _EYE[1] * v
        c = np.maximum(1e-8, u * u + v * v)
        z = (np.sqrt(b * b + c * (6.7**2 - _EYE[0] ** 2 - _EYE[1] ** 2)) - b) / c
        th = np.arctan2(v * z + _EYE[1], u * z + _EYE[0])
        tex = cv.remap(books, th * (4200 * 3 / tau), -z * 310, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)
        val = 0.57 + 0.18 * np.cos(th * 3 + 1.9) + 0.14 * np.sin(z * 1.32)
        _glazes(tex, (val * 0.82, val * 0.91, val * 1.13), (3, 6, 16), 0)
        a[start : start + 128] = tex
    _copper(a, _CAP, _R)
    lights = _stairs(a)
    for i in (9, 13, 14, 18, 29, 35, 41, 52, 53, 55, 68, 83, 84, 92, 120):
        t, z = -0.68 + tau / 59 * i, 4.6 + 0.177 * i
        for j in range(3):
            _ivy(
                a,
                i * 11 + j,
                _project(4.24, t + j * 0.024, z + 0.94),
                t + 0.67 - j * 0.5,
                8 + (i * j) % 15,
                9.0 / z,
            )
    rng = np.random.default_rng(92628)
    a = _paint(a, rng, 0.54)
    for start in range(0, size, 128):
        patch = a[start : start + 128]
        v = u[start : start + 128, None]
        r = np.maximum(0.04, np.hypot(u, v))
        th = np.arctan2(v, u)
        beam = np.maximum(0, np.cos(th - 2.26)) ** 12
        beam += 0.63 * np.maximum(0, np.cos(th + 0.54)) ** 36
        stripe = 0.71 + 0.13 * np.sin(29 * th) + 0.13 * np.cos(43 * th + 1) + 0.03 * np.sin(78 * th)
        beam *= stripe
        glow = np.exp(-r * 3.3)
        fog = 1 - np.exp(-np.maximum(0, 4.75 / r - 4.8) * 0.025)
        _glazes(patch, (1.0, 1.0, 1.0), (beam * 14 + glow * 2, beam * 42 + glow * 28, beam * 68 + glow * 48), fog)
    for x, y, k in lights:
        s = round(k * 0.9)
        l, t, b, r = max(0, round(x) - s), max(0, round(y) - s), min(size, round(y) + s), min(size, round(x) + s)
        if l >= r or t >= b:
            continue
        yy, xx = np.ogrid[t:b, l:r]
        d = np.exp(-np.hypot(xx - x, yy - y) * 4.8 / s)
        cv.add(a[t:b, l:r], (d[:, :, None] * [234, 107, 28]).astype(np.uint8), dst=a[t:b, l:r])
    _iris(a, _CAP, round(_R * 0.83), 0.0)
    return a


def _unbind(a, x, y, r, angle, opened, seed, flutter):
    if x < -2 * r or x > W + 2 * r or y < -2 * r or y > H + 2 * r:
        return
    ca, sa = cos(angle) * r, sin(angle) * r

    def p(u, v):
        u += v * 0.23 * sin(seed * 3.48)
        v *= 0.77 + 0.24 * cos(seed * 2.17)
        return round(x + ca * u - sa * v), round(y + sa * u + ca * v)

    hide = [(92, 54, 59), (60, 67, 78), (92, 63, 63), (46, 78, 79), (121, 45, 40)][seed % 5]
    ink = (36, 24, 43)
    gold = (217, 152, 80)
    width = max(1, round(r * 0.009))
    spine = (0.36, -0.72)
    _fill(a, [p(-0.08, 0.13), p(*spine), p(0.44, -0.77), p(0.08, 0.15)], hide, ink, width)
    for sign in (-1, 1):
        arc = 0.15 + opened * 1.49
        u, v = sign * sin(arc), -cos(arc)
        corners = [p(0, 0), p(u, v), p(u + 0.36, v - 0.72), p(*spine)]
        _fill(a, [corners[0], corners[1], p(u, v + 0.102), p(0, 0.14)], hide, ink, width)
        _path(a, [p(0, 0.062), p(u, v + 0.042)], gold, width)
        _fill(a, corners, hide, ink, width)
        n = 6 if r > 116 else 3
        for j in range(n):
            amt = j / n
            t = 0.08 + opened * (1.48 - (amt**3) * 2.1) + 0.09 * amt * sin(flutter + sign)
            wu, wv = sign * sin(t) * 0.93, -cos(t) * 0.93
            lift = 0.17 * opened + 0.055 * sin(flutter + amt * 4.0)

            def page(k, l, wu=wu, wv=wv, lift=lift):
                return p(wu * k + l * 0.36, wv * k - 0.72 * l - sin(k * pi) * lift)

            pts = [page(k / 7, 1.0) for k in range(8)]
            pts += [page(k / 7, 0) for k in range(7, -1, -1)]
            c = _mix((131, 134, 148), (248, 224, 180), amt)
            if j == n - 1:
                c = (246, 235, 205) if sign == 1 else (214, 210, 195)
            _fill(a, pts, c, (77, 67, 84), width)
            _path(a, pts[7:10], (251, 229, 183), width)
            if j == n - 1 and r > 71:
                for line in range(6 + seed % 4):
                    v = 0.18 + line * 0.076
                    if r > 150:
                        _quill(a, page(0.20, v), page(0.48, v), (130, 108, 94), seed + line)
                        _quill(a, page(0.48, v), page(0.77 - 0.039 * (line % 3), v), (130, 108, 94), seed + line)
                    else:
                        _path(
                            a,
                            [page(0.20, v), page(0.40, v), page(0.51, v), page(0.77 - 0.048 * (line % 3), v)],
                            (133, 114, 102),
                        )
    _fill(a, [p(-0.1, 0), p(0.09, 0), p(0.1, 0.11), p(0, 0.155), p(-0.11, 0.11)], hide, ink, width)
    _path(a, [p(-0.06, 0.032), p(0.06, 0.036)], gold, width)


@lru_cache(1)
def _seeds():
    return np.random.default_rng(42218).random((1800, 8)).tolist()


def _burst(t):
    q = t - 32.0
    A = _seeds()
    roll = 8 + 5 * sin(q * 1.55) + 1.5 * sin(q * 55) * exp(-q * 6)
    m = cv.getRotationMatrix2D((980, 575), roll, 1.28 + 0.09 * q)
    m[:, 2] += (q * 25 - 62, 103 * q - 73)
    a = cv.warpAffine(_gallery(), m, (W, H), borderMode=cv.BORDER_REFLECT_101)
    for i, (d, s, u, v, r, k, h, j) in enumerate(A[:98]):
        time = q - 0.15 * u
        if time <= 0:
            continue
        z = 0.26 + 0.74 * (i / 98) ** 2
        x = 1570 + (1 if d > 0.69 else -1) * (1300 * z)
        y = 674 + (int(v * 8) - 4.27) * 406 * z
        x, y = m[0, 0] * x + m[0, 1] * y + m[0, 2], m[1, 0] * x + m[1, 1] * y + m[1, 2]
        spread = (1 - exp(-time * 3.9)) * z * (97 + 1386 * k)
        x += spread * (-1 if d > 0.69 else 1)
        y += z * (time**2 * 385 - time * (h * 921 + 153))
        size = z * (72 + 123 * j) * (0.56 + _sat(time * 4)) * _sat(time * 11)
        _unbind(a, x, y, size, (r - 0.55) * 1.7 + time * (s - 0.56) * 3.7, _sat(time * (2.7 + 3 * k)), i, time * 21)
    for i, (d, k, u, v, r, h, l, j) in enumerate(A[110:930]):
        if i % 4 == 0:
            continue
        time = q - (0.04 + 0.63 * k**1.6)
        if time <= 0:
            continue
        z = 0.055 + 0.84 * (i / 820) ** 2.9
        x = 1463 + (1 if d > 0.77 else -1) * (2010 * z)
        y = 629 + z * (1730 * (v - 0.41))
        amp = 215 + 1270 * z
        x += (1 - exp(-time * 1.39)) * amp * ((-1 if d > 0.77 else 1) * (r + 0.12) * 1.73)
        x += amp * 0.26 * sin(time * 3.1 + l * tau)
        y -= amp * (time * (u + 0.46) - 0.31 * sin(time * 3.7 + h * tau))
        y += 225 * q
        b = _sat((time - 0.18 - l * 0.58) * 4.2)
        size = (12 + z * 106) * (0.24 + j) * min(1, time * 8)
        f = int(time * 12 + h * 4) * 0.69
        theta = atan2(
            -u - 0.35 + 0.88 * cos(time * 3.7 + h * tau),
            (0.4 + r) * (-1 if d > 0.77 else 1) + 0.72 * cos(time * 3.1 + l * tau),
        )
        theta += (1 - b) * (k - 0.5) * 5.6
        _paper(a, x, y, size, theta, f, b, i, depth=0.93 * (1 - z))
    burst = q * 6 * exp(1 - q * 6)
    if q < 0.76:
        rays = np.zeros((288, 512, 3), np.uint8)
        for i, (d, s, u, v, r, k, h, j) in enumerate(A[:257]):
            th = tau * r
            ri = 140 + 1160 * (q * 0.56 + d * 0.74)
            x, y = (1220 + ri * cos(th)) * 0.25, (534 + ri * sin(th)) * 0.25
            if i % 5 == 0:
                l = (28 + 116 * s) * burst
                _path(rays, [(x, y), (x + l * cos(th), y + l * sin(th))], (79, 81, 103))
            else:
                cv.circle(rays, (int(x), int(y)), 1, (178, 157, 109), -1, AA)
        cv.addWeighted(a, 1.0, cv.resize(rays, (W, H)), 0.59 * burst, 6.0 * burst, dst=a)
    for i, (x, y, r, v, h) in enumerate(
        (
            (780, 1049, 350, 0.28, 0.9),
            (1313, 790, 253, -0.3, 1.19),
            (430, 690, 210, -0.55, 1.44),
            (1062, 1105, 306, 0.2, 1.7),
        )
    ):
        t0 = q - h + 0.8
        if t0 < 0:
            continue
        b = _sat((t0 - 0.44) * 5)
        _paper(
            a,
            x + (861 + 164 * i) * (t0 - 0.8),
            y - 786 * (t0 - 0.59) + 85 * sin(t0 * 6.5),
            r * _sat(t0 * 1.6),
            v - 0.68 + (1 - b) * sin(t0 * 4),
            int(t0 * 12) * (0.66 + i * 0.051) + i,
            b,
            i + 44,
        )
    return a


def _iris(a, c, r, opening, spin=0.0):
    x, y = c
    ink = (39, 47, 64)

    def pt(rad, theta):
        return round(x + rad * r * cos(theta)), round(y + rad * r * sin(theta))

    cv.circle(a, c, r + 2, (255, 242, 166) if opening else (143, 200, 238), -1, AA)
    if opening < 1:
        for i in range(12):
            t = i * pi / 6 + spin
            dt = pi / 6
            mid = t + 0.69 * (1 - opening)
            s = 0.034 + 0.967 * opening
            v = _mix((55, 87, 98), (110, 157, 169), 0.49 + 0.4 * sin(i * 2.0 + 0.45))
            pts = [pt(1, t + j * dt / 8) for j in range(9)]
            pts += [pt(s, mid + dt), pt(s, mid + dt * 0.5), pt(s, mid)]
            _fill(a, pts, v, ink, 2)
            _path(a, [pt(1, t + 0.032), pt(s, mid + 0.032)], (218, 163, 99), 2)
            for u in (0.17, 0.85):
                cv.circle(a, pt(0.916, t + u * dt), 2, (255, 216, 146), -1, AA)
            if not opening:
                _fill(
                    a,
                    [pt(0.96, t + 0.055), pt(0.96, t + 0.42), pt(0.41, t + 0.64), pt(0.29, t + 0.35)],
                    _tone(v, 0.68),
                    ink,
                )
                _fill(a, [pt(0.88, t + 0.095), pt(0.90, t + 0.38), pt(0.47, t + 0.55)], _tone(v, 0.91))
                _path(a, [pt(0.25, mid - 0.51), pt(0.93, t + 0.035)], (165, 209, 221))
                _path(a, [pt(0.51, t + 0.41), pt(0.8, t + 0.24), pt(0.87, t + 0.24)], (103, 147, 150))
                for n in range(5):
                    u0 = 0.14 + n * 0.043
                    _path(a, [pt(0.78 + n * 0.015, t + u0), pt(0.91, t + u0 - 0.041)], _tone(v, 0.76))
                _fill(
                    a,
                    [pt(0.86, t), pt(0.82, t - 0.075), pt(0.69, t), pt(0.82, t + 0.066)],
                    (58, 45, 52),
                    (164, 114, 69),
                )
                cv.circle(a, pt(0.805, t), 3, (200, 146, 88), -1, AA)
    for s, w, color in [(1.014, 6, ink), (1.033, 2, (193, 146, 95)), (1.055, 2, (61, 57, 61))]:
        cv.circle(a, c, round(r * s), color, w, AA)
    if not opening:
        for f, color, w in [
            (1.1, ink, 6),
            (1.1, (213, 170, 108), 1),
            (0.61, ink, 6),
            (0.61, (163, 117, 86), 2),
            (0.60, (206, 172, 125), 1),
            (0.35, ink, 3),
            (0.33, (172, 138, 94), 2),
            (0.28, (105, 73, 53), 4),
            (0.25, ink, -1),
        ]:
            cv.circle(a, c, round(r * f), color, w, AA)
        for j in range(48):
            u = tau * j / 48
            cv.circle(a, pt(1.073, u), 2, (208, 150, 80), -1, AA)
            if j % 2:
                cv.circle(a, pt(0.61, u), 2, (222, 167, 91), -1, AA)
        cv.circle(a, c, round(r * 0.20), (221, 173, 107), 2, AA)
        for i in range(8):
            _fill(
                a, [pt(0.05, i * pi / 4 - 0.38), pt(0.168, i * pi / 4), pt(0.05, i * pi / 4 + 0.38)], (216, 169, 98)
            )
        l = int(r * 1.16)
        patch = a[y - l : y + l, x - l : x + l]
        patch[:] = _paint(patch, np.random.default_rng(711), 0.88)


def _sunbreak(a, x, y, age):
    g = _sat(age / 0.36)
    intensity = 0.78 * g + 0.69 * exp(-(((age - 0.37) / 0.18) ** 2)) + 2.95 * _sat((age - 0.54) / 1.14) ** 2
    yy, xx = np.mgrid[0:H:4, 0:W:4].astype(np.float32)
    xx -= x
    yy -= y
    r = np.hypot(xx, yy)
    th = np.arctan2(yy, xx)
    shaft = 0.5 + 0.19 * np.sin(th * 21 + age * 2) + 0.13 * np.sin(th * 39 + age) + 0.03 * np.sin(th * 87)
    shaft += 0.83 * np.maximum(0, np.cos(th - 2.33 - age * 0.24)) ** 26
    ray = (0.24 + 0.55 * shaft) * np.exp(-r / 1227)
    ray += np.exp(-r / 354) * 1.39
    ray += 0.27 * np.exp(-((yy * 0.016) ** 2)) * np.exp(-r / 863)
    light = intensity * ray
    tint = np.empty((H // 4, W // 4, 3), np.uint8)
    for i, amount in enumerate([300, 169, 54]):
        tint[:, :, i] = np.clip(light * amount + (light**2) * 17, 0, 255)
    cv.add(a, cv.resize(tint, (W, H), interpolation=cv.INTER_LINEAR), dst=a)


def _ascend(t):
    q = t - 34.1
    age = t - 37.30
    g = _sat(age / 0.51)
    opening = 1 - (1 - g) ** 3
    jolt = g * exp(-max(0, age) * 5) * 50
    zoom = 0.99 + 0.086 * q + 0.25 * g + 0.52 * _sat(age / 1.7) ** 2
    x = round(1160 - 40 * q + jolt * sin(q * 66))
    y = round(503 + 27 * q + jolt * cos(q * 77))
    roll = 7 - 13 * q - 5 * max(age, 0) ** 2
    m = cv.getRotationMatrix2D(_CAP, roll, zoom)
    m[:, 2] += (x - _CAP[0], y - _CAP[1])
    a = cv.warpAffine(_tower(), m, (W, H), borderMode=cv.BORDER_REFLECT_101)
    if opening:
        _iris(a, (x, y), int(zoom * _R * 0.83), opening, -roll * pi / 180)
    sun = _sat(age * 3)
    A = _seeds()
    for i, (r, ang, k, v, h, u, d, b) in enumerate(A[:550]):
        th = ang * tau + q * (0.23 + 0.5 * h)
        rho = 95 + 1140 * ((r - q * 0.19) % 1)
        px, py = round(x + rho * cos(th)), round(y + rho * sin(th))
        c = _mix((145, 181, 219), (255, 214, 150), h)
        if i % 5:
            cv.circle(a, (px, py), 1, c, -1, AA)
        else:
            _path(a, [(px, py), (px + 4 * sin(th) + 3 * cos(th), py - 4 * cos(th) + 3 * sin(th))], c)
    birds = []
    for i, (r, k, h, b, l, j, d, u) in enumerate(A[550:]):
        elapsed = q + 8.65 * r - 3.76
        if elapsed < -0.68:
            continue
        travel = elapsed + 0.42 * max(0.0, age) ** 2
        radius = 1049 * exp(-travel * 0.62)
        if radius < 30:
            continue
        theta = 0.54 + travel * 2.07 - 1.03 * q + 1.62 * (h + b - 1.0) * 0.46
        if i % 8 == 0:
            theta += 2.9
        if i % 15 == 0:
            theta += 5 * j
        radius *= 0.88 + 0.24 * l
        px = x + radius * cos(theta)
        py = y + radius * sin(theta)
        size = radius * (0.026 + 0.078 * k**2) * (0.7 + 0.58 * u)
        size *= _sat((radius - 30) / 80)
        if size < 2 or px < -size or px > W + size or py < -size or py > H + size:
            continue
        birds.append((radius, i, size, theta, px, py, j, d))
    for radius, i, size, theta, px, py, j, d in sorted(birds):
        flap = int(q * 12 + d * 3) * (0.63 + 0.21 * j) + i
        direction = theta + 2.11 + (d - 0.5) * 0.63
        _paper(a, px, py, size, direction, flap, 1.0 if i % 17 else 0.0, i, sun, _sat(1 - radius / 630))
    if age > 0:
        for i in range(10):
            th = i * tau * 0.1 + age * (0.27 + 1.4 * sin(i * 52.2))
            rho = (82 + age * (1570 + 610 * cos(i * 32))) * zoom
            span = 0.14 * exp(-age * 2.9) * (0.64 + 0.29 * sin(i * 8.7))
            rw = rho * (0.062 + 0.028 * cos(7 * age + i))

            def shard(d, r, th=th, rho=rho, rw=rw):
                return x + cos(th + d) * (rho + rw * r), y + sin(th + d) * (rho + rw * r)

            _fill(
                a,
                [
                    shard(-span, 0.12),
                    shard(-span * 0.52, -0.67),
                    shard(0, -0.54),
                    shard(span, -1.43),
                    shard(span * 0.6, 0.68),
                    shard(0, 0.98),
                ],
                (73, 57, 55),
                (217, 142, 69),
            )
            _fill(
                a, [shard(-span, 0.12), shard(0, 0.98), shard(span * 0.6, 0.68), shard(span, -1.43)], (47, 86, 93)
            )
            _path(a, [shard(0, 0.98), shard(0, -0.54), shard(span, -1.43)], (133, 122, 91), 2)
            _path(a, [shard(-span, 0.12), shard(0, 0.98), shard(span * 0.6, 0.68)], (248, 207, 122), 3)
        for i, (r, k, h, b, l, j, d, u) in enumerate(A[:42]):
            angle = tau * h + age * (d - 0.5)
            rho = (183 + age * (500 + 1770 * r)) * zoom
            xx, yy = x + rho * cos(angle), y + rho * sin(angle)
            s = (11 + 58 * d) * age
            _fill(
                a,
                [(xx + cos(angle + v) * s, yy + sin(angle + v) * s) for v in (0, 2.43, 3.14, 4.01)],
                (113, 88, 64),
                (238, 154, 73),
            )
        _sunbreak(a, x, y, age)
    return a


def vortex(t):
    """Return a newly painted 2048 x 1152 RGB exposure at film time t."""
    return _burst(t) if t < 34.1 else _ascend(t)
