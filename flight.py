"""The Last Page / The Great Bird. Coordinates are relative to the breastbone."""

from functools import lru_cache
from math import sin, cos, atan2, hypot, pi

import cairo
import cv2
import numpy as np


def _ease(a, b, t):
    f = min(1., max(0., (t - a) / (b - a)))
    return f * f * (3 - 2 * f)


def _color(c, col, opacity=1.):
    c.set_source_rgba(col[0] / 255., col[1] / 255., col[2] / 255., opacity)


def _draw(c, fill, path, stroke=None, width=1., opacity=1.):
    c.move_to(*path[0])
    for p in path[1:]:
        if len(p) == 2:
            c.line_to(*p)
        else:
            c.curve_to(*p)
    if fill:
        c.close_path()
        _color(c, fill, opacity)
        c.fill_preserve()
    if stroke:
        _color(c, stroke, opacity)
        c.set_line_width(width)
        c.stroke()
    else:
        c.new_path()


def _dot(c, x, y, radius, color, opacity=1.):
    _color(c, color, opacity)
    c.arc(x, y, radius, 0., 2 * pi)
    c.fill()


_INK = (62, 51, 65)
_RUSSET = (124, 74, 69)
_LIGHT = (255, 252, 212)
_WHITE = (255, 255, 240)
_GOLD = (255, 202, 106)


def _etching(c, rng, motif):
    ink = (109, 76, 65)
    if motif == 0:
        _dot(c, 14, 120, 9, (178, 76, 56), .69)
        for i in range(3):
            x = (-12, 5, -21)[i]
            y = 111 + 14 * i
            for j in range(16):
                f = j / 16
                dx = (rng.random() - .4) * 5
                _draw(c, None, [(x, y), (x + 8 * f, y + 17 + dx, x + 14 * f, y + 20,
                                          x + 37 * f, y + 29)], ink, 1.1, .55)
            _draw(c, None, [(x - 27, y + 28), (x - 14, y + 24, x - 7, y + 9, x, y),
                              (x + 15, y + 19, x + 21, y + 22, x + 36, y + 29)], ink, 1.8)
        for j in range(12):
            x, y = rng.uniform(-30, 22), rng.uniform(146, 177)
            _draw(c, None, [(x, y), (x + rng.uniform(3, 15), y - 1)], ink, 1, .7)
    elif motif == 1:
        _draw(c, None, [(-20, 173), (4, 155, -21, 136, 14, 108)], ink, 2.5)
        for i in range(21):
            y = 161 - i * 2.3
            x = -10 + 19 * ((158 - y) / 49) ** 2
            w, h = (-1) ** i * rng.uniform(11, 28), rng.uniform(-20, 1)
            _draw(c, ink, [(x, y), (x + .55*w, y - 6, x + w*.8, y + h - 5, x+w, y+h),
                           (x + .7*w, y + h + 3, x + .28*w, y + 2, x, y)], opacity=.83)
    else:
        for i in range(5):
            x, y = rng.uniform(-17, 16), 113 + i * 13
            w = rng.uniform(5, 21)
            _draw(c, ink, [(x-w, y-6), (x-3, y-4, x, y, x, y),
                           (x + w/3, y-7, x + w/2, y-7, x+w, y-9),
                           (x + w*.3, y-8, x+2, y+3, x, y+4)])


@lru_cache(None)
def _sheet(index):
    rng = np.random.default_rng(6133 + index)
    sheet = cairo.ImageSurface(cairo.FORMAT_ARGB32, 264, 472)
    c = cairo.Context(sheet)
    c.scale(2, 2)
    c.translate(66, 10)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    shade = index // 18
    paper = [(255, 244, 202), (250, 209, 152), (205, 173, 164), (146, 143, 164)][shade]
    paper = tuple(min(255, x + rng.integers(-10, 10)) for x in paper)
    curve = rng.uniform(-17, 16)
    skew = rng.uniform(-23, 19)
    end = rng.uniform(-8, 14)
    path = [(-44, 0), (45, 4), (48+curve, 65, 39+curve, 139, 48, 196+skew),
            (26, 188+skew, -19, 210+end, -50, 198+end),
            (-53+curve, 129, -41+curve, 52, -44, 0)]
    c.save()
    c.translate(3, 9)
    _draw(c, (67,50,80), path, opacity=.31)
    c.restore()
    for j in (6, 3, 0):
        c.save()
        c.translate(-j*.68, j)
        _draw(c, (170, 125, 116) if j == 6 else paper, path, _INK, 1.23)
        c.restore()
    c.move_to(*path[0])
    c.line_to(*path[1])
    for p in path[2:]:
        c.curve_to(*p)
    c.clip()
    _draw(c, (63, 58, 96), [(-61, 0), (55, 0), (52, 56), (-13, 118), (-56, 170)],
          opacity=.29)
    _draw(c, (106, 79, 96), [(-50, -4), (curve+4, 95), (-41, 213), (-60, 223)], opacity=.24)
    _draw(c, _WHITE, [(48, -1), (8+curve, 102), (37, 214), (60, 208)], opacity=.24)
    _draw(c, None, [(-49, 2), (curve+3, 97), (-45, 202)], _WHITE, 1.3, .71)
    _draw(c, None, [(10+curve, 99), (43, 191)], _RUSSET, 1.3, .44)
    c.save()
    c.translate(.62*curve, 0)
    c.transform(cairo.Matrix(1, skew/137, -curve/180, 1, curve*.55, 0))
    illustrated = index % 4 == 0
    if illustrated:
        _etching(c, rng, index % 3)
    for j in range(6):
        x = 29 - 12 * j + rng.uniform(-1.5, 1.5)
        y = rng.uniform(25, 44)
        stop = rng.uniform(84, 100) if illustrated else rng.uniform(134, 185)
        while y < stop:
            n = rng.integers(2, 6)
            for _ in range(n):
                dx = rng.uniform(-3.5, 2.5)
                dy = rng.uniform(1.3, 4.4)
                _draw(c, None, [(x+dx-3, y), (x+dx+6, y-1, x+dx+3, y+dy, x+dx-1, y+dy+.5)],
                      _INK, rng.uniform(.8, 2.6), rng.uniform(.42, .9))
                y += dy + .8
            y += rng.uniform(1., 5.)
    if index % 11 == 0:
        _draw(c, None, [(-34, 166), (-22, 166), (-22, 179), (-35, 179), (-34, 166)],
              (192, 52, 35), 2)
        _draw(c, None, [(-31, 169), (-24, 170), (-31, 175), (-25, 176)], (188, 48, 34), 2)
    c.restore()
    _draw(c, None, [(-52, 195+end), (-19, 207+end, 28, 185+skew, 51, 193+skew)], _WHITE, 4)
    if index % 3:
        _draw(c, _LIGHT, [(-52, 161+end), (-49, 179+end, -41, 190+end, -17, 188+end),
                          (-39, 201+end), (-57, 206+end)], _RUSSET, 1.3)
    pixels = np.frombuffer(sheet.get_data(), dtype=np.uint8).reshape(472,264,4)
    smaller = cv2.resize(pixels, (132,236), interpolation=cv2.INTER_AREA)
    return cairo.ImageSurface.create_for_data(smaller, cairo.FORMAT_ARGB32, 132,236)


@lru_cache(None)
def _mip(index, level):
    if level == 0:
        return _sheet(index)
    p = _sheet(index)
    pixels = np.frombuffer(p.get_data(), dtype=np.uint8).reshape(236,132,4)
    w,h = 132 >> level,236 >> level
    small = cv2.resize(pixels,(w,h),interpolation=cv2.INTER_AREA)
    return cairo.ImageSurface.create_for_data(small,cairo.FORMAT_ARGB32,w,h)


def _page(c, index, x, y, angle, w, h, alpha=1.):
    c.save()
    c.translate(x, y)
    c.rotate(angle)
    c.scale(w / 100, h / 200)
    c.translate(-66, -10)
    a,b,d,e,x0,y0 = c.get_matrix()
    sampling = max(a*a+b*b,d*d+e*e)
    mip = 2 if sampling < .071 else 1 if sampling < .29 else 0
    c.scale(1 << mip, 1 << mip)
    c.set_source_surface(_mip(index,mip), 0, 0)
    c.get_source().set_filter(cairo.FILTER_BILINEAR)
    rx, ry = abs(a)*66+abs(d)*118+1, abs(b)*66+abs(e)*118+1
    c.identity_matrix()
    c.rectangle(int(x0+a*66+d*118-rx), int(y0+b*66+e*118-ry), int(2*rx+2), int(2*ry+2))
    if alpha < .999:
        c.clip()
        c.paint_with_alpha(alpha)
    else:
        c.fill()
    c.restore()


@lru_cache(None)
def _plumage(side):
    rng = np.random.default_rng(1145 + side)
    ridge = np.array([(0, 0), (125,-118), (232,-226), (330,-287), (420,-306),
                      (517,-306), (572,-297), (585,-300), (597,-303), (607,-306)])
    tips = np.array([(84, 143), (194, 120), (337, 116), (455, 92), (597, 58),
                     (736, 24), (854,-56), (959,-164), (1018,-301), (971,-429)])
    rows = []
    for layer, (count, r0, r1, width, shade) in enumerate([
        (19, .64, .93, 109, 2), (19, .46, 1., 105, 0), (25, .27, .72, 82, 2),
        (28, .17, .52, 72, 3), (29, .045, .33, 63, 1), (31, -.04, .17, 51, 0)
    ]):
        for i in range(count):
            s = max(0., min(9., (i + rng.uniform(-.22, .22)) * (6.1 if layer >=4 else 9) / (count - 1)))
            k = min(8, int(s))
            a = ridge[k] + (s-k) * (ridge[k+1]-ridge[k])
            b = tips[k] + (s-k) * (tips[k+1]-tips[k])
            x, y = a + (b-a) * r0
            dx, dy = a + (b-a) * (r1 + rng.uniform(-.052, .056))
            if s < 5:
                x -= 46 * (1-r0) * (1-s/5)
                dx += 85 * (1-r1) * (1-s/5)
            else:
                x -= 29 * (s-5)/4
            x += rng.uniform(-9, 10)
            y += rng.uniform(-10, 10)
            w = width * rng.uniform(.83, 1.24)
            if layer == 1 and s > 5:
                dx += 56 * (-1)**i
                dy -= 33 * (-1)**i
                w *= .82
            if layer >= 2 and s > 6:
                w *= .8
            tone = max(0, min(3, shade + int(rng.choice([-1,0,0,0,1]))))
            style = int(rng.integers(18)) + 18*tone
            delay = .48 + .106*s + rng.uniform(-.31, .55)
            rows.append((style, x, y, dx, dy, w, delay, rng.uniform(0, 6.28), layer))
    return rows


def _wing(c, side, t):
    c.save()
    c.scale(side * (1 if side < 0 else .86), 1 if side < 0 else .86)
    if side > 0:
        c.translate(105, 23)
        c.rotate(.21 - _ease(3.5, 4.6, t)*.09)
    beat = t - (.055 if side < 0 else 0)
    def pose(x, y):
        f = max(0., min(1., x / 970.))
        u = beat - .48 * f ** 1.55
        lift = -.31 * _ease(1.8, 3.27, u) + 1.28 * _ease(3.45, 4.08, u)
        lift -= 1.00 * _ease(4.22, 5.17, u)
        lift += .11 * sin(4*f + t*2.5) * _ease(4.9, 5.5, u)
        lift += .18 * (1-_ease(0, 2, t))
        depth = 57*sin(min(pi, max(0, x/183))) if side==1 else 0.
        return (x*(1-.21*abs(lift)) - y*.26*lift,
                y * (1 - .28*abs(lift)) + x*lift + depth)
    if t > .76:
        outline = [(4,29), (144,-97), (239,-206), (329,-259), (425,-292),
                   (603,-282), (827,-311), (917,-243), (782,-85), (620,-4),
                   (429, 57), (280, 85), (90, 78)]
        _draw(c, (119,100,117), [pose(x, y) for x, y in outline],
              opacity=_ease(.76, 1.79, t))
    for index, x, y, dx, dy, w, delay, phase, layer in _plumage(side):
        x, y = pose(x, y)
        dx, dy = pose(dx, dy)
        flap = sin(phase + t*5.4) * (9 if layer < 2 else 4)
        dy += flap
        dx += flap*.49
        h = hypot(dx-x, dy-y)
        angle = atan2(x-dx, dy-y)
        gather = 1 - _ease(delay-.87, delay+.33, t)
        if gather:
            x += gather * (1240*cos(phase + gather*1.93) + 152)
            y += gather * (885*sin(phase + gather*1.93) + 247)
            h *= 1-.88*gather
            w *= (1-.62*gather) * (1 - .88*gather*abs(sin(phase+gather*8)))
            angle += gather * 5.7
        _page(c, index, x, y, angle, w, h, 1-.22*gather)
    if t > 1.3:
        for j in range(8):
            x = j*63
            def upper(k,dy):
                z = x+k
                return pose(z,-33 - 294*sin( min(1,z/440.)*1.65) + dy)
            _draw(c, _LIGHT if j%2 else _GOLD, [
                upper(0,48), (*upper(35,22), *upper(90,1), *upper(156,8)),
                (*upper(102,13), *upper(50,54), *upper(0,48))], _RUSSET,
                1.5, _ease(1.29,2.2,t))
            _draw(c,None,[upper(33,33), (*upper(54,19), *upper(94,12), *upper(126,11))],
                  _WHITE,2.3,_ease(1.29,2.2,t))
    c.restore()


def _tail(c, t):
    wave = 85*sin(2.65*t) + 112*_ease(3.7,4.58,t) - 152*_ease(4.6, 5.6, t)
    for i in range(7):
        d = i-3
        dx = -640 + abs(d)*91 + 19*sin(i)
        dy = 379 + d*54 + wave + 39*cos(4*t + i)
        _draw(c, (211,134,95) if i%2 else _LIGHT,
              [(-113,68), (-241, 187, dx+196, dy-64, dx, dy),
               (dx+24,dy+8), (dx+233,dy-17, -201,240, -51,95)], _RUSSET, 1.6)
        _draw(c,None, [(-106,102), (-229,230,dx+108,dy-35,dx+20,dy+5)], _WHITE, 4)
        _draw(c,None, [(-106,89), (-208,236,dx+127,dy-65,dx+14,dy+1)], _RUSSET, 1.6)
    for layer in range(3):
        for i in range(10):
            f = i/9
            length = (423 + 79*cos(8*f+1.56) - layer*95)
            a = .51 + f*1.04 + .115*sin(2.65*t + f*2) - wave*.0009
            root = max(length-204,0)
            _page(c, (i+layer*8)%18 + 18*((i*3 + layer)%3),
                  -68 - f*24-root*sin(a), 74-f*51+root*cos(a),
                  a, 73-layer*8, length-root)


def _body(c, t):
    _draw(c,(183,146,136),[(-53,20), (10,-10,94,-32,157,8),
        (117,60,64,124,-92,126)], _INK, 2.1)
    _draw(c, (210, 177, 160), [(-199,74), (-68,-18, -45,-60, 98,-94), (127,-36),
        (88, 109, -26, 138, -174,155), (-135,126), (-214,141), (-156,100),
        (-212,113)], _INK, 3)
    _draw(c, _LIGHT, [(-171,155), (-20,135, 21,118, 108,32), (53,109, -31,141,-171,155)])
    for i in range(13):
        _page(c, 33 + i, -59+i*8, 40-i*3, 1.07-.044*i, 51, 147+11*sin(1.7*i))
    c.save()
    c.translate(39,-15)
    c.rotate(-.24 + .16*_ease(2.45,3.52,t) - .15*_ease(3.55,4.21,t) + .13*_ease(4.6,5.34,t))
    c.translate(-39,15)
    for j in range(4):
        x = -177 + 38*j
        y = -228 + 23*j + 33*sin(t*4.24 - j*.7)
        _draw(c, _LIGHT if j%2==0 else (189, 79, 59),
              [(191,-157), (63,-135, -22,-215, x,y), (x+93, y-4, 65,-112, 151,-114)],
              _RUSSET, 1.9)
        _draw(c, None, [(x+6,y-.3), (x+84,y-3, 73,-142, 158,-138)], _GOLD, 2.3, .84)
    _draw(c, _LIGHT, [(-109,52), (-19,7, 8,-64, 74,-107), (101,-126, 117,-172,169,-173),
         (209,-176, 230,-159, 239,-123), (219,-88), (182,-78,153,-68,143,-27),
         (126,34, 92,80, 32,92), (47,70), (-12,91), (6,71), (-76,96), (-51,73),
         (-124,84)], _INK, 3.4)
    _draw(c, (212,174,159), [(-113,72), (24,4, 18,-39, 105,-102), (176,-114),
         (124,-58, 114,43, 30,77), (65,38), (-14,83), (15,49), (-71,87),
         (-27,52)], opacity=.93)
    _draw(c, (252,221,172), [(118,-75), (75,-20, 83,38, 20,67), (48,42),
         (-7,55), (69,5)], _RUSSET, 1.25)
    _draw(c, (255,255,232), [(79,-103), (115,-130, 129,-186, 202,-165),
         (159,-167, 154,-133, 79,-103)])
    _draw(c, _WHITE, [(34,87), (111,44,123,-41,166,-75), (149,-54,138,-5,115,29),
         (100,54,74,76,34,87)])
    _draw(c, (154,111,112), [(145,-75), (133,-46,115,-30,108,-15),
          (110,-32,126,-60,145,-75)])
    for j in range(5):
        x, y = 60-j*15, -59+j*16
        _draw(c, None, [(x+39,y-29), (x+19,y-8,x+21,y+7,x,y+16)], _RUSSET, 1.6, .82)
    _draw(c, (201,69,47), [(98,-120), (139,-136,149,-173,193,-165),
          (158,-158,172,-130,98,-120)])
    _draw(c, (78,57,69), [(98,-77), (163,-93,165,-136,229,-130), (232,-116),
          (192,-113,171,-80,137,-82), (149,-92)])
    _draw(c, _INK, [(161,-121), (184,-129,205,-134,212,-121), (204,-97,182,-95,173,-111)])
    _dot(c, 191,-117,12, (237,146,52))
    _dot(c, 193,-119,8.7, (44,34,48))
    _dot(c, 196,-123,3.7, _WHITE)
    _dot(c, 187,-112,1.75, _LIGHT)
    _draw(c, (238,156,69), [(220,-132), (242,-138,271,-139,310,-127), (262,-118,231,-94,211,-96),
          (226,-114)], _INK, 2.8)
    _draw(c, (110,65,61), [(217,-102), (244,-122,278,-125,306,-127), (226,-96)], _INK, 1.5)
    _draw(c, _LIGHT, [(226,-132), (252,-139,285,-132,306,-128), (247,-130)])
    _draw(c, _INK, [(233,-125), (239,-129,241,-126,244,-125), (233,-123)])
    c.restore()


def _pose(t):
    p = _ease(4.27, 5.48, t)
    q = max(0., (t-5.16)/2.84)
    u = q**1.38
    x = 953 + 115*_ease(0, 2.6, t) - 581*p + 1710*u
    y = 580 + 89*_ease(1.9,3.68,t) - 211*_ease(3.62,4.34,t)
    y += 330*p + 208*u - 1048*u*u
    scale = .55 + .32*_ease(0,2.05,t) + .12*_ease(2.05,3.88,t)
    scale += .15*_ease(3.93,4.52,t) - .79*_ease(4.36,5.54,t) - .213*q
    roll = .08 - .23*_ease(.7,2.4,t) + .44*_ease(3.72,5.,t)
    roll -= .78*_ease(5.,7.8,t)
    return x,y,scale,roll


@lru_cache(None)
def _seeds():
    rng = np.random.default_rng(90556)
    return tuple(map(tuple,rng.random((1932,7)).tolist()))


def _swifts(c,t):
    for i,(r, a, b, d, p, w, z) in enumerate(_seeds()):
        out = 1 - _ease(-.15+.78*r, 1.24+1.28*r, t)
        if out <= .002:
            continue
        angle = (i%4)*1.571 + (a-.5)*.49 + r*2.91 + .53*t - .72*out
        radius = out * (205+r*1018 + (b-.5)*380)
        x = 1000 + radius*cos(angle)*1.21 + (1-out)*(p-.5)*1210
        y = 560 + radius*sin(angle)*.65 + (1-out)*(d-1)*216 + 25*sin(t*6+p*6)
        if not (-150 < x < 2200 and -150 < y < 1300):
            continue
        size = (.22 + .78*out) * (2.4 + z**5*24) * (4.2 if i%38==0 else 1.)
        if size < .87:
            continue
        a = angle + (w-.5)*1.37 - .67
        flap = sin((12+p*11)*t + w*6)
        tint = _WHITE if d < .45 else _GOLD if d < .54 else (103,81,94)
        c.save()
        c.translate(x,y)
        c.rotate(a)
        c.scale(size,size)
        tip = -.36 - flap*1.07
        if size > 14:
            _draw(c, (196,154,133), [(-.12,0),(.11,tip*.63),(.47,tip),(.29,tip*.4),(.32,.04)],
                  _INK,.033)
            _draw(c,_LIGHT,[(-.62,.11),(-.22,-.13),(.51,-.11),(.79,-.03),(.44,.025),
                            (-.08,.19),(-.42,.14)],_INK,.033)
            _draw(c, _WHITE, [(-.31,.09), (-.49,tip*.18,-.86,tip*.5,-.97,tip*.84),
                              (-.36,tip*.56),(.13,-.09),(-.06,.14)],_INK,.03)
            _draw(c, (212,169,146), [(-.91,tip*.79),(-.52,tip*.49),(-.05,.09),(-.31,-.08)])
            _draw(c, None, [(-.75,tip*.64),(-.31,tip*.36),(-.21,-.12)],_RUSSET,.015)
            _dot(c,.47,-.064,.04,_INK)
        else:
            _draw(c, tint, [(-.87,tip*.74),(-.23,-.41),(.1,-.13),(.6,tip),
                            (.38,-.15),(.82,-.04),(.13,.16),(-.51,.09)], opacity=.93)
        c.restore()


def _wake(c, t, x, y):
    strength = _ease(4.24, 5.45, t)
    def path(k, offset=0.):
        u = k/1710
        return k+487, 788 + u*(208-1048*u) + offset
    m = cairo.ImageSurface(cairo.FORMAT_ARGB32,512,288)
    mc = cairo.Context(m)
    mc.scale(.25,.25)
    mc.set_line_cap(cairo.LINE_CAP_ROUND)
    lead = x-487
    gap = y-path(lead)[1]
    for j in range(36):
        a,b,d,f,z,q,w = _seeds()[j]
        phase = b*6.28
        pts = []
        start = (0 if j < 10 else z*1290)
        for h in range(68):
            r = start + h*39.
            fade = min(1.,r*.002)
            off = (a-.5)*239 + sin(phase+r*.004+t*1.4)*86*fade + sin(phase + .01*r)*21*fade
            pts.append(path(lead-r, gap + off*(.19 + .81*fade)))
        _draw(mc,None,pts, _WHITE if j%3 else _GOLD, 24+d*75, .145*strength)
        _draw(c,None,pts[:(24+int(40*w))], _WHITE, 1.1 + f*4, .42*strength)
    for i,(a,b,d,f,z,q,w) in enumerate(_seeds()[:1290]):
        r = a*2770
        spread = min(1.,r*.0012)
        px,py = path(lead-r, gap+(d+q-1)*(70+430*spread)+spread*97*sin(3*t+f*6))
        if -90 < px < 2100 and -120 < py < 1250:
            if i < 160:
                _dot(mc,px,py,10+z*82,_LIGHT,strength*.085)
            if i < 122:
                sz = (6+38*w*w)*(.24+.98*spread)
                _page(c,i%36,px,py,4*b+t*(2*d+2),sz*(.21+abs(cos(t*4+z*6))),sz*1.46,strength)
            else:
                _dot(c,px,py,(.7+z*z*4)*(.44+abs(cos(t*5+q*7))),_WHITE, strength*.8)
    m.flush()
    mb = np.frombuffer(m.get_data(),np.uint8).reshape(288,512,4)
    cv2.GaussianBlur(mb,(25,25),6,dst=mb)
    m.mark_dirty()
    c.save()
    c.scale(4,4)
    c.set_source_surface(m,0,0)
    c.paint()
    c.restore()


def _squall(c,t):
    x,y,scale,roll = _pose(t)
    head_x = x+scale*(189*cos(roll)+146*sin(roll))
    head_y = y+scale*(189*sin(roll)-146*cos(roll))
    for i,(a,b,d,f,z,q,w) in enumerate(_seeds()[:681]):
        start = .21 + a*3.72
        age = t-start
        if age < 0 or age > 2.7:
            continue
        force = _ease(3.86,4.65,t)
        alpha = _ease(0,.4,age)*(1-_ease(1.1,2.7,age))
        px = 1000 + (q-.5)*1780 - age*221 + 110*sin(t*2+6*z) + (q-.5)*1070*force
        py = 351 + (b-.5)*719 + 179*age + 84*cos(3.14*f+t*2) + force*(848*d-132)
        if i%9 == 0:
            alpha *= _ease(114,236,hypot(px-head_x,py-head_y))
            w = 10 + w**3*69
            _page(c, i%36, px,py, -2*d+t*(1.13+z), w*(.15+abs(sin(4*t+z*7))),
                  w*1.5,alpha)
        else:
            length = force*113*(.07+z*z)
            _draw(c,_WHITE,[(px-2,py), (px+1,py-3-w*4), (px+3,py),
                            (px+(q-.5)*length,py+7*w+d*length)],opacity=alpha*.93)


def _near(c,t):
    for i,(start,x,y,dx,dy,size) in enumerate((
        (-.2, 285,1360, 1380,-1660, 138), (.15,2190,831,-1634,-597,153),
        (.61, -300,413, 1832,-756,174), (.53,1235,1388,-1302,-887,91),
        (2.26, -180,392, 452,1088,86), (2.42,2114,320,-612,1085,69),
        (3.72, 118,-245, 316,1680,142), (3.98,1842,-255, 109,1889,177),
        (4.08, 1641,-293,-697,1912,102), (4.2,403,-450,-674,2126,124),
        (4.35, 2438, 709,-2574,893,182), (4.57,2214,14,-1105,1391,122),
        (6.93, -297, 103,1015,1480,108), (7.66,-232,903,1153,411,183)
    )):
        f = (t-start)/.92
        if not 0. < f < 1.:
            continue
        alpha = _ease(0.,.16,f)*(1-_ease(.72,1.,f))
        width = size*(.18+abs(cos(7*f+i)))
        x += f*dx + 70*sin(9*f+i)
        y += f*dy + 49*sin(f*8+i*.2)
        _page(c, (i*4)%36, x,y, 5.7*f+i, width, size*1.6,alpha)


@lru_cache(None)
def _wash(level):
    layer = cairo.ImageSurface(cairo.FORMAT_ARGB32, 640,512)
    c = cairo.Context(layer)
    c.translate(320,256)
    c.scale(.25,.25)
    grad = cairo.LinearGradient(-51,-304,74,137)
    grad.add_color_stop_rgba(0.,1.,.85,.52,.29)
    grad.add_color_stop_rgba(.46,.07,.1,.29,.14)
    grad.add_color_stop_rgba(.67,.09,.12,.29,.22)
    grad.add_color_stop_rgba(1.,1.,.8,.44,.29)
    c.set_source(grad)
    c.paint()
    bloom = cairo.RadialGradient(338,96,14,338,96,651)
    intensity = .12 + .022*level
    bloom.add_color_stop_rgba(0,1.,.91,.61,intensity)
    bloom.add_color_stop_rgba(1,1.,.91,.64,0.)
    c.set_source(bloom)
    c.paint()
    return layer


def _light(c,t):
    c.save()
    c.set_operator(cairo.OPERATOR_ATOP)
    c.scale(4,4)
    c.set_source_surface(_wash(round(13*_ease(3.26,4.29,t))),-320,-256)
    c.get_source().set_filter(cairo.FILTER_BILINEAR)
    c.paint()
    c.restore()


def flight(im, t):
    """Draw shot 8 into a contiguous RGB sunrise frame, t in film seconds."""
    t -= 44
    buf = cv2.cvtColor(im, cv2.COLOR_RGB2BGRA)
    s = cairo.ImageSurface.create_for_data(buf, cairo.FORMAT_ARGB32, 2048, 1152)
    c = cairo.Context(s)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    c.set_line_cap(cairo.LINE_CAP_ROUND)
    x,y,scale,roll = _pose(t)
    if t < 2.53:
        _swifts(c,t)
    if t > 4.24:
        _wake(c,t,x,y)
    if t < 6.65:
        _squall(c,t)
    c.save()
    c.translate(x,y)
    c.rotate(roll)
    c.scale(scale,scale)
    c.push_group()
    _wing(c, 1, t)
    c.save()
    c.set_operator(cairo.OPERATOR_ATOP)
    _color(c,(75,64,87),.22)
    c.paint()
    c.restore()
    a = _ease(.39, 1.29, t)
    if a:
        c.save()
        c.scale(a, a)
        _tail(c,t)
        _body(c,t)
        c.restore()
    _wing(c, -1, t)
    _light(c,t)
    c.pop_group_to_source()
    c.paint()
    c.restore()
    _near(c,t)
    s.flush()
    cv2.cvtColor(buf, cv2.COLOR_BGRA2RGB, dst=im)
