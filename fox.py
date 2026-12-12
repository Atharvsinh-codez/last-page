"""The Last Page — fox exposure drawings. One model unit is .001 of standing height."""

from functools import lru_cache
from math import cos, sin, pi, ceil, floor

import cairo
import cv2
import numpy as np


_SWATCHES = {
    "ink": ("281c2c", "432431"),
    "russet": ("78363a", "a4402d"),
    "deep": ("653042", "983937"),
    "shade": ("ac4639", "cf5431"),
    "fox": ("db6233", "ed7131"),
    "honey": ("fc9844", "ffac43"),
    "sun": ("ffcb65", "ffda71"),
    "rim": ("ffdf86", "fff7bb"),
    "moon": ("bd9694", "ffcb85"),
    "milk": ("ffdea0", "fff0c9"),
    "cream": ("f3bb80", "ffd393"),
    "ash": ("b47666", "e69764"),
    "clay": ("865461", "b26857"),
    "boot": ("493039", "613638"),
    "heel": ("332533", "452735"),
    "cuff": ("975041", "b7603d"),
    "coal": ("211926", "2e1e27"),
    "ear": ("803d46", "9d4641"),
    "rose": ("cd6a58", "e87e5c"),
    "pink": ("ff9d69", "ffad79"),
    "ivory": ("fff3c5", "fffbdc"),
}


def _rgb(hexcode):
    return tuple(i / 255 for i in bytes.fromhex(hexcode))


_PALETTES = [{name: _rgb(pair[i]) for name, pair in _SWATCHES.items()} for i in range(2)]


class _Ink:
    def __init__(self, ctx, sun, s):
        self.c = ctx
        self.p = _PALETTES[int(sun)]
        self.sun = sun
        self.width = max(1., min(2.35, .30 / s))
        self.detail = s > .43
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)

    def color(self, name):
        self.c.set_source_rgb(*(self.p[name] if name in self.p else _rgb(name)))

    def path(self, points):
        c = self.c
        c.new_path()
        c.move_to(*points[0][-2:])
        for p in points[1:]:
            if len(p) == 2:
                c.line_to(*p)
            else:
                c.curve_to(*p)

    def __call__(self, fill, *points, pen=None, w=2.7):
        c = self.c
        self.path(points)
        if fill:
            c.close_path()
            self.color(fill)
            if not pen:
                c.fill()
                return
            c.fill_preserve()
        self.color(pen)
        if self.detail and w>=2:
            self.stroke(points,w*self.width,bool(fill))
        else:
            c.set_line_width(w * self.width)
            c.stroke()

    def stroke(self, pts, width, closed):
        c = self.c
        x,y = pts[0][-2:]
        samples = [(x,y)]
        for pt in pts[1:]:
            u,v = pt[-2:]
            if len(pt)==6:
                a,b,e,f = pt[:4]
                n = min(60,max(5,int((abs(x-u)+abs(y-v))/5)))
                for i in range(1,n):
                    t = i/n
                    r = 1-t
                    samples.append((r**3*x+3*r*r*t*a+3*r*t*t*e+t**3*u,
                                    r**3*y+3*r*r*t*b+3*r*t*t*f+t**3*v))
            samples.append((u,v))
            x,y = u,v
        if closed and samples[-1]!=samples[0]:
            samples.append(samples[0])
        c.new_path()
        right = []
        n = len(samples)-1
        for i,(x,y) in enumerate(samples):
            a,b = samples[max(0,i-1)]
            u,v = samples[min(n,i+1)]
            dx,dy = u-a,v-b
            length = (dx*dx+dy*dy)**.5
            if not length:
                continue
            x += .20*sin(y*.179+x*.043) + .12*sin(y*.43+x*.26)
            y += .20*sin(x*.17-y*.036) + .14*sin(x*.41-y*.19)
            pressure = .47+.08*sin(.024*x+.061*y)+.05*sin(x*.126+y*.154)
            radius = pressure*width/length
            if i in (0,n) and not closed and samples[0]!=samples[-1]:
                radius *= .43
            c.line_to(x+dy*radius,y-dx*radius)
            right.append((x-dy*radius,y+dx*radius))
        for x,y in reversed(right):
            c.line_to(x,y)
        c.close_path()
        c.fill()

    def clip(self, pts):
        self.c.save()
        self.path(pts)
        self.c.clip()

    def end(self, pts, pen="ink", w=2.7):
        self.c.restore()
        self(None, *pts, pts[0], pen=pen, w=w)

    def dot(self, col, x, y, rx, ry=None):
        c = self.c
        c.save()
        c.translate(x, y)
        c.scale(rx, ry or rx)
        c.arc(0, 0, 1, 0, 2*pi)
        self.color(col)
        c.fill()
        c.restore()


def _ear(d, x, y, side, flat, far=False):
    c = d.c
    c.save()
    c.translate(x-13*side*flat, y+33*flat*flat)
    c.scale(side*(.80 if far else 1), 1)
    c.rotate(flat*1.19)
    c.scale(1-.18*flat, 1-.08*flat)
    shape = ((-94+17*flat, 26), (-86+15*flat, -64, -1, -148, 68, -207),
             (77, -215, 82, -208, 84, -198),
             (98, -134, 100, -47, 76, 17), (74, 6), (69, 29),
             (42, 56, -73, 70, -94+17*flat, 26))
    d("shade" if far else "fox", *shape)
    d.clip(shape)
    d("boot", (-10,-148), (30,-156,63,-174,75,-234), (110,-230), (106,-56),
      (91,-81,89,-107,82,-119), (82,-104), (72,-130,62,-143,56,-150),
      (33,-137,12,-136,-10,-148))
    d("heel", (32,-163), (61,-180,68,-200,72,-222), (101,-216),
      (94,-101), (82,-160,67,-170,32,-163))
    d("sun" if side>0 or d.sun else "moon", (-90,-22), (-63,-111,39,-208,96,-217),
      (102,-143), (82,-198), (80,-203,76,-205,71,-200), (8,-154,-63,-77,-90,-22))
    if far:
        d("deep", (13,-105), (51,-158,63,-172,77,-186), (55,-109,49,-43,4,0), (-43,4))
    else:
        d("ear", (-71,1), (-35,-84,26,-129,63,-171),
          (72,-135,82,-46,44,17), (-11,21), pen="deep", w=2.2)
        d("heel", (-64,-1), (-19,-87,41,-139,63,-171),
          (44,-123,53,-69,26,-32), (18,-9))
    d("rose", (57,-133), (66,-80,61,-37,27,3),
      (42,-29,42,-59,40,-69), (48,-60), (51,-93,57,-119,57,-133))
    d("pink", (56,-82), (58,-68,57,-58,48,-40), (54,-61))
    d("clay", (-64,6), (-57,-13,-33,-48,-24,-55), (-27,-36),
      (0,-51,4,-68,10,-79), (19,-52,13,-41,5,-30),
      (28,-38), (25,-17,10,4,3,8))
    d("cream" if not far else "ash", (-58,6), (-48,-18,-35,-25,-18,-35),
      (-23,-19), (0,-29,8,-47,14,-55), (19,-39,13,-24,6,-17),
      (30,-30), (24,-9,11,9,-6,18))
    d("milk", (-60,9), (-42,-4,-27,-9,-21,-17), (-22,-8), (1,-17),
      (0,-10,-13,4,-18,10))
    d("honey", (54,18), (72,-18,90,-61,89,-110),
      (101,-21,79,-1,69,25))
    d.end(shape, w=3)
    c.restore()


def _eye(d, x, y, sx, blink, gaze, turn, front, breath):
    c = d.c
    c.save()
    c.translate(x, y)
    c.scale(sx, 1)
    k = 1-blink
    if k < .12:
        d("coal", (-37,11), (-19,7,8,15,34,-8), (38,-8,41,-11,44,-14),
          (34,6,-10,21,-37,11))
        d("deep", (-30,17), (-17,20,-1,20,7,17), (-12,22,-17,22,-30,17))
        c.restore()
        return
    upper = 11-51*k
    lower = 11+24*k
    lid = ((-34,7), (-31,upper+4*k,-16,upper-6*k,5,upper),
           (23,upper,33,upper+19*k,35,-4),
           (30,lower-8*k,6,lower+11*k,-15,lower-1),
           (-25,lower-2,-31,13+4*k,-34,7))
    if k > .09:
        d("ivory", *lid)
        d.clip(lid)
        c.save()
        c.translate(turn, -gaze*10)
        d.dot("coal", 0, -2, 32, 40)
        d.dot("5e3230", 0, 2, 27, 33)
        d("bd5e29", (-27,4), (-21,20,18,18,27,0), (24,22,19,33,0,34),
          (-18,34,-26,17,-27,4))
        d("ffb344", (-23,15), (-16,24,6,26,22,14), (18,31,-13,44,-23,15))
        d.dot("coal", -1,-7,17.5,30)
        d("coal", (-33,-1), (-22,-22,20,-25,30,0), (32,-40), (-32,-49))
        d("493348", (-27,-14), (-26,-35,6,-41,19,-25),
          (3,-27,-15,-24,-27,-14))
        a = 1 if sx>0 else -1
        d.dot("ivory", -12*a,-20,7.5,8.5)
        d.dot("ivory", -22*a,-11,2.6)
        d.dot("fffdf1", -11*a,-21,4,5)
        if d.sun:
            d.dot("ivory", 16*a, 14, 4.3, 3.1)
            d.dot("sun", 10*a, 20, 1.9)
        else:
            j = -1 if front else a
            c.save()
            c.translate(breath*.6,0)
            c.scale(1,1+breath*.06)
            d.dot("ffad31", 13*j, 12, 6.7, 8.2)
            d("fff6b5", (13*j,1), (10*j,8,6*j,11,10*j,16),
              (15*j,21,19*j,14,16*j,9), (14*j,13,16*j,4,13*j,1))
            d.dot("ivory", 5*j, 22, 1.8, 2.4)
            d.dot("honey", 21*j, 5, 1.5)
            c.restore()
        c.restore()
        d.end(lid, "ink", 2.2)
    d("coal", (-36,9), (-34,upper,-17,upper-9,3,upper-5),
      (22,upper-4,32,upper+10*k,34,-10),
      (38,-6,39,-8,43,-12), (39,-6,39,-2,33,2),
      (26,upper+18*k,19,upper+3,5,upper+2),
      (-16,upper+1,-26,upper+7*k+2,-36,9))
    if k > .6:
        d("russet", (-24,-33), (-6,-54,18,-47,26,-38), (2,-49,-11,-43,-24,-33))
        d("deep", (-17,39), (-4,45,7,42,17,38), (10,44,-5,47,-17,39))
    c.restore()


def _nose(d, x, y, front, breath):
    c = d.c
    c.save()
    c.translate(x, y-breath*2)
    c.scale(1+.035*breath, 1+.05*breath)
    j = 0 if front else 15
    d("coal", (-29,-8), (-26,-22,18,-23,27,-14),
      (34,-6,26,1,20,7), (13+j*.5,14,6+j,20,j,19),
      (-9+j,19,-30,2,-29,-8), pen="ink", w=1.9)
    d("56404b", (-27,-9), (-20,-21,19,-20,25,-13),
      (18,-7,0,-10,-12,-4), (-19,-1,-26,-3,-27,-9))
    d("moon", (-20,-10), (-16,-15,-5,-15,4,-15), (-2,-13,-15,-9,-20,-10))
    d("boot", (-24,-1), (-16,-6,-8,-2,-8,6), (-13,0,-18,-1,-24,-1))
    d("cuff", (2+j,16), (9+j,11,16+j*.5,9,24,1), (19,10,12+j,16,2+j,16))
    c.restore()


def _mouth(d, x, y, gap, front, alarm):
    c = d.c
    c.save()
    c.translate(x,y)
    if front:
        a,b = -33,33
    else:
        a,b = -54,18
    narrow = 1-.38*alarm*max(0,1-gap*3)
    a *= narrow
    b *= narrow
    if gap > .025:
        h = gap*39
        inside = ((a+3,2), (a*.6,4,-12,3,0,-3), (9,1,b-8,3,b,2),
                  (b-5,h*.67,10,h+3,-2,h+4), (-18,h+3,-14,5+h*.45,a+3,2))
        d("heel", *inside)
        d.clip(inside)
        d.dot("rose", -6,h+5,20,h*.5)
        d.dot("pink", -8,h+3,17,h*.3)
        d.end(inside, w=2.5)
    corner = alarm * max(0,1-gap*3)*12
    d(None, (a,-2+corner), (a+6,5,-10,7-corner*.42,0,-3),
      (6,1-corner*.27,b-6,5,b,-1+corner), pen="ink", w=3.2)
    d("ink", (a-1,5+corner), (a-3,corner,a-2,-4+corner,a+3,-6+corner),
      (a+1,-2+corner,a+2,1+corner,a-1,5+corner))
    d(None, (0,-3), (1,-10,1,-15,0,-25) if front else (1,-10,3,-21,11,-29), pen="russet", w=1.9)
    c.restore()


def _face(d, front, look, blink, ears, mouth, wind, breath=0):
    c = d.c
    a = look if front else 0
    stretch = 21*mouth-16*a
    alarm = max(0,(min(ears)-.45)/.55)
    _ear(d, 151 if front else 112,-117,1,ears[1],not front)
    _ear(d,-153,-122,-1,ears[0])
    l = -266-13*wind
    if front:
        r = 268+6*wind
        outline = ((26,-163), (94,-161,172,-140,198,-42),
                   (204,-21,220,-9,239,-5), (227,-1,218,-1,213,-3),
                   (230,13,244,25,r,21), (r-8,32,241,42,233,44), (258,44),
                   (233,69,210,83,180,91), (195,91), (146,130,77,121,46,139+stretch*.63),
                   (31,146+stretch,13,151+stretch,-3,151+stretch),
                   (-21,151+stretch,-40,143+stretch,-50,138+stretch*.62))
    else:
        outline = ((26,-163), (105,-162,157,-139,181,-72),
                   (193,-43,184,-17,196,2), (212,24,243,32,254,49),
                   (263,69,249,91,235+mouth*5,99),
                   (234+mouth*9,124+stretch,190+mouth*19,144+stretch,153,143+stretch),
                   (98,145,43,130,-50,137))
    outline += ((-103,121+stretch*.27,-158,115,-194,89), (-177,90),
                (-212,80,l+29,66,l+9,43), (l+33,44), (l+21,39,l+6,29,l,16),
                (-248,22,-222,14,-205,-6), (-228,-3),
                (-195,-22,-205,-45,-184,-78), (-158,-132,-91,-160,-28,-163),
                (-40,-174), (-14,-169), (-20,-184), (4,-174), (21,-171,37,-176,48,-182),
                (40,-171,33,-165,26,-163))
    d("fox", *outline)
    d.clip(outline)
    d("shade", (-243,-117), (-120,-172,-14,-170,52,-180),
      (-73,-125,-114,-122,-151,-56), (-132,-73), (-148,-43,-151,-16,-173,-3),
      (-150,-9), (-207,44,-71,10,24,121), (-184,151), (-293,77))
    d("deep", (-214,-130), (-163,-135), (-173,-101,-199,-76,-197,-28),
      (-174,-52), (-189,-3,-221,6,-253,15))
    d("sun" if d.sun else "moon", (-219,-52), (-132,-189,-56,-168,48,-187),
      (45,-171,27,-168,14,-158), (-7,-169), (-4,-159),
      (-127,-147,-174,-113,-202,-43))
    d("honey", (58,-168), (148,-160,179,-126,214,-7),
      (247,16,276,27,278,79), (113,116), (141,39,170,-6,159,-53),
      (157,-42), (149,-87,134,-120,58,-168))
    d("rim" if d.sun else "sun", (84,-159), (185,-153,201,-89,216,-24),
      (251,-3), (192,-13), (177,-98,152,-130,84,-159))
    c.save()
    c.translate(0,-32*a)
    if front:
        mask = ((-285,24), (-221,47,-172,6,-125,30), (-139,19),
                (-81,28,-67,61,-39,48), (-20,41,-20,28,-13,12),
                (-12,22), (-1,13), (4,-3), (17,30,16,37,40,46),
                (79,60,90,22,146,16), (134,27), (186,7,228,43,276,21))
        nx,ny,mx,my = 0,62,0,101
    else:
        mask = ((-277,20), (-219,42,-176,3,-112,28), (-126,17),
                (-75,30,-56,47,-8,45), (63,44,83,68,122,47),
                (150,30,166,24,194,14), (190,24), (198,19), (283,35))
        nx,ny,mx,my = 234,59,217,99
    mask += ((295,242), (-300,222))
    d("milk", *mask)
    d.clip(mask)
    d("cream", (-279,26), (-170,-13,-100,93,-42,97), (-61,97),
      (-11,137,69,142,124,145), (205,150), (103,188), (-226,166))
    d("ash", (-290,26), (-264,39,-228,51,-188,52), (-218,56),
      (-162,84,-135,89,-117,93), (-132,94), (-71,122,-51,130,8,152),
      (-209,138), (-301,77))
    d("ivory", (nx-78,79), (nx-49,30,nx-12,26,nx+38,37),
      (nx+48,40,nx+60,47,nx+83,77), (nx+41,72,nx-14,48,nx-78,79))
    d("cream", (nx-30,61), (nx-20,92,nx+13,97,nx+33,68),
      (nx+32,85,nx+12,94,nx-5,92), (nx-17,88,nx-27,78,nx-30,61))
    d("ivory", (164,85), (197,58,242,58,280,25),
      (260,88,185,99,139,112), (166,97,191,82,204,72))
    c.restore()
    if front:
        poses = [(-102,-4,-1,-1), (103,-5,1,-1)]
    else:
        poses = [(36,-1,-1.04,-7), (167,-12,.62,7)]
    for i,(ex,ey,sx,turn) in enumerate(poses):
        c.save()
        c.translate(ex,ey)
        c.scale(sx,1)
        d("honey", (-52,7), (-61,-51,-29,-68,4,-63), (47,-61,67,-17,59,10),
          (46,5), (42,19,42,28,24,36), (-5,48,-41,38,-52,7))
        d("shade", (-37,-6), (-28,-39,-3,-63,26,-43), (50,-27,49,-22,57,-18),
          (47,-15), (51,-7,55,-4,59,-2), (43,6), (21,-18,-2,-50,-37,-6))
        c.save()
        c.translate(-22*alarm,4*blink-4*ears[i])
        c.rotate(.16*ears[i]+.25*alarm)
        d("milk", (-36,-68), (-28,-85,-1,-84,13,-70),
          (-11,-77,-21,-60,-36,-68))
        d("russet", (-30,-84), (-21,-90,-14,-89,0,-87), (-12,-86,-18,-87,-30,-84))
        c.restore()
        d("rose", (47,13), (62,6,84,14,94,22), (79,18), (81,23),
          (68,19,57,17,47,13))
        c.restore()
        _eye(d, ex,ey,sx,blink,look,turn,front,breath)
    _mouth(d,mx,my,mouth,front,alarm)
    _nose(d,nx,ny,front,breath)
    for side in ((-1,1) if front else (-1,)):
        c.save()
        c.translate(mx,my)
        c.scale(side,1)
        for xx,yy in ((46,-17),(60,-25),(64,-12)):
            d.dot("ash",xx,yy,1.8,1.35)
        d("ash", (74,-17), (101,-24,134,-28,183,-22),
          (157,-23,107,-23,74,-17))
        d("ash", (73,-9), (106,-8,130,0,158,12), (133,4,104,-6,73,-9))
        c.restore()
    c.restore()
    d.end(outline,w=2.75)
    d("ink", (-182,90), (-205,85,-242,66,l+9,43), (-224,75,-193,81,-182,90))
    d("russet", (-176,-41), (-167,-62,-154,-71,-142,-80),
      (-158,-65,-167,-55,-176,-41))
    d("honey", (-104,-107), (-92,-123,-72,-131,-55,-135),
      (-77,-123,-88,-117,-104,-107))
    d("honey", (-70,-112), (-62,-121,-56,-123,-43,-125), (-58,-118))
    d("ink", (-96,-148), (-86,-154,-56,-161,-28,-164),
      (-65,-156,-75,-154,-96,-148))
    d("ink", (-175,-98), (-152,-123,-148,-122,-123,-133),
      (-152,-118,-164,-110,-175,-98))
    return c.user_to_device(mx, my-32*a+mouth*15)


def _tail(d, anchor, lift, sitting, wind):
    c = d.c
    c.save()
    c.translate(*anchor)
    if sitting:
        c.scale(.87, .86)
        lift *= .62
    t = 235*lift
    mid = 88*lift if not sitting else 23*lift
    flick = 25*wind
    tip = (-842+abs(lift)*34, -133-t+flick)
    settle = 0 if not sitting else max(0,-t*.58)
    pl = ((45,-43), (-61,-69,-128,-61,-195,-37-mid*.43),
          (-182,-53-mid*.43), (-244,-44-mid*.43,-326,-15-mid,-415,-25-mid),
          (-383,-38-mid), (-479,-22-mid,-511,-44-mid,-579,-67-mid*1.4),
          (-559,-69-mid*1.4), (-623,-96-mid*1.4,-704,-66-t,-752,-112-t),
          (-736,-91-t), (-779,-91-t,tip[0]+25,tip[1]+16,*tip),
          (tip[0]+6,tip[1]+29,-779,-39-t,-733,11-t),
          (-768,-8-t), (-749,32-t,-708,90-t*.8,-652,125-t*.72-settle*.65),
          (-680,117-t*.72-settle*.65), (-610,198-t*.65-settle,-514,221-mid,-430,219-mid),
          (-458,232-mid), (-341,235-mid,-218,193-mid*.4,-142,138-mid*.3),
          (-150,152-mid*.3), (-84,105,12,77,48,61))
    d("fox", *pl)
    d.clip(pl)
    d("shade", (-787,-79-t), (-612,138-t*.7,-427,141-mid,-269,114-mid),
      (-308,130-mid), (-203,116-mid,-119,24,36,3), (83,226), (-786,407))
    d("deep", (-229,177-mid), (-152,116,-144,58,-91,-1),
      (-114,11), (-90,-25,7,-58,38,-69), (30,158))
    d("honey", (-509,-64-mid), (-379,29-mid,-288,-24-mid,-74,-89),
      (-8,-102), (-60,-36,-165,-34,-267,24-mid),
      (-253,11-mid), (-345,40-mid,-430,39-mid,-490,23-mid), (-454,21-mid))
    d("milk", (-856,-482), (-591,-460),
      (-586,-80-mid,-541,-11-mid,-429,47-mid), (-504,37-mid),
      (-480,67-mid,-444,92-mid,-388,108-mid), (-433,109-mid),
      (-426,122-mid,-397,136-mid,-365,146-mid), (-409,142-mid,-440,135-mid,-471,117-mid),
      (-456,140-mid), (-501,134-mid,-535,109-mid,-558,95-mid),
      (-508,147-mid,-484,195-mid,-467,263-mid), (-830,432), (-907,194))
    d.clip(((-833,-478), (-530,-440), (-521,9-mid),
            (-585,102-mid,-481,127-mid,-437,280-mid), (-843,346)))
    d("cream", (-837,-89-t), (-722,43-t,-661,72-t*.7,-525,118-mid),
      (-547,118-mid), (-462,158-mid,-420,173-mid,-328,173-mid), (-530,344), (-801,326))
    d("ash", (-759,-12-t), (-662,118-t*.8,-560,168-mid,-479,169-mid),
      (-504,165-mid), (-421,196-mid,-356,197-mid,-304,192-mid),
      (-426,321), (-803,351))
    c.restore()
    d("rim" if d.sun else "moon", (-869,-461), (-24,-293), (-9,-59),
      (-176,-64,-292,17-mid,-441,-9-mid), (-375,-12-mid),
      (-517,-6-mid,-600,-44-mid*1.4,-641,-55-mid*1.5),
      (-621,-55-mid*1.5), (-688,-72-t,-785,-63-t,*tip))
    d.end(pl, w=3.15)
    d("russet", (-381,170-mid), (-324,165-mid,-282,149-mid,-265,143-mid),
      (-308,162-mid,-350,169-mid,-381,170-mid))
    d("honey", (-381,78-mid), (-341,69-mid,-303,65-mid,-283,56-mid),
      (-308,74-mid,-354,77-mid,-381,78-mid))
    c.restore()


def _paw(d, x, y, far, front=False, roll=0):
    c = d.c
    c.save()
    c.translate(x,y)
    c.rotate(roll)
    if front:
        c.translate(-14, 0)
    contour = ((-34,-48), (-41,-26,-49,-4,-27,-2), (-5,1,36,2,60,-2),
               (70,-3,73,-13,69,-23), (68,-37,54,-47,43,-47),
               (39,-55,28,-62,19,-67))
    d("heel" if far else "boot", *contour)
    d.clip(contour)
    d("heel", (-44,-64), (-17,-61,-19,-38,-26,-27),
      (-28,-7,-10,-4,3,-6), (34,-4,53,-8,70,-14), (80,3), (-55,3))
    d("cuff" if not far else "russet", (62,-63), (72,-10), (48,-41),
      (26,-41), (41,-54,12,-54,4,-51), (14,-68))
    d("honey" if not far else "cuff", (12,-68), (69,-59), (75,-9),
      (61,-29,64,-41,39,-42), (31,-55,20,-56,8,-54))
    c.restore()
    d(None, *contour, pen="ink", w=2.9)
    for u in ((-6,29) if front else (14,46)):
        d("ink", (u,-2), (u-6,-11,u-2,-23,u+8,-27), (u+2,-22,u,-11,u+3,-2))
    if not far:
        d("cuff", (17,-32), (21,-39,33,-40,39,-34), (31,-36))
        d("cuff", (-24,-29), (-20,-40,-9,-41,0,-36), (-11,-37))
    c.restore()


def _leg(d, root, foot, hind=False, far=False, front=False, roll=0, flex=0):
    x,y = root
    u,v = foot
    c = d.c
    c.save()
    c.translate(x,y)
    u -= x
    v -= y
    hock = (u*.74-58-flex*14 if hind else u*.60-flex*22)
    knee = (u*.29+15+flex*14 if hind else u*.25)
    a = .60*v
    b = .37*v
    width = 115 if hind else 65
    drift = (u-hock)*.4
    width1 = 39+abs(drift)*.19
    shape = ((-width,0), (-width,b*.68,hock-width1,a-42,hock-width1,a),
             (hock-width1,a+33,u-32-drift*.6,v-97,u-34,v-45),
             (u-32,v-22), (u+38,v-41), (u+29,v-90,u+32-drift,v-100,hock+35,a+9),
             (hock+28,a-12,knee+54,b+33,knee+57,b-8),
             (knee+60,b-49,width*.87,42,width-8,0))
    top = ((width-17,-73,-width+28,-117,-width,0),) if hind else ((0,-56),)
    d("deep" if far else "fox", *shape,*top)
    d.clip(shape+top)
    d("russet" if far else "shade", (-width-55,-91),
      (-67,-66,-51,b-28,knee+9,b+17),
      (knee-19,b+9), (hock+41,a), (hock-125,a+55))
    d("shade" if far else "honey", (width,-17),
      (width-8,b*.47,knee+54,b-12,hock+16,a+5), (knee+158,a+44), (width+70,-14))
    cuff = min(a-15, max(v-222, b*.63))
    n = hock*.65+knee*.35
    d("heel" if far else "boot", (n-290,cuff-19),
      (n-66,cuff-21,n-25,cuff+10,n+1,cuff+3), (n-10,cuff-7),
      (n+38,cuff+20,n+84,cuff+7,n+103,cuff-7),
      (n+318,cuff-30), (u+276,v+9), (u-325,v+15))
    d("ink" if far else "heel", (n-157,cuff),
      (n-53,cuff+5,n-29,cuff+20,n+6,cuff+27), (n-23,cuff+29),
      (hock-31,a+12,u-14,v-66,u-16,v-34), (u-73,v-24))
    d("russet" if far else "cuff", (n+86,cuff+5),
      (hock+41,a-16,hock+6,a-13,hock+24,a+18),
      (u+14-drift,v-86,u+22,v-64,u+5,v-55), (u+30,v-46),
      (u+240,v-44),(n+235,cuff+6))
    c.restore()
    d(None, *shape[:3], pen="ink", w=3.1)
    d(None, *shape[4:], pen="ink", w=2.5)
    if hind and not far:
        d("ink", (-width,5), (-width-2,-19,-width+9,-35,-width+24,-46),
          (-width+12,-32,-width+2,-16,-width+1,5))
        d("russet", (width-9,4), (width-13,-24,width-27,-37,width-42,-45),
          (width-21,-40,width-7,-19,width-7,3))
        d("honey", (0,-45), (21,-49,35,-41,44,-35), (19,-41))
    if front:
        d("boot" if not far else "heel",(u-35,v-50),(u+23,v-65),
          (u+16,v-26),(u-36,v-24))
    _paw(d,u,v,far,front,roll)
    c.restore()


def _mane(d, x, y, front, wind, crouch):
    c = d.c
    c.save()
    c.translate(x,y)
    c.scale(1.13 if front else .87, 1-.46*crouch)
    q = 12*wind
    tuft = ((-117,-82), (-110,2,-145,69,-181-q,102), (-160,99),
            (-177,147,-181-q,159,-197-q,170), (-172-q,165),
            (-177-q,181,-182-q,188,-193-q,199), (-157-q,196),
            (-155,230,-114,262,-76,275), (-92,275),
            (-67,299,-24,297,-5,325), (6,310), (15,321),
            (25,304,65,280,74,263), (71,279), (109,258,135,214,138,182),
            (148,197), (151,175,144,154,136,139), (157,148),
            (133,109,142,64,113,17), (82,-73))
    d("cream", *tuft)
    d.clip(tuft)
    d("ash", (-200,-67), (-93,20,-137,138,-75,200),
      (-96,188), (-83,229,-57,248,-49,254), (-76,247),
      (-38,284,4,280,23,330), (-204,336))
    d("milk", (-35,33), (13,78,-4,136,-27,159), (-4,149),
      (-27,214,23,219,-3,292), (190,260), (188,-36))
    d("ivory", (96,32), (104,40,120,96,100,160), (114,147),
      (125,187,102,219,86,241), (169,201), (164,39))
    d("clay" if not d.sun else "ash", (-213,-95), (-150,55,-132,84,-151,123),
      (-127,102), (-121,106,-101,126,-86,134), (-95,113),
      (-62,131,-10,127,11,147), (6,129), (29,145,56,112,91,105),
      (76,127), (104,113,130,93,161,69), (164,-90))
    c.restore()
    d(None, *tuft[:12], pen="ink" if front else "russet", w=2.1)
    d(None, *tuft[11:], pen="ink",w=2.9)
    d("ash", (-38,188), (-39,200,-34,216,-20,227), (-27,219,-40,192,-38,188))
    c.restore()


def _body(d, sit, cro, dy, wind):
    c = d.c
    c.save()
    if sit:
        outline = ((169,-622), (81,-534,84,-424,-124,-288),
                   (-206,-206,-199,-50,-109,-35), (88,-31),
                   (163,-61,202,-265,217,-413), (213,-536), (197,-624))
    else:
        c.translate(0,dy)
        c.transform(cairo.Matrix(1,cro*.24,0,1,0,119*cro))
        outline = ((262,-652), (138,-660,111,-551,-8,-539),
                   (-118,-527,-252,-574,-323,-496),
                   (-383,-430,-339,-270,-247,-248),
                   (-146,-245,-123,-333,-24,-294),
                   (125,-230,253,-234,321,-355), (363,-417,329,-577,310,-605))
    d("fox", *outline)
    d.clip(outline)
    d("shade", (-360,-510), (-273,-463,-134,-401,-80,-417),
      (-111,-404), (-12,-395,90,-406,152,-485),
      (70,-338,90,-223,159,-182), (187,-2), (-365,7))
    d("deep", (-321,-312), (-191,-311,-69,-372,25,-328),
      (-6,-351), (104,-335,153,-381,214,-415), (264,-12), (-380,-15))
    d("moon" if not d.sun else "sun", (-350,-569), (112,-691), (174,-604),
      (114,-550,46,-514,-96,-519), (-72,-523),
      (-221,-534,-281,-515,-317,-478), (-373,-349))
    if sit:
        d("honey", (-208,-385), (141,-566), (129,-471,-47,-323,-56,-284),
          (-49,-317), (-88,-262,-190,-198,-215,-95))
        d("ash", (148,-447), (63,-282,143,-167,20,-30), (189,-19), (212,-395))
    else:
        d("cream", (-96,-315), (-12,-312,27,-302,92,-327), (84,-337),
          (126,-325,159,-356,195,-400), (211,-9), (-34,-5))
        d("ash", (-47,-294), (27,-295,76,-268,184,-308), (222,-20), (-20,-20))
    d.end(outline, w=2.8)
    c.restore()


def _seat(d, front):
    c = d.c
    for sign in ((1,-1) if front else (-1,)):
        c.save()
        if front:
            c.scale(sign*.72,1)
            c.translate(147,0)
        else:
            c.translate(-36,0)
            c.scale(-1,1)
        _paw(d,-84,-12,False,front)
        haunch = ((-41,-281), (29,-359,144,-288,162,-181),
                  (175,-96,149,-25,83,-18), (-49,-18),
                  (-130,-67,-116,-229,-41,-281))
        d("fox", *haunch)
        d.clip(haunch)
        d("shade", (-126,-325), (12,-266,105,-193,90,-106),
          (96,-122), (96,-58,48,-34,-28,-44), (-50,-67), (-78,-34), (-160,0))
        d("deep", (-121,-172), (-74,-40,-13,-28,54,-29),
          (135,-37), (59,2), (-115,-12))
        d("honey" if sign>0 else "moon", (4,-315), (103,-283,134,-196,153,-65),
          (198,-98), (131,-326))
        c.restore()
        d(None, *haunch, pen="ink", w=3.2)
        c.restore()


def _step(phase):
    p = phase % 1
    if p < .59:
        return 143-286*p/.59,0,0
    p = (p-.59)/.41
    return -143*cos(pi*p)-21*sin(2*pi*p), -96*sin(pi*p)**1.35, sin(pi*p)


def _draw(d, pose, phase, look, blink, ears, mouth, tail):
    front = pose=="front"
    sit = pose=="sit"
    cro = int(pose=="crouch")
    walk = pose=="walk"
    leap = pose=="leap"
    p = 2*pi*phase
    dy = 11*cos(p*2-1.35) if walk else 0
    wind = sin(p) if d.sun else .26*sin(p)
    hx = 0 if front else (175 if sit else 310+125*cro)
    hy = -650 if front or sit else -670+323*cro+dy
    if leap:
        hx+=46*sin(pi*phase)
        hy+=71*(phase-.5)
    _tail(d,(-75,-203) if front or sit else (-292,-442+dy+57*cro),tail,
          front or sit,wind)
    if front:
        d("shade", (-145,-544), (-140,-432,-237,-257,-175,-56),
          (-104,-34,-22,-28,175,-58), (216,-239,142,-432,141,-556), pen="ink")
        _seat(d,True)
        for sign in (-1,1):
            d.c.save()
            d.c.scale(sign,1)
            reach=phase if sign==1 else 0
            height=58*reach-149*sin(pi*reach)
            _leg(d,(90,-368),(97+83*reach,height),front=True,flex=sin(pi*reach))
            d.c.restore()
        _mane(d, 0,-575,True,wind,0)
    else:
        def leg(hind,far):
            base = ((-121 if far else -245) if hind else (320 if far else 207))
            dx,up,flex = _step(phase+far*.5+hind*.30) if walk else (0,0,0)
            if leap:
                u=min(1,phase+(.048 if far else -.03))
                flex=sin(pi*u)**2
                if hind:
                    dx=-143*(1-u)+74*flex
                    up=55*(1-u)-133*flex-24*far
                else:
                    dx=149*sin(pi*u)-56*(1-u)
                    up=-177*(1-u)+33*flex-14*far
            base += (102 if not hind else -49)*cro
            if sit:
                base -= 65
            root = (-170 if not far else -116,-409+dy+51*cro) if hind else (
                (242 if far else 172)-sit*52+cro*26,-404+dy+174*cro)
            foot = (base+dx, up-16*far)
            _leg(d,root,foot,hind,far,False, flex*.21,flex)
        if not sit:
            leg(True,True)
        leg(False,True)
        _body(d,sit,cro,dy,wind)
        if sit:
            _seat(d,False)
        else:
            leg(True,False)
        leg(False,False)
        _mane(d,hx-68-26*cro+sit*53,hy+52-68*cro,False,wind,cro)
    c = d.c
    c.save()
    c.translate(hx,hy-19*look)
    if not front:
        c.rotate(-.50*look + (.025*sin(2*p) if walk else 0))
    point = _face(d,front,look,blink,ears,mouth,wind,sin(p))
    c.restore()
    return point


@lru_cache(maxsize=5)
def _cel(w,h,x,y,s,pose,phase,look,blink,ears,mouth,tail,sun):
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 2*w, 2*h)
    c = cairo.Context(surface)
    c.translate(2*x,2*y)
    c.scale(s*2,s*2)
    mx,my = _draw(_Ink(c,sun,s),pose,phase,look,blink,ears,mouth,tail)
    surface.flush()
    buf = np.frombuffer(surface.get_data(),dtype=np.uint8).reshape((2*h,2*w,4))
    image = cv2.resize(buf,(w,h),interpolation=cv2.INTER_LANCZOS4)
    return image, mx*.5,my*.5


def fox(im,x,y,h,pose='stand',phase=0.,look=0.,blink=0.,ears=(0.,0.),mouth=0.,tail=0.,light='lamp'):
    """Ink a fox into an RGB frame; return the mouth anchor in image pixels."""
    s = h/1000
    height,width = im.shape[:2]
    l = max(0,floor(x-s*(850 if pose in ("front","sit") else 1170))-4)
    r = min(width,ceil(x+s*(460 if pose=="front" else 880))+4)
    t = max(0,floor(y-s*1150)-4)
    b = min(height,ceil(y+s*185)+4)
    if s<=0:
        return x,y
    cel,mx,my = _cel(max(1,r-l),max(1,b-t),x-l,y-t,s,pose,phase,look,blink,
                     tuple(ears),mouth,tail,light=="sun")
    if r>l and b>t:
        roi = im[t:b,l:r]
        alpha = cv2.cvtColor(cv2.bitwise_not(cel[:,:,3]),cv2.COLOR_GRAY2RGB)
        bg = cv2.multiply(roi,alpha,scale=1/255.)
        cv2.add(bg,cv2.cvtColor(cel,cv2.COLOR_BGRA2RGB),dst=roi)
    return mx+l,my+t
