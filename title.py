"""The last sheet. All lettering, including the inscription, is drawn here."""

from functools import lru_cache
import math

import cairo
import cv2
import numpy as np


W, H = 2048, 1152
_WORDS = "Every story begins with a blank page."


def _noise(rng, shape, size):
    h, w = shape
    return cv2.resize(rng.standard_normal((max(2, round(h / size)), max(2, round(w / size))),
                                           dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)


def _byte(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def _mix(p, q, a):
    return _byte(p + (np.asarray(q, np.float32) - p) * a[..., None])


_SCRIPT = [
    (257,197,5, 287,241,9, 253,341,4, 306,355,12,
     369,372,44, 470,273,37, 600,281,2),
    (301,651,0, 178,679,6, 202,791,27, 308,700,30,
     390,630,35, 505,380,12, 592,282,16),
    (594,272,2, 603,340,42, 517,527,65, 521,632,48,
     524,712,17, 600,634,6, 650,553,2),
    (290,554,1, 323,603,44, 490,487,42, 636,501,0),
    (734,501,1, 803,402,21, 607,481,30, 648,554,43,
     664,583,44, 747,604,49, 693,649,30,
     653,683,18, 571,675,8, 611,614,3),
    (662,664,4, 751,636,8, 805,531,8, 894,342,5),
    (897,328,0, 886,385,55, 733,619,57, 789,652,20,
     821,671,7, 891,581,7, 919,517,3),
    (738,462,1, 792,480,44, 893,420,28, 1001,437,0),
    (895,569,3, 916,525,5, 923,451,30, 942,475,32,
     953,489,47, 899,582,46, 887,650,30),
    (887,650,7, 927,556,13, 991,436,15, 1032,467,39,
     1043,475,41, 1024,502,34, 1055,510,1),
    (1173,489,1, 1152,396,24, 1003,551,65, 1014,629,46,
     1026,698,30, 1134,575,6, 1181,457,9),
    (1189,449,2, 1207,475,45, 1103,623,61, 1150,642,17,
     1183,655,7, 1236,565,7, 1308,526,1),
    (1536,338,1, 1505,268,21, 1368,372,43, 1324,506,56,
     1272,663,65, 1392,685,14, 1464,573,29,
     1546,446,60, 1398,417,23, 1323,546,3),
    (1517,604,4, 1547,598,83, 1534,640,64, 1501,635,1),
    (1630,408,0, 1664,320,18, 1863,271,56, 1811,376,39,
     1788,424,38, 1716,461,15, 1666,473,14),
    (1665,474,2, 1769,430,37, 1847,486,65, 1734,594,41,
     1666,659,15, 1559,640,19, 1600,565,1),
]

_OVAL = (34, -31, 1, 29, -55, 6, 0, -30, 10, 4, -6, 7,
         7, 10, 3, 27, -6, 2, 34, -33, 2)
_STEM = (35, -42, 1, 35, -31, 8, 24, 4, 10, 39, -2, 1)
_GLYPH = {
    " ": (24,),
    "E": (51, (51,-49,1, 58,-73,9, 15,-66,11, 11,-46,6,
               8,-34,5, 27,-31,4, 35,-36,2, 27,-34,3, 3,-30,8, 2,-11,8,
               0,5,6, 36,6,6, 46,-12,0)),
    "v": (39, (0,-34,1, 17,-53,8, -1,-3,11, 13,-1,6,
               22,0,2, 41,-33,2, 34,-41,6)),
    "e": (36, (5,-16,1, 27,-18,3, 39,-41,6, 23,-40,3,
               3,-38,7, -9,18,12, 33,-9,1)),
    "r": (32, (0,-35,1, 14,-49,6, 5,-10,8, 4,0,6,
               7,-17,2, 24,-53,3, 32,-35,6)),
    "y": (43, (8,-41,2, -6,18,15, 22,4,5, 35,-36,1),
          (37,-40,3, 30,-15,9, 30,28,7, 4,30,4, -17,30,2, 10,6,3, 42,-7,0)),
    "s": (33, (32,-32,2, 30,-47,7, 5,-39,3, 9,-27,5, 12,-20,7, 30,-16,9, 24,-7,6,
               19,3,4, 2,4,5, 0,-8,2)),
    "t": (28, (21,-58,2, 11,-30,9, -7,17,10, 24,-6,1),
          (0,-36,2, 7,-36,5, 22,-39,4, 32,-40,1)),
    "o": (40, (26,-38,2, 5,-41,7, -6,5,11, 16,-1,5,
               34,-6,3, 41,-46,6, 22,-39,3, 16,-37,2, 18,-30,2, 24,-28,0)),
    "b": (41, (0,-2,3, 6,-26,10, 22,-78,9, 23,-66,1),
          (5,-10,1, 24,-59,3, 46,-41,10, 29,-13,8, 23,-3,6, 8,6,3, 7,-6,1)),
    "g": (43, _OVAL, (37,-40,2, 24,11,10, 21,29,7, 1,30,4,
                        -20,31,4, 2,8,2, 42,-7,1)),
    "i": (21, (12,-40,3, 9,-23,10, -6,11,8, 16,-4,1),
          (15,-54,3, 13,-63,11, 22,-63,7, 15,-54,4)),
    "n": (46, (1,-35,1, 17,-51,6, 3,-7,9, 3,0,5,
               9,-18,2, 31,-49,4, 35,-37,6, 38,-27,9, 19,10,9, 43,-6,1)),
    "w": (57, (9,-41,2, -7,5,13, 7,15,4, 28,-31,2,
               22,24,11, 49,-2,4, 52,-39,4)),
    "h": (44, (1,-1,4, 10,-35,9, 13,-61,8, 26,-67,1),
          (4,-7,2, 24,-47,3, 39,-47,7, 34,-30,7, 30,-16,9, 22,7,8, 42,-6,1)),
    "a": (43, _OVAL, _STEM),
    "l": (23, (19,-66,2, 9,-36,9, -9,15,10, 22,-6,1)),
    "k": (41, (0,0,5, 10,-29,9, 15,-65,7, 22,-67,1),
          (6,-19,2, 18,-27,4, 25,-43,7, 39,-40,3),
          (13,-23,1, 24,-13,8, 23,5,9, 39,-3,1)),
    "p": (42, (12,-39,2, 9,-18,9, 1,10,8, -4,27,4),
          (7,-17,2, 33,-65,3, 47,-26,10, 26,-7,7, 18,1,5, 10,1,3, 9,-5,1)),
    ".": (14, (5,-4,5, 5,-10,9, 13,-6,10, 6,-2,7)),
}


def _spline(controls):
    """Bezier handles carry a third coordinate: width of the loaded brush."""
    points = np.asarray(controls, np.float32).reshape(-1, 3)
    result = []
    for i in range(0, len(points)-1, 3):
        a, b, c, d = points[i:i+4]
        length = np.linalg.norm(np.diff(points[i:i+4, :2], axis=0), axis=1).sum()
        u = np.linspace(0, 1, int(length / 1.5) + 6, endpoint=False, dtype=np.float32)[:, None]
        v = 1-u
        result.append(v**3*a + 3*u*v**2*b + 3*u**2*v*c + u**3*d)
    return np.vstack([*result, points[-1:]])


def _tagline():
    rng = np.random.default_rng(551)
    x = 0
    lines = []
    for ch in _WORDS:
        w, *strokes = _GLYPH[ch]
        dy, slant, height = rng.uniform(-1.9, 1.9), rng.uniform(-.035,.035), rng.uniform(.95,1.045)
        for stroke in strokes:
            p = _spline(stroke)
            p[:, 0] += x + slant*p[:, 1]
            p[:, 1] = p[:, 1]*height + dy
            lines.append(p)
        x += w + 3
    for p in lines:
        p[:, 0] = (p[:, 0] - x/2)*.99 + 998
        p[:, 1] += 865 - (p[:, 0]-1024)*.032
    return lines


def _brush(rng, mask, clock, path, start, end):
    xy, pressure = path[:, :2], path[:, 2:]
    n = len(path)
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    progress = dist / dist[-1]
    tangent = np.gradient(xy, axis=0)
    norm = tangent[:, ::-1] * [-1, 1] / np.maximum(.001, np.linalg.norm(tangent, axis=1, keepdims=True))
    major = pressure.max() > 15

    def tremor(scale):
        axis = np.arange(0,dist[-1]+scale,scale)
        return np.interp(dist,axis,rng.normal(size=len(axis)))[:,None]

    xy = xy + norm * (tremor(30)*.8 + tremor(6)*.29) * (1 if major else .28)
    width = pressure * (.5 + tremor(19)*.018 + tremor(7)*.009)
    edges = []
    for side in (-1, 1):
        edges.append(xy + norm * (width + tremor(3)*np.minimum(.52, width*.07))*side)
    for lo in range(0,n-1,6):
        a, b = (s[lo:lo+7] for s in edges)
        cv2.fillPoly(mask,[np.rint(np.vstack((a,b[::-1]))*16).astype(np.int32)],255,cv2.LINE_AA,4)
    if major:
        for _ in range(int(dist[-1]/5)):
            side = rng.choice((-1,1))
            i = rng.integers(0, n-2)
            j = min(n, i+rng.integers(7,105))
            offset = rng.uniform(-.64, 1.36)
            dry = offset < .96
            spread = width[i:j]*offset + tremor(17)[i:j]*.46
            strand = xy[i:j]+norm[i:j]*spread*side
            val = rng.integers(129,235) if dry else rng.integers(42,176)
            cv2.polylines(mask, [np.rint(strand*8).astype(np.int32)], False, int(val), 1, cv2.LINE_AA,3)
    tip = np.rint(xy).astype(int)
    time = 1000 * (start - 55 + (end-start)*(.66*progress + .34*np.linspace(0,1,n)))
    for i in range(n-1, -1, -2):
        cv2.circle(clock,tuple(tip[i]),int(width[i,0]*1.56+4),int(time[i]),-1)


def _lettering(rng):
    mask = np.zeros((H,W),np.uint8)
    clock = np.full((H,W),65535,np.uint16)
    scripts = [_spline(c) for c in _SCRIPT]
    for start, end, lines in [(55.275,56.75,scripts), (57.13,57.59,_tagline())]:
        weight = np.cumsum([0]+[np.linalg.norm(np.diff(p[:,:2],axis=0), axis=1).sum()**.83 for p in lines])
        times = start+(end-start)*weight/weight[-1]
        for i in reversed(range(len(lines))):
            _brush(rng,mask,clock,lines[i],times[i],times[i+1])
    y,x = np.mgrid[:382, :480].astype(np.float32)
    d = np.hypot(x-252,y-201)
    edge = d + 3*_noise(rng,d.shape,6) + 8*_noise(rng,d.shape,16) + 1.8*_noise(rng,d.shape,2)
    pool = _byte((58 - edge)*17)
    mask[:382,:480] = np.maximum(mask[:382,:480],pool)
    clock[:382,:480] = np.minimum(clock[:382,:480],np.maximum(150,150+edge*2.23))
    for cx,cy,number,stamp in [(281,245,45,300),(308,352,16,364),(288,738,16,530),
                               (1443,613,8,1420),(1663,362,7,1580),(1770,559,12,1660)]:
        for _ in range(number):
            x,y = np.rint(rng.normal((cx,cy),(33,31))).astype(int)
            r = int(1+rng.exponential(1.35))
            if y < 791 and mask[y,x] == 0:
                cv2.ellipse(mask,(x,y),(r, max(1,int(.7*r))),float(rng.uniform(0,180)),0,360,225,-1,cv2.LINE_AA)
                cv2.circle(clock,(x,y),r+4,int(stamp+rng.integers(0,54)),-1)
    mask = cv2.GaussianBlur(mask,(3,3),.56)
    mask = _byte(mask.astype(np.float32)+_noise(rng,mask.shape,1)*9*(mask>0))
    clock = cv2.erode(clock,np.ones((5,5),np.uint8))
    clock[(clock==65535) & (mask>0)] = 1750
    return mask,clock


def _hanko(rng):
    seal = np.zeros((416,240),np.uint8)
    cv2.rectangle(seal,(24,25),(216,391),255,-1)
    cv2.rectangle(seal,(37,38),(203,378),0,8)

    def carve(y, line, w=5.1):
        points = np.reshape(line,(-1,2)) + [30,y]
        points = np.rint(points*2+rng.normal(0,1.23,points.shape)).astype(np.int32)
        cv2.polylines(seal,[points],False,0,round(2*w),cv2.LINE_AA)

    for path in [
        (28,0,32,5), (1,8,0,16), (2,9,60,8,58,15),
        (11,20,12,41), (11,20,51,19,50,40,12,41), (13,30,49,29),
        (31,19,31,62), (3,51,3,71), (4,50,58,49,58,71,52,70),
        (13,64,44,61), (42,57,47,65),
    ]:
        carve(28,path)
    for path in [
        (7,0,14,5), (0,12,21,11), (3,22,19,22), (3,33,19,32),
        (3,43,20,43,20,64,4,65,3,43), (56,1,47,5,31,8),
        (44,6,44,38), (29,23,61,22), (30,39,58,39,58,64,30,65,30,39),
    ]:
        carve(115,path,5.55)
    seal = cv2.resize(seal,(120,208),interpolation=cv2.INTER_AREA)
    y,x = np.indices(seal.shape, np.float32)
    seal = cv2.remap(seal,x+.056*(y-104)+.66*_noise(rng,x.shape,6)+.32*_noise(rng,x.shape,1),
                     y-.056*(x-60)+.68*_noise(rng,x.shape,4)+.34*_noise(rng,x.shape,1),cv2.INTER_LINEAR)
    age = 1.1+.1*_noise(rng,x.shape,21)+.13*_noise(rng,x.shape,3)+.17*_noise(rng,x.shape,1)
    return _byte(seal*age.clip(.04,1))


def _pigment(page):
    rng = np.random.default_rng(551)
    mask,clock = _lettering(rng)
    tooth = _noise(rng,mask.shape,1)
    y,x = np.indices(mask.shape,np.float32)
    mask = cv2.remap(mask,x+.41*tooth+.95*_noise(rng,mask.shape,12),
                     y+.43*_noise(rng,mask.shape,1)+.96*_noise(rng,mask.shape,15),cv2.INTER_LINEAR)
    grain = (_noise(rng,mask.shape,28)*7+_noise(rng,mask.shape,6)*3+tooth*3)
    ink = .119*page.astype(np.float32) + np.array([5,4,7],np.float32) + grain[...,None]
    bleed = cv2.GaussianBlur(mask,(11,11),2.4).astype(np.float32)/255
    ink *= (.96 + .11*_noise(rng,mask.shape,110))[...,None]
    a = mask.astype(np.float32)/255
    painted = _mix(page,ink,a+(1-a)*bleed*.25)
    seal = _hanko(rng)
    slot = np.s_[681:889,1734:1854]
    painted[slot] = _mix(page[slot],np.array([169,40,23])+grain[slot][...,None]*1.8,
                        seal.astype(np.float32)/255)
    clock[slot] = _byte((y[slot]-681)*.25+tooth[slot]*5+8).astype(np.uint16)+1990
    return painted, clock, mask


def _sunlight(rng, x, y):
    canopy = np.zeros((H//4,W//4),np.float32)
    for _ in range(37):
        start = rng.uniform([0,0],[W/4,H/4])
        if 95 < start[0] < 424 and 42 < start[1] < 248:
            continue
        angle = rng.uniform(-1.82,-.12)
        direction = np.array([math.cos(angle),math.sin(angle)])
        for j in range(13):
            mid = start + j*direction*3
            tip = mid + rng.uniform(5,23)*np.array([math.cos(angle+.77*(-1)**j),math.sin(angle+.77*(-1)**j)])
            radius = (2+rng.random()*4)*np.roll(direction,1)*[-1,1]
            points = [mid,mid+.56*(tip-mid)+radius,tip,mid+.5*(tip-mid)-radius]
            cv2.fillConvexPoly(canopy,np.rint(points).astype(np.int32),1)
    canopy = cv2.GaussianBlur(canopy,(0,0),5.1)
    dim = cv2.resize(canopy,(W,H),interpolation=cv2.INTER_CUBIC)
    spread = np.clip(((x-1080)/1150)**2+((y-534)/733)**2-.52,0,1)
    ray = x+1.52*y
    light = .19*np.exp(-((ray-1790)/261)**2) + .09*np.exp(-((ray-2410)/122)**2)
    shade = np.clip(1.24-ray/1140,0,.68) + .21*np.exp(-((ray-3480)/298)**2)
    return spread*dim*.61 + shade*.48 - light


def _paper():
    rng = np.random.default_rng(941823)
    y,x = np.indices((H,W),np.float32)
    n = lambda k: _noise(rng,x.shape,k)
    fleck = n(1)
    pulp = n(9)
    age = n(77) + .71*n(28) + .52*pulp + .45*n(5)
    fibres = np.zeros_like(x)
    for _ in range(17200):
        p = rng.uniform((0,0),(W,H))
        angle = rng.uniform(0,math.tau)
        q = p + np.array([math.cos(angle),math.sin(angle)])*rng.gamma(1.7,3.6)
        r = rng.normal((p+q)*.5,.95)
        cv2.polylines(fibres,[np.rint([p,r,q]).astype(np.int32)],False,float(rng.normal(-2,10)),1)
    fibres = cv2.GaussianBlur(fibres,(3,3),.63)
    wash = np.zeros((H//4,W//4),np.float32)
    for _ in range(165):
        p = rng.uniform((0,0),(W//4,H//4))
        angle = rng.uniform(0,math.tau)
        points = rng.normal(0,(rng.uniform(4,19),rng.uniform(4,17)),(13,2))
        c,s = math.cos(angle),math.sin(angle)
        hull = cv2.convexHull(np.rint(points @ [[c,-s],[s,c]]+p).astype(np.int32))
        cv2.fillConvexPoly(wash,hull,float(rng.normal(0,1.6)))
    wash = cv2.resize(cv2.GaussianBlur(wash,(3,3),.67),(W,H),interpolation=cv2.INTER_CUBIC)
    tooth = 3.27*fleck+2.23*n(2.3)+fibres
    values = age*2.25+wash+tooth
    left = x+.036*y-34+np.cos(y*.01)*4
    right = 1983+.046*y-x+np.sin(y*.006)*6
    top = y+.038*x-54+np.sin(x*.005)*5
    base = 1200-.054*x-y+np.cos(x*.009)*3
    edge = np.minimum(np.minimum(left,right),np.minimum(top,base))
    edge += .32*fleck + .59*pulp + 1.31*n(21)
    patina = np.exp(-np.maximum(0,edge)/94)*(1+.25*age)
    shadow = np.clip((1300-x-1.19*y+wash*9)/740,0,1)
    ray = np.clip((x+1.27*y-1130+age*4)/135,0,1)
    bounce = np.exp(-((x+1.14*y-1910)/530)**2)
    shade = .25*shadow+.11*(1-ray)+.35*np.exp(-((x+1.35*y-3780)/450)**2)
    shade += .09*(y/H) + .12*((x/W-.62)**2) - .04*bounce
    shade += _sunlight(rng,x,y)
    shade = shade.clip(-.17,1)
    page = np.empty((H,W,3),np.float32)
    for i,(paper,ambient,wear) in enumerate([(253,126,10),(235,121,19),(194,125,28)]):
        page[...,i] = paper-(paper-ambient)*shade + values - patina*wear
    page += np.exp(-((edge-2)/2.6)**2)[...,None]*21
    page -= np.exp(-((edge-10)/5.7)**2)[...,None]*7
    page += np.exp(-((right-64)/48)**2)[...,None]*9
    stone = np.empty_like(page)
    paver = (age*6.4 + wash*2.15 + tooth*1.34 + n(42)*5)
    contact = np.exp(np.minimum(0,edge)/22)+.55*np.exp(np.minimum(0,edge)/3)
    for i,(sun,sky) in enumerate([(202,101),(170,103),(121,100)]):
        stone[...,i] = sun+(sky-sun)*np.clip(shade*1.9,0,1) + paver - contact*56
    area = np.clip(1-(edge/136),0,1)
    for _ in range(120):
        u,v = rng.integers(0,W),rng.integers(0,H)
        if area[v,u] < .15:
            continue
        d = rng.integers(0,360)
        intensity = float(rng.uniform(5,24))
        cv2.ellipse(values,(u,v),(int(rng.integers(1,9)),int(rng.integers(1,6))),d,0,360,-intensity,-1)
    page -= area[...,None]*np.clip(-values-9,0,15)[...,None]
    result = _mix(stone,page,(edge+.5).clip(0,1))
    return _mix(result,cv2.GaussianBlur(result,(0,0),1.56),area*.76)


class _Cel:
    def __init__(self,w,h,pose):
        self.surface = cairo.ImageSurface(cairo.FORMAT_ARGB32,2*w,2*h)
        self.c = cairo.Context(self.surface)
        self.c.scale(2,2)
        self.c.set_line_cap(cairo.LINE_CAP_ROUND)
        self.c.set_line_join(cairo.LINE_JOIN_ROUND)
        self.pose = pose
        self.w, self.h = w,h

    def __call__(self,fill,*parts,line=None,width=2.8,clip=False):
        c = self.c
        c.move_to(*self.pose(*parts[0]))
        for part in parts[1:]:
            if len(part)==2:
                c.line_to(*self.pose(*part))
            else:
                c.curve_to(*self.pose(*part[:2]),*self.pose(*part[2:4]),*self.pose(*part[4:]))
        if fill:
            c.close_path()
            c.set_source_rgb(*(a/255 for a in bytes.fromhex(fill)))
            c.fill_preserve()
        if line:
            c.set_line_width(width)
            c.set_source_rgb(*(a/255 for a in bytes.fromhex(line)))
            c.stroke_preserve()
        if clip:
            c.clip()
        c.new_path()

    def image(self):
        self.surface.flush()
        a = np.frombuffer(self.surface.get_data(),dtype=np.uint8).reshape(2*self.h,2*self.w,4)
        return cv2.resize(a,(self.w,self.h),interpolation=cv2.INTER_LANCZOS4)[:,:,[2,1,0,3]].copy()


@lru_cache(maxsize=4)
def _paw(squash):
    def pose(x,y):
        return x + (x-164)*squash/1040, y + (223-y)*squash/325
    c = _Cel(370,270,pose)
    contour = [(47,-65), (47,0,58,34,74,62), (61,54),(68,72,74,86,83,97),
               (74,96),(87,120,83,132,89,157), (84,153),
               (85,183,98,204,123,208), (139,211,143,206,149,207),
               (165,228,196,235,222,218), (247,234,289,216,296,190),
               (319,182,321,154,302,129), (289,111,268,101,255,81),
               (263,85), (239,56,226,33,222,9), (231,16),
               (222,-1,213,-26,214,-57)]
    c("563634",*contour,line="352127",width=3.4,clip=True)
    c("865044",(54,-54),(162,-50),(193,42,229,91,265,110),(282,122),
      (265,115,242,111,222,121),(237,110),(210,112,190,128,176,152),
      (171,138),(156,144,149,158,149,173),(140,157),
      (127,158,118,163,114,175),(108,153,117,130,130,116),
      (116,120),(148,77,84,22,54,-54))
    c("b8704b",(156,-55),(247,-30),(318,103),(326,196),
      (299,189),(299,162,280,135,253,131),(268,133),
      (259,113,235,103,216,97),(230,98),(205,75,190,61,182,28),
      (196,49),(182,14,169,7,156,-55))
    c("cc683c",(8,-60),(224,-66),(232,8),(219,6),
      (219,6,226,22,226,28),(206,10),(208,24),
      (193,7,189,1,183,-5),(194,25),(175,11,162,-1,157,-9),
      (163,11),(143,-10),(149,14),(135,8),(148,34),(116,18),
      (126,36),(98,20),(108,39),(83,16),(88,40),(65,23),(69,45),(32,27))
    c("ffaf50",(158,-50),(227,39),(221,10),(240,29),(227,-47))
    c("3e2930",(20,2),(91,109),(78,93),
      (111,138,78,171,121,189),(135,195,144,187,142,166),
      (158,210,177,211,188,209),(206,206,215,207,215,177),
      (223,218,259,220,280,207),(273,221),(222,240),(98,233))
    c("72423c",(162,129),(202,98,228,139,232,165),
      (205,148,197,146,185,154),(193,147),(171,148,159,161,158,170))
    c("9a5e4b",(235,122),(270,119,294,151,288,176),
      (283,157,261,145,244,151),(255,144),(247,136,237,134,223,138))
    c("a5674d",(155,138),(158,133,175,118,192,122),
      (181,122,173,127,168,131),(174,126))
    c("ffbc6c",(203,-15),(240,0),(341,128),(353,199),(292,195),
      (307,181,307,150,285,127),(304,147),(290,109,250,115,226,50),
      (236,63),(223,41,212,17,203,-15))
    c("ffe7a1",(220,0),(240,38),(340,114),(330,189),
      (306,186),(317,142,300,139,283,115),(290,120),
      (250,82,228,50,220,0))
    c("edaa6b",(267,137),(285,143,295,165,295,182),
      (291,167,280,147,267,137))
    c("76444a",(87,178),(97,195,120,207,133,201),
      (111,214),(85,191))
    c("7f4a43",(158,212),(189,227,207,215,211,212),
      (198,227),(178,227))
    c("995c45",(228,216),(252,219,271,212,284,202),
      (259,229),(230,221))
    for path in [[(135,151),(133,161,134,202,152,212),(148,201,139,200,135,151)],
                 [(222,155),(208,174,208,207,225,220),(218,205,212,181,222,155)],
                 [(296,194),(292,180,289,155,275,150),(293,155,297,179,299,194)],
                 [(112,114),(130,90,132,82,137,70),(136,90,123,104,112,114)]]:
        c("32202a",*path)
    for path in [[(99,106),(105,112),(103,102)],[(150,80),(159,65),(156,76)],
                 [(184,53),(190,70),(196,76)],[(239,108),(251,111),(245,104)],
                 [(142,123),(149,116),(148,112)],[(209,148),(213,153),(215,161)]]:
        c("603634",*path)
    c.c.reset_clip()
    c(None,*contour,line="40252a",width=1.9)
    c(None,(220,3),(230,47,249,83,276,101),line="ffdb7e",width=1.45)
    c("ffde90",(207,9),(220,56,260,85,280,112),(239,79,211,46,207,9))
    c("ffd179",(243,73),(262,93,290,105,294,118),(287,106,260,102,243,73))
    c("b87451",(151,109),(167,91,166,84,167,79),(171,87,166,95,151,109))
    c("b87451",(133,116),(138,108,148,97,151,94),(148,102,143,110,133,116))
    c("6b4340",(120,132),(131,129,132,124,139,115),(135,124,133,127,120,132))
    image = c.image()
    mask = np.zeros((445,420),np.uint8)
    cv2.ellipse(mask,(192,200),(117,36),0,0,360,182,-1)
    contact = cv2.GaussianBlur(mask,(0,0),9)
    mask[:] = 0
    cv2.fillPoly(mask,[np.array([(-120,-75),(201,-44),(306,173),(268,216),
                                 (-146,478),(-214,196)])],184)
    shade = cv2.GaussianBlur(cv2.resize(mask,(105,111)),(0,0),4)
    shade = cv2.resize(shade,(420,445),interpolation=cv2.INTER_CUBIC)
    density = np.minimum(1,(shade.astype(np.float32)*.58+contact*.85)/255)
    return image,density


@lru_cache(maxsize=3)
def _tail(bend,flick):
    def pose(x,y):
        d = (700-x)/640
        return x+flick*d**3*.21, y + bend*d + flick*d**3
    c = _Cel(714,340,pose)
    shape = [(750,-201),(558,-231,464,-134,389,-81),
             (283,-12,235,74,106,91),(127,83),(82,101,38,97,5,85),
             (48,130,122,147,169,151),(134,152),(172,168,229,177,276,171),
             (258,179),(321,187,370,177,411,162),(393,174),
             (461,169,524,148,568,109),(555,128),
             (627,87,685,49,755,-26)]
    c("dc6b30",*shape,line="773728",width=3.4,clip=True)
    c("ff9f3c",(240,48),(464,-184),(625,-158),(619,-122,500,10,407,44),
      (430,20),(324,94),(346,66),(245,93))
    c("f98934",(414,79),(530,4,583,-86,632,-92),
      (585,-29,524,63,414,79))
    c("ffe5aa",(213,53),(290,9),(250,53),(192,74))
    c("b64b29",(96,101),(257,127,328,127,416,92),(381,116),
      (464,92,502,76,534,52),(511,76),(573,60,662,-13,710,-60),
      (665,-4),(747,-68),(726,183),(265,237))
    c("953e28",(235,145),(297,176,341,159,383,148),(355,164),
      (440,153,522,134,560,97),(548,117),(644,45),(601,97),(743,36),(620,255),(99,235))
    c("ffeebd",(-60,35),(246,-12),(368,-60),
      (306,-2,274,49,270,51),(330,17),(292,73),(359,48),
      (337,76,298,100,298,100),(344,88),(319,101,314,113,301,124),
      (371,111),(355,133,327,149,327,149),(387,148),(340,173),
      (391,173),(391,203),(-90,211))
    c("e6b984",(0,86),(112,128,201,118,252,106),(221,126),
      (246,125,290,118,322,100),(300,124),(371,111),
      (346,138,327,149,327,149),(387,148),(339,173),
      (391,173),(391,206),(-12,202))
    c("d49869",(64,128),(158,163,238,151,276,141),(254,154),
      (300,149,307,144,331,137),(318,149),(381,148),
      (330,176),(389,176),(351,197),(81,165))
    c("fff8d1",(10,95),(254,-17),(319,-23),
      (291,14,235,58,188,68),(210,55),(149,92,104,105,60,102))
    c("ffe590",(350,16),(398,-44,443,-65,462,-77),
      (432,-48,375,3,350,16))
    for points in [[(469,52),(506,28),(478,51)],[(545,24),(580,-2),(565,14)],
                   [(391,108),(407,93),(383,106)],[(276,94),(255,97),(303,76)]]:
        c("ffd17b",*points)
    for points in [[(500,85),(519,69),(508,74)],[(396,146),(441,133),(413,144)],
                   [(571,57),(623,19),(588,39)],[(457,121),(475,111),(469,119)]]:
        c("903f30",*points)
    c.c.reset_clip()
    c(None,*shape,line="803c2c",width=2.2)
    image = c.image()
    sm = cv2.GaussianBlur(image,(0,0),2.25)
    silhouette = np.zeros((420,960),np.uint8)
    silhouette[:340,235:949] = image[:,:,3]
    silhouette = cv2.warpAffine(silhouette,np.float32([[1,0,-137],[0,1,85]]),(960,420))
    shade = cv2.resize(cv2.GaussianBlur(cv2.resize(silhouette,(120,53)),(0,0),6),(960,420))
    return sm,shade.astype(np.float32)*(.24/255)


def _lay(frame,cel,x):
    h,w = cel.shape[:2]
    part = frame[:h,x:x+w]
    part[:] = cv2.add(cel[:,:,:3],cv2.multiply(part,cv2.cvtColor(255-cel[:,:,3],cv2.COLOR_GRAY2RGB),scale=1/255))


def _animal(frame,t):
    squash = (2,11,7,4,0)[min(4,max(0,int((t-55.1)*24)))]
    paw,shadow = _paw(squash)
    frame[:445,:420] = _mix(frame[:445,:420],(66,44,60),shadow)
    _lay(frame,paw,0)
    motion = [(0,0),(9,0),(24,-5),(30,2),(4,41),(-67,74),(-152,66),
              (-173,26),(-151,-14),(-112,-2),(-73,0),(-58,0)]
    bend,flick = motion[min(len(motion)-1,max(0,int((t-57.95)*12)))]
    tail,shadow = _tail(bend,flick)
    frame[:420,-960:] = _mix(frame[:420,-960:],(147,81,55),shadow)
    _lay(frame,tail,W-tail.shape[1])


@lru_cache(maxsize=1)
def _plates():
    page = _paper()
    painted,clock,mask = _pigment(page)
    glint = cv2.subtract(mask,cv2.warpAffine(mask,np.float32([[1,0,1],[0,1,4]]),(W,H)))
    saturated = cv2.subtract(painted,(13,10,7,0))
    gloss = cv2.add(saturated,cv2.cvtColor(glint//7,cv2.COLOR_GRAY2RGB))
    wet = painted.copy()
    cv2.copyTo(gloss,mask,wet)
    return page,painted,clock,wet


def title(t):
    """Final shot, 55.10 through 60.00 seconds. Returns an independent RGB frame."""
    page,painted,clock,wet = _plates()
    if t < 55.15:
        frame = page.copy()
    elif t < 57.635:
        frame = page.copy()
        ms = round((t-55)*1000)
        cv2.copyTo(wet,cv2.compare(clock,ms,cv2.CMP_LE),frame)
        cv2.copyTo(painted,cv2.compare(clock,max(0,ms-105),cv2.CMP_LE),frame)
        if ms > 2120:
            part = np.s_[772:946,242:1712]
            damp = ((ms-clock[part].astype(np.float32)+22)/67).clip(0,1)
            frame[part] = _mix(page[part],painted[part],damp)
    else:
        frame = painted.copy()
    _animal(frame,t)
    if t > 59:
        a = min(1,(t-59)/.49)
        cv2.addWeighted(frame,1-a,page,a,0,frame)
    if t > 59.52:
        frame = cv2.convertScaleAbs(frame,alpha=max(0,(59.95-t)/.43))
    return frame
