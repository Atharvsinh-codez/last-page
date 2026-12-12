import os, sys, math, time
from pathlib import Path
from functools import lru_cache
from math import sin, cos, pi
sys.path.insert(0, str(Path(__file__).parent/'.runtime'))
import numpy as np
import cv2 as cv
import cairo
from PIL import Image
from scipy.ndimage import gaussian_filter

W,H=2048,1152
cv.setNumThreads(3)
F=np.float32
rng=np.random.default_rng
def unit(v):
    return np.array(v)/np.linalg.norm(v)
SUN_DIR=unit([-.72,-.92,-1])
def byte(a):
    return np.clip(a,0,255).astype('uint8')
def sat(x):
    return min(1,max(0,x))
def rgb(c):
    if isinstance(c,str):
        return tuple(v/255 for v in bytes.fromhex(c))
    return tuple(v/255 for v in c)
def col(c,m=1):
    return tuple(min(255,max(0,int(v*m))) for v in c)
def blur(a,s):
    return cv.GaussianBlur(a,(0,0),s,borderType=cv.BORDER_REFLECT_101)
def noise(r,w,h,s,t=None):
    p=r.standard_normal((max(2,round(h/(t or s))),max(2,round(w/s))),dtype=F)
    p=(p-p.mean())/max(.01,p.std())
    return cv.resize(p,(w,h),interpolation=cv.INTER_CUBIC)
def fbm_gouache(r,w,h):
    n=sum(a*noise(r,w,h,x,y) for a,x,y in [(.68,72,68),(.48,26,29),(.34,10.5,9.5),(.23,4.5,4.8)])
    d=np.zeros((h//4,w//4),F)
    for i in range(95):
        p=cv.boxPoints(((r.uniform(0,w/4),r.uniform(0,h/4)),(r.uniform(8,50),r.uniform(2,15)),r.uniform(-180,180)))
        cv.fillConvexPoly(d,np.int32(p),float(r.normal(0,.64)))
    return n+cv.resize(blur(d,1.15),(w,h))+r.normal(0,.36,n.shape).astype(F)
def paint(a,seed,amount=5):
    n=fbm_gouache(rng(seed),a.shape[1],a.shape[0])
    b=a.astype(F)
    b+=n[:,:,None]*amount
    b[:,:,0]+=np.maximum(0,71-b[:,:,1])*.07
    return byte(b)
def over(a,b):
    alpha=b[:,:,3]
    return cv.add(cv.multiply(a,cv.cvtColor(255-alpha,cv.COLOR_GRAY2RGB),scale=1/255),b[:,:,:3])
def make_disc_kernel(radius=7.8):
    n=math.ceil(radius)
    y,x=np.mgrid[-n:n+1,-n:n+1]
    d=np.hypot(x,y)/radius
    k=np.clip((1-d)*radius+.5,0,1)*(1+.22*d**6)
    return F(k/k.sum())
def defocus(b,r=7.8):
    b=cv.filter2D(b,-1,make_disc_kernel(r))
    for k in [0,2]:
        b[:,:,k]=cv.warpAffine(b[:,:,k],F([[1,0,k-1],[0,1,0]]),(b.shape[1],b.shape[0]),borderMode=cv.BORDER_REFLECT_101)
    return b
class Cel:
    def __init__(self,w=W,h=H,ss=2):
        self.w,self.h=w,h
        self.s=cairo.ImageSurface(cairo.FORMAT_ARGB32,w*ss,h*ss)
        self.c=cairo.Context(self.s)
        self.c.scale(ss,ss)
        self.c.set_line_join(cairo.LINE_JOIN_ROUND)
        self.c.set_line_cap(cairo.LINE_CAP_ROUND)
    def image(self,straight=False):
        self.s.flush()
        p=np.frombuffer(self.s.get_data(),np.uint8).reshape(self.s.get_height(),-1,4)
        p=cv.cvtColor(cv.resize(p,(self.w,self.h),interpolation=cv.INTER_LANCZOS4),cv.COLOR_BGRA2RGBA)
        if straight:
            p[:,:,:3]=byte(p[:,:,:3].astype(F)*255/np.maximum(1,p[:,:,3:]))
        return p
    def path(self,pts,fill=None,ink=None,width=1,a=1,smooth=False):
        c=self.c
        c.move_to(*pts[0])
        if smooth:
            q=np.array([pts[0],*pts,pts[-1]],float)
            for i in range(1,len(q)-2):
                c.curve_to(*(q[i]+(q[i+1]-q[i-1])/6),*(q[i+1]-(q[i+2]-q[i])/6),*q[i+1])
        else:
            for p in pts[1:]:
                c.line_to(*p)
        if fill:
            c.close_path()
            c.set_source_rgba(*rgb(fill),a)
            c.fill_preserve()
        if ink:
            c.set_line_width(width)
            c.set_source_rgba(*rgb(ink),a)
            c.stroke()
        c.new_path()
    def dot(self,x,y,r,color,a=1):
        self.c.arc(x,y,r,0,2*pi)
        self.c.set_source_rgba(*rgb(color),a)
        self.c.fill()
    def brush(self,pts,ink,w,z=0,seed=0):
        p=np.array(pts,float)
        p+=rng(seed).normal(0,.35,p.shape)
        w*=max(.25,min(1,1/(1+z/(19*.45))))
        for i in range(len(p)-1):
            q=p[max(i-1,0):i+3]
            v=p[i]+(p[i+1]-q[0])/6
            u=p[i+1]-(q[-1]-p[i])/6
            c=self.c
            c.move_to(*p[i])
            c.curve_to(*v,*u,*p[i+1])
            c.set_line_width(w*(.12+.88*sin(pi*(i+.5)/(len(p)-1))**.65))
            c.set_source_rgb(*rgb(ink))
            c.stroke()

class Camera3D:
    def __init__(self,eye=(0,-6,1.34),target=(-1.12,4,2.68),f=1480):
        self.eye=np.array(eye,float)
        d=unit(np.subtract(target,eye))
        x=unit(np.cross(d,[0,0,1]))
        self.R=np.array([x,np.cross(d,x),d])
        self.K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1]])
        self.P=self.K@self.R
        self.horizon=H/2+f*d[2]/np.hypot(*d[:2])
        y,x=np.indices((H,W),dtype=F)
        self.rays=cv.transform(cv.merge((x,y,np.ones_like(x))),F(np.linalg.inv(self.P)))
    def project(self,p):
        v=self.P@(np.array(p)-self.eye)
        return v[:2]/v[2]
    def segment(self,p,q):
        p,q=np.array(p,float),np.array(q,float)
        d,e=[self.R[2]@(u-self.eye) for u in (p,q)]
        if max(d,e)<.05:
            return
        if min(d,e)<.05:
            v=p+(q-p)*((.05-d)/(e-d))
            if d<.05:p=v
            else:q=v
        return [self.project(p),self.project(q)]
    def plane(self,a,uv,p0,e1,e2,fog=.032,start=4,air=(49,67,109)):
        h,w=uv.shape[:2]
        if uv.shape[2]==3:
            uv=cv.cvtColor(uv,cv.COLOR_RGB2RGBA)
        else:
            uv=uv.copy()
            uv[:,:,:3]=byte(uv[:,:,:3].astype(F)*uv[:,:,3:]/255)
        M=self.P@np.column_stack((e1,e2,p0-self.eye))@np.diag([1/w,1/h,1])
        b=cv.warpPerspective(uv,M,(W,H))
        n=unit(np.cross(e1,e2))
        den=cv.transform(self.rays,F([n]))
        depth=F((n@(p0-self.eye)))/np.where(abs(den)<1e-7,1e-7,den)
        b[depth<=.05]=0
        if fog:
            dist=depth*np.sqrt(np.einsum('ijk,ijk->ij',self.rays,self.rays))
            k=1-np.exp(-np.maximum(0,dist-start)*fog)
            for i in range(3):
                b[:,:,i]=byte(b[:,:,i]*(1-k)+k*b[:,:,3]*(air[i]/255))
        a[:]=over(a,b)
    def cast(self,cel,p,q,color,w):
        seg=self.segment(p,q)
        if seg:
            cel.path(seg,None,color,w)
def mirror(p,p0=(0,0,0),n=(0,0,1)):
    p=np.array(p,float)
    return p-2*np.expand_dims((p-p0)@n,-1)*n

def paving(w,h,meters,seed):
    r=rng(seed)
    y,x=np.indices((h,w),dtype=F)
    x=(x+noise(r,w,h,32)*2+noise(r,w,h,7)*.8)*meters/w/.85+2
    y=(y+noise(r,w,h,35)*2+noise(r,w,h,6)*.9)*meters/w/.7+2
    gx=x.astype('int32')
    gy=y.astype('int32')
    off=r.uniform(.18,.82,(gy.max()+2,gx.max()+2,3)).astype(F)
    d1=d2=np.full_like(x,100)
    tone=0
    for j in range(-1,2):
        for i in range(-1,2):
            ox,oy,v=off[gy+j,gx+i].transpose(2,0,1)
            d=(gx+i+ox-x)**2+(gy+j+oy-y)**2
            tone=np.where(d<d1,v,tone)
            d2=np.minimum(d2,np.maximum(d,d1))
            d1=np.minimum(d,d1)
    gap=np.sqrt(d2)-np.sqrt(d1)
    g=fbm_gouache(r,w,h)
    return F((tone-.5)*24+g*4-29*np.exp(-gap*55)+13*np.exp(-((gap-.045)*65)**2))

def beam_coordinates(x,y,z):
    t=(6-y)/-SUN_DIR[1]
    return x-t*SUN_DIR[0]-2.23,z-t*SUN_DIR[2]
def aperture(x,z):
    return (abs(x)<1.31)&(z>1.25)&(z<5.02+np.sqrt(np.maximum(0,1.31**2-x*x)))&(abs(x)>.045)&(abs(abs(x)-.66)>.026)&(abs((z-1.25)%.94-.47)<.45)
def stone(camera,a):
    w,h=2304,1296
    y,x=np.indices((h,w),dtype=F)
    x=x*16/w-8
    y=6-y*9/h
    b=paving(w,h,16,63)
    u,v=beam_coordinates(x,y,0)
    light=gaussian_filter(aperture(u,v).astype(F),4)
    light+=.42*np.exp(-.42*u*u-.13*(v-4)**2)
    slab=byte(b[:,:,None]*F([.76,.91,1])+F([36,41,62])+light[:,:,None]*F([62,97,127]))
    refl=a.copy()
    camera.plane(a,slab,(-8,6,0),(16,0,0),(0,-9,0))
    y,x=np.indices((H,W),dtype=F)
    hy=float(camera.horizon)
    r=rng(641)
    ry=2*hy-y+noise(r,W,H,42,2)*2.7
    wet=cv.remap(refl,x,ry,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
    p,q,s=mirror([(1.03,6,1.25),(3.43,6,1.25),(1.03,6,6.3)])
    uv=cv.resize(window(),(300,630),interpolation=cv.INTER_AREA)
    camera.plane(wet,uv,p,q-p,s-p)
    wet=cv.remap(wet,x,2*hy-ry,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
    dist_t=np.clip((y-hy)/max(1,H-hy),0,1)
    mask=np.clip((noise(r,W,H,98,18)+.25*noise(r,W,H,28,4)+.75)*.65,0,1)
    alpha=(.09+.48*(1-dist_t)**1.4)*mask
    alpha*=np.clip((y-953-.018*(x-1024))/14,0,1)
    return byte(a+(wet.astype(F)-a)*alpha[:,:,None])

def line(a,p,q,c,w=1):
    cv.line(a,tuple(map(int,p)),tuple(map(int,q)),c,w,cv.LINE_AA)
def rect(a,x,y,u,v,c):
    cv.rectangle(a,(int(x),int(y)),(int(u),int(v)),c,-1)
def poly(a,p,c):
    cv.fillPoly(a,[np.int32(p)],c,cv.LINE_AA)
def ivy(c,r,x,y,length,scale=1):
    dx=r.uniform(-.29,.29)
    b=r.uniform(0,6)
    def vine(t):
        return x+t*dx+sin(t/39+b)*13*scale,y+t
    c.brush([vine(t) for t in np.linspace(0,length,14)],'182634',3.4*scale)
    for t in np.arange(0,length,8*scale):
        X,Y=vine(t)
        k=scale*r.uniform(7,20)*(1-.5*t/length)
        angle=r.uniform(-.2,1.38) if r.random()<.5 else r.uniform(1.8,3.4)
        def pt(u,v):
            return X+k*(u*cos(angle)-v*sin(angle)),Y+k*(u*sin(angle)+v*cos(angle))
        color=[(26,46,48),(33,64,62),(44,79,67),(38,56,61),(65,94,78)][r.integers(5)]
        c.path([pt(0,0),pt(.06,-.4),pt(.44,-.32),pt(.67,-.41),pt(.71,-.26),pt(1.39,0),pt(.54,.37),pt(.24,.43)],color,'152332',.65)
        c.path([pt(0,0),pt(.08,-.32),pt(.48,-.25),pt(1.27,0),pt(.42,-.04)],col(color,1.39))
        c.path([pt(0,0),pt(.87,0)],None,'9ca778',.72,.6)

@lru_cache(None)
def window():
    w,h=600,1140
    r=rng(183)
    y,x=np.indices((h,w),dtype=F)
    base=F([79,148,217])+(y/h)[:,:,None]*F([121,95,38])
    base+=np.exp(-((x-392)**2+(y-318)**2)/50000)[:,:,None]*F([138,101,65])
    a=byte(base+fbm_gouache(r,w,h)[:,:,None]*6)
    cv.circle(a,(392,318),79,(252,255,248),-1,cv.LINE_AA)
    metal=(31,46,70)
    for i in range(-16,17):
        for s in [-1,1]:
            line(a,(0,i*130),(600,i*130+s*990),(85,133,168),2)
    for x0 in [150,300,450]:
        line(a,(x0,300),(x0,h),metal,12 if x0!=300 else 23)
        line(a,(x0+6,300),(x0+6,h),(80,115,141),2)
    for y0 in range(301,h,210):
        line(a,(0,y0),(w,y0),metal,8)
    for x0 in [75,225,375,525]:
        cv.ellipse(a,(x0,419),(74,109),0,180,360,metal,11,cv.LINE_AA)
        for y0 in range(510,h,210):
            poly(a,[(x0,y0-33),(x0+19,y0),(x0,y0+34),(x0-19,y0)],(65,94,117))
            poly(a,[(x0,y0-24),(x0+12,y0),(x0,y0+24),(x0-12,y0)],(255,222,139))
    for j in range(12):
        th=j*pi/6
        p=(int(300+107*cos(th)),int(186+107*sin(th)))
        cv.ellipse(a,p,(68,27),j*30,0,360,metal,7,cv.LINE_AA)
        radius=460 if sin(th)<0 else 113/max(.01,sin(th))
        if radius>170:
            line(a,(300+155*cos(th),186+155*sin(th)),(300+radius*cos(th),186+radius*sin(th)),metal,7)
    for rad in [42,164,180]:
        cv.circle(a,(300,186),rad,metal,11,cv.LINE_AA)
    for x0 in [0,600]:
        cv.circle(a,(x0,300),120,metal,12,cv.LINE_AA)
    a=cv.cvtColor(a,cv.COLOR_RGB2RGBA)
    a[(y<300)&((x-300)**2+(y-300)**2>300**2)]=0
    return a

palette=[(101,53,48),(81,42,47),(42,63,67),(81,70,55),(46,56,80),(109,72,52),(114,91,66),(65,48,59),(40,65,60),(67,57,48),(133,113,83),(83,63,46)]
def spine(a,r,x,y,w,h,dx,lum=1):
    base=col(palette[r.integers(len(palette))],lum*r.uniform(.64,1.3))
    gilt=col((190,150,89),lum*r.uniform(.45,1.05))
    def p(u,v):
        return x+u*w+v*dx,y-h*v+sin(dx)*u*w*.05
    def band(u,v,g,f,color):
        poly(a,[p(u,v),p(u,f),p(g,f),p(g,v)],color)
    band(0,0,1,1,(13,16,26))
    band(.05,.014,.91,.98,base)
    band(.7,.03,.94,.98,col(base,.67))
    band(.14,.05,.26,.96,col(base,1.28))
    band(.13,.976,.83,.99,col(base,1.64))
    for v in [.08,.89]+([.14,.68,.84] if r.random()<.53 else []):
        band(.08,v,.87,v+.018,col(base,.48))
        band(.1,v+.016,.82,v+.027,gilt)
    if r.random()<.7:
        v=r.uniform(.38,.67)
        band(.1,v,.84,v+.16,col(base,.55) if r.random()<.75 else col((201,173,118),.83*lum))
        for k in range(r.integers(1,5)):
            line(a,p(r.uniform(.14,.37),v+.03+k*.032),p(r.uniform(.58,.81),v+.03+k*.032),gilt,max(1,int(w/29)))
    if r.random()<.5:
        poly(a,[p(.48,.25),p(.24,.31),p(.48,.38),p(.73,.31)],gilt)
        poly(a,[p(.48,.268),p(.32,.31),p(.48,.36),p(.65,.31)],base)
    for _ in range(r.integers(3,13)):
        u,v=r.uniform(.07,.85),r.uniform(.04,.95)
        line(a,p(u,v),p(u+.06,v+.013),col(base,1.68),1)
def cornice(a,x,y,w,s):
    for i,j,c in [(-9,19,'100f1e'),(-8,3,'766052'),(-6,4,'4e3534'),(-2,6,'281f2c'),(3,2,'655044'),(5,3,'3e3034')]:
        rect(a,x,y+i*s,x+w,y+(i+j)*s,tuple(bytes.fromhex(c)))
def stacks(seed,bays=8,rows=17):
    r=rng(seed)
    w,h=bays*400,rows*108
    a=np.full((h,w,3),(15,16,28),np.uint8)
    for i in range(bays):
        for j in range(rows):
            x=i*400+15
            y=(j+1)*108-7
            while x<i*400+372:
                wid=r.uniform(9,25)
                height=r.uniform(51,95)
                lean=r.uniform(6,22) if r.random()<.09 else r.uniform(-2,2)
                if r.random()<.048 and x<i*400+293:
                    for k in range(r.integers(2,5)):
                        rect(a,x,y-15*k-14,x+73,y-15*k,palette[r.integers(12)])
                        rect(a,x+5,y-15*k-11,x+72,y-15*k-4,(137,113,84))
                    x+=77
                else:
                    spine(a,r,x,y,wid,height,lean)
                    x+=wid+max(0,lean*.89)
            cornice(a,i*400,y+8,400,.86)
        x=i*400
        for d,c in [(17,(13,14,24)),(14,(50,36,39)),(10,(81,55,45)),(7,(51,40,42)),(4,(67,48,42))]:
            rect(a,x-d,0,x+d,h,c)
        for y in range(0,h,324):
            cornice(a,x-23,y,46,1.9)
    for y in range(h-648,0,-648):
        cornice(a,0,y,w,2.2)
    return a

def glow(a,x,y,sx,sy,color):
    x0,y0=max(0,int(x-sx*3)),max(0,int(y-sy*3))
    x1,y1=min(W,int(x+sx*3)),min(H,int(y+sy*3))
    if x0>=x1 or y0>=y1:return
    dy,dx=np.ogrid[y0:y1,x0:x1]
    m=F(np.exp(-.5*(((dx-x)/sx)**2+((dy-y)/sy)**2)))
    b=a[y0:y1,x0:x1]
    b[:]=byte(b+m[:,:,None]*F(color))
def shaft(a,cam):
    rays=cam.rays[::3,::3]
    d=np.zeros(rays.shape[:2],F)
    for y in np.linspace(-1,5.99,65):
        t=(y+6)/rays[:,:,1]
        z=cam.eye[2]+rays[:,:,2]*t
        u,v=beam_coordinates(rays[:,:,0]*t,y,z)
        d+=F(aperture(u,v)&(z>0))*(1+.5*np.sin(19*u)+.25*np.cos(44*u))
    d=cv.resize(blur(d,1.9),(W,H),interpolation=cv.INTER_CUBIC)
    a[:]=byte(a+d[:,:,None]*F([1.08,1.86,2.46]))
    glow(a,1480,467,240,350,(24,51,63))
def railing(cam,c,x0,x1,y,z):
    for x in np.arange(x0,x1,.132):
        cam.cast(c,(x,y,z),(x,y,z+.67),'171827',5)
        p=cam.project((x,y,z+.43))
        c.dot(*p,5,'252539')
        c.dot(p[0]+2,p[1]-2,2,'967959')
    for h,w in [(-.09,32),(.03,13),(.64,5),(.69,8)]:
        cam.cast(c,(x0,y,z+h),(x1,y,z+h),'141423',w)
        cam.cast(c,(x0,y,z+h+.025),(x1,y,z+h+.025),'655049',w*.23)
    for x in np.linspace(x0,x1,8):
        cam.cast(c,(x,y,z-.12),(x,y,z+.74),'272231',15)
        cam.cast(c,(x+.03,y,z-.07),(x+.03,y,z+.74),'594444',4)
        p=cam.project((x,y,z+.8))
        c.dot(*p,10,'201e2c')
        c.dot(p[0]+3,p[1]-5,3,'997661')
        c.path([cam.project((x+u,y,z+v)) for u,v in [(-.12,-.15),(0,-.52),(.12,-.15)]],'191827')
@lru_cache(None)
def hall():
    cam=Camera3D()
    a=np.full((H,W,3),(18,22,40),np.uint8)
    r=rng(927)
    rear=stacks(1985,8,16)
    h,w=rear.shape[:2]
    rect(rear,2010,0,2815,h,(42,40,54))
    for y in range(0,h,95):
        for x in range(2020+(y//95%2)*147,2813,295):
            rect(rear,x,y,min(x+290,2810),y+90,col((73,68,74),r.uniform(.75,1.24)))
            line(rear,(x,y),(min(x+290,2810),y),(124,107,99),3)
    u=2410
    v=h-5.02*216
    for rad,c in [(369,(15,20,32)),(352,(100,83,71)),(340,(54,45,49)),(325,(27,28,43)),(300,(88,87,89))]:
        cv.circle(rear,(u,int(v)),rad,c,-1,cv.LINE_AA)
        rect(rear,u-rad,v,u+rad,h-239,c)
    cornice(rear,u-395,h-246,790,3)
    rear=paint(rear,231,5)
    cam.plane(a,rear,(-8.93,6,8),(14.82,0,0),(0,0,-8),.017)
    cam.plane(a,window(),(.92,5.98,6.33),(2.62,0,0),(0,0,-5.08),0)
    for x,d,seed in [(-6.8,1,842),(5,-1,85)]:
        side=paint(stacks(seed,5,16),seed,4)
        cam.plane(a,side,(x,6,8),(0,-10,0),(0,0,-8),.018)
    a=stone(cam,a)
    c=Cel()
    for x,y in [(-6.8,5.92),(-6.8,4.1),(5,5.92),(5,4.1)]:
        for width,color,off in [(49,'151526',0),(36,'372f38',0),(20,'252435',0),(4,'715747',.08)]:
            cam.cast(c,(x+off,y,0),(x+off,y,8),color,width)
    railing(cam,c,-6.92,.39,5.11,3.3)
    for i in range(20):
        z=i*.278
        x=-4.4+.26*z
        y=3.44+.27*z
        cam.cast(c,(x,y,z),(x+.63,y,z),'211b27',9)
        cam.cast(c,(x,y,z+.02),(x+.63,y,z+.02),'73543e',3)
    for x in [-4.4,-3.77]:
        for off,w,color in [(0,17,'151626'),(0,12,'493439'),(.03,4,'99704b')]:
            cam.cast(c,(x+off,3.44,0),(x+off+1.4,4.89,5.38),color,w)
        p=cam.project((x,3.44,0))
        cam.cast(c,(x,3.44,0),(x-.45,2.9,0),'19192d',8)
    for x,y in [(-6.8,5.92),(-6.8,4.1),(5,5.92),(5,4.1)]:
        X,Y=cam.project((x,y,0))
        for i in range(5):
            w=26+i*2
            c.path([(X-w,Y-23+i*6),(X+w,Y-23+i*6)],None,['513740','211e31','352737','16182a','17182a'][i],8)
    for x,y,L,n in [(1278,-35,511,8),(1640,0,730,9),(562,438,410,6),(1004,436,220,4),(1780,0,390,6),(121,0,600,7)]:
        for _ in range(n):
            ivy(c,r,x+r.uniform(-78,78),y,r.uniform(.23,1)*L,r.uniform(.56,1.34))
    a=over(a,c.image())
    y,x=np.indices((H,W),dtype=F)
    amb=.44+.55*np.exp(-((x-1380)/800)**2-((y-670)/680)**2)+.33*np.clip((y-620)/346,0,1)
    a=byte(a*amb[:,:,None]*F([.81,.93,1.15])+F([3,6,13]))
    shaft(a,cam)
    c=Cel()
    for _ in range(430):
        x,y=r.uniform(920,1730),r.uniform(50,1060)
        if abs(x+.53*y-1650)<240:
            c.dot(x,y,r.uniform(.45,1.62),'fffad7',r.uniform(.1,.61))
    a=over(a,c.image())
    return paint(a,422,2.35)
@lru_cache(None)
def framing():
    r=rng(7613)
    c=Cel()
    for k in range(6):
        x,y=1640+r.uniform(0,135),1190-k*56
        w=r.uniform(320,475)
        d=r.uniform(-28,9)
        c.path([(x,y),(x+w,y+d),(x+w+44,y+d-56),(x+48,y-58)],'161624','090c17',7)
        c.path([(x,y-8),(x+w,y+d-10),(x+w+22,y+d-45),(x+40,y-47)],'524147')
        c.path([(x+40,y-48),(x+105,y-125),(x+w+150,y-128+d),(x+w+10,y-43+d)],'241d2b','100e1e',6)
        c.path([(x+35,y-43),(x+w,y-42+d)],None,'775144',5)
    for i in range(14):
        ivy(c,r,r.uniform(-70,190),-40,r.uniform(140,980),3)
    return defocus(c.image())

def paste(a,p,x,y):
    x,y=int(x),int(y)
    h,w=p.shape[:2]
    x0,y0,x1,y1=max(0,x),max(0,y),min(W,x+w),min(H,y+h)
    if x0<x1 and y0<y1:
        a[y0:y1,x0:x1]=over(a[y0:y1,x0:x1],p[y0-y:y1-y,x0-x:x1-x])
def dust(a,t,count=250,stream=False):
    r=rng(404)
    for k in range(count):
        x,y=r.uniform(0,W),r.uniform(0,H)
        if stream:
            x=352+450*(k%4)+r.normal(0,24)+sin(y/129)*19
            y=(y+t*r.uniform(140,340))%H
        else:
            x+=sin(1.24*t+y)*18
            y=(y+t*r.uniform(8,37))%H
        rad=r.uniform(.5,3)
        xx,yy=int(x),int(y)
        if 3<=xx<W-3 and 3<=yy<H-3:
            m=(.5+.5*sin(k+1.61*t))*(.75 if stream else .49)
            v=tuple(map(int,(1-m)*a[yy,xx]+m*F([255,223,156])))
            cv.circle(a,(xx,yy),int(rad),v,-1,cv.LINE_AA)
def lantern(a,x,y,h,t,lean=0,swing=0):
    s=h/200
    size=round(330*s)
    c=Cel(size,size)
    c.c.scale(s,s)
    c.c.translate(165,46)
    c.c.rotate(swing)
    c.path([(-33,64),(-31,26),(-11,5),(1,1),(16,8),(32,31),(33,64)],None,'37232c',4,smooth=True)
    c.path([(-31,29),(-12,6),(2,2),(11,5)],None,'e8934e',1.4,smooth=True)
    c.path([(-37,56),(-54,85),(-53,159),(-35,191),(34,191),(54,159),(54,85),(37,56)],'ff9e32','6a3022',3,smooth=True)
    c.path([(-26,59),(-40,87),(-40,162),(-25,186),(16,186),(31,160),(29,86),(18,61)],'ffda68',smooth=True)
    f=sin(t*21)*4
    c.path([(-3,165),(-19,152),(-18+lean*9,127),(f+lean*35,78+lean*26),(6+lean*25,110),(18,145),(12,159)],'ffffd0',smooth=True)
    c.path([(-3,162),(-8,151),(lean*10+2,123),(8,151),(5,163)],'fffefc',smooth=True)
    for j in range(10):
        y0=68+j*12
        w=58-((j-4.5)/4.5)**2*12
        c.path([(-w,y0),(-.57*w,y0+3),(0,y0+4),(w*.61,y0+3),(w,y0)],None,'ba4924',1.3,.6,True)
    for k in [-1,1]:
        c.path([(k*29,57),(k*47,93),(k*48,151),(k*30,187)],None,'8a361c',2,.81,True)
    for y0 in [48,184]:
        c.path([(-40,y0),(38,y0),(36,y0+14),(-36,y0+14)],'46212a','311b23',3)
        c.path([(-35,y0+4),(35,y0+4)],None,'d97a32',2)
        for u in range(-30,31,10):
            c.path([(u-3,y0+8),(u,y0+6),(u+3,y0+8),(u,y0+11)],'ffc35e')
    for k in (-1,1):
        for j in range(4):
            u=12*j*k
            c.path([(u,184),(u-5,178),(u,169-j*3),(u+5,179)],'d66a23','b74f1c',.6,.61,True)
    paste(a,c.image(),x-165*s,y-46*s)
    glow(a,x-sin(swing)*125*s,y+124*s,h*.46,h*.51,(50+f,21,2))
    glow(a,x-sin(swing)*125*s,y+124*s,h*.21,h*.22,(45,34,13))

@lru_cache(None)
def film_maps():
    y,x=np.indices((H,W),dtype=F)
    u,v=(x-W/2)/(W/2),(y-H/2)/(H/2)
    r=(u*u+v*v)*.5
    maps=[]
    for d in [-.85,0,.85]:
        mx=x+u*d*r+rng(18).normal(0,.068,(H,1)).astype(F)
        maps.append(cv.convertMaps(mx,y+v*d*r,cv.CV_16SC2))
    vig=(1-.19*r**1.6)*(1+.0026*np.cos(y*pi))
    tooth=rng(222).standard_normal(y.shape,dtype=F)
    return maps,vig,tooth
def optics(a,frame):
    maps,vig,tooth=film_maps()
    b=F(a)*(1/255)
    lum=cv.cvtColor(b,cv.COLOR_RGB2GRAY)
    hi=cv.resize(np.maximum(0,lum-.72),(W//4,H//4),interpolation=cv.INTER_AREA)
    halo=sum(blur(hi,s/4)*k for s,k in [(6.5,.39),(24,.58),(72,.56)])
    halo=cv.resize(halo,(W,H))
    env=np.clip(1.12-.95*lum**1.55,.12,1.12)
    g=(np.roll(tooth,(frame*103)%H,0)*.004+tooth*.006)*env
    yiq=cv.transform(b,F([[.299,.587,.114],[.596,-.274,-.322],[.211,-.523,.312]]))
    soft=cv.GaussianBlur(yiq,(7,1),.92,borderType=cv.BORDER_REFLECT_101)
    soft[:,:,0]=lum+.09*(lum-soft[:,:,0])
    b=cv.transform(soft,F([[1,.956,.621],[1,-.272,-.647],[1,-1.106,1.703]]))
    channels=[]
    for chan,maps_i,tint in zip(cv.split(b),maps,[1,.92,.81]):
        v=cv.remap(chan,*maps_i,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
        v=(v+(1-v)*halo*tint)*vig
        v+=.017*(1-v)
        mask=v>.8
        v[mask]=.8+.165*np.tanh((v[mask]-.8)/.165)
        channels.append(byte((v+g)*255+.5))
    return cv.merge(channels)

@lru_cache(None)
def background():
    a=stacks(318,4,9)
    a=cv.resize(a,(W,H))
    a=byte(F(a)*F([.68,.76,1.18])+F([1,7,22]))
    glow(a,1600,0,420,794,(43,84,107))
    return cv.filter2D(a,-1,make_disc_kernel(13))
def shadow(a,x,y,w,h,strength=.65):
    x,y,w,h=map(int,(x,y,w,h))
    lo,hi=max(0,x-w),min(W,x+w)
    top,bot=max(0,y-h),min(H,y+h)
    if hi<=lo or bot<=top:return
    j,i=np.ogrid[top:bot,lo:hi]
    mask=F(np.clip(1-((i-x)/w)**2-((j-y)/h)**2,0,1))**.72
    b=a[top:bot,lo:hi]
    b[:]=byte(b*(1-mask[:,:,None]*strength)+mask[:,:,None]*F([8,4,5]))
@lru_cache(None)
def lectern():
    a=background().copy()
    glow(a,430,1010,560,420,(92,34,7))
    r=rng(190)
    c=Cel()
    p=c.path
    p([(725,873),(1630,830),(1410,1180),(973,1190)],'42252a','1e1421',16)
    for x in (930,1040,1400,1510):
        p([(x,924),(x+(1250-x)*.54,1144)],None,'916047',17)
    p([(65,840),(412,565),(1800,540),(2099,822),(2070,935),(62,983)],'522b26','211429',10)
    for i in range(65):
        x,y=r.uniform(90,1690),r.uniform(845,974)
        p([(x,y),(x+r.uniform(50,349),y-8)],None,'ac6442',r.uniform(.4,3),.44)
    for j,w,color in [(0,18,'2d1923'),(8,10,'945132'),(15,4,'db8c4c'),(75,6,'301a22'),(88,5,'d88949'),(102,16,'2b1623')]:
        p([(65,850+j),(2090,806+j)],None,color,w)
    for x in range(97,2040,133):
        y=902-.021*x
        p([(x-26,y),(x,y-18),(x+26,y),(x,y+18)],'291725','b37742',3)
        c.dot(x,y,7,'bd863c')
        c.dot(x-2,y-2,3,'ffde8d')
    p([(664,839),(795,515),(1741,477),(1910,811),(1886,848),(1278,865),(1231,885),(1160,872),(669,880)],'6e2527','241823',8)
    p([(680,749),(844,454),(1198,444),(1693,420),(1879,716),(1853,799),(687,833)],'be8853')
    for j in range(44):
        h=843-j*2.45
        dx=r.uniform(-8,8)
        color=col((215,158,92),r.uniform(.64,1.09))
        p([(691+dx,h),(930,h-8),(1100,h-4),(1211,h+9),(1380,h-21),(1600,h-30),(1864+dx,h-30)],None,color,r.uniform(2,5),smooth=True)
    p([(1211,744),(1246,744),(1302,874),(1315,1008),(1276,978),(1250,1011),(1242,882)],'95232b','451829',3)
    p([(1220,761),(1252,880),(1262,975)],None,'ed7743',5)
    for pts,fill in [
        ([(1208,762),(1090,722),(948,708),(680,742),(755,613),(851,452),(1080,412),(1205,475)],'efc27c'),
        ([(1208,762),(1205,475),(1331,412),(1468,398),(1690,419),(1878,714),(1625,676),(1372,699)],'ffe7a2')]:
        p(pts,fill,'693c2d',4,smooth=False)
    p([(1208,761),(1094,711),(957,710),(678,742),(837,441),(1026,411),(1148,426),(1205,475)],'ffde92')
    for k in range(39):
        f=k/39
        p([(1208,761),(1167+41*f,701),(1122+83*f,448+27*f),(1205,475),(1311-106*f,415+60*f),(1253-45*f,676)],'92512e',a=.044)
    p([(1208,761),(1191,595),(1205,475),(1223,514)],'945631')
    p([(681,742),(947,706),(1093,718),(1207,761),(1381,699),(1627,675),(1875,715)],None,'fff1b5',6,smooth=True)
    p([(836,441),(1032,411),(1141,431),(1205,475),(1330,414),(1471,398),(1690,419)],None,'fff6cc',7,smooth=True)
    a=over(a,c.image())
    glow(a,1455,609,375,164,(15,14,20))
    return paint(a,39,4.8)
@lru_cache(None)
def parchment():
    y,x=np.indices((H,W),dtype=F)
    r=rng(811)
    v=F(np.exp(-((x-1060)/1040)**2-((y-629)/830)**2))
    a=byte(F([181,121,75])+v[:,:,None]*F([95,116,98]))
    a=paint(a,141,5.4)
    for i in range(15000):
        x,y=r.integers(0,W-12),r.integers(0,H-6)
        line(a,(x,y),(x+r.normal(1,3),y+r.normal(0,1)),col(a[y,x],r.uniform(.78,1.13)))
    c=Cel()
    c.path([(1768,-10),(2070,-10),(2090,1191),(1980,1180),(1865,495)],'94522f',a=.42)
    for x,k in [(1815,'fff0aa'),(1830,'693523'),(1840,'fff3c3'),(1847,'ffedc6')]:
        c.path([(x,-10),(x+42,391),(x+132,835),(x+203,1180)],None,k,6,.66,True)
    return over(a,c.image())
def paw(a,x,y,scale=1):
    shadow(a,x-192*scale,y,338*scale,74*scale,.39)
    c=Cel(940,900)
    c.c.translate(709,682)
    p=c.path
    p([(-738,-670),(-209,-693),(-146,-476),(-146,-396),(-81,-231),(-81,-190),(-15,-142),(9,-75),(-7,-12),(-45,7),(-105,5),(-137,16),(-197,11),(-221,0),(-270,5),(-323,-12),(-357,-62),(-348,-151),(-465,-300),(-559,-322)],'382331','281722',6,1,True)
    p([(-458,-364),(-137,-396),(-77,-211),(-95,-196),(-64,-180),(-38,-149),(-82,-161),(-43,-132),(-164,-171),(-204,-219),(-222,-201),(-234,-244),(-260,-228)],'633333')
    p([(-745,-733),(-176,-713),(-138,-583),(-110,-586),(-121,-550),(-78,-442),(-113,-464),(-93,-348),(-151,-399),(-138,-302),(-211,-353),(-258,-322),(-300,-361),(-341,-291),(-368,-311),(-416,-246),(-553,-295)],'bf4920','482026',5)
    p([(-445,-707),(-171,-713),(-133,-581),(-115,-584),(-123,-543),(-84,-458),(-129,-487),(-106,-366),(-156,-438),(-171,-408),(-232,-509),(-219,-455),(-268,-515)],'ff9436')
    p([(-197,-697),(-166,-681),(-121,-520),(-145,-544)],'ffe37e')
    for dx,dy in [(0,0),(-113,11),(-212,0)]:
        p([(dx-87,dy-135),(dx-56,dy-128),(dx-30,dy-96),(dx-27,dy-44),(dx-49,dy-26),(dx-90,dy-34),(dx-105,dy-58)],'55303a',smooth=True)
        p([(dx-103,dy-103),(dx-116,dy-77),(dx-122,dy-35),(dx-114,dy-1)],None,'241420',5,smooth=True)
        p([(dx-54,dy-117),(dx-37,dy-98),(dx-37,dy-73)],None,'99523c',5,smooth=True)
    p([(-95,-272),(-76,-219),(-90,-194),(-36,-158),(-8,-122),(3,-81)],None,'e98742',6,smooth=True)
    b=c.image()
    if scale!=1:b=cv.resize(b,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    paste(a,b,x-709*scale,y-682*scale)
def swallow(a,t):
    u=sat((t-21.08)/1.87)
    if u<=0:return
    c=Cel()
    ink='291d29'
    trail=[(533,685),(617,690),(734,661),(874,584),(1045,524),(1163,526),(1210,577),(1176,627),(1021,681),(914,753),(827,840),(866,809),(979,753),(1124,701)]
    n=min(len(trail),int(u*29)+1)
    if n>1:c.brush(trail[:n],ink,10)
    for j in range(28):
        b=.12*j
        c.dot(551+cos(j)*b*18,681+sin(6*j)*b*8,u*(3+j%6),ink,.74)
    c.dot(547,682,36*u,ink)
    lift=sat((t-23.46)/1.54)
    shiver=sin(44*t)*sat((t-22.93)*4)*(1-sat((t-23.4)*7))
    x=1236+408*lift+4*shiver
    y=624-1040*lift**1.72-31*sin(lift*12)+3*shiver
    shadow(a,x-128,y+85+lift*529,265,48,.32*lift)
    c.c.translate(x,y)
    c.c.scale(1+.22*lift,1+.3*lift)
    c.c.rotate(-.45*lift+.035*shiver)
    fill=(int(244+10*lift),int(215+36*lift),int(156+72*lift))
    def draw(points,start,end,color=fill,w=5):
        k=sat((u-start)/(end-start))
        if k==0:return
        if k<1:
            n=int(k*(len(points)-1))
            c.path(points[:n+1]+[np.array(points[n])+(np.subtract(points[n+1],points[n]))*(k*(len(points)-1)-n)],None,ink,w)
        else:c.path(points,color,ink,w)
    wing=1 if not lift else np.interp(lift*5.1%1,[0,.19,.40,.59,.76,1],[1,.52,-.75,-.98,.22,1])
    draw([(-74,-24),(-20,-143*wing),(14,-225*wing),(31,-304*wing),(47,-260*wing),(50,-165*wing),(22,-64*wing),(26,-18)],.49,.64)
    draw([(-97,-28),(-14,-63),(32,-91),(88,-82),(139,-52),(92,-46),(59,-5),(-12,33),(-117,43),(-176,29),(-348,131),(-214,15),(-350,-22),(-162,-14)],.36,.68)
    draw([(79,-78),(138,-52),(93,-46)],.64,.69,ink)
    draw([(-176,29),(-348,131),(-196,23),(-326,-17),(-133,1)],.7,.8,ink,2)
    if u>.68:
        c.dot(57,-64,9,ink)
        c.dot(59,-67,2.5,'fffbd0')
        c.brush([(-138,16),(-24,-8),(13,-35),(94,-43)],ink,4)
    def wpt(x,y):
        return (x,y*wing-22)
    draw([(-54,1),wpt(-157,-35),wpt(-245,-171),wpt(-326,-295),wpt(-160,-233),wpt(-53,-108),(-23,-29)],.69,.92)
    draw([wpt(-249,-172),wpt(-327,-295),wpt(-164,-228),wpt(-236,-236),wpt(-181,-172)],.9,.95,ink,2)
    if u>.94:
        for j in range(4):
            c.brush([(-54,-26-j*6),wpt(-117-j*4,-85),wpt(-160-j*9,-145),wpt(-254,-235+j*13)],ink,2+j*.55)
    a[:]=over(a,c.image())

def keys(t,*pairs):
    return float(np.interp(t,*zip(*pairs)))
def hall_action(t):
    from fox import fox
    a=hall().copy()
    dust(a,t,370)
    x=keys(t,(7,-117),(10.75,829),(11,878),(11.62,886),(12.33,857))
    phase=((x-878)/(.485*212))%1
    y=1064
    look=keys(t,(7,.04),(10.91,.04),(11.25,-.12),(11.67,-.96),(11.91,-.94),(12.21,-.04),(12.75,.72),(13.1,.5),(13.62,.67))
    lx,ly=x+110,951
    if t>=11.67:lx,ly=984,963
    glow(a,lx,1055,150,39,(115,55,4))
    glow(a,lx,1082,24,82,(84,49,7))
    shadow(a,x-35,y,168,16)
    shadow(a,x-120,y+21,194,20,.48)
    mx,my=fox(a,x,y,212,'walk' if t<11 else 'stand',phase,look,tail=.23*sin(3*t))
    if t<11.67:
        lx,ly=mx,my
    lantern(a,lx,ly,101,t,swing=.135*sin(phase*2*pi)*sat((11.6-t)*2))
    return over(a,framing())
def closeup(t,alarm=False):
    from fox import fox
    a=background().copy()
    glow(a,1330,1140,620,433,(118,56,9))
    glow(a,1612,74,334,440,(51,69,82))
    dust(a,t,130)
    if alarm:
        t=min(t,31.4)
        e=keys(t,(30,.03),(30.32,.15),(30.49,1),(30.66,.79),(31,.96))
        eyes=keys(t,(30.3,0),(30.45,1),(30.63,1),(30.78,.12),(31,.06))
        fox(a,404,1680,1540,look=.58-.54*e,blink=eyes,ears=(e,e*.98),mouth=.44)
        if t<31.4:dust(a,t,340,True)
    else:
        e1=keys(t,(14.25,0),(14.51,.63),(14.79,.16),(15.33,.03))
        e2=keys(t,(14.79,0),(15.02,.6),(15.22,0))
        sniff=keys(t,(15.4,0),(15.56,1),(15.71,0),(15.84,.8),(16,0))
        eyes=keys(t,(16.38,0),(16.49,1),(16.72,1),(16.86,0))
        look=keys(t,(14,.38),(15.2,.38),(15.42,.25),(16.73,.27),(17.05,.68),(17.42,.52))+.07*sniff
        fox(a,390+14*sniff,1753-14*sniff,1610,phase=sniff*.25,look=look,blink=eyes,ears=(e1,e2),mouth=.17*sniff+.2*sat((t-16.89)*6))
    glow(a,1173,1097,412,280,(49,20,3))
    return a
def book(t):
    from fox import fox
    if t<19.84:
        a=lectern().copy()
        dust(a,t,121)
        x=keys(t,(18.38,-212),(18.66,4),(18.86,298),(19.03,437),(19.27,468))
        y=keys(t,(18.34,1850),(18.5,1210),(18.72,778),(18.83,683),(18.94,698),(19.08,782))
        look=keys(t,(18.48,.77),(18.86,.23),(19.11,-.16),(19.52,-.31),(19.78,-.73))
        if t>18.62:
            shadow(a,x,785,232,31,.58)
        streak=18.47<t<18.73
        if streak:
            before=a[:,:615].copy()
        fox(a,x,y,595,'leap' if t<19.08 else 'stand',phase=sat((t-18.37)/.71),look=look,tail=keys(t,(18.4,-.5),(18.86,.43),(19.19,-.56),(19.49,.1),(19.83,-.09)))
        if streak:
            kernel=np.zeros((19,19),F)
            cv.line(kernel,(3,18),(15,0),1,2)
            delta=F(a[:,:615])-before
            a[:,:615]=byte(before+.34*delta+.66*cv.filter2D(delta,-1,kernel/kernel.sum()))
    else:
        a=parchment().copy()
        drop=keys(t,(19.83,-378),(19.93,-99),(20,9),(20.1,0),(23.58,0),(23.86,-72),(24.22,-177))
        paw(a,541+drop*.45,666+drop)
        swallow(a,t)
    return a

@lru_cache(None)
def tremor_plate(wide):
    r=rng(325 if wide else 444)
    scale=.66 if wide else 1
    a=np.full((H,W,3),(21,19,31),np.uint8)
    x=0
    bounds=[]
    while x<W:
        w=r.uniform(85,195)*scale
        h=r.uniform(609,874)*scale
        if 793<x<1110 and not wide:
            h=910
        left=int(x)
        lean=r.uniform(-6,6)
        spine(a,r,x+7,989,w,h,lean,1.29)
        engrave=rng(600+int(x))
        gold=col((221,172,97),engrave.uniform(.56,.95))
        def uv(u,v):
            return int(x+7+w*u+lean*v),int(989-v*h)
        for u in [.1,.13,.79,.84]:
            line(a,uv(u,.09),uv(u,.9),col(gold,.73))
        for v in [.17,.81]:
            X,Y=uv(.48,v)
            radius=int(w*.094)
            cv.circle(a,(X,Y),radius,gold,2,cv.LINE_AA)
            if len(bounds)%3==1:
                cv.circle(a,(X,Y),radius//2,gold,-1,cv.LINE_AA)
            else:
                poly(a,[uv(u,v+b*.014) for u,b in [(.37,0),(.48,-1),(.59,0),(.48,1)]],gold)
            for s in [-1,1]:
                for j in range(3):
                    U=.48+s*(.15+j*.051)
                    Y0=v+.006*cos(j*3)
                    line(a,uv(U,Y0),uv(U+s*.05,v-.006*cos(j*3)),gold,2)
                    cv.circle(a,uv(U,Y0),max(1,int(w*.016)),gold,-1,cv.LINE_AA)
        for _ in range(58):
            u,v=engrave.uniform(.08,.88),engrave.uniform(.05,.95)
            X,Y=uv(u,v)
            if X<W:
                line(a,(X,Y),(X+engrave.normal(0,1),Y+engrave.uniform(1,12)),col(a[Y,X],engrave.uniform(.68,1.4)))
        x+=w+r.uniform(13,20)
        bounds.append((left,min(W,int(x))))
    cornice(a,0,1017,W,5.5)
    if wide:
        a[:356]=cv.resize(stacks(478,2,1),(W,356))
    a=paint(a,518,5)
    a=byte(a*(.66+.34*np.sin(np.linspace(0,pi,H,dtype=F))[:,None,None]))
    c=Cel()
    for j in range(10):
        ivy(c,r,r.uniform(-30,319),-64,r.uniform(180,809),2.03)
    for j in range(88):
        x=r.uniform(1254,1893)
        y=967+12*cos(x/45)+r.normal(0,13)
        for _ in range(8):
            c.dot(x+r.normal(0,9),y+r.normal(0,10),r.uniform(3,17),[(37,56,52),(77,87,53),(86,102,62),(122,121,61)][r.integers(4)])
    glow(a,1630,101,471,748,(22,58,92))
    return a,bounds,c.image()
@lru_cache(None)
def lamp_plate():
    a=background().copy()
    b=paving(W,260,2.8,51)
    a[936:]=byte(b[:H-936,:,None]+F([71,46,39]))
    glow(a,1102,963,639,126,(171,96,36))
    shadow(a,974,996,370,66)
    return a
def tremor(t):
    if t>=30:return closeup(t,True)
    if t>=28.5:
        a=lamp_plate().copy()
        lantern(a,1012,114,878,t,keys(t,(28.67,0),(28.87,.13),(29.23,1.16),(29.42,.68),(29.66,1)))
        dust(a,t,256)
        return a
    wide=t>=27
    plate,bounds,moss=tremor_plate(wide)
    a=plate.copy()
    j=int(t*12)
    amp=keys(t,(25,0),(25.4,0),(25.61,1),(26,.11),(26.46,.28),(26.8,1),(27,.43),(28.4,1))
    r=rng(125+j)
    for x,x1 in (bounds if wide else [bounds[len(bounds)//2]]):
        d=round(amp*r.uniform(1,38))
        if d:
            y=359 if wide else 0
            a[y:976-d,x:x1]=plate[y+d:976,x:x1]
            a[976-d:976,x:x1]=(18,19,30)
    a=over(a,moss)
    dust(a,t,int(689*sat((t-25.43)*2)),True)
    slope=.088 if wide else -.066
    return cv.warpAffine(a,F([[1.1,0,-95],[slope,1,-slope*1024]]),(W,H),borderMode=cv.BORDER_REFLECT_101)
@lru_cache(None)
def balcony_floor():
    a=np.zeros((H,W,3),np.uint8)
    cam=Camera3D(eye=(0,-3,1.1),target=(-.23,1,.72),f=1460)
    b=paving(1728,864,6.32,5781)
    uv=byte(b[:,:,None]*1.6+F([206,161,102]))
    cam.plane(a,uv,(-3.16,2.56,0),(6.32,0,0),(0,-4.06,0),0)
    for i in range(3):
        p=(-3.16,2.56-i*.032,.01)
        q=(3.16,2.56-i*.032,.01)
        line(a,cam.project(p),cam.project(q),[(159,104,74),(251,203,135),(255,234,161)][i],3)
    return a
def loose(a,x,y,w,turn,fold,blank=False):
    s=math.ceil(w*.71)
    c=Cel(2*s,2*s)
    c.c.translate(s,s)
    c.c.rotate(turn)
    c.c.scale(w/500,w/500)
    c.c.scale(1,max(.04,abs(fold)))
    c.path([(-247,-172),(-16,-164),(211,-160),(253,83),(234,146),(-62,165),(-228,192),(-241,-21)],'fff5ce','bc8852',3,1,True)
    c.path([(218,46),(245,37),(233,146),(144,162),(193,122)],'edcd8b',smooth=True)
    if not blank:
        for i in range(8):
            c.path([(-193,i*28-122),(12,i*28-127),(166-44*sin(i),i*28-131)],None,'735340',5,.65,True)
    paste(a,c.image(),x-s,y-s)
@lru_cache(None)
def verge():
    c=Cel(610,630)
    r=rng(290)
    for i in range(159):
        x=r.uniform(68,650)
        y=657
        h=r.uniform(50,193)+x*.45
        d=r.uniform(-210,137)
        p=(x+d,y-h)
        mid=(x+d*.47,y-h*.74)
        color=['96593a','a77c3c','686333','828444','555333','a5a445'][r.integers(6)]
        c.path([(x-12,y),mid,p,(mid[0]+6,mid[1]+3),(x+7,y)],color,smooth=True)
        c.path([(x-9,y),mid,p],None,'ffdb7c',2,.85,True)
        if i%8==0:
            for j in range(5):
                c.dot(p[0]+10*cos(2*pi*j/5),p[1]+9*sin(2*pi*j/5),8,'fff8d3')
            c.dot(*p,6,'ffa531')
    return defocus(c.image(),4.5)
def sunrise(t):
    from fox import fox
    from skies import sky,grass
    a=sky(t)
    if 44<=t<52:
        from flight import flight
        flight(a,t)
    elif t<44:
        shadow(a,462,912,214,23,.56)
        fox(a,510,910,355,phase=(2.13*t)%1,look=keys(t,(39,.01),(39.9,.1),(40.5,.88),(41,.64),(42.3,.66),(43.4,.94)),ears=(.18+.09*sin(t*7),.12),tail=.38*sin(6*t),mouth=.64*sat(t-39.82),light='sun')
        grass(a,t)
    else:
        floor=balcony_floor()
        cv.copyTo(floor,cv.inRange(floor,(1,1,1),(255,255,255)),a)
        r=rng(88)
        for j in range(32):
            x,y=r.uniform(-100,W),r.uniform(-400,630)
            phase=t*r.uniform(1,4)+j
            loose(a,x+105*sin(phase),((y+210*(t-52)+360)%1060)-360,r.uniform(27,104),.82*cos(phase),sin(phase))
        shadow(a,775,944,547,68,.37)
        u=sat((t-52)/1.51)
        x,y=1143+150*sin(u*6.283)+445*(1-u),110+918*u-61*sin(u*pi*4)
        shadow(a,x,1046,305,78,u*.39)
        loose(a,x,y,554,(1-u)*2.7-.09,.36+.57*sin((1-u)*9),True)
        front=t>=54.08
        gaze=keys(t,(52,.25),(52.5,-.26),(53.52,-.98),(53.91,-.47),(54.1,.08),(54.68,.08),(55.1,-.5))
        reach=keys(t,(54.54,0),(54.78,.45),(54.92,.59),(55.09,1))
        fox(a,816 if front else 741,948,827,'front' if front else 'sit',phase=reach,look=gaze,blink=keys(t,(53.98,0),(54.08,1),(54.17,0)),tail=.18*sin(t*4),light='sun')
        glow(a,1720,280,422,582,(43,28,9))
        dust(a,t,235)
        paste(a,verge(),1470,539)
    return a

def frame_at(i):
    t=i/24
    if t<7:
        from skies import sky
        a=sky(t)
    elif t<14:a=hall_action(t)
    elif t<18:a=closeup(t)
    elif t<25:a=book(t)
    elif t<32:a=tremor(t)
    elif t<39:
        from vortex import vortex
        a=vortex(t)
    elif t<55.125:a=sunrise(t)
    else:
        from title import title
        a=title(t)
    b=optics(a,i)
    if t<2.42:b=cv.convertScaleAbs(b,alpha=sat((t-.46)/1.96))
    if t>59.8:b=cv.convertScaleAbs(b,alpha=sat((59.91-t)*9.1))
    return b

def render_shot(number):
    import subprocess
    start=time.time()
    Path('reels').mkdir(exist_ok=True)
    cuts=[0,7,14,18,25,32,39,44,52,60]
    lo,hi=cuts[number-1]*24,cuts[number]*24
    out=f'reels/{number}.mp4'
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','2048x1152','-framerate','24','-i','-','-vf','scale=out_color_matrix=bt709,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-preset','veryfast','-threads','3','-crf','16','-tune','animation','-g','96','-video_track_timescale','24000',out]
    i=lo
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        while i<hi:
            hold=3 if number in (1,5,7) else 2
            if 384<=i<409 or 438<=i<462 or 560<=i<600 or 768<=i<820 or 891<=i<915 or 1144<=i<1164:
                hold=1
            if 754<=i<768:hold=768-i
            if 480<=i<505:hold=506-i
            if 1320<=i<1323:hold=1323-i
            if 1323<=i<1384:hold=1
            hold=min(hold,hi-i)
            image=frame_at(i)
            assert image.shape==(H,W,3) and image.dtype==np.uint8
            for _ in range(hold):
                encoder.stdin.write(memoryview(image))
            i+=hold
        encoder.stdin.close()
        if encoder.wait():raise RuntimeError(out)
    print(out,hi-lo,'frames',round(time.time()-start,2),'seconds',flush=True)

def audit():
    dest=Path('audit')
    dest.mkdir(exist_ok=True)
    clock=time.time()
    a=Image.fromarray(frame_at(305))
    a.save(dest/'hall.png')
    for name,x,y in [('aperture',1170,104),('surface',1082,702),('fox',546,702)]:
        a.crop((x,y,x+600,y+450)).save(dest/(name+'.png'))
    print('Hall frame and 1:1 crops:',time.time()-clock)

if __name__=='__main__':
    if len(sys.argv)==1:audit()
    else:
        for arg in sys.argv[1:]:render_shot(int(arg))
