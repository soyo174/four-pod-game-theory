"""Certified lower and upper step functions for the remaining last-turn tests.
All slopes are cotangents (right/outward), in each lane's outward frame.
Fixed-point outward interval arithmetic with integer endpoints.
"""
from collections import Counter,defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import isqrt
from pulse_final import low,threshold,last_prices,angle
from contact_bounds import I
from pulse_records import slope,SHIFT
from open_finish import down,up
from private_angles import fs

S=10**29
R=1<<58
YMAX=R*728//1000
EPS=S//10**5
HD=("10","11a","11b","11c")
SHIFTS=tuple(SHIFT)
M=2**42
T=203*M
O=202*M
assert F(YMAX,R)>slope(36).b


def ceil(a,b):
    return -((-a)//b)


def raw(x):
    return down(x.a*S),up(x.b*S)


def root(a):
    k=S*10**5
    m=isqrt(down(a.a*k*k))
    n=isqrt(down(a.b*k*k))+1
    return I(F(m,k),F(n,k))


@lru_cache(None)
def init(k,z,g):
    (a,b,u,v),(p,q)=low(k)
    assert a==6 and b==1
    # More precision is needed here than for the yes/no proof for a fixed target.
    # cos(18)^2=(5+sqrt(5))/8 and sin(18)=(sqrt(5)-1)/4.
    x,y=angle(k)
    root5=root(I(5))
    c=root((5+root5)/8)
    s=(root5-1)/4
    length=root(I(x*x+y*y))
    P=200*(x*c+y*s)/length
    Q=200*(y*c-x*s)/length
    assert p.a<=P.a<=P.b<=p.b and q.a<=Q.a<=Q.b<=q.b
    ax,ay=raw(u+P),raw(v+Q)
    return (z-14,ax[0],ax[1],ay[0],ay[1],g)


@lru_cache(30000)
def vector(r):
    # Positive velocity of a unit right/outward slope r/R at scale S.
    t=isqrt(S*S*R*R//(R*R+r*r))
    return t*r//R,ceil((t+1)*r,R),t,t+1


def region(data,x0,x1,y0,y1):
    Y,u0,u1,v0,v1,g=data
    sm=u0-5*S-x1
    sp=u1-5*S-x0
    wm=g*S+y0-v1
    wp=g*S+y1-v0
    assert 282*S<=sm<=sp<=415*S and 0<wm<=wp<=250*S
    # D=800, t=800*k^2/(s*(1+h)), h=sqrt(1-k^2).
    t0=0;t1=S//2000
    for _ in range(9):
        k0=(Y*S+wm*t0//S)//800
        k1=ceil(Y*S+ceil(wp*t1,S),800)
        h0=isqrt(S*S-k1*k1)
        h1=isqrt(S*S-k0*k0)+1
        t0=800*S*k0*k0//(sp*(S+h1))
        t1=ceil(800*S*k1*k1,sm*(S+h0))
    j0=(sm*h0-wp*k1)//S
    j1=ceil(sp*h1-wm*k0,S)
    assert j0>240*S and t1<S//2000
    # Impulse J=p in this box, including the outward 1e-5 correction.
    w0=j0*(S-t1)//S+EPS
    w1=ceil(j1*(S-t0),S)+EPS
    ax0=-598*S+u0-ceil(h1*w1,S)
    ax1=-598*S+u1-h0*w0//S
    ay0=6777*S+v0-ceil(k1*w1,S)
    ay1=6777*S+v1-k0*w0//S
    assert ax1<-300*S and ay0>6700*S
    return (ceil(ax0-S//2,S),(ax1+S//2)//S,ceil(ay0-S//2,S),(ay1+S//2)//S)


def classify(data,force,lo,hi):
    a,b=vector(lo),vector(hi)
    return region(data,a[0]*force,b[1]*force,b[2]*force,a[3]*force)


def labels(k,z):
    if k in ("11b","11c"):return (1,2)if z==21 else ()
    return SHIFTS if z==20 else SHIFTS[:7]


@lru_cache(None)
def critical(k,z,g):
    # Return changes in two outward step functions for every legal power.
    ready=init(k,z,g)
    offsets=labels(k,z)
    bounds=[(d,threshold(k,d)+6764**2) for d in offsets]
    hist=Counter()
    def outside(a,b,c,d,depth=0):
        # A target reaching 90 degrees or beyond cannot win.
        x0,x1,y0,y1=region(ready,a*S,b*S,c*S,d*S)
        if all((x1+i)**2+y0*y0>q for i,q in bounds):
            hist["outside"]+=1
            return
        assert depth<13 and d>c
        mid=(c+d)//2
        outside(a,b,c,mid,depth+1);outside(a,b,mid,d,depth+1)
    outside(-6,0,0,200)
    jumps={d:[Counter(),Counter()]for d in offsets}
    def visit(f,l,h,active):
        x0,x1,y0,y1=classify(ready,f,l,h)
        hist["boxes"]+=1
        rem=[]
        for d,q in active:
            if (x0+d)**2+y1**2<q:
                wins=(0,1)
            elif (x1+d)**2+y0**2>q:
                continue
            elif h-l==1:
                wins=(1,)
                hist["boundary"]+=1
            else:
                rem.append((d,q))
                continue
            # A raw command of (positive) ratio r in the interval (l/R,h/R].
            for j in wins:
                scale=1+int(f==200)
                jumps[d][j][l]+=scale
                jumps[d][j][h]-=scale
        if rem:
            m=(l+h)//2
            visit(f,l,m,rem);visit(f,m,h,rem)
    for f in range(1,201):
        visit(f,0,YMAX,bounds)
    # Sufficient summary: number of simultaneously winning accelerations as a step function.
    out={}
    for d in offsets:
        pair=[]
        for a in jumps[d]:
            t=0;seq=[]
            for x,y in sorted(a.items()):
                if y:
                    assert x>0
                    t+=y;seq.append((x,y))
                    assert 0<=t<=201
            assert t==0
            pair.append(seq)
        out[d]=pair
    return out,dict(hist)


def tasks():
    for k in HD:
        for z,g in ((20,16),(21,16),(21,17)):
            if labels(k,z):yield k,z,g


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    for k,z,g in tasks():
        a,r=critical(k,z,g)
        print(k,z,g,r,[len(u[0]) for u in a.values()],flush=True)
