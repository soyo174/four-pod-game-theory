"""Visible last-turn records in the broad pulse game, using rational enclosures."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import isqrt
from contact_bounds import I,EPS,UNIT,step1,cap_norm,Empty,Q
from open_finish import cosine,sine,up,down
from match_menu import SIN,COS
from pulse_physics import D
from pulse_support import vec,SHIFT,shield_risk
from steering import HERE
import io,csv

# The single hit exists before t=1 for high vs either first shield or hostile low attack.
# We can use the closed form directly, with an outward square root.
N=10**15
HQ=1000000
X0=I(0)


def grid(x):
    return I(F(down(x.a*N),N),F(up(x.b*N),N))


def sqrt(x):
    return I(F(isqrt(down(x.a*N*N)),N),F(isqrt(down(x.b*N*N))+1,N))


@lru_cache(None)
def slope(h):
    return grid(I(*sine(h))/I(*cosine(h)))


def bounds(d):
    return slope(max(0,F(d)-F(1,2))).a,slope(min(36,F(d)+F(1,2))).b


def first(f,p,u=X0,w=X0,shield=True):
    a=grid(I(f)/sqrt(1+p.sq()))
    b=grid(a*p)
    v=240+a
    s=v-u;t=w-b
    assert (1040-s).a>0 and ((1040-s).sq()+(t-12).sq()).b<640000
    # d=(1040,-12), relative velocity (-s,t)
    dot=1040*s+12*t
    k=1040**2+144-640000
    disc=dot.sq()-k*(s.sq()+t.sq())
    assert disc.a>0
    time=grid(I(k)/(dot+sqrt(disc)))
    assert 0<time.a<=time.b<1
    h=grid((1040-s*time)/800);q=grid((t*time-12)/800)
    m=10 if shield else 1
    j=grid((s*h-t*q)*F(m,m+1))
    j+=I(max(j.a,120),max(j.b,120))
    ix,iy=grid(j*h),grid(j*q)
    left=1-time
    ax=-844+v-ix*left-EPS*h
    ay=6776+b-iy*left-EPS*q
    bx=196+u+ix*left/m+EPS*h
    by=6764+w+iy*left/m+EPS*q
    return ax.rnd(),ay.rnd(),((v-ix)*F(17,20)).trunc(),((b-iy)*F(17,20)).trunc(),bx.rnd(),by.rnd(),((u+ix/m)*F(17,20)).trunc(),((w+iy/m)*F(17,20)).trunc()


def records(s):
    return list(product(*(range(int(x.a),int(x.b)+1)for x in s)))


def _cell(c,h):
    # If the centre is a bin boundary require strict interior.
    p=F(h,HQ)
    if not (c==h==0 or (slope(max(0,F(c)-F(1,2))).b<p<slope(min(36,F(c)+F(1,2))).a)):return None
    return p


def high_bins(c):
    found={}
    local={}
    def add(a,b,d=0):
        s=first(200,I(a,b))
        # Skip enumeration of very wide products.
        if sum(x.width() for x in s)>14:
            possible=None
        else:
            possible=records(s)
            if all(t in found for t in possible):return
        for h in set((down((a+b)*HQ/2),up(a*HQ),down(b*HQ))):
            if h not in local:
                p=_cell(c,h)
                if p is None:continue
                hits=records(first(200,I(p)))
                if len(hits)!=1:continue
                local[h]=hits[0]
            key=local[h]
            found[key]=min(h,found.get(key,h))
        if possible is not None and all(t in found for t in possible):return
        if d>=28:raise ArithmeticError(c,float(a),float(b),[x for x in possible if x not in found])
        m=(a+b)/2
        add(a,m,d+1);add(m,b,d+1)
    add(*bounds(c))
    return {(c,*k):v for k,v in found.items()}


@lru_cache(None)
def high():
    result={}
    for c in range(37):
        result.update(high_bins(c))
    return result


def orient(pod,base):
    # Output keys have the referee's actual integer direction and local coordinates.
    # For pod 0, a positive outward angle in the first half degree reads 360, not 0.
    assert pod in (0,1)
    if pod==1:return dict(base)
    out={}
    for key,p in base.items():
        if p==0:
            assert key[0]==0 and records(first(200,I(F(1,HQ))))==[key[1:]]
            out[key]=0
            p=1
        out[(360-key[0],*key[1:])]=p
    assert len(out)==len(base)+1
    return out


@lru_cache(None)
def oriented_high(pod):
    return orient(pod,high())


if __name__=="__main__":
    for pod in range(2):
        h=oriented_high(pod)
        print(pod,len(h),Counter(c[0]for c in h))
