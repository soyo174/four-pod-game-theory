"""Second path count from forced 20-step returns, interval checks and word audit."""
import csv,io
import itertools
import math
import random
from fractions import Fraction as F
from functools import lru_cache
from steering import (PODS, P, N, BOTH, Bridge, count, bridges, encode, decode,
                      counts, delta, step_mask, children, target, lift, field, HERE)


@lru_cache(None)
def independent(n,h,w):
    """Does not use sign masks. Count inadmissible saturated returns directly."""
    a=[0]*360
    a[h]=1
    p=[int(h==0)]
    neg=[0]
    for t in range(1,n+1):
        if t == n:
            d=w//18 or 20
            excluded=neg[t-d] if t >= d else 0
            return sum(a[(w-j)%360] for j in range(-18,19))-excluded
        b=[sum(a[(u-j)%360] for j in range(-18,19)) for u in range(360)]
        p.append(b[0]-(neg[t-20] if t>=20 else 0))
        neg.append(b[0]-(p[t-20] if t>=20 else 0)-int(h != 0 and t*18==h))
        assert p[t]>=0 and neg[t]>=0
        b[0]=p[t]+neg[t]
        a=b


def folded(n,h,w):
    a=[0]*360
    a[h]=1
    for _ in range(n):
        b=[0]*360
        for j in range(360):
            for s in range(-18,19):
                b[(j+s)%360]+=a[j]
        a=b
    return a[w]


def atan_bounds(x):
    """Exact alternating series interval on [-1/2,1/2]."""
    assert -F(1,2)<=x<=F(1,2)
    if x<0:
        a,b=atan_bounds(-x)
        return -b,-a
    v=x
    a=F(0)
    for i in range(14):
        a+=v/(2*i+1)
        v*=-x*x
    return a,a+v/29


a0,b0=atan_bounds(F(1,5))
a1,b1=atan_bounds(F(1,239))
PI=(16*a0-4*b1,16*b0-4*a1)


def vector_angle(x,y):
    """Degrees near the closest cardinal, including small negative angles."""
    k=0
    while x<=0 or abs(y)>x:
        x,y=y,-x
        k+=1
        assert k<=4
    u=F(abs(y),x)
    if u<=F(1,2):
        a,b=atan_bounds(u)
        a,b=180*a/PI[1],180*b/PI[0]
    else:
        c,d=atan_bounds((1-u)/(1+u))
        a,b=45-180*d/PI[0],45-180*c/PI[1]
    if y<0:a,b=-b,-a
    return a+90*k,b+90*k


def certify_library():
    assert F(31415926,10**7)<PI[0]<PI[1]<F(31415927,10**7)
    checks=0
    for d,s in itertools.product(range(360),(-1,1)):
        x,y=target(d,s)
        a,b=vector_angle(x,y)
        goal=F(d)+F(s,10)
        k=360*round((goal-a)/360)
        assert goal-F(1,1000)<a+k<=b+k<goal+F(1,1000)
        assert max(abs(x),abs(y))<=100000
        checks+=1
    for r in range(-9,10):
        a,b=vector_angle(57,r)
        assert -9<a<=b<9 and r-F(1,2)<a<=b<r+F(1,2)
        checks+=1
    # Breakpoints when approaching an exact forced reading.
    for old in (-1,0,1):
        for preferred in (-1,0,1):
            for turn in range(-18,19):
                choice=min(old,preferred) if turn==18 else max(old,preferred) if turn==-18 else preferred
                if turn==18:assert choice<=old
                elif turn==-18:assert choice>=old
                else:assert choice==preferred
    return checks


def symbol_replay(word):
    """Propagate exact sign classes from actual commanded integer vectors."""
    out=lift(word)
    e=0
    for old,new,cmd in zip(word,word[1:],out):
        d=new%360
        s=delta(old,new)
        sign=next(r for r in ((-1,0,1) if not d%90 else (-1,1)) if target(d,r)==cmd)
        e=min(e,sign) if s==18 else max(e,sign) if s==-18 else sign
        if new==360:assert e<0
        elif new==0:assert e==0
        else:assert -1<=e<=1
    assert e==0
    return len(out)


def exhausted():
    # All walks of up to three steps between any cardinal anchors.
    checked=0
    for h in (0,90,180,270):
        for n in (1,2,3):
            layer={(h,)}
            for _ in range(n-1):
                layer={word+(o,) for word in layer for s in range(-18,19)
                       for o in ([(word[-1]+s)%360] if (word[-1]+s)%360 else [0,360])}
            for w in (0,90,180,270):
                bridge=Bridge(0,n,h,w)
                numbers=[]
                for word in layer:
                    seq=list(word)+[w]
                    if abs(delta(word[-1],w))>18:continue
                    # Forward feasibility with finite residual signs, independent of
                    # the ranking table. Sign 0 is the exact cardinal reset.
                    signs={0}
                    for j in range(1,len(seq)):
                        o=seq[j]
                        step=delta(seq[j-1],o)
                        goals={0} if o==0 or j==n else ({-1} if o==360 else {-1,0,1})
                        signs={v for v in goals for e in signs if (step!=18 or v<=e) and (step!=-18 or v>=e)}
                    if not signs:continue
                    num=bridge.rank(seq)
                    assert bridge.unrank(num)==seq
                    symbol_replay(seq)
                    numbers.append(num)
                    checked+=1
                assert sorted(numbers)==list(range(bridge.count))
    # Each excluded saturated return must actually be rejected.
    invalid=0
    for seq in ([0]+[(-18*i)%360 for i in range(1,20)]+[360,0],
                [0,360]+[18*i for i in range(1,5)]+[90],
                [90,72,54,36,18,360,0]):
        try:
            lift(seq)
        except ValueError:
            invalid+=1
    assert invalid==3
    return checked


def run(write=False):
    rng=random.Random(721210)
    stats=[]
    allfolded=1
    samplewords=steps=0
    for pod in PODS:
        for b in bridges(pod):
            n,h,w=b.n,b.h,b.w
            assert b.count==independent(n,h,w)
            f=folded(n,h,w)
            assert b.count>=f
            stats.append([pod,b.start,b.end,h,w,n-1,b.count,f])
            allfolded*=f
            for i in [0,b.count-1,b.count//2]+[rng.randrange(b.count) for _ in range(20)]:
                word=b.unrank(i)
                assert b.rank(word)==i
                steps+=symbol_replay(word)
                samplewords+=1
        for _ in range(4):
            i=rng.randrange(count(pod))
            assert decode(pod,encode(pod,i)[1])==i
    assert len(stats)==72
    assert sum(row[5] for row in stats)==1750
    assert sum(any(field(t,pod,'force')==0 for pod in PODS) for t in range(498))==456
    for pod in PODS[:2]:
        for b in bridges(pod,483):
            assert b.count==independent(b.n,b.h,b.w)
    assert math.prod(s[-2] for s in stats)==int(counts()["N"]["decimal"])
    checks=certify_library()
    f=io.StringIO(newline="")
    w=csv.writer(f,lineterminator="\n")
    w.writerow(["pod","first_anchor","last_anchor","start_deg","end_deg","free_turns","words","folded_words"])
    w.writerows(stats)
    path=HERE/"data"/"bridges.csv"
    if write:path.write_bytes(f.getvalue().encode("utf8"))
    else:assert path.read_bytes()==f.getvalue().encode("utf8")
    return dict(bridges=len(stats),steering_turns=1750,union_turns=456,
                folded=str(allfolded),target_vectors=checks,short_paths=exhausted(),
                ranked_words=samplewords,checked_steps=steps)


if __name__=="__main__":
    if not __debug__:raise SystemExit("Assertions required")
    s=run()
    print({k:v if k!="folded" else v[:20] for k,v in s.items()})
