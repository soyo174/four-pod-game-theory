"""Audit the two-lane collision windows by enumerating force triples and
checking every return count by a different formula. Python standard library.
"""
from collections import Counter
from fractions import Fraction as Q
import itertools
import random
from steering import HERE,field,PODS
from collisions import (STARTS,WINDOWS,catalog,entry,outgoing,approach,approach_id,
                        brake,brake_id,return_table,stats,spans,F,ways)
from verify_words import independent


def by_force():
    counts=Counter()
    naive=dead=alive=0
    for a in range(201):
        for b in range(201):
            q=a*17//20+b
            early=a+q
            assert early<=570
            for c in range(201):
                naive+=1
                w=q*17//20+c
                if early+w<701:continue
                assert w>120 and w<=514
                counts[early+w,w]+=1
    allraw=sum(counts.values())
    ret=return_table()
    entries={(S,w):hi-lo+1 for S,w,lo,hi in catalog()[0]}
    assert {key:m for key,m in counts.items() if ret[(key[1]*17)//20][1400-key[0]]}==entries
    for S,w in counts:
        if (S,w) not in entries:dead+=counts[S,w]
        else:alive+=counts[S,w]
    velocities={(1400-S,w*17//20) for S,w in counts}
    checked=0
    for d,v in velocities:
        n=0
        # Fix first raw braking thrust. Bound the second displacement by the
        # third force (0..200), residual distance and final braking force.
        for a in range(201):
            x=v-a
            if x<0:continue
            t=d-x
            lo=max(0,x*17//20-200,t-236,(20*t+36)//37)
            hi=min(x*17//20,t,(20*t+4019)//37)
            n+=max(0,hi-lo+1)
            checked+=1
        assert n==ret[v][d]
    assert alive==stats()[0] and alive+dead==allraw and naive==201**3
    return dict(triples=naive,overlap=allraw,nonreturnable=dead,usable=alive,
                precontact_classes=len(counts),outgoing_classes=len(velocities),
                return_subtotals=checked)


def returns_and_pairs(samples=2400):
    rng=random.Random(79037)
    R,T,mn,mx,short,long,_=stats()
    anchors=[short,long,approach(0),approach(R-1),approach(1)]
    cases=list(itertools.product(anchors,repeat=2))
    cases+=[(approach(rng.randrange(R)),approach(rng.randrange(R))) for _ in range(samples)]
    low=Q(1)
    near=Q(0)
    for ua,ub in cases:
        assert approach(approach_id(ua))==ua and approach(approach_id(ub))==ub
        # Independent elastic one-dimensional collision calculation.
        p=[2200,0]
        v=[0,0]
        for h in range(2):
            v=[v[0]-ua[h],v[1]+ub[h]]
            p=[p[0]+v[0],p[1]+v[1]]
            assert p[0]-p[1]>=1060
            v=[-((-v[0])*17//20),v[1]*17//20]
        v=[v[0]-ua[2],v[1]+ub[2]]
        dt=Q(p[0]-p[1]-800,v[1]-v[0])
        assert 0<dt<1
        low=min(dt,low)
        near=max(dt,near)
        p=[p[i]+dt*v[i] for i in (0,1)]
        assert p[0]-p[1]==800
        j0=Q(v[1]-v[0],2)
        assert j0>120
        j=j0+max(120,j0)
        v=[v[0]+j,v[1]-j]
        p=[(p[i]+(1-dt)*v[i]+Q(1-2*i,100000)+Q(1,2))//1 for i in (0,1)]
        v=[int(w*17/20) for w in v]
        assert p[0]-p[1]>=802
        assert (2200-p[0],v[0])==outgoing(ub) and (p[1],-v[1])==outgoing(ua)
        actions=[]
        for other in (ub,ua):
            z=outgoing(other)
            index=rng.randrange(ways(other))
            actions.append(brake(*z,index))
            assert brake_id(*z,actions[-1])==index
        for h in range(4):
            v=[v[0]-actions[0][h],v[1]+actions[1][h]]
            assert v[0]>=0>=v[1]
            p=[p[0]+v[0],p[1]+v[1]]
            v=[v[0]*17//20,-((-v[1])*17//20)]
        assert p==[2200,0] and v==[0,0]
    # A hit at t=1 would *not* be admissible: it produces a new forced hit at time 0.
    assert entry((51,200,200))[0]==700
    try:
        approach_id((51,200,200))
    except ValueError:
        pass
    else:
        raise AssertionError("end-of-turn recurrence was not excluded")
    return dict(paired_returns=len(cases),first=str(low),last=str(near),rejected_700=True)


def windows_check():
    n=0
    for s,k,l,r,t in WINDOWS:
        for h in range(s-1,s+7*k):
            xs=[field(h,p,"x_after") for p in PODS]
            ys=[field(h,p,"y_after") for p in PODS]
            assert xs[0]==xs[1] and xs[2]==xs[3] and xs[0]-xs[2]==2200
            assert ys==[-500,500,-500,500]
            for i,p in enumerate(PODS):
                assert field(h,p,"vx_after")==field(h,p,"vy_after")==0
                target=4400*((field(h,p,"gates")+1)%3)
                assert abs(target-xs[i])>=2200
                n+=1
    bridges=0
    for pod in PODS:
        for b in spans(pod):
            assert b.count>0 and b.count==independent(b.n,b.h,b.w)
            bridges+=1
    return dict(anchors=n,angular_bridges=bridges,starts=STARTS)


def verify():
    return dict(enumeration=by_force(),physical=returns_and_pairs(),placements=windows_check())


if __name__=="__main__":
    if not __debug__:raise SystemExit("Assertions required")
    print(verify())
