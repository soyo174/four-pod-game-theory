"""Blind play when A must choose a pair that loses under disclosure.
All continuous-angle implications use the rational contact certificates.
"""
import csv,io
from collections import Counter
from itertools import product
from math import sqrt,log2
from fractions import Fraction as F
from functools import lru_cache

from contact_bounds import I,UNIT,initial,step1,last
from free_projection import check_low
from match_menu import evade,minor,shield,SIN,COS
from shield_policy import defend
from projection import read,HERE
from verify_rank import rank
from simulate import step,price,score,SH

# Each is a B pair; both ships repeat SHIELD on 499.
P=(SH,7,13,17,20)
TESTS=((SH,SH),(7,7),(SH,13),(SH,17),(SH,20),(13,SH),(17,SH),(20,SH))
GATES=((0,0),(1,1),(0,2),(0,3),(0,4),(2,0),(3,0),(4,0))
ROWS=((145,145),(2,2),(0,4),(145,5),(145,6),(4,0),(5,145),(6,145))
CHEAP=((145,145),(2,2),(0,2),(145,5),(145,6),(2,0),(5,145),(6,145))


def entropy(parts):
    return -sum((q/8)*log2(q/8)for q in parts)


def interval_claims():
    blocks=Counter()
    # Fee 13: A score >=119426 for every 0..4 regardless of both A commands.
    for i in range(5):check_low(i,blocks,13,119426)
    # Fee 17: A score >86436 for every 0..4, and >119425 for 5.
    for i in range(5):check_low(i,blocks,17,86437)
    check_low(5,blocks,17,119426)
    check_low(6,blocks,20,79137)
    for i in (1,2):check_low(i,blocks,7)
    defend_stats=Counter()
    for n in (1,10):
        for k,z in ((0,119425),(2,195000)):
            defend(0,defend_stats,I(0,200),I(-64,64),I(0,200 if n==1 else 0),n,avoid=k,goal=z)
    # Special A5 action and all possible first hits and ordinary second accelerations.
    extra=Counter()
    for t in (None,UNIT):
        for n in (1,10):
            if t is None and n==10:continue
            for case in ("free","hit","touch"):
                h=[None] if t is not None else [(I(-38,38),I(0,50)),(I(-120,120),I(50,200))]
                for e in h:minor(I(5),I(-64,64),I(0,200),t,n,case,e,extra,final_thrust=199)
    st=step1(initial(2,(I(0),I(0),I(5)),10),10,UNIT,False)
    a,b=last(2,st,10,10,"free",True,True,final_thrust=199)
    assert a.b<57000 and b.a>a.b
    assert shield(2)[0]<57000 and shield(145)==(125781,78961)
    # For f=2 use ordinary 200 even when there was no prior hit.
    # The conditions below only matter on a first miss and a final shield.
    cases=[(4,5,200,119424,None,0),(5,6,199,78960,None,0),
           (5,5,199,194999,None,0),(2,4,200,209999,None,0),
           (2,2,200,None,235921,0),(2,5,200,119424,None,0),
           (0,0,200,None,119425,7),(0,2,200,235920,None,0)]
    evidence=[]
    for i,k,t,cap,small,first in cases:
        r=Counter()
        evade(I(i),I(first,200),I(-64,64),r,final_thrust=t,avoid=k,own_cap=cap,risk_min=small)
        evidence.append(dict(f=i,K=k,thrust=t,cap=cap,threat=small,zmin=first,stats=dict(r)))
    assert (798+6*SIN.b)**2+144<640000
    assert 7*COS.a>F(13,2)
    # Verify the five test categories using outward rounding.
    for fee,upper in zip(P[1:],(2,4,5,6)):
        assert ((800-upper+fee*SIN).sq()+(fee*COS-12).sq()).a>640000
        assert ((799-upper+fee*SIN).sq()+(fee*COS-12).sq()).b<640000
    return dict(adverse=dict(blocks),defend=dict(defend_stats),regular5=dict(extra),escape=evidence)


@lru_cache(None)
def risk(k):
    if k==0:return 119425
    if k>=129:return shield(k)[1]
    return None


@lru_cache(None)
def double(k):
    if k==0:return 119426,119425
    if k>=129:
        t=risk(k)
        return t+1,t
    if 122<=k<=128:return shield(k)
    return None


def covered(i,j,test):
    a,b=test
    if a==b==SH:
        if (i==0 or i>=129) and (j==0 or j>=129):return True
        if i>=129 and 122<=j<=128:return double(j)[0]>risk(i)
        if j>=129 and 122<=i<=128:return double(i)[0]>risk(j)
        return False
    if a==b==7:return i in (1,2) and j in (1,2)
    if b==SH:i,j,a,b=j,i,b,a
    h=risk(i)
    if h is None:return False
    if b==13:return j<=4 and h<119426
    if b==17:return j==5 and h<119426 or j<=4 and h<86437
    if b==20:return j==6 and h<79137
    raise ValueError(test)


def mode(i):
    return 0 if i==0 else 1 if i<=2 else 2 if i<=4 else 3 if i==5 else 4 if i==6 else 5 if i<124 else 6 if i<129 else 7


def largest_rectangles(T):
    # Over-approximate a product support by using coarse row/column types.
    rects=set()
    axes=sorted(set(a for a,b in T))
    for mask in range(1,1<<len(axes)):
        rows=[k for j,k in enumerate(axes) if mask>>j&1]
        cols=[l for l in axes if all((k,l)in T for k in rows)]
        rects.add(frozenset(p for k in rows for l in cols for p in T[k,l]))
    best=[frozenset()]
    top=[]
    for i in range(4):
        best=list({q|z for q in best for z in rects})
        top.append(max(map(len,best)))
    return top,sorted(sorted(r)for r in rects if r and all(not r<t for t in rects))


def catalogue(write):
    G=read()
    stats=Counter();cover=Counter();multi=Counter()
    co={};allco={}
    rows=[]
    for i,j in product(range(201),repeat=2):
        S=[k for k,z in enumerate(TESTS) if covered(i,j,z)]
        assert bool(S)==(not G[i][j]),(i,j,S,G[i][j])
        if not S:continue
        rows.append((i,j,*[int(k in S)for k in range(8)]))
        cover.update(S);multi[len(S)]+=1
        allco.setdefault((mode(i),mode(j)),set()).add(S[0])
        if len(S)>1:continue
        co.setdefault((mode(i),mode(j)),set()).add(S[0])
        stats[S[0]]+=1
    assert len(rows)==6223 and len(stats)==8
    assert all(len(s)==1 for s in co.values())
    both,rx=largest_rectangles(co)
    assert both==[3,5,7,8]
    assert largest_rectangles(allco)[0][0]==4
    b,rb=largest_rectangles({q:{i}for i,q in enumerate(GATES)})
    assert b==[4,7,8,8]
    fmt=io.StringIO(newline="")
    w=csv.writer(fmt,lineterminator="\n")
    w.writerow(["A0","A1"]+["B_"+str(i)for i in range(8)])
    w.writerows(rows)
    f=HERE/"data"/"blind_cover.csv"
    if write:f.write_bytes(fmt.getvalue().encode("utf8"))
    else:assert fmt.getvalue().encode("utf8")==f.read_bytes()
    return dict(total=len(rows),certified_per_test=dict(cover),multiple=dict(multi),
              unique=dict(stats),A_union=both,B_union=b,A_rectangles=rx,B_rectangles=rb,
              A_independent_max=4,shared_A=entropy([3,2,2,1]),shared_B=entropy([4,3,1]))


def boxes(first,ordinary=True):
    """Dependency-free combinations of storage for one coordinate."""
    if first in (2,4,5,6):
        return {2:{1,2,3,4},4:{2,3,4},5:{3,4},6:{4}}[first]
    raise ValueError(first)


def allowed(a,cheap=False):
    i,j=a
    if a==(145,145):return {(0,0)}
    if a==(2,2):return {(1,1)}
    if i in (2,4,5,6):return {(b,a)for a,b in allowed((j,i),cheap)}
    if i not in (0,145):raise ValueError((i,j))
    assert i==(0 if j<=4 else 145)
    # K>=2 through K<=4 are possible on the cheap (0,2) witness.
    if cheap and j==2:return {(0,1),(0,2)}
    return {(0,{4:2,5:3,6:4}[j])}


def mismatch(a,b):
    """B's coarse cases on the four entries of the A-independent construction."""
    i,j=a
    if i==j==2:return b==(1,1)
    if i==j==145:return b==(0,0)
    if i==2:return b[0]>0 and b[1]==0
    return b[1]>0 and b[0]==0


def run_trial(f,fee,sign,cheap):
    A=(-844,sign*6776,240,0);B=(196,sign*6764,0,0)
    c=Counter()
    a,b=step(A,B,(f,0,False),(fee,90 if fee<0 else 72,False),sign,c)
    force=199 if f in (5,6)else 200
    if f==0 and a[2]>=204 and (not cheap or sign*b[1]<6771):force=SH
    x,y=step(a,b,(force,-18,False),(SH,90,fee==SH),sign,c)
    return price(x),price(y)


def check_designs():
    M=[[int((i,j)in GATES)for j in range(5)]for i in range(5)]
    assert rank(M)==3
    assert list(map(sum,M))==[4,1,1,1,1]
    for p in product(range(5),repeat=2):
        for cheap,menu in ((False,ROWS),(True,CHEAP)):
            assert sum(p in allowed(a,cheap)for a in menu)<=1
        assert sum(mismatch(a,p)for a in product([2,145],repeat=2))<=1
    gaps=[]
    for cheap,menu in ((False,ROWS),(True,CHEAP)):
        dist=[]
        for k,(i,j) in enumerate(menu):
            row=[score(run_trial(i,p,-1,cheap),run_trial(j,q,1,cheap)) for p,q in TESTS]
            assert all(x!=0 and (x<0)==(k==t)for t,x in enumerate(row)),(i,j,row)
            dist.append(row)
        gaps.append(dist)
    # Every row is chosen once in a mixture of product distributions.
    for menu,parts in ((CHEAP,((0,3,4),(6,7),(1,2),(5,))),
                       (TESTS,((0,2,3,4),(5,6,7),(1,)))):
        assert sorted(sum((list(r) for r in parts),[]))==list(range(8))
        for u in parts:
            z={menu[k]for k in u}
            assert len({x for x,y in z})*len({y for x,y in z})==len(z)
    return dict(tests=TESTS,witnesses=ROWS,alternate=CHEAP,coarse=GATES,
                coarse_rank=rank(M),gaps=gaps,independent_B_success=1/(1+2*sqrt(3))**2)


def run(write=False):
    return dict(intervals=interval_claims(),cover=catalogue(write),examples=check_designs())


if __name__=="__main__":
    if not __debug__:raise SystemExit("Assertions required")
    z=run(True)
    print(z["cover"])
    print(z["examples"]["gaps"])
