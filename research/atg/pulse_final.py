"""Last-turn support in the full-aim race. No grid sampling is used to exclude an action."""
from fractions import Fraction as F
from collections import Counter
from itertools import product
from functools import lru_cache
import math
import csv,io
from contact_bounds import I,Empty
from free_projection import last_shield
from open_finish import sine,cosine,down,up
from pulse_records import grid,sqrt,slope,vec,SHIFT,shield_risk,HQ,high,oriented_high
from pulse_support import TARGETS,P2
from pulse_reverse import limit_states,sub,first,final_vector,low_win,small
from steering import HERE

# Per initial display and post-step velocities, a single low angle will suffice.
# All directions are explicit integer offsets. The class 5 splits at y=6776.5.
QUICK={"0":(1,0),"1":TARGETS[20],"2":(HQ,26200),"3":(HQ,43700),"4":(HQ,61200),
       "5a":(HQ,78800),"5b":(HQ,84000),"6":(HQ,96300),"7":(HQ,113940),
       "8":(HQ,131670),"9":(HQ,149460),"360":(HQ,1)}
BOUND=2**20-1-7156+4
HARD=["10","11a","11b","11c","12"]


def lower_slope(label):
    if label=="11b":return grid(I(10)/sqrt(I(2501)))
    if label=="11c":return grid(sqrt(I(101))/50)
    return slope(dict(zip(["10","11a","12"],[F(19,2),F(21,2),F(23,2)]))[label])


@lru_cache(None)
def angle(label):
    if label in QUICK:return QUICK[label]
    # Enumerate the minimum raw slope at or above the boundary. Use a 10^-15 rational
    # upper bound in the search. Certify strict adjacency by the preceding fraction.
    e=lower_slope(label)
    best_a,best_b=1,1
    num,den=e.b.numerator,e.b.denominator
    for x in range(1,BOUND+1):
        y=(num*x+den-1)//den
        if y*best_b<best_a*x:best_a,best_b=y,x
    k=math.gcd(best_a,best_b);best_a//=k;best_b//=k
    q=pow(best_a,-1,best_b)
    q+=(BOUND-q)//best_b*best_b
    p=(q*best_a-1)//best_b
    assert best_a*q-best_b*p==1 and q+best_b>BOUND and best_b<=BOUND-8 and best_a<=BOUND-20000
    assert F(p,q)<e.a<=e.b<F(best_a,best_b)
    return best_b,best_a


@lru_cache(None)
def low(label):
    x,y=angle(label)
    deg=int(label.rstrip("abc"))%360
    p=F(y,x)
    assert (p==0 and not deg)or slope(F(2*deg-1,2)).b<p<slope(F(2*deg+1,2)).a
    u,v=vec(x,y,6)
    t=(u.rnd(),v.rnd(),((240+u)*F(17,20)).trunc(),(v*F(17,20)).trunc())
    assert all(z.a==z.b for z in t)
    return tuple(int(z.a)for z in t),final_vector(I(p),199 if label in ("0","1","360")else 200)


def layout():
    # Enumerate all reset states for first angle below 12.5 degrees.
    assert 6*cosine(F(25,2))[0]>F(11,2)
    assert 6*sine(F(25,2))[1]<F(3,2)
    assert 6*sine(F(9,2))[1]<F(1,2)<6*sine(F(11,2))[0]
    assert slope(F(21,2)).b<lower_slope("11b").a<lower_slope("11b").b<lower_slope("11c").a<lower_slope("11c").b<slope(F(23,2)).a
    assert (240+6*cosine(F(25,2))[0])*17/20>208 and F(246*17,20)<210
    assert 6*sine(F(25,2))[1]*17/20<2
    assert 0<BOUND and BOUND+7156-4<2**20
    for k in list(QUICK)+HARD:
        row,vec2=low(k)
        assert row[0]==6 and row[1]==int(k not in ("0","360","1","2","3","4","5a"))
        assert row[2]==209-int(k in ("11c","12")) and row[3]==int(k in ("11b","11c","12"))
    return {k:[*angle(k),*low(k)[0]]for k in list(QUICK)+HARD}


def eligible_k(k,s,pod):
    if k=="360":return pod==0
    return k not in ("11b","11c","12") or (k!="12"and s in (1,2))


def many(k,s):
    return k in ("0","360","1","2","3","4","5a","5b","6")or (k=="7"and s>=1)


def threshold(k,s):
    # All H records are eligible here, otherwise only the first 41 or 42.
    if many(k,s):
        return (282-s)**2+6755**2-6764**2
    return shield_risk(s)


def check_lower_records(r):
    a=high();assert len(a)==456
    for s in SHIFT:
        v=[(k[5]+k[7]-s)**2+(k[6]+k[8])**2-6764**2 for k in a]
        assert min(v)==threshold("0",s) and max(v)==shield_risk(s)
        assert sum(x>52309-1826*s+s*s for x in v)==66 or s>=3
        if s<=2:
            assert all(x==shield_risk(s) or x<52309-1826*s+s*s for x in v)
    for k in [*list(QUICK)[:9],"360"]:
        if k=="1":
            for x,y in TARGETS.values():low_win(y,r,x)
        else:
            x,y=angle(k);low_win(int(F(y,x)*HQ),r)
    return True


def last_prices(k,z,g,s,u,w):
    (a,b,v,t),vec2=low(k)
    p,q=P2 if k=="1"else vec2
    st=I(-604+a+s),I(6776+b),v+p,t+q,I(202+s),I(6763+z),u+5,w+g
    return last_shield(st,1,1,True)


def check_case(k,z,g,s,good,r):
    # The ordinary B thrust is allowed to range across the entire relaxed upper envelope.
    bound=threshold(k,s)
    def check(u,w,depth=0):
        try:
            w=w.clamp(I(0,((40000-u.sq()).sr()).b))
            u=u.clamp(I(-6,min(200*sine(36)[1],((40000-w.sq()).sr()).b,F(73,100)*w.b)))
        except Empty:return
        a,b=last_prices(k,z,g,s,u,w)
        assert b.a>64757
        if (a.b<bound if good else a.a>bound):
            r["terminal_wins"if good else"terminal_losses"]+=1
            r["terminal_depth"]=max(r["terminal_depth"],depth)
            return
        if depth>28:raise ArithmeticError(k,z,g,s,good,u,w,a,b,bound)
        if u.width()*5>w.width():
            for v in sub(u):check(v,w,depth+1)
        else:
            for v in sub(w):check(u,v,depth+1)
    check(I(-6,118),I(0,200))


def check_ties():
    q=0
    # Only when H is one of the small-angle cells and low angle >=9.5°.
    # Its price is exactly (299-s)^2+6762^2-6764^2.
    for s in SHIFT:
        for x in range(-1100,-466):
            z=(299-s)**2+6762**2-x*x
            y=math.isqrt(z)
            assert y*y!=z or not 6700<=y<=6752,(s,x,y)
            q+=1
    return q


def examples(r):
    # Each claimed cell admits an actual ordinary B test. Others cannot score at all.
    rows=[]
    u=200*I(*sine(36));w=200*I(*cosine(36))
    for s in SHIFT:
        for k in QUICK:
            for z,g in [(20,16),(21,16),(21,17)][:1 if s>2 else 3]:
                check_case(k,z,g,s,True,r)
        for k in HARD:
            wanted=eligible_k(k,s,1)
            if wanted:
                z=21 if k in ("11b","11c")else 20
                if z==21:check_case(k,20,16,s,False,r)
                a,b=last_prices(k,z,16,s,u,w)
                assert a.b<threshold(k,s)<b.a,(s,k,a,b)
                rows.append([s,k,z,int(a.b),threshold(k,s)])
            else:
                for z,g in [(20,16),(21,16),(21,17)][:1 if s>2 else 3]:
                    check_case(k,z,g,s,False,r)
    return rows


def algebra():
    # Analytic comparisons in the dominance proof. At high y the weak-win ray cannot exist.
    assert 200*sine(F(73,2))[1]>118
    assert 200*sine(36)[1]<118 and 200*sine(F(8,5))[1]<6
    assert 21*sine(F(164,10))[1]<F('5.95')
    assert sine(36)[1]<F(73,100)*cosine(36)[0]
    assert (801-F(85,50))**2+13**2<640000
    assert (7+F(250,50))/800==F('.015')
    assert (800-F(85,2000))**2+F('7.125')**2<640000
    assert 410*F('.015')**2+250*F('.015')+F('.1')<4
    assert 467**2+6753**2-6764**2>64757
    assert 6777+1-200*sine(F(11,2))[1]-411*F('.015')>F('6752.5')
    assert 6777-200*sine(F(17,2))[1]-411*F('.015')>6700
    assert 208+200*cosine(F(17,2))[0]-123>=282
    assert sine(F(17,2))[1]<F(16,100)*cosine(F(17,2))[0]
    assert F(250)*259/(240*F('1.999')*240)<F('.57')
    assert 250*F('.0005')/(800*80)<F('.000002')
    assert 415*F('.0005')/(800*80)<F('.000004')
    return True


def counts():
    return {j:{d:sum(len(oriented_high(1-j)if many(k,d)else small(1-j))
                         for k in list(QUICK)+HARD if eligible_k(k,d,j))for d in SHIFT}
            for j in (0,1)}


@lru_cache(None)
def analysis():
    r=Counter()
    directions=layout()
    check_lower_records(r)
    assert algebra()
    ties=check_ties()
    sample=examples(r)
    assert [list(a.values())for a in counts().values()]==[[4309]*5+[4806]*2+[4724]*2,[3866]*5+[4365]*2+[4281]*2]
    return dict(low=directions,high=[len(oriented_high(i))for i in (0,1)],
                viable_small=[len(small(i))for i in (0,1)],eligible_pairs=counts(),
                cases=dict(r),excluded_ties=ties,tests=sample)


def run(write=False):
    d=analysis()
    z=io.StringIO(newline="")
    out=csv.writer(z,lineterminator="\n")
    out.writerow(["pod","display","ax","ay","avx","avy","bx","by","bvx","bvy","dx","dy","admissible_with_high_low_angle"])
    for pod in range(2):
        g=small(pod)
        for k,y in sorted(oriented_high(pod).items()):
            v=g.get(k,y)
            out.writerow([pod,*k,HQ,v,int(k in g)])
    f=HERE/"data"/"pulse_high.csv"
    if write:f.write_bytes(z.getvalue().encode("ascii"))
    else:assert f.read_bytes()==z.getvalue().encode("ascii")
    return d


if __name__=="__main__":
    if not __debug__:raise SystemExit("Keep assertions")
    print(run(True))
