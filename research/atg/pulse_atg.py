"""Every legal B program in the 38-stage walk, reparameterized as two inputs.
Enclose BOTH the cardinality and the ATG budget of all first departures, at once.
No strategy weights are rounded. Integer lower and upper bounds on 2/3 powers.
"""
from bisect import bisect_left
from collections import Counter
from functools import lru_cache
from math import isqrt,comb
from fractions import Fraction as F
from decimal import Decimal,localcontext
from pulse_sectors import R,M,T,O,critical,tasks,labels,fs,ceil,HD
from pulse_support import boundary,SHIFT
from pulse_final import counts,many,QUICK
from pulse_history import active,ending,PAIRS,H
from match_menu import SIN,COS
from open_finish import down,up

B=2**62
SMALL=41
NGRID=2048
# cot(18 degrees)^2=5+2 sqrt(5).
root5=isqrt(5*B**4)
T0=isqrt(B**4//(5*B*B+2*(root5+1)))
T1=isqrt(B**4//(5*B*B+2*root5))+1
assert T0+1==T1
B17=isqrt(41*B*B//400)
assert 400*B17**2<41*B*B<400*(B17+1)**2


def power(x):
    """floor(x^(2/3)) exactly."""
    assert x>=0
    if not x:return 0
    assert isinstance(x,int)
    n=x*x
    a=1<<((n.bit_length()+2)//3)
    while True:
        b=(2*a+n//(a*a))//3
        if b>=a:break
        a=b
    assert a**3<=n<(a+1)**3
    return a


def extents(pod,y):
    # In the outward frame, dy lies in [-W,V].
    s=2*pod-1
    a,b=sorted([s*(-2**20-5000-s*y),s*(2**20-1-5000-s*y)])
    assert b-a+1==2**21
    return b,-a


def below(n,x,q=B):
    # Positive horizontal and outward offsets. dx / dy <= x/q.
    return fs(n,q,x,x)


def cap(w,x):
    # dy<0, dx<=0, -dx/(-dy) < x/B. Include dx=0.
    return w+fs(w,B,x,x-1)


def saturation(a,upper):
    t=T1 if upper else T0
    den=B*B-a*t
    num=(a+t)*B*R
    assert den>0
    return ceil(num,den) if upper else num//den


class Sweep:
    # At a fixed B first angle, every positive-thrust command with positive
    # target slope higher than the turn-limited slope saturates at equality.
    def __init__(self,jumps,V):
        self.at=[];self.states=[(0,0)]
        x=y=0
        for r,delta in jumps:
            self.at.append(r)
            x-=delta*below(V,r,R)
            y+=delta
            assert 0<=y<=201
            self.states.append((x,y))
    def where(self,r):
        return bisect_left(self.at,r)
    def bound(self,i,j,k,upper):
        if i==j:
            a,b=self.states[i]
            return a+b*k
        return (max if upper else min)(a+b*k for a,b in self.states[i:j+1])


def weights(angles,pod,d,z,k,rpt):
    # Sum over ALL first targets, keeping the two possible truncated B velocities separate.
    sg=2*pod-1
    full,l,h=boundary(z,sg,True,d)
    low=down(B/h);hi=up(B/l)
    a,b=extents(pod,6764)
    V,W=extents(pod,6763+z)
    X=2**20-1-(8202+d)
    Y=X+6
    assert X*100>max(V,W)*73 and Y*100>a*33
    assert below(a,low)==below(a,hi)and below(a,T0)==below(a,T1)
    assert below(a,B17)==below(a,B17+1)
    sat=Y*2**21-below(a,T0)
    assert full==sat+below(a,T0)-below(a,low)
    assert (z==20 or z==21 and low<B17<T0) and low<T0
    tot=Counter()
    def part(n,m,vel,bins,saturating=False):
        lo,upb=[Sweep(jumps,V)for jumps in angles[k,z,vel][d]]
        def add(a0,a1,num):
            if not num:return
            r0=saturation(a0,False)
            r1=saturation(a1,True)
            i0,j0=lo.where(r0),lo.where(r1)
            i1,j1=upb.where(r0),upb.where(r1)
            if (i0<j0 or i1<j1)and a1>a0+1 and not saturating:
                u=(a0+a1)//2
                left=below(a,u)-below(a,a0)
                assert 0<=left<=num
                add(a0,u,left);add(u,a1,num-left)
                return
            rpt["groups"]+=1
            rpt["ambiguous_clips"]+=int(i0<j0 or i1<j1)
            # Targets with dx>0 anywhere, plus the strict side of the antipodal cut.
            c0=X*2**21+cap(W,a0)
            c1=X*2**21+cap(W,a1)
            u=lo.bound(i0,j0,c0,False)
            v=upb.bound(i1,j1,c1,True)
            assert 0<=u<=v<=O,(pod,d,z,k,vel,a0,a1,u,v)
            charge(tot,num,u,v)
        if saturating:
            add(n,m,sat)
        else:
            for i in range(bins):
                a0=n+(m-n)*i//bins
                a1=n+(m-n)*(i+1)//bins
                add(a0,a1,below(a,a1)-below(a,a0))
    part(T0,T1,16,1,True)
    if z==21:
        part(low,B17,17,NGRID)
        part(B17,T0,16,NGRID)
    else:part(low,T0,16,NGRID)
    assert tot["first"]==full
    return tot


def charge(r,n,lo,hi):
    assert lo<=hi
    r["first"]+=n
    r["positive_lo"]+=n*(lo>0)
    r["positive_hi"]+=n*(hi>0)
    r["edges_lo"]+=n*lo*T
    r["edges_hi"]+=n*hi*T
    r["budget_lo"]+=n*power(lo*(T-1))
    r["budget_hi"]+=n*(power(hi*T)+(hi>0))


def addmul(dest,src,m):
    for k,v in src.items():dest[k]+=m*v


def fmt(n):
    return f"{Decimal(n):.15e}"


def finish(x):
    out={}
    for k in ("positive","edges","budget"):
        a,b=x[k+"_lo"],x[k+"_hi"]
        assert 0<a<=b
        out[k]=dict(lower=str(a),upper=str(b),interval=[fmt(a),fmt(b)],
                    relative_gap=f"{Decimal(b-a)/a:.12e}" if b>a else "0")
    return out


@lru_cache(None)
def run():
    r=Counter()
    angles={}
    for k,z,g in tasks():
        angles[k,z,g],h=critical(k,z,g)
        r.update(h)
    a=active()
    e=ending(a)["full"]
    R0=a["paths"]
    rows=[]
    total=Counter()
    m=counts()
    for pod in range(2):
        for d in SHIFT:
            easy=(456+pod)*sum(many(k,d)for k in QUICK if k!="360" or pod==0)
            easy+=(41+pod)*sum(not many(k,d)for k in QUICK)
            assert easy+(4 if d in (1,2)else 2)*(41+pod)==m[pod][d]
            hits=R0**2*comb(8,4+d)*PAIRS**36
            for z in ((20,21)if d<=2 else (20,)):
                n=boundary(z,2*pod-1,True,d)[0]
                q=Counter()
                charge(q,n*easy,O,O)
                for k in HD:
                    if d not in labels(k,z):continue
                    g=weights(angles,pod,d,z,k,r)
                    addmul(q,g,SMALL+pod)
                addmul(total,q,hits*M)
                rows.append(dict(pod=pod,offset=d,fee=z,first_targets=n,easy=easy,**finish(q)))
    last=finish(total)
    # All earlier stages are tiny by comparison. Include a lower bound on turn 498.
    nr=int(a["terminal_records"])
    allx=total.copy()
    prev=int(e["first_E"])+int(a["early_E"])
    allx["edges_lo"]+=prev;allx["edges_hi"]+=prev
    allx["positive_lo"]+=nr
    allx["positive_hi"]+=nr
    # Every active record really has an exit in the first 36 layers?
    # The extra move may be illegal even at an active record. If no standard move exits,
    # a record need not have an exit. Count such records individually.
    individual=active_early()
    assert individual["edges"]==int(a["early_E"])
    for kind in ("positive_lo","positive_hi"):
        allx[kind]+=individual["with_exits"]
    allx["budget_lo"]+=nr*power(O*O)+individual["lower"]
    allx["budget_hi"]+=nr*(power(T*T)+1)+individual["upper"]
    for key in ("positive","edges","budget"):
        assert (allx[key+"_hi"]-allx[key+"_lo"])*10**7<allx[key+"_lo"]
    return dict(grid=NGRID,stats=dict(r),early={k:str(v)for k,v in individual.items()},
                last=last,all=finish(allx),rows=rows)


def active_early():
    from pulse_game import N,L,D,actual,width,reach,moves
    g={D:1}
    ans=Counter()
    for n in range(N,0,-1):
        if n==L:mult=sum(g.values())
        if n>L:mult=sum(g.values())
        ng=Counter()
        for i,j in g.items():
            x=actual(i,n)
            new=tuple(a-(n%2==0)for a in x)
            bad=int(max(new)>=-D and min(new)>=-D-((n-1)&1)and max(new)<=D)
            for k in moves(n,i):
                if width(reach(n-1,k))==min(n-1,L):ng[k]+=j
                else:bad+=1
            assert bad<=2
            if bad:
                q=j*mult*PAIRS**(N-n)
                ans["with_exits"]+=q
                ans["edges"]+=q*bad*H*H
                ans["lower"]+=q*power(bad*H*(H-1))
                ans["upper"]+=q*(power(bad*H*H)+1)
        g=ng
    return ans


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    d=run()
    print(d["stats"])
    for k,z in d["all"].items():print(k,z["interval"],z["relative_gap"])
