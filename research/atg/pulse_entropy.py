"""Sharp pure-plan entropy and a majorization bound under the full deviation floor.
Integer units are one full-coverage atom / r, where r is the coverage dilution.
"""
from collections import Counter
from decimal import Decimal,localcontext
from functools import lru_cache
from itertools import product
from math import comb
from pulse_history import backward
from pulse_game import L,D,N,moves,reach
from pulse_final import counts


@lru_cache(None)
def model():
    m=counts()
    return tuple((m[0][D-k],m[1][k-D])for k in range(L+1))


@lru_cache(None)
def floor(n,i):
    if n==0:return 2*max(model()[i])
    child=moves(n,i)
    assert len(child)==2
    ans=8*max(floor(n-1,k)for k in child)
    a,b=reach(n,i)
    assert ans==2*8**n*max(max(row)for row in model()[a:b+1])
    return ans


@lru_cache(None)
def piles(n,i,c):
    assert c>=floor(n,i) and c%2==0
    p=Counter()
    if not n:
        for total in model()[i]:
            p[1]+=total-1
            p[c//2-total+1]+=1
    else:
        for k in moves(n,i):
            b=floor(n-1,k)
            assert c//2>=4*b
            for t in (b,b,b,c//2-3*b):
                p.update(piles(n-1,k,t))
    assert sum(x*y for x,y in p.items())==c
    return p


def hist(r=1):
    a=backward()*4**(N-L)
    least=floor(L,D)
    den=least*a*r
    assert den==backward()*2**81*r*4806
    p=Counter({k:v*(a-1)for k,v in piles(L,D,least).items()})
    p.update(piles(L,D,least+den-least*a))
    assert sum(k*v for k,v in p.items())==den
    support=backward()*4**N*sum(comb(L,k)*sum(w)for k,w in enumerate(model()))
    assert sum(p.values())==support
    with localcontext()as ctx:
        ctx.prec=48
        h=Decimal(den).ln()-sum(Decimal(k*v)*Decimal(k).ln()for k,v in p.items())/den
        entropy=str(h/Decimal(2).ln())
    return dict(denominator=str(den),plans=str(support),entropy=entropy,
                unit_piles=str(p[1]),largest=str(max(p)),distinct=len(p),
                atoms={str(k):str(p[k])for k in sorted(p)})


def majorizes(x,y):
    assert sum(x)==sum(y)and len(x)==len(y)
    x,y=sorted(x,reverse=True),sorted(y,reverse=True)
    return all(sum(x[:k])>=sum(y[:k])for k in range(len(y)+1))


def toys():
    # Small imbalanced tree. For a split into two equally sized branches,
    # check the comparison for every allocation to each child's two labels.
    def hist_leaf(n,a,b):
        assert n>=max(a,b)
        return [n-a+1,n-b+1]+[1]*(a+b-2)
    r=0
    for a,b in product(range(1,6),repeat=2):
        f=max(a,b)
        for c in range(2*f,2*f+15):
            z=hist_leaf(f,a,b)+hist_leaf(c-f,a,b)
            for d in range(f,c-f+1):
                t=hist_leaf(d,a,b)+hist_leaf(c-d,a,b)
                assert majorizes(z,t)
                r+=1
    return r


def guarantee():
    # Even the smallest allowed conditional mass at each offset gives
    # positive slack against every real first deviation at turn 498.
    lower=Counter()
    for j,d in product((0,1),range(-D,D+1)):
        a,b=model()[D-d if j==0 else D+d][::1 if not j else -1]
        u=max(a,b)
        e,f=u-a,u-b
        h,k=456+j,457-j
        ss=(6-j)*h+(5+j)*k+e+f
        gains={
            "SS_or_UU":ss-u,
            "QQ":(3-j)*h+(2+j)*k+10*260+e+f-u,
            "QS":(8-j)*h+(5+j)*260+e+f-u,
            "QU":(9-j+(d>0))*h+e+(2+j)*160+f-u,
            "US":min(228,(2-j)*(66+j)+e)}
        assert min(gains.values())>0
        for t,x in gains.items():lower[t]=min(lower.get(t,x),x)
    return dict(lower)


def run():
    return dict(minimum_498_surplus=guarantee(),leaf_sizes=model(),minimum=str(floor(L,D)),toy_checks=toys(),
                profile={r:hist(r)for r in (1,2,10,1000,1000000)})


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    d=run()
    print(d["leaf_sizes"],d["minimum"],d["toy_checks"])
    for r,h in d["profile"].items():print(r,{k:v for k,v in h.items()if k!="atoms"})
