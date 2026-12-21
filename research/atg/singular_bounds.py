"""Certified, non-asymptotic bounds for Frobenius error in RAW entries.
All sign tests, scores and reported decimal endpoints by exact integers.
"""
from math import isqrt
from fractions import Fraction as F
from verify_tensor import mm,ident,matrix,cert_matrix
from projection import read

GRID=10**20
SCALE=10**12
def root_pair(t):
    q=isqrt((t.numerator*SCALE**2)//t.denominator)
    return F(q,SCALE),F(q+1,SCALE)


def interval_squares(q,marks):
    # Nonzero eigenvalues from M W, similar to W^(1/2) M W^(1/2).
    A=[[k*w for k,w in zip(r,q["multiplicities"])] for r in q["M"]]
    d=len(A)
    assert len(marks)==d+1
    B=ident(d)
    tr=[0];p=[1]
    for i in range(1,d+1):
        B=mm(A,B)
        tr.append(sum(B[j][j] for j in range(d)))
        t=sum(p[i-j]*tr[j] for j in range(1,i+1))
        assert t%i==0
        p.append(-t//i)
    def ev(k):
        r=1;u=1
        for c in p[1:]:
            u*=GRID
            r=r*k+c*u
        return r
    sq=[]
    for a,b in zip(marks,marks[1:]):
        a,b=a*(GRID//10),b*(GRID//10)
        h=ev(a)
        assert h*ev(b)<0
        while b-a>1:
            m=(a+b)//2
            if ev(m)*h>0:a=m
            else:b=m
        assert a*b>0 and ev(a)*ev(b)<=0
        lo,hi=sorted((a*a,b*b))
        sq.append((F(lo,GRID**2),F(hi,GRID**2)))
    sq.sort(reverse=True)
    assert all(v[0]>w[1]for v,w in zip(sq,sq[1:]))
    assert sum(z[0]for z in sq)<=tr[2]<=sum(z[1]for z in sq)
    return tr[2],p,sq


def coarse(t,up=False):
    z=t*10**8
    i=-((-z.numerator)//z.denominator) if up else z.numerator//z.denominator
    return "%d.%08d"%(i//10**8,i%10**8)


def bound(error,total,sq):
    # Each p_i belongs to [0,1], so replacing the squared singular
    # values by their upper endpoints can only reduce the optimum.
    sig=[v for u,v in sq]
    need=(1-error**2)*total
    d=len(sq)
    for j in range(d):
        remain=need-sum(sig[:j])
        u=remain/sum(w*w for w in sig[j:])
        if u*sig[j]<=1:break
    p=[F(1)]*j+[u*w for w in sig[j:]]
    assert all(x==min(1,u*s) for x,s in zip(p,sig))
    assert sum(x*s for x,s in zip(p,sig))==need
    low2=sum(x*x for x in p)
    lower=root_pair(low2)[0]
    share=root_pair(low2/d)[0]
    # Upper bound. Truncate to i or k singular modes on different
    # histories. Round the high-rank frequency up to a multiple of 1/N.
    tail=[sum(sig[i:]) for i in range(d+1)]
    costs=[root_pair(F(i))[1] if i else 0 for i in range(d+1)]
    budget=error**2*total
    options=[]
    for i in range(d):
        for k in range(i+1,d+1):
            if tail[k]<=budget and tail[i]>=budget:
                r=(tail[i]-budget)/(tail[i]-tail[k])
                assert 0<=r<=1 and r*tail[k]+(1-r)*tail[i]<=budget
                val=r*costs[k]+(1-r)*costs[i]
                options.append((val,i,k,r))
    val,i,k,r=min(options)
    assert val>=lower
    # Both concrete families in the text have N much larger than this.
    assert max(costs)<4
    outer=val+F(4,10**10)
    return dict(relative_error=str(error),saturated=j,per_history_lower=coarse(lower),
                share_lower=coarse(share),per_history_upper=coarse(outer,True),
                share_upper=coarse(outer/root_pair(F(d))[0],True),
                ranks=[i,k],high_frequency_ceiling=coarse(r,True))


def run():
    out={}
    for typ,src,free,marks in (
            ("optimized",read(),True,[-100,-50,-40,-20,0,10,20,50,100,1000]),
            ("fixed",matrix(),False,[-100,-50,-40,-20,-10,-8,0,8,9,11,20,50,100,1000])):
        t,p,s=interval_squares(cert_matrix(src,free),marks)
        assert t==(6223 if free else 6261)
        a=[bound(F(e),t,s)for e in ["0.001","0.01","0.025","0.05","0.1","0.2","0.3","0.5"]]
        out[typ]=dict(trace=t,characteristic=p,squared_eigenvalues=[[str(z)for z in r]for r in s],bounds=a)
    return out


if __name__=="__main__":
    if not __debug__:raise SystemExit("Keep assertions")
    for ty,a in run().items():
        print(ty)
        for r in a["bounds"]:print(list(r.values()))
