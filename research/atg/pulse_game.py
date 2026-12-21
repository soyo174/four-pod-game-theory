"""Exact public recursion for the 36-stage race, all histories and all terminal outcomes."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from collections import Counter
import csv,io
from steering import HERE
from pulse_physics import D
L=2*D
N=36


def count(n,L=L):
    return L+1+(n&1)


@lru_cache(None)
def reach(n,i,L=L):
    return max(0,i-(n+1)//2),min(L,i+n//2)


def width(r):
    return r[1]-r[0]


def subset(a,b):
    return b[0]<=a[0] and a[1]<=b[1]


def value(n,i,j,L=L):
    a,b=reach(n,i,L),reach(n,j,L)
    return F(int(subset(a,b)),1<<width(a))


@lru_cache(None)
def moves(n,i,L=L):
    # Prefer pulsing lane 0. The two phases alternate.
    assert n>0
    return tuple(k for k in (i+(-1 if n&1 else 1),i) if 0<=k<count(n-1,L))


@lru_cache(None)
def fixed(n,i,j,L=L):
    """A and B next indices. None means each must mix uniformly over its two actions."""
    a,b=reach(n,i,L),reach(n,j,L)
    rows,cols=moves(n,i,L),moves(n,j,L)
    r=[reach(n-1,k,L)for k in rows]
    c=[reach(n-1,k,L)for k in cols]
    if not subset(a,b):
        return rows[next(t for t,g in enumerate(r) if not subset(g,b))],cols[0]
    if width(a)<n:
        return rows[r.index(a)],cols[next(t for t,g in enumerate(c) if subset(a,g))]
    assert a==b and i==j and len(rows)==len(cols)==2
    return None


def saddle(a,b,c,d):
    # A minimises the loss, B maximises.
    lower=max(min(a,c),min(b,d));upper=min(max(a,b),max(c,d))
    if lower==upper:return lower
    return (a*d-b*c)/(a-b-c+d)


def audit(L=L,rounds=N,output=None):
    T=[[F(i==j)for j in range(L+1)] for i in range(L+1)]
    total=mixed=0
    for n in range(1,rounds+1):
        Z=[]
        for i in range(count(n,L)):
            row=[]
            for j in range(count(n,L)):
                A,B=moves(n,i,L),moves(n,j,L)
                a,b=A[0],A[-1];c,d=B[0],B[-1]
                z=saddle(T[a][c],T[a][d],T[b][c],T[b][d])
                assert z==value(n,i,j,L),(n,i,j,z)
                action=fixed(n,i,j,L)
                if action is None:
                    assert all(T[a][h]+T[b][h]==2*z for h in B)
                    assert all(T[h][c]+T[h][d]==2*z for h in A)
                    mixed+=1
                else:
                    u,v=action
                    assert max(T[u][h]for h in B)==min(T[h][v]for h in A)==z
                if output is not None:
                    output.writerow([n,i,j,*reach(n,i,L),*reach(n,j,L),str(z),str(1-z/2),
                                     "fair"if action is None else action[0],
                                     "fair"if action is None else action[1]])
                total+=1
                row.append(z)
            Z.append(row)
        T=Z
        if n>=2*L:assert all(v==F(1,2**L)for row in Z for v in row)
    return dict(width=L,n=rounds,states=total,mixed_states=mixed,
                centered_loss=str(T[L//2][L//2]/2))


def next_pair(n,i,j,key_a,key_b):
    a=fixed(n,i,j)
    if a is None:
        assert n<=L
        return (moves(n,i)[(key_a>>n)&1],moves(n,j)[(key_b>>n)&1])
    return a


def meet(key_a,key_b):
    # 28 initial pure rounds return to the centre for every seed pair.
    i=j=D
    for n in range(L,0,-1):i,j=next_pair(n,i,j,key_a,key_b)
    # Two last tests: if i!=j A puts 6 on the side where its offset is larger.
    return i==j and (key_a&1)==(key_b&1)


def seeds():
    i=j=D
    for n in range(N,L,-1):
        assert fixed(n,i,j) is not None
        i,j=fixed(n,i,j)
        assert i==j==D+(1-n%2)
    assert i==j==D
    n=1<<(L+1)
    loss=0
    for a,b in product(range(n),repeat=2):
        s=meet(a,b)
        assert s==(a==b)
        loss+=s
    return dict(checked_pairs=n*n,B_strict=loss,A_strict=n*n-loss,pure_each=n,
                total_entropy_each=L+1,root_A=str(1-F(1,n)))


def actual(k,n):
    return D-k,k-D-(n&1)


def schedules():
    # All public offset states, including arbitrary histories of extra B pulses.
    # A uses exactly one pulse. On a negative turn B may use both, on a positive turn none.
    S={((0,0),(0,0))}
    layers=[];total=0
    for n in range(N,0,-1):
        nxt=set()
        def legal(x):
            return max(x)>=-D and all(-D-((n-1)&1)<=p<=D for p in x)
        def step(x,m):
            return tuple(x[k]+m[k]*(1 if n&1 else -1)for k in (0,1))
        norm=[(1,0),(0,1)]
        for a,b in sorted(S):
            A={step(a,m)for m in norm if legal(step(a,m))}
            B={step(b,m)for m in norm+[(0,0)if n&1 else (1,1)]if legal(step(b,m))}
            assert A and B
            assert sum(a)==-(n&1) and sum(b)<=sum(a)
            for u,v in product(A,B):
                assert sum(u)==-((n-1)&1)
                assert sum(v)-sum(u)<=sum(b)-sum(a)
                nxt.add((u,v));total+=1
            if sum(b)==sum(a):
                i,j=D-a[0],D-b[0]
                assert A=={actual(k,n-1)for k in moves(n,i)}
                assert {v for v in B if sum(v)==-((n-1)&1)}=={actual(k,n-1)for k in moves(n,j)}
        layers.append(len(nxt))
        S=nxt
    for a,b in S:assert (a==b) or any(x>y for x,y in zip(a,b))
    return dict(layer_sizes=layers,transitions=total,finals=len(S),matches=sum(a==b for a,b in S))


def run(write=False):
    s=io.StringIO(newline="")
    out=csv.writer(s,lineterminator="\n")
    out.writerow(("left","A","B","A_low","A_high","B_low","B_high","match_value","A_score","A_next","B_next"))
    game=audit(output=out)
    p=HERE/"data"/"pulse_value.csv"
    if write:p.write_bytes(s.getvalue().encode("ascii"))
    else:assert s.getvalue().encode("ascii")==p.read_bytes()
    general=[audit(m,2*m+4)for m in range(1,23)]
    return dict(game=game,general_states=sum(j["states"]for j in general),
                seeds=seeds(),walk=schedules())


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    d=run(True)
    print(d)
