"""Integer changes of basis, response blocks and replay-word counts."""
from fractions import Fraction as F
from itertools import product
from decimal import Decimal,localcontext
from collections import Counter
from math import prod,log2
import csv
from verify_rank import rank,rref
from steering import HERE,Bridge,bridges,big,counts,PODS
from prior.endpoints import bracket,S
from verify_words import independent,vector_angle
import collisions


def matrix():
    with (HERE/"data"/"action_pairs.csv").open() as f:
        outcomes=[int(r["guaranteed_strict_win"]) for r in csv.DictReader(f)]
    return [outcomes[i:i+201] for i in range(0,len(outcomes),201)]


def det(X):
    A=[list(map(F,r)) for r in X]
    d=F(1)
    for i in range(len(A)):
        k=next((j for j in range(i,len(A)) if A[j][i]),None)
        if k is None:return 0
        if i!=k:
            A[k],A[i]=A[i],A[k];d*=-1
        d*=A[i][i]
        for j in range(i+1,len(A)):
            w=A[j][i]/A[i][i]
            A[j]=[x-w*y for x,y in zip(A[j],A[i])]
    return int(d)


def ident(n):
    return [[int(i==j) for j in range(n)] for i in range(n)]


def mm(X,Y):
    return [[sum(u*v for u,v in zip(x,y)) for y in zip(*Y)] for x in X]


def cert_matrix(M,free=False):
    idx=[0,1,3,6,7,124,128,129,184,192] if free else [0,1,2,3,5,6,7,122,124,128,129,155,184,192]
    dim=len(idx)-1
    win=[[M[i][j] for j in idx]for i in idx]
    assert det(win)==-1 and len(set(map(tuple,M)))==dim+1
    idx.remove(7)
    loss=[[1-M[i][j] for j in idx]for i in idx]
    assert all(M[30]) and all(M[7])
    assert det(loss)==1 and rank(loss)==dim
    z,p=rref([r+t for r,t in zip(loss,ident(dim))])
    C=[r[dim:] for r in z]
    assert mm(C,loss)==ident(dim) and all(q.denominator==1 for r in C for q in r)
    inv=[[int(q)for q in r]for r in C]
    w=[M.count(M[i]) for i in idx]
    assert sum(w)==(84 if free else 86)
    R=[[F(inv[i][j]**2,w[i]*w[j])for j in range(dim)]for i in range(dim)]
    factor=sum(map(sum,R))
    total=6223 if free else 6261
    assert sum(w[i]*w[j]*loss[i][j] for i in range(dim) for j in range(dim))==total
    return dict(representatives=idx,M=loss,determinant=1,inverse=inv,multiplicities=w,
                full_error_squared_factor=str(factor*total/dim),
                inverse_frobenius2=sum(sum(q*q for q in r) for r in inv))


def last_blocks():
    rows={}
    with (HERE/"prior"/"certificate"/"selected.csv").open() as f:
        for row in csv.DictReader(f):
            i,r,a,b,t,p,q=map(int,row.values())
            rows[i,r]=bracket(0,a,b),bracket(t,p,q,1099998 if t==4 else 2700002),t
    idx=sorted(i for (i,k) in rows if not k and rows[i,k][2]==4)
    assert all(rows[i,1][2]>=52 for i in idx)
    low=bracket(0,295061,789526);high=bracket(0,115681,311158)
    for k in range(2):
        seq=idx[::-1] if k else idx
        prev=low
        for i in seq:
            a,t,u=rows[i,k]
            assert prev[1]<t[0]<t[1]<a[0]<a[1]<high[0]
            prev=a
    intervals=0
    for i in idx:
        for k in (0,1):
            for j in idx:
                win=rows[i,k][0][0]>rows[j,k][1][1]
                assert win==(i>=j if k==0 else i<=j)
                intervals+=1
    # Inactive B0 vertical 4 or B1 vertical 52 forces a failed test.
    assert high[1]<1099998*S//100000 and high[1]<2700002*S//100000
    B=3;L=4
    axis=list(product(range(B),range(L)))
    A1=idx[:L][::-1]
    A0=idx[:L]
    def score(i,j,k,l):
        a,b=i;c,d=j;e,f=k;g,h=l
        p=rows[A0[b],0][0] if a==e and a==c and a==g else low
        q=rows[A1[d],1][0] if a==e and a==c and a==g else low
        return int(p[0]>rows[A0[f],0][1][1] and q[0]>rows[A1[h],1][1][1])
    # Direct basis transformation versus assembling D_B times two shared indices.
    def e(i,z):
        return (i[0],i[1]+z)
    def value(i,j,k,l):
        if k[1]>=L or l[1]>=L:return 0
        return score(i,j,k,l)
    cnt=0
    for i,j,k,l in product(axis,repeat=4):
        y=sum((-1)**(u+v)*value(i,j,e(k,u),e(l,v))for u,v in product(range(2),repeat=2))
        assert y==int(i==k and j==l and k[0]==l[0])
        cnt+=1
    V=[[score(i,j,k,l)for k,l in product(axis,repeat=2)] for i,j in product(axis,repeat=2)]
    assert rank(V)==B*L*L
    return dict(paired_samples=len(idx),thresholds=intervals,four_entries=cnt,rank=B*L*L)


def dimensions():
    z=counts()
    ac=int(z["N"]["decimal"])
    c=collisions.results()
    cc=int(c["joint"]["decimal"])
    for p in PODS[2:]:
        h=list(bridges(p))[-1]
        w=Bridge(h.start,497,h.h,h.w)
        assert w.count==independent(w.n,w.h,w.w)
        assert ac%h.count==cc%h.count==0
        ac=ac//h.count*w.count;cc=cc//h.count*w.count
    def stats(n):
        with localcontext() as q:
            q.prec=32
            return dict(N=big(n),rank=big(13*n),free_rank=big(9*n),
                        free_square=big(3*n),free_triangle=f"{Decimal(n)*Decimal(9)**(Decimal(2)/3):.13e}",
                        square=f"{Decimal(n)*Decimal(13).sqrt():.13e}",
                        triangle=f"{Decimal(n)*Decimal(13)**(Decimal(2)/3):.13e}")
    return {"angular":stats(ac),"collisions":stats(cc)}


def sync(M):
    a,b=vector_angle(57,1)
    assert F(1,2)<a<=b<F(3,2)
    # With signs read from the previous display, the nonmatching marker
    # is reachable and visible even when the previous display equals the anchor.
    assert b+F(1,2)<18 and 18-a<18
    # Public components of a small product. A0,A1 emit only their own parts.
    # B0,B1 compare all four past words independently before they emit the mark.
    codes=list(product(range(2), repeat=4))
    dist=Counter()
    for ix in product(range(16),repeat=4):
        r,s,t,u=[codes[i]for i in ix]
        stream=(r[0],s[1],t[2],u[3])
        unmarked=stream==t and stream==u
        ok0=unmarked and r==stream
        ok1=unmarked and s==stream
        assert (ok0 and ok1)==(len(set(ix))==1)
        if not unmarked:assert not ok0 and not ok1
        if ok0!=ok1:assert all(M[30]) and all(row[30] for row in M)
        dist[int(ok0)+int(ok1)]+=1
    return {str(k):v for k,v in dist.items()}


def cross_terms():
    # Genuine early and late first deviations. The A policy parameter can
    # affect only the corresponding score factors. Verify that the ordinary
    # score tensor yields precisely the claimed blocks by policy contrasts.
    tree=[()]
    for d in range(2):
        tree+=[p+((a,b,o),) for p in tree if len(p)==d for a,b in
               ((0,0),(0,1),(1,0)) for o in (0,1)]
    def plan(index,side,select):
        z={}
        for t,s in enumerate(index):z[index[:t]]=s[side]
        z[index]=select
        return z
    def raw(p,q):
        hits=[]
        for D in tree:
            if p.get(D,0)*q.get(D,0)==0:continue
            if all((p.get(D[:t],0),q.get(D[:t],0))==u[:2] for t,u in enumerate(D)):
                hits.append(D)
        return Counter(hits)
    tests=0
    for i,j in product(tree,repeat=2):
        z=Counter()
        for a,b in product(range(2),repeat=2):
            u=raw(plan(i,0,a),plan(j,1,b))
            if a==b:z.update(u)
            else:z.subtract(u)
        assert z==Counter([i] if i==j else [])
        tests+=1
    return dict(records=len(tree),mixed_contrasts=tests)


def run():
    M=matrix()
    from projection import read
    free=read()
    assert sync(M)==sync(free)
    return dict(two_command_loss=cert_matrix(M),optimized=cert_matrix(free,True),marker_checks=sync(M),prefix=dimensions(),
                older_thresholds=last_blocks(),global_contrasts=cross_terms())


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    a=run()
    print({k:v for k,v in a.items()if k not in ["prefix","two_command_loss"]})
    v=a["two_command_loss"]
    print(v["multiplicities"],v["full_error_squared_factor"],v["inverse_frobenius2"])
    for k,v in a["prefix"].items():print(k,v["N"]["approx"],v["rank"]["approx"],v["square"],v["triangle"])
