"""Finite checks accompanying the mathematical proofs. Needs NumPy."""
from collections import defaultdict
from itertools import product, combinations, permutations
from pathlib import Path
from math import isqrt, pi, factorial
from fractions import Fraction as Q
import csv, json, numpy as np
from endpoints import S, bracket
from probe_tools import check as check_schedule
BASE=Path(__file__).resolve().parent
TMP=BASE/'tmp'
CERT=BASE/'certificate'
rng=np.random.default_rng(20261221)

def diff(X):
    a=X.copy()
    a[:,:-1,:]-=X[:,1:,:]
    b=a.copy()
    b[:,:,1:]-=a[:,:,:-1]
    return b

def restore(Y):
    return Y[:,::-1,:].cumsum(axis=1)[:,::-1,:].cumsum(axis=2)

def target(n):
    i,j,k=np.ogrid[:n,:n,:n]
    T=((j<=i)&(i<=k)).astype('int64')
    U=(i<=k).astype('int64')-(i<j).astype('int64')
    D=((i==j)&(i==k)).astype('int64')
    return T,U,D
def ranks(Y):
    return [int(np.linalg.matrix_rank(np.moveaxis(Y,i,0).reshape(Y.shape[i],-1))) for i in range(Y.ndim)]

def interval_checks():
    cnt=0;empty=0;cp=0;pure=0
    for n in range(2,11):
        T,U,D=target(n)
        assert np.array_equal(diff(T),D) and np.array_equal(restore(D),T)
        assert ranks(T)==ranks(U)==[n]*3
        assert np.array_equal(np.maximum(U,0),T)
        assert np.array_equal(diff(T+2*rng.integers(-1000,1000,T.shape))%2,D)
        i,j,k=np.ogrid[:n,:n,:n]
        assert np.array_equal(U*(j<=k+1),T)
        for t in range(1,n+1):
            keep=D.copy();keep[t:]=0
            X=restore(keep)
            assert np.sum((diff(X)-D)**2)==n-t
            assert int((diff(X)*D).sum())==t
        # Promise cases with a sparse selection of the second empty diagonal.
        for s in range(1<<(n-2)):
            A=[0]+[r+1 for r in range(n-2) if s>>r&1]+[n-1]
            valid=np.broadcast_to(j<=k+1,T.shape).copy()
            upper=U.copy()
            for v in A[1:-1]:
                valid[:,v+1,v-1]=True
                upper[v,v+1,v-1]+=1
            X=np.where(valid,T,rng.integers(-300,301,T.shape))
            assert np.array_equal(upper[valid],T[valid])
            Z=diff(X)[np.ix_(A,A,A)]
            m=len(A);_,jj,kk=np.ogrid[:m,:m,:m]
            assert np.array_equal(Z*(jj<=kk),target(m)[2])
            empty+=1
        # Every composition of n is an anchor partition.
        for s in range(1<<(n-1)):
            starts=np.array([0]+[a+1 for a in range(n-1) if s>>a&1])
            B=np.searchsorted(starts,np.arange(n),side='right')-1
            Z=diff(T[:,starts,:])
            assert np.array_equal(Z,(i==k)&(np.arange(len(starts))[None,:,None]==B[:,None,None]))
            # Low-cost completion correct across blocks and on every nonempty interval.
            mask=B[None,:,None]<=B[None,None,:]
            X=U*mask
            assert np.array_equal(X[:,starts,:],T[:,starts,:])
            assert np.array_equal(X*((j<=k)|(B[None,:,None]!=B[None,None,:])),T)
            cnt+=1
        # Valid half-mass plans with two extra endpoint records.
        # t_i is measured in units 1/(n+2); only the n interior records contribute.
        if n%2==0:
            for v in range(n):
                spare=[t for t in range(n+1) if t!=v][:n//2]
                a=np.zeros(n+2,dtype=int);a[spare]=1
                b=a.copy();a[v]=1;b[-1]=1
                assert a.sum()==b.sum()==(n+2)//2
                assert np.array_equal(np.einsum('i,ijk->jk',(a-b)[:n],T),T[v])
                pure+=1
        for r in range(1,n+1):
            rep=np.arange(n)*r//n
            centers=[np.nonzero(rep==t)[0][0] for t in range(r)]
            Y=T[np.asarray(centers)[rep]]
            d=np.abs(np.arange(n)-np.asarray(centers)[rep])
            assert np.sum((T-Y)**2)==np.sum((n+1)*d-d*d)
            assert np.sum((T-Y)**2)/np.sum(T*T)<=6*((n+r-1)//r)/n
            cp+=1
        F=T.reshape(n,-1)
        lambdas=(n+1)/(4*np.sin(pi*np.arange(1,n+1)/(2*(n+1)))**2)
        assert np.allclose(np.linalg.eigvalsh(F@F.T)[::-1],lambdas)
    return dict(anchor_partitions=cnt,empty_promises=empty,coarsenings=cp,pure_swaps=pure)

def policy_probes():
    """Two admissible balanced probes per singleton. No spectral API is assumed."""
    gen=np.random.default_rng(1729)
    binary=0; accepted=0; rejected=0; quant=0
    for n in range(2,18):
        T,U,D=target(n)
        i,j,k=np.ogrid[:n,:n,:n]
        completion=U+(j>=k+2).astype('int64')
        assert np.array_equal(completion*(j<=k+1),T)
        assert np.array_equal(completion*completion,completion)
        assert np.linalg.matrix_rank((j>=k+2)[0].astype('int64'))==n-2
        assert np.array_equal(np.minimum(T.diagonal(axis1=1,axis2=2)[:,:,None],
                                        T.diagonal(axis1=1,axis2=2)[:,None,:])*(j>k),np.zeros_like(T))
        binary+=1
        if n%2:continue
        ids=np.arange(n)
        minus=(ids[:,None]+ids[None,:])%2
        plus=minus.copy()
        plus[ids,(ids+1)%n]=0
        plus[ids,ids]=1
        assert np.all(plus.sum(0)==n//2) and np.all(minus.sum(0)==n//2)
        assert np.all(plus.sum(1)==n//2) and np.all(minus.sum(1)==n//2)
        if n<=4:
            # One deterministic pair or a null state for each hidden record.
            labels=list(product(range(n),repeat=2))+[(-1,n)]
            probes=np.array([[int(v<=j<=u) for j in ids] for u,v in labels])
            models=np.asarray(list(product(range(n*n+1),repeat=n)),dtype=int)
            diagonals=probes[models]
            neg=(diagonals*minus.T).sum(axis=1)
            pos=(diagonals*plus.T).sum(axis=1)
            good=np.all((neg==0)&(pos==1),axis=1)
            assert good.sum()==1 and np.array_equal(models[good][0],ids*(n+1))
            accepted+=int(good.sum()); rejected+=int((~good).sum())
        def f(t):return t*t/((1-t)**2+t*t)
        for _ in range(160):
            Y=gen.integers(0,200,(n,n,n),dtype=np.int64)
            Y[ids,ids,ids]=0
            loss=gen.integers(0,200,n)
            weights=Y.sum((1,2))+loss
            spill=restore(Y)[:,ids,ids]
            mx=max(int(weights.max()),int((spill*minus.T).sum(axis=0).max()),
                   int((spill*plus.T).sum(axis=0).max()))
            mass=int(gen.integers(8,26))*mx+1
            Y[ids,ids,ids]=mass-weights
            X=restore(Y)
            assert np.array_equal(diff(X),Y)
            tests=X[:,ids,ids]
            err=max(int((tests*minus.T).sum(axis=0).max()),
                    int(abs((tests*plus.T).sum(axis=0)-mass).max()))
            assert err*8<=mass
            neighbours=(tests*(abs(ids[:,None]-ids[None,:])==1)).sum(axis=1)
            assert neighbours.sum()<=n*err and neighbours.max()<=2*err
            assert np.all(weights<=err*2+neighbours)
            eta=err/mass
            rowwise=((mass-weights)**2/(Y*Y).sum((1,2))).sum()
            assert rowwise+1e-11>=n*(1-(f(2*eta)+f(4*eta))/2)
            quant+=1
        # All positive probes have exactly the right sum for a constant model.
        wrong=np.full_like(T,2)
        assert np.all((wrong[:,ids,ids]*plus.T).sum(axis=0)==n)
        assert np.all((wrong[:,ids,ids]*minus.T).sum(axis=0)==n)
    return dict(binary_completions=binary,deterministic_models=accepted+rejected,
                exact_models=accepted,quantitative_trials=quant)

def permute_support():
    # Integer finite checks on every nonempty support of the product grid [3]^2.
    pts=list(product(range(3),repeat=2))
    tested=0;allocations=0
    for mask in range(1,1<<9):
        chosen=[x for k,x in enumerate(pts) if mask>>k&1]
        m=len(chosen)
        W={tuple(i for i,(p,q) in enumerate(chosen) if p>=j and q>=k) for j,k in pts}
        W.discard(())
        maximal=[i for i,x in enumerate(chosen) if not any(y!=x and
                 y[0]>=x[0] and y[1]>=x[1] for y in chosen)]
        assert all((i,) in W for i in maximal)
        assert all(set(w).intersection(maximal) for w in W)
        # Capacities 2 at each point. Total to allocate is m.
        feasible=[z for z in product(range(3),repeat=m) if sum(z)==m]
        best=max(min(sum(z[i] for i in w) for w in W) for z in feasible)
        assert best==min(2,m//len(maximal))
        allocations+=len(feasible);tested+=1
    cases=0
    for p in permutations(range(3)):
        weights=np.array([99,2,99])
        X=np.zeros((3,3,3,3),dtype=int)
        for i,y in enumerate(p):X[i,y,:i+1,:y+1]=weights[i]
        Z=X.copy()
        Z[:,:,:-1,:]-=X[:,:,1:,:]
        Y=Z.copy();Y[:,:,:,:-1]-=Z[:,:,:,1:]
        Y=Y[:,list(p),:,:][:,:,:,list(p)]
        assert Y.sum()==sum(Y[i,i,i,i] for i in range(3))==200
        assert ranks(Y)==[3]*4
        cases+=1
    return dict(supports=tested,integer_allocations=allocations,permutations=cases)

def sample_pairs():
    d=defaultdict(dict)
    with (CERT/'selected.csv').open() as f:
        r=csv.reader(f);next(r)
        for row in r:
            i,j,a,b,t,p,q=map(int,row)
            d[i][j]=((a,b),(t,p,q))
    return d

def local_ab(a,b):
    # Return the two terminal squared distances with the common 6776^2 removed.
    p,q=a
    f,u,v=b
    al,ah=bracket(0,p,q)
    # Horizontal b = 27.00002 - threshold, also for forces 3 or 4.
    fl,fh=bracket(f,u,v,2700002)
    K=2700002*S//100000
    L,H=al+K-fh,ah+K-fl
    def rounded(offset,sign):
        def R(X):return (2*S*offset+X+2*sign*(S//100000)+S)//(2*S)
        y=R(L);assert y==R(H);return y
    # The displayed samples have no vertical half-ties.
    d=u*u+v*v;num=f*f*v*v
    z=isqrt(num//d)
    assert 4*num!=d*(2*z+1)**2
    z+=4*num>d*(2*z+1)**2
    return rounded(-622,-1)**2,rounded(418,1)**2+135620+13572*z+z*z

def empirical_grid():
    pairs=sample_pairs()
    keys=[3,60000002,128424320]
    rows=[pairs[i][0] for i in keys]
    cols=[pairs[i][1] for i in keys[::-1]]
    assert all(r[1][0]==4 for r in rows) and all(c[1][0]>4 for c in cols)
    w=[]
    for j,k in product(range(3),repeat=2):
        for x,y in product(range(3),repeat=2):
            A,B=local_ab(rows[x][0],rows[j][1])
            C,D=local_ab(cols[y][0],cols[k][1])
            gap=min(B,D)-min(A,C)
            assert gap=={(1,1):36,(0,1):-811,(1,0):-1181,(0,0):-2028}[x>=j,y>=k]
            w.append((j,k,x,y,gap))
    output=[]
    # For 200 total units all dual bounds are attained by integral allocations.
    for p in [(0,1,2),(2,1,0)]:
        cuts={tuple(i for a,b,i,t,g in w if a==j and b==k and t==p[i] and g>0)
              for j,k in product(range(3),repeat=2)}
        cuts.discard(())
        scores=[(min(sum(t[i] for i in row) for row in cuts),t) for t in
                product(range(100),range(3),range(100)) if sum(t)==100]
        val,z=max(scores)
        payoff=Q(1,2)+Q(val,200)
        output.append(dict(order=p,optimal=str(payoff),one_allocation_200=z))
    assert [q['optimal'] for q in output]==['199/200','51/100']
    return dict(score_checks=len(w),examples=output)

def physical_mix():
    d=sample_pairs();order=sorted(d)
    low,high=(295061,789526),(115681,311158)
    small,large=(3,0,1),(178,207767,900688)
    A0=[low]+[d[k][0][0] for k in order]+[high]
    A1=[high]+[d[k][1][0] for k in order]+[low]
    B0=[small]+[d[k][0][1] for k in order]+[large,(150,27,100),(52,0,1)]
    B1=[large]+[d[k][1][1] for k in order]+[small,(150,27,100)]
    n=len(A0)
    a,b=[np.array([[local_ab(x,y) for y in B] for x in A],dtype='int32')
          for A,B in [(A0,B0),(A1,B1)]]
    Am=np.minimum(a[:,:,0,None],b[:,None,:,0])
    Bm=np.minimum(a[:,:,1,None],b[:,None,:,1])
    assert np.all(Am!=Bm)
    W=(Am<Bm).astype(np.int16)
    assert np.array_equal(W[:,np.arange(n),np.arange(n)],np.eye(n))
    Y=W.copy()
    Y[:,n-1,:]-=Y[:,n,:]
    Y[:,:,0]-=Y[:,:,n]
    c=np.array([a[0]!=4 for a in B0[1:n-1]])
    Y[:,1:n-1,:]-=Y[:,n+1:n+2,:]*c[None,:,None]
    X=Y[:,:n,:n]
    T=target(n)[0]
    T[:,0,:]=0;T[:,-1,:]=0;T[:,:,0]=0;T[:,:,-1]=0
    T[0,0,0]=T[-1,-1,-1]=1
    T[:,1:-1,1:-1]*=(c[:,None]==c[None,:])[None,:,:]
    assert np.array_equal(X,T)
    assert np.all(X[:,np.tril_indices(n,-1)[0],np.tril_indices(n,-1)[1]]==0)
    return dict(histories=n,payoff_entries=int(W.size),residual_mismatches=0)

def quantitative():
    # Test the promised-domain escape and the unequal-block type calculation.
    promises=types=0
    for n in range(3,14):
        i,j,k=np.ogrid[:n,:n,:n]
        T,U,_=target(n)
        for eta in [.5,.125,.03125]:
            X=U+(j==i+1)*np.power(eta,k-i+1)
            assert np.max(np.abs((T-X)*(j<=k+2)))<=eta
            assert np.max(np.abs((T-X)*(j==k+2)))==0
            promises+=1
    for b in [(1,2,3),(1,1,7),(2,5),(1,2,3,4)]:
        for n in range(1,7):
            total=0
            for t in product(range(n+1),repeat=len(b)):
                if sum(t)!=n:continue
                A=factorial(n);dim=1
                for length,degree in zip(b,t):
                    A//=factorial(degree);dim*=length**degree
                total+=A*dim**(2/3);types+=1
            assert np.isclose(total,sum(v**(2/3) for v in b)**n)
    # Exhaust all 2-by-2 nonnegative integer joint distributions with nonempty margins.
    distributions=0
    for den in range(2,25):
        for u,v in product(range(1,den),repeat=2):
            L,U=max(u+v-den,0),min(u,v)
            for x in range(L,U+1):
                a=np.array([[den-u-v+x,v-x],[u-x,x]])
                points=list(zip(*np.where(a>0)))
                M=[(i,j) for i,j in points if not any((k>=i and l>=j and (i,j)!=(k,l)) for k,l in points)]
                value=min([Q(1,2*len(M))]+[Q(int(a[z]),den) for z in M])
                assert 0<value<=min(Q(1,2),Q(U,den))
                if x:assert value==min(Q(1,2),Q(x,den))
                distributions+=1
    return dict(unbounded_completion_cases=promises,type_blocks=types,couplings=distributions)

def main():
    if not __debug__:raise SystemExit('Assertions must be enabled.')
    result=dict(interval=interval_checks(),grid=permute_support(),
                three=empirical_grid(),mixed=physical_mix(),additional=quantitative(),
                probes=policy_probes(),schedule=check_schedule())
    TMP.mkdir(exist_ok=True)
    s=json.dumps(result,indent=2)
    (TMP/'theory.json').write_text(s+'\n',encoding='utf8')
    print(s)
if __name__=='__main__':main()
