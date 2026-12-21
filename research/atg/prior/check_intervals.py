"""Independent small cases for §06. NumPy is needed only by this test file."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product,combinations
from math import comb,prod
import random
from pathlib import Path
import numpy as np
import json
from interval_tools import maximum_basis,overlap_dimension,response,sparsify,packet_optimum

def matrix(r,I):
    return np.array([[int(x is not None and x[0]<=i<=x[1]) for x in I] for i in range(1,r+1)]
                    +[[1]*len(I)],dtype=int)

def rank(M):
    if not M.size:return 0
    return int(np.linalg.matrix_rank(M))

def rank_tests():
    rng=random.Random(80050)
    result=dict(subsets=0,random_trials=0,weighted_bases=0)
    for r in range(1,5):
        labels=[None]+[(i,j) for i in range(1,r+1) for j in range(i,r+1)]
        for mask in range(1<<len(labels)):
            L=[I for j,I in enumerate(labels) if mask>>j&1]
            A=matrix(r,L)
            chosen=maximum_basis(r,L)
            assert rank(A)==len(chosen)==rank(A[:,chosen])
            result['subsets']+=1
    for _ in range(400):
        r=rng.randint(1,6)
        labels=[None]+[(i,j) for i in range(1,r+1) for j in range(i,r+1)]
        L=[rng.choice(labels) for _ in range(rng.randint(2,14))]
        c=[rng.randint(1,20) for x in L]
        C=[Q(a,sum(c)) for a in c]
        t=[a/2 for a in C]
        sparse=sparsify(r,L,C,t)
        A=matrix(r,L)
        assert (A@np.array(t,dtype=object)).tolist()==(A@np.array(sparse,dtype=object)).tolist()
        inner=[i for i,x in enumerate(sparse) if 0<x<C[i]]
        assert rank(A[:,inner])==len(inner)
        assert all((v*2*sum(c)).denominator<=max(1,r-1) for v in sparse)
        mask=[i for i in range(len(L)) if rng.randint(0,1)]
        assert overlap_dimension(r,L,mask)==rank(A[:,mask])+rank(np.delete(A,mask,axis=1))-rank(A)
        result['random_trials']+=1
        if len(L)<=8:
            w=[rng.randint(-9,9) for _ in L]
            B=maximum_basis(r,L,w)
            assert sum(w[j] for j in B)==max(sum(w[j] for j in S) for S in combinations(range(len(L)),len(B)) if rank(A[:,S])==len(B))
            result['weighted_bases']+=1
    for r in range(3,24):
        D=2*(r-1)
        L=[(i,i) for i in range(1,r+1)]+[(1,r)]
        t=[Q(1,D*(r-1))]*r+[Q(1,2)-Q(r,D*(r-1))]
        z=response(r,L,t)
        assert z==(Q(r-2,D),)*r+(Q(1,2),) and all((D*x).denominator==r-1 for x in t)
        assert rank(matrix(r,L))==r+1
    result['sharp_denominator_examples']=21
    return result

def packets():
    L=[(i,j) for i in range(1,4) for j in range(i,4)]
    cases=seen=0
    for c in product(range(4),repeat=6):
        n=sum(c)
        if not n or n%2:continue
        target,t=packet_optimum(3,L,c)
        assert sum(t)==n//2 and all(0<=x<=y for x,y in zip(t,c))
        best=0
        for a in product(*(range(h+1) for h in c)):
            if sum(a)!=n//2:continue
            x,y,z,u,v,w=a
            best=max(best,min(x+y+z,y+z+u+v,z+v+w))
            seen+=1
        assert best==target
        caps=[sum(c[k] for k,(s,t) in enumerate(L) if s<=j<=t) for j in range(1,4)]
        continuous=min(map(Q,caps))
        for l in range(1,4):
            for chain in combinations(range(1,4),l):
                cost=sum(c[k] for j,m in zip(chain,chain[1:]) for k,(s,t) in enumerate(L) if s<=j<m<=t)
                continuous=min(continuous,Q(n//2+cost,l))
        assert target==continuous.numerator//continuous.denominator
        cases+=1
    L=[(1,1),(1,2),(2,2),(2,3),(3,3)]
    vals=[]
    for k in (1,3):
        c=[23*k,12*k,24*k,8*k,33*k]
        x,t=packet_optimum(3,L,c)
        vals.append([100*k,x,t])
    assert vals[0][1]==23 and vals[1][1]==70
    return dict(systems=cases,allocations=seen,example=vals)

def exterior():
    # The 5 columns from §23, reordered at each of two positions only at flattening.
    L=[(1,1),(1,2),(2,2),(2,3),(3,3)]
    X=matrix(3,L)
    assert overlap_dimension(3,L,[1,3])==1
    bases=[]
    for B in combinations(range(5),4):
        sign=round(np.linalg.det(X[:,B]))
        if sign:bases.append((B,sign))
    assert len(bases)==4 and all(2 in B for B,_ in bases)
    result=[]
    for n in range(1,7):
        matrices=defaultdict(dict)
        for seq in product(bases,repeat=n):
            columns=[(i,j) for j,(B,_) in enumerate(seq) for i in B]
            # From grouped-by-color order to the (column,color) convention.
            inv=sum(a>b for t,a in enumerate(columns) for b in columns[t+1:])
            sign=prod(x[1] for x in seq)*(-1)**inv
            masks=tuple(sum(1<<j for u,j in columns if u==i) for i in range(5))
            sector=tuple(m.bit_count() for m in masks)
            matrices[sector][masks[0::2],masks[1::2]]=sign
        top=0
        for sector,entries in matrices.items():
            rows={x:k for k,x in enumerate(sorted(set(i for i,j in entries)))}
            cols={x:k for k,x in enumerate(sorted(set(j for i,j in entries)))}
            M=np.zeros((len(rows),len(cols)),int)
            for (x,y),v in entries.items():M[rows[x],cols[y]]=v
            z=rank(M);top=max(top,z)
            assert z==comb(n,2*n-sector[0]-sector[4])
        assert top==comb(n,n//2)
        result.append(dict(copies=n,sectors=len(matrices),top_rank=top))
    return result

def main():
    if not __debug__:raise SystemExit('Assertions must be enabled.')
    result=dict(forest=rank_tests(),packets=packets(),exterior=exterior())
    s=json.dumps(result,indent=2)
    tmp=Path(__file__).resolve().parent/'tmp';tmp.mkdir(exist_ok=True)
    (tmp/'intervals.json').write_text(s+'\n',encoding='utf8')
    print(s)
if __name__=='__main__':main()
