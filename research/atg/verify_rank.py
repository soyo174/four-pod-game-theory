"""Independent normal-form comparisons to the rank recursion."""
from response_rank import F, Summary, reduce_block, solve, repeated
from itertools import product
import random


def rref(X):
    A=[[F(q) for q in r] for r in X]
    piv=[]
    for j in range(len(A[0])):
        r=len(piv)
        i=next((k for k in range(r,len(A)) if A[k][j]),None)
        if i is None:continue
        piv.append(j)
        A[i],A[r]=A[r],A[i]
        a=A[r][j];A[r]=[z/a for z in A[r]]
        for k in range(len(A)):
            if k==r or not A[k][j]:continue
            a=A[k][j];A[k]=[x-a*y for x,y in zip(A[k],A[r])]
    return A,piv


def rank(M):
    return len(rref(M)[1])


def certify(M):
    # Four augmented ranks, independent of which mixed pivots the recursion used.
    m,n=len(M),len(M[0])
    a=rank(M)
    row=rank(M+[[1]*n])
    col=rank([r+[1] for r in M])
    mixed=rank([[M[i][j]-M[0][j]-M[i][0]+M[0][0] for j in range(n)] for i in range(m)])
    L=col-1-mixed
    R=row-1-mixed
    assert L in (0,1) and R in (0,1)
    c=0
    if not (L or R):
        # Find a signed unit-mass mixture of rows with payoff constant across columns.
        A=[[M[i][j] for i in range(m)]+[-1,0] for j in range(n)]+[[1]*m+[0,1]]
        B,piv=rref(A)
        assert m+1 not in piv
        if m in piv:c=B[piv.index(m)][-1]
    z=Summary(mixed,bool(L),bool(R),F(c))
    assert z.rank==a
    return z


def expand(tree,cap=650):
    """Enumerate reduced pure policies independently for the two component players."""
    m,n=len(tree),len(tree[0])
    block={(i,j):[expand(t,cap) for t in c] for i,r in enumerate(tree)
           for j,(_,c) in enumerate(r)}
    def plans(left):
        p=[]
        for a in range(m if left else n):
            choices={(i,j,k):range(len(t) if left else len(t[0]))
                     for (i,j),children in block.items() if (i if left else j)==a
                     for k,t in enumerate(children)}
            for z in product(*choices.values()):
                p.append((a,dict(zip(choices,z))))
                if len(p)>cap:raise OverflowError
        return p
    l=plans(True);r=plans(False)
    if len(l)*len(r)>cap:raise OverflowError
    return [[tree[i][j][0]+sum(t[u[i,j,k]][v[i,j,k]] for k,t in enumerate(block[i,j]))
             for j,v in r] for i,u in l]


def generate(rng,d,deep=False):
    m,n=(rng.choice([1,2,2]),rng.choice([1,2,2]))
    a,b=rng.randrange(m),rng.randrange(n)
    tree=[]
    for i in range(m):
        row=[]
        for j in range(n):
            amt=0 if d==1 else int((i,j)==(a,b)) if deep else rng.choice([0,0,0,1,1,1,2])
            c=[generate(rng,d-1,deep) for _ in range(amt)]
            value=rng.choice([0,0,1,2,-2,-1,F(1,2)])
            row.append((value,c))
        tree.append(row)
    return tree


def run():
    rng=random.Random(4509)
    tests=0; flags=[0]*4
    for x in product((-1,0,1),repeat=6):
        M=[list(x[:3]),list(x[3:])]
        s=certify(M)
        assert s==reduce_block(M)
        flags[2*s.left+s.right]+=1
        tests+=1
    checked=0;entries=0;depths={}
    for d,n,deep in [(2,140,False),(3,100,False),(4,90,True),(8,80,True)]:
        z=0
        while z<n:
            t=generate(rng,d,deep)
            try:M=expand(t)
            except OverflowError:continue
            assert certify(M)==solve(t)
            entries+=len(M)*len(M[0])
            checked+=1;z+=1
        depths[d]=z
    constant=[[ (0,[[[(1,[])]],[[(1,[])]]]) ]]
    a=[[(0,[])],[(1,[])]]
    b=[[(0,[]),(1,[])]]
    same=[[(0,[a,a])]]
    crossed=[[(0,[a,b])]]
    assert [solve(t).rank for t in [constant,same,crossed]]==[1,1,2]
    leaves=[[(int(i==j),[])for j in range(2)] for i in range(2)]
    tree=[[(0,[leaves,leaves]) for j in range(2)]for i in range(2)]
    M=expand(tree,2048)
    assert len(M)==len(M[0])==32 and certify(M).rank==repeated(2).rank==9
    result=repeated(500)
    assert result==Summary(8**499,False,False,F(1,2)) and result.rank==8**499+1
    return dict(rectangular_matrices=tests,flags=flags,trees=checked,by_depth=depths,
                pure_entries=entries,two_turn_expansion=[32,32,9],depth_500_rank=str(result.rank))


if __name__=="__main__":
    if not __debug__:raise SystemExit("Assertions required")
    r=run()
    print({k:v for k,v in r.items()if k!="depth_500_rank"})
