"""Exact finite-game checks. A commits to one of two invisible types.
B sees the actual signal and its own actions. No LP library or rounding.
"""
from fractions import Fraction as F
from itertools import product,combinations
import random


def ev(r,p):
    return r[0]+p*(r[1]-r[0])


def knots(lines,lo=F(0),hi=F(1)):
    pts={lo,hi}
    for (a,b),(c,d) in combinations(set(lines),2):
        w=b-a-d+c
        if w:
            p=F(c-a,w)
            if lo<p<hi:pts.add(p)
    return sorted(pts)


def upper(lines,lo=F(0),hi=F(1)):
    z=[(min(ev(a,t) for a in lines),t) for t in knots(lines,lo,hi)]
    v=max(x for x,t in z)
    face=[t for x,t in z if x==v]
    return v,min(face),max(face)


def lower(lines):
    # Vertices of the epigraph minimisation over B. With two A types these
    # are pure B columns or pairs crossing on the diagonal.
    for i,(a,b) in enumerate(lines):
        yield max(a,b),{i:F(1)}
        if a<=b:continue
        for j,(c,d) in enumerate(lines):
            if c<d:
                p=F(d-c,a-b+d-c)
                assert 0<p<1 and p*a+(1-p)*c==p*b+(1-p)*d
                yield p*a+(1-p)*c,{i:p,j:1-p}


def expansion(node):
    # Each plan contains one own sequence for each signal that follows it.
    cols=[]
    for a,(r,subtrees) in node.items():
        for descendants in product(*(expansion(c) for c in subtrees)):
            v=tuple(r[i]+sum(z[0][i] for z in descendants) for i in range(2))
            chosen=frozenset([a]).union(*(z[1] for z in descendants))
            cols.append((v,chosen))
    return cols


def evaluate(tree,p):
    gaps={}
    def walk(node):
        u={i:ev(r,p)+sum(walk(c) for c in subs) for i,(r,subs) in node.items()}
        w=min(u.values())
        for seq,t in u.items():gaps[seq]=t-w
        return w
    return walk(tree),gaps


def check(tree):
    cols=expansion(tree)
    rows=[x for x,t in cols]
    val,left,right=upper(rows)
    vertices=list(lower(rows))
    assert min(a for a,y in vertices)==val
    S=set().union(*(cols[i][1] for a,y in vertices if a==val for i in y))
    S.add(())
    mid=(left+right)/2
    all_edges=set().union(*(t for _,t in cols))
    first={q for q in all_edges if q not in S and q[:-1] in S}
    counts=[len(t & first) for x,t in cols]
    boundary=False
    for p in {left,right,mid,F(1,7),F(5,7)}:
        best,gap=evaluate(tree,p)
        assert best==min(ev(r,p) for r in rows)
        for x,t in cols:
            assert ev(x,p)==best+sum(gap[q] for q in t)
        if left<=p<=right:
            assert all(gap[e]==0 for e in S if e)
            for e in first:
                isolated=[ev(x,p)-val for x,t in cols if t & first=={e}]
                assert isolated and min(isolated)==gap[e]
                if p==mid:assert gap[e]>0
                elif gap[e]==0:boundary=True
    if first:
        # Primal over the exact optimal interval, then independently price
        # all vertices of the B epigraph with q>0.
        lines=[(a-val,b-val) for (a,b),u in cols if len(u&first)==1]
        gam,p,_=upper(lines,left,right)
        res=[]
        for a,y in vertices:
            v=sum(w*counts[i] for i,w in y.items())
            if v:res.append((a-val)/v)
        assert gam==min(res)>0
        assert min(evaluate(tree,p)[1][e] for e in first)==gam
    else:gam=None
    return len(cols),len(first),max(counts),boundary,gam,left,right


def random_game(rng,shape):
    def make(prefix,d,w):
        n,obs=shape[d]
        actions={}
        for i in range(n):
            edge=prefix+((d,i),)
            if not obs:
                v=tuple(a*rng.randrange(3)/2 for a in w)
                actions[edge]=(v,[])
            else:
                assert obs in (1,2)
                u=tuple(a*rng.randrange(1,4)/4 for a in w) if obs==2 else w
                tr=[]
                for j,z in enumerate([u,tuple(a-b for a,b in zip(w,u))][:obs]):
                    c=make(edge,d+1,z)
                    # Carry a unique signal id into every subsequent sequence.
                    def rename(node):
                        return {k[:d+1]+((j,k[d+1]),)+k[d+2:]:(r,[rename(t) for t in ts])
                                for k,(r,ts) in node.items()}
                    tr.append(rename(c))
                actions[edge]=((F(0),F(0)),tr)
        return actions
    return make((),0,(F(1),F(1)))


def run():
    rng=random.Random(707)
    checked=primary=sizes=boundary=deep=qmax=0
    def visit(tree):
        nonlocal checked,primary,sizes,boundary,deep,qmax
        k,n,q,b,g,_,_=check(tree)
        checked+=1;primary+=int(n>0);sizes+=k
        boundary+=int(b)
        deep+=int(q>=2)
        qmax=max(qmax,q)
    for z in product((F(0),F(1,2),F(1)),repeat=6):
        visit({(j,):((z[j],z[j+3]),[]) for j in range(3)})
    stage1=checked
    for shape,N in (([(2,2),(2,0)],180), ([(2,1),(2,2),(2,0)],110),
                    ([(2,2),(2,1),(2,0)],40), ([(2,1)]*4+[(2,0)],40)):
        for _ in range(N):visit(random_game(rng,shape))
    h=F(1,2)
    # A hidden choice reveals exactly one of two public observations.
    # B's nonoptimal actions at either observation each cost 1/2 on arrival.
    ex={(0,):((F(0),F(0)),[
        {(0,(0,0)):((F(0),F(0)),[]),(0,(0,1)):((h,F(0)),[])},
        {(0,(1,0)):((F(0),F(0)),[]),(0,(1,1)):((F(0),h),[])}])}
    assert check(ex)==(4,2,2,True,F(1,4),F(0),F(1))
    assert stage1==729 and qmax>1 and deep>0 and boundary>0
    return dict(matrices=stage1,trees=checked-stage1,pure_columns=sizes,nonempty_E=primary,
                optima_missing_strictness=boundary,simultaneous_counterfactual_errors=deep,
                max_q=qmax,example_gamma="1/4")


if __name__=="__main__":
    if not __debug__:raise SystemExit("Do not disable assertions")
    print(run())
