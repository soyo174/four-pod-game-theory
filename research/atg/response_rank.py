"""Exact root response rank with A fixed and B split by output component.
No pure-plan expansion. The inputs include unnormalised counterfactual weights.
"""
from fractions import Fraction as F
from dataclasses import dataclass


@dataclass(frozen=True)
class Summary:
    mixed: int
    left: bool
    right: bool
    constant: F

    @property
    def rank(self):
        return self.mixed+int(self.left)+int(self.right)+int(bool(self.constant))


def reduce_block(K, m=None, n=None):
    """Separate the two constant functions, then eliminate only mixed pivots.
    The first m/n coordinates are the command indicators, the rest are independent
    nonconstant features. Use exact arithmetic.
    """
    if not K or not K[0]:
        raise ValueError("empty action menu")
    m=m or len(K)
    n=n or len(K[0])
    t=[[F(v) for v in r] for r in K]
    if any(len(r)!=len(t[0]) for r in t):
        raise ValueError("non-rectangular matrix")
    for i in range(1,m):
        t[i]=[a-b for a,b in zip(t[i],t[0])]
    for r in t:
        for j in range(1,n):
            r[j]-=r[0]
    rank=0
    while True:
        ij=next(((i,j) for i in range(1,len(t)) for j in range(1,len(t[0])) if t[i][j]),None)
        if ij is None:break
        i,j=ij
        pivot=t[i][j]
        row=t[i]
        t=[[x-r[j]*row[c]/pivot for c,x in enumerate(r) if c!=j] for z,r in enumerate(t) if z!=i]
        rank+=1
    left=any(r[0] for r in t[1:])
    right=any(t[0][1:])
    return Summary(rank,left,right,F(0) if left or right else t[0][0])


def combine(node):
    """Input node[j][k] = (immediate value, [summary of each distinct child]).
    Weight each outcome only once, including its prior A reach probability.
    """
    m,n=len(node),len(node[0])
    G=[[F(0)]*n for _ in range(m)]
    flags_left=set()
    flags_right=set()
    mixed=0
    for i,row in enumerate(node):
        if len(row)!=n:raise ValueError("non-rectangular node")
        for j,(a,children) in enumerate(row):
            G[i][j]=F(a)
            for z in children:
                G[i][j]+=z.constant
                mixed+=z.mixed
                if z.left:flags_left.add(j)
                if z.right:flags_right.add(i)
    for i in sorted(flags_right):
        for k,row in enumerate(G):
            row.append(F(k==i))
    for j in sorted(flags_left):
        G.append([F(k==j) for k in range(len(G[0]))])
    core=reduce_block(G,m,n)
    return Summary(mixed+core.mixed,core.left,core.right,core.constant)


def solve(tree):
    """tree[j][k]=(terminal contribution, [raw child trees]) for each response node."""
    return combine([[(a,[solve(c) for c in cs]) for a,cs in row] for row in tree])


def scaled(z, q):
    return Summary(z.mixed,z.left,z.right,F(q)*z.constant) if q else Summary(0,False,False,F(0))


def repeated(depth):
    """Two commands per component; two distinguishable fair signals after each pair.
    Only the last pair matters; it scores 1 when the two final commands agree.
    Reuse an isomorphic shape, without identifying the players' information sets.
    """
    if depth<1:raise ValueError("positive horizon required")
    z=reduce_block([[1,0],[0,1]])
    for _ in range(depth-1):
        q=scaled(z,F(1,2))
        z=combine([[(0,[q,q]) for _ in range(2)] for _ in range(2)])
    return z


if __name__=="__main__":
    z=repeated(500)
    print("depth 500, response rank == 8**499 + 1:", z.rank==8**499+1)
