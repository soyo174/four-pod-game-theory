"""Interval tests with the total-mass row. Python standard library only.

Rows are 1,...,r. Each column is either None or a closed pair (left,right).
All allocations use joint mass t_i, not the conditional probability t_i/lambda_i.
"""
from fractions import Fraction
from heapq import heappop, heappush

def edge(r,interval):
    if interval is None:return 0,0
    a,b=interval
    if not (1<=a<=b<=r):raise ValueError(interval)
    return a-1,b

def response(r,intervals,t):
    d=[0]*(r+1)
    for I,x in zip(intervals,t,strict=True):
        a,b=edge(r,I)
        d[a]+=x
        d[b]-=x
    for i in range(1,r):d[i]+=d[i-1]
    return tuple(d[:r])+(sum(t),)

class _Potentials:
    """Test consistency of potential[v]-potential[u]=1 while inserting arcs."""
    def __init__(self,n):
        self.parent=list(range(n))
        self.delta=[0]*n
        self.size=[1]*n
    def find(self,x):
        p=self.parent[x]
        if p==x:return x,0
        q,h=self.find(p)
        self.parent[x]=q
        self.delta[x]+=h
        return q,self.delta[x]
    def insert(self,u,v):
        x,a=self.find(u)
        y,b=self.find(v)
        if x==y:return 'balanced' if b-a==1 else 'unbalanced'
        d=1+a-b
        if self.size[x]<self.size[y]:x,y,d=y,x,-d
        self.parent[y]=x
        self.delta[y]=d
        self.size[x]+=self.size[y]
        return 'tree'

def maximum_basis(r,intervals,weights=None):
    """Maximum-weight independent basis including the half-mass constraint."""
    n=len(intervals)
    if weights is not None and n!=len(weights):raise ValueError('weight count')
    order=range(n) if weights is None else sorted(range(n),key=lambda k:-weights[k])
    forest=_Potentials(r+1)
    chosen=[];extra=False
    for i in order:
        kind=forest.insert(*edge(r,intervals[i]))
        if kind=='tree':chosen.append(i)
        if kind=='unbalanced' and not extra:
            extra=True;chosen.append(i)
    return chosen

def overlap_dimension(r,intervals,right):
    """Dimension of common changes between two groups of columns."""
    high=set(right)
    if not high.issubset(range(len(intervals))):raise ValueError('index out of range')
    a=[v for i,v in enumerate(intervals) if i not in high]
    b=[v for i,v in enumerate(intervals) if i in high]
    return (len(maximum_basis(r,a))+len(maximum_basis(r,b))-
            len(maximum_basis(r,intervals)))

def _dependence(r,intervals,free):
    forest=_Potentials(r+1)
    links=[[] for _ in range(r+1)]
    first=None
    for i in free:
        u,v=edge(r,intervals[i])
        kind=forest.insert(u,v)
        if kind=='tree':
            links[u].append((v,i,1))
            links[v].append((u,i,-1))
            continue
        # Follow this edge u->v, then take the unique forest path v->u.
        pred={v:None};stack=[v]
        while u not in pred:
            p=stack.pop()
            for w,k,sign in links[p]:
                if w not in pred:pred[w]=(p,k,sign);stack.append(w)
        z={i:1};p=u
        while p!=v:
            p,k,sign=pred[p]
            z[k]=sign
        c=sum(z.values())
        if not c:return z
        if first is None:first=(z,c);continue
        a,b=first
        return {k:b*z.get(k,0)-c*a.get(k,0) for k in sorted(a.keys()|z.keys())
                if b*z.get(k,0)!=c*a.get(k,0)}
    return None

def sparsify(r,intervals,capacities,allocation):
    """Preserve every row and the total. Intended as a small exact reference."""
    caps=list(map(Fraction,capacities))
    t=list(map(Fraction,allocation))
    start=response(r,intervals,t)
    if any(not 0<=x<=c for x,c in zip(t,caps,strict=True)):raise ValueError('infeasible')
    while True:
        free=[i for i,x in enumerate(t) if 0<x<caps[i]]
        d=_dependence(r,intervals,free)
        if d is None:break
        step=min(((caps[i]-t[i]) if z>0 else -t[i])/z for i,z in d.items())
        assert step>0
        for i,z in d.items():t[i]+=step*z
    assert response(r,intervals,t)==start
    assert all(0<=x<=c for x,c in zip(t,caps))
    assert len(free)==len(maximum_basis(r,[intervals[i] for i in free]))
    return t

def packet_optimum(r,intervals,counts):
    """Maximize the minimum row subject to exactly half the integer packets."""
    N=sum(counts)
    if N<=0 or N%2 or any(not isinstance(c,int) or c<0 for c in counts):
        raise ValueError('positive even total of nonnegative integers required')
    if len(intervals)!=len(counts) or r<1:raise ValueError('shape')
    left=[[] for _ in range(r+1)]
    for i,I in enumerate(intervals):
        edge(r,I)
        if I:left[I[0]].append(i)
    def realize(k):
        q=[];t=[0]*len(counts);end=[0]*(r+2);active=spent=0
        for j in range(1,r+1):
            active-=end[j]
            for i in left[j]:
                if counts[i]:heappush(q,(-intervals[i][1],i))
            while active<k:
                if not q or -q[0][0]<j:return None
                e,i=q[0]
                add=min(k-active,counts[i]-t[i])
                t[i]+=add;active+=add;spent+=add;end[1-e]+=add
                if spent>N//2:return None
                if t[i]==counts[i]:heappop(q)
        for i,c in enumerate(counts):
            add=min(N//2-spent,c-t[i]);t[i]+=add;spent+=add
        assert spent==N//2 and min(response(r,intervals,t)[:-1])>=k
        return t
    a,b=0,N//2+1
    while b>a+1:
        h=(a+b)//2
        if realize(h) is not None:a=h
        else:b=h
    return a,realize(a)

if __name__=='__main__':
    L=[(1,1),(1,2),(2,2),(2,3),(3,3)]
    C=[23,12,24,8,33]
    print('basis',maximum_basis(3,L),'overlap',overlap_dimension(3,L,[1,3]))
    print('100 packets',packet_optimum(3,L,C))
    print('300 packets',packet_optimum(3,L,[3*x for x in C]))
    print('sparse allocation',sparsify(3,L,[Fraction(x,100) for x in C],
                                          [Fraction(x,200) for x in C]))
