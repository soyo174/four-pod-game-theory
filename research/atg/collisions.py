"""Seven-turn, freely chosen head-on collisions in two lanes.
All coordinates are 1-dimensional integers with the rightmost pod from team A.
"""
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from math import prod
from steering import Bridge,PODS,bridges,field,ROWS,HERE,big

# First approach turn, number of 7-turn cycles, left pair of per-team angular anchors,
# and first common powered turn after the window. Left cuts are not included.
WINDOWS=((37,3,14,32,68),(95,6,82,82,149),(180,6,169,169,232),
         (260,6,248,248,313),(338,6,327,327,391))
STARTS=tuple(s+7*j for s,n,*_ in WINDOWS for j in range(n))
assert len(STARTS)==27
F=lambda x:(17*x)//20
def ceildiv(x,y):
    return -(-x//y)


def approach_range(S,w):
    """All first thrusts yielding free displacement S and last inward speed w."""
    t=S-w
    return (max(0,ceildiv(20*(t-200),37),t-(20*w+19)//17),
            min(200,(20*t+19)//37,t-ceildiv(20*(w-200),17)))


def return_range(d,v,x):
    """For fixed first outgoing displacement x, a contiguous interval of second ones."""
    t=d-x
    return (max(0,F(x)-200,t-236,ceildiv(20*t,37)),
            min(F(x),t,(20*t+4019)//37))


@lru_cache(None)
def return_table():
    """Integer interval summation over third displacements and two sliding sums."""
    h=[[0]*700 for _ in range(437)]
    for x in range(437):
        diff=[0]*2000
        for y in range(max(0,F(x)-200),F(x)+1):
            lo=x+y+max(0,F(y)-200)
            hi=x+y+min(F(y),236)
            if lo<=hi:
                diff[lo]+=1
                diff[hi+1]-=1
        run=0
        for d in range(700):
            run+=diff[d]
            h[x][d]=run
    q=[row.copy() for row in h]
    for v in range(1,437):
        q[v]=[a+b for a,b in zip(q[v],q[v-1])]
        if v>200:q[v]=[a-b for a,b in zip(q[v],h[v-201])]
    return q


def entry(u):
    a,b,c=u
    assert all(0<=t<=200 for t in u)
    y=F(a)+b
    w=F(y)+c
    return a+y+w,w


def outgoing(u):
    S,w=entry(u)
    return 1400-S,F(w)


def ways(u):
    d,v=outgoing(u)
    assert 316<=d<=699 and v<=436
    return return_table()[v][d]


@lru_cache(None)
def catalog():
    """Order approach triples by free displacement, last speed, then first force."""
    limit=[]
    ranges=[]
    total=0
    for S in range(701,1085):
        d=1400-S
        for w in range(120,515):
            lo,hi=approach_range(S,w)
            if lo>hi:continue
            v=F(w)
            if not return_table()[v][d]:continue
            ranges.append((S,w,lo,hi))
            total+=hi-lo+1
            limit.append(total)
    return ranges,limit


def approach(index):
    spans,limits=catalog()
    if not 0<=index<limits[-1]:
        raise ValueError("invalid approach index")
    z=bisect_right(limits,index)
    S,w,lo,hi=spans[z]
    a=hi+1-(limits[z]-index)
    q=S-a-w
    u=(a,q-F(a),w-F(q))
    assert entry(u)==(S,w) and lo<=a<=hi
    return u


def approach_id(u):
    from bisect import bisect_left
    S,w=entry(u)
    spans,limits=catalog()
    i=bisect_left(spans,(S,w))
    if i==len(spans) or spans[i][:2]!=(S,w) or not spans[i][2]<=u[0]<=spans[i][3]:
        raise ValueError("approach outside the closed menu")
    return limits[i]-(spans[i][3]-u[0]+1)


def brake(d,v,index):
    if not 316<=d<=699 or not 0<=v<=436 or not 0<=index<return_table()[v][d]:
        raise ValueError("invalid return")
    for x in range(max(0,v-200),v+1):
        l,h=return_range(d,v,x)
        if l>h:continue
        if index<=h-l:
            y=l+index
            z=d-x-y
            actions=(v-x,F(x)-y,F(y)-z,F(z))
            assert 0<=z<=236 and all(0<=a<=200 for a in actions)
            return actions
        index-=h-l+1
    raise AssertionError("return index lost")


def brake_id(d,v,actions):
    x=v-actions[0]
    y=F(x)-actions[1]
    z=F(y)-actions[2]
    assert x+y+z==d and actions[3]==F(z) and min(x,y,z)>=0
    idx=0
    for t in range(max(v-200,0),x+1):
        a,b=return_range(d,v,t)
        if t==x:
            assert a<=y<=b
            return idx+y-a
        idx+=max(0,b-a+1)
    raise ValueError("invalid return trajectory")


def spans(pod, nearcut=False):
    """Fix a cardinal direction through each cycle, count intervening coasting."""
    side=int(pod[0]=='B')
    heading=180*(1-side)
    for b in bridges(pod,483 if nearcut and not side else None):
        window=next((v for v in WINDOWS if b.end == v[-1]),None)
        if window is None:
            yield b
        else:
            s,n,leftA,leftB,right=window
            assert b.start==(leftB if side else leftA)
            yield Bridge(b.start,s,b.h,heading)
            yield Bridge(s+7*n-1,right,heading,b.w)


def angular_count(pod,nearcut=False):
    return prod(b.count for b in spans(pod,nearcut))


def coasts(pod,rank,nearcut=False):
    seq=list(spans(pod,nearcut))
    from steering import lift
    if not 0<=rank<prod(b.count for b in seq):raise ValueError("coast word out of range")
    acts,view={},{}
    for b in reversed(seq):
        rank,k=divmod(rank,b.count)
        word=b.unrank(k)
        for t,o,tar in zip(range(b.start+1,b.end+1),word[1:],lift(word)):
            acts[t],view[t]=tar,o
    return acts,view


def decode_coasts(pod,view,nearcut=False):
    r=0
    for b in spans(pod,nearcut):
        r=r*b.count+b.rank([b.h]+[view[t] for t in range(b.start+1,b.end+1)])
    return r


@lru_cache(None)
def stats():
    spans0,limits=catalog()
    mass=Counter()
    examples={}
    for i,(S,w,x,y) in enumerate(spans0):
        n=return_table()[F(w)][1400-S]
        mass[n]+=y-x+1
        examples.setdefault(n,approach(limits[i]-1))
    R=limits[-1]
    T=sum(d*q for d,q in mass.items())
    mn,mx=min(mass),max(mass)
    assert sum(mass.values())==R
    return R,T,mn,mx,examples[mn],examples[mx],mass


def results():
    R,T,mn,mx,short,long,mass=stats()
    angles=[angular_count(pod) for pod in PODS]
    A,B=prod(angles[:2]),prod(angles[2:])
    C=2*len(STARTS)
    n=A*B*T**(2*C)
    largest=A*(R*mx)**C
    smallest=A*(R*mn)**C
    K=prod(angular_count(pod,True) for pod in PODS[:2])*(R*mn)**C
    m,j=64811368,128424321
    return dict(approaches=R,weighted=T,minimum=mn,maximum=mx,example_min=short,example_max=long,
                distinct_counts=len(mass),loops=len(STARTS),pair_impacts=C,
                coast_A=big(A),coast_B=big(B),joint=big(n),cover_denominator=big(largest),
                message_capacity=big(smallest),prefix_capacity=big(K),prefix_bits=K.bit_length()-1,
                max_antichain_support=big(largest*(j+1)),square_budget=big(n*m),team_rank=big(n*m*m),
                conditional_dimension=big(n*(j-1)),fixed_face_rectangle=big(n*(m-1)**2))


if __name__=="__main__":
    for k,v in results().items():
        if isinstance(v,dict):print(k,v["approx"],"bits",v["log2"])
        else:print(k,v)
