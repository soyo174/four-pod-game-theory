"""Integer counting, ranking and physically implementable steering words.
All turn labels refer to *after* the specified turn. Use only Python 3.10+.
"""
import csv
import hashlib
import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "data" / "trajectory.csv"
SHA = "7540f448fc59f04a0d5e436535506ba1e5f648c390c3ccd9a89207276e18982e"
PODS = ("A0", "A1", "B0", "B1")
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SHA
with SOURCE.open(encoding="utf-8-sig") as f:
    ROWS = list(csv.DictReader(f))
assert len(ROWS) == 499
N, P, BOTH = 1, 2, 3  # negative, nonnegative, both possible


def field(t, pod, key):
    return int(ROWS[t][pod+"_"+key])


def delta(d, e):
    return (e-d+180) % 360 - 180


def step_mask(mask, s):
    assert abs(s) <= 18
    if s == 18:
        return mask | N
    if s == -18:
        return mask | P
    return BOTH


def children(d, mask, anchor=None):
    """Yield raw display and new set of possible signs in signed-increment order."""
    for s in range(-18, 19):
        e = (d+s) % 360
        m = step_mask(mask, s)
        if anchor is not None:
            if e == anchor and m & P:
                yield e, P
        elif e:
            yield e, m
        else:
            if m & P:
                yield 0, P
            if m & N:
                yield 360, N


@lru_cache(None)
def tails(w, r):
    """Tail counts for r transitions to the prescribed exact cardinal w."""
    assert w in (0,90,180,270) and r >= 1
    z = [[0]*360 for _ in range(4)]
    if r == 1:
        for s in range(-18,19):
            for m in (P,N,BOTH):
                z[m][(w-s) % 360] = int(s != 18 or m != N)
        return z
    p = tails(w, r-1)
    q = p[BOTH].copy()
    q[0] = p[P][0]+p[N][0]
    total = sum(q[-17:])+sum(q[:18])
    for d in range(360):
        if d:
            total += q[(d+17)%360]-q[d-18]
        a, b = d-18, (d+18)%360
        z[BOTH][d] = total+q[a]+q[b]
        z[P][d] = total+p[P][a]+q[b]
        z[N][d] = total+q[a]+p[N][b]
    return z


@dataclass(frozen=True)
class Bridge:
    start: int
    end: int
    h: int
    w: int

    @property
    def n(self):
        return self.end - self.start

    @property
    def count(self):
        return tails(self.w, self.n)[P][self.h]

    def unrank(self, rank):
        if not 0 <= rank < self.count:
            raise ValueError("invalid word number")
        word = [self.h]
        d, m = self.h, P
        for r in range(self.n, 1, -1):
            a = tails(self.w,r-1)
            for o, nm in children(d,m):
                v = a[nm][o%360]
                if rank < v:
                    word.append(o)
                    d,m = o%360,nm
                    break
                rank -= v
            else:
                raise AssertionError("no admissible extension")
        assert (self.w, P) in list(children(d,m,self.w)) and rank == 0
        return word+[self.w]

    def rank(self, word):
        if (len(word),word[0],word[-1]) != (self.n+1,self.h,self.w):
            raise ValueError("wrong endpoints")
        d,m,rank = self.h,P,0
        for t,obs in enumerate(word[1:-1],start=1):
            a=tails(self.w,self.n-t)
            for o,nm in children(d,m):
                v = a[nm][o%360]
                if o == obs:
                    d,m=o%360,nm
                    break
                rank += v
            else:
                raise ValueError("impossible display")
        if (self.w,P) not in list(children(d,m,self.w)):
            raise ValueError("unreachable exact anchor")
        return rank


def bridges(pod, stop=None):
    """Only through 497. A's private zero-thrust command on 498 is separate."""
    for idle, group in itertools.groupby(range(499), lambda t: field(t,pod,'force') == 0):
        ts = list(group)
        if not idle or ts[-1] == 498:
            continue
        a,b=ts[0]-1,ts[-1]+1
        h,w = field(a,pod,'heading_after'),field(b,pod,'heading_after')
        assert h%90 == w%90 == 0
        if stop is not None and b > stop:
            assert pod.startswith("A") and a == 455 and stop >= 466
            yield Bridge(a,stop,h,0)
            break
        yield Bridge(a,b,h,w)


def count(pod, stop=None):
    return math.prod(b.count for b in bridges(pod,stop))


@lru_cache(None)
def target(d, sign):
    if sign == 0:
        assert d%90 == 0
        return ((1,0),(0,1),(-1,0),(0,-1))[d//90]
    a=math.radians(d+sign/10)
    return round(100000*math.cos(a)),round(100000*math.sin(a))


def lift(word):
    """Commands for one *preselected* word. A 0 mark resets exactly.
    A 360 mark has a strictly negative residual. The successor true heading
    is not inferred from the integer display.
    """
    h,w = word[0],word[-1]
    bridge=Bridge(0,len(word)-1,h,w)
    bridge.rank(word)
    assert h%90 == w%90 == 0
    out=[]
    start=0
    for i in range(1,len(word)):
        if i+1 < len(word) and word[i]%360:
            continue
        last_direction=delta(word[i-1],word[i])
        neg=word[i] == 360
        sign=-1 if neg or last_direction == -18 else 1
        for t in range(start+1,i+1):
            out.append(target(word[t]%360,0 if t == i and not neg else sign))
        start=i
    assert len(out) == len(word)-1
    return out


def encode(pod, idx, stop=None):
    """Map one integer to raw angular targets and their intended public displays."""
    spans = list(bridges(pod,stop))
    if not 0 <= idx < math.prod(b.count for b in spans):
        raise ValueError("out of range")
    commands,display={},{}
    for b in reversed(spans):
        idx,r=divmod(idx,b.count)
        word=b.unrank(r)
        assert b.rank(word)==r
        for t,o,tar in zip(range(b.start+1,b.end+1),word[1:],lift(word)):
            commands[t],display[t]=tar,o
    assert not idx
    return commands,display


def decode(pod, display, stop=None):
    rank=0
    for b in bridges(pod,stop):
        word=[b.h]+[display[t] for t in range(b.start+1,b.end+1)]
        rank=rank*b.count+b.rank(word)
    return rank


def message(prefix,bit_position):
    """One A prefix from a binary subfamily and a later public bit request."""
    n0,n1=count("A0",483),count("A1",483)
    L=(n0*n1).bit_length()-1
    if not (0 <= prefix < 1<<L and 0 <= bit_position < L):
        raise ValueError("prefix or bit request out of range")
    assert L < 19**4
    plans=[]
    for i,rank in enumerate(divmod(prefix,n1)):
        act,public=encode(PODS[i],rank,483)
        for t in (484,485):
            r=(bit_position//(19**(2*(t-484)+i)))%19-9
            act[t],public[t]=(57,r),r%360
        for t in range(486,496):
            act[t],public[t]=(1,0),0
        plans.append((act,public))
    return plans


def query_index(public):
    return sum((delta(0,public[i][t])+9)*19**(2*(t-484)+i)
               for t in (484,485) for i in (0,1))


def big(n):
    s=str(n)
    return {"decimal":s,"digits":len(s),"log2":math.log2(n),
            "approx":s[0]+"."+s[1:14]+"e"+str(len(s)-1)}


def counts():
    sizes=[count(p) for p in PODS]
    a,b=math.prod(sizes[:2]),math.prod(sizes[2:])
    n=a*b
    p=count("A0",483)*count("A1",483)
    L=p.bit_length()-1
    m,j=64811368,128424321
    return {"sha256":SHA, "per_pod":dict(zip(PODS,map(big,sizes))),
            "A":big(a),"B":big(b),"N":big(n),
            "square_budget":big(n*m),"team_rank":big(n*m*m),
            "root_support_antichain":big(a*(j+1)),"optimal_face_rank":big(n*(j-1)),
            "min_scores":big(n*j),"prefix_A_483":big(p),"index_bits":L,
            "optimal_face_3port_log2_budget":math.log2(n)+4/3*math.log2(m-1),
            "random_memory_bits":{str(e):math.ceil(L*(1+e*math.log2(e)+(1-e)*math.log2(1-e)))
                                 for e in (0.01,0.05,0.10,0.25)}}


if __name__ == "__main__":
    x=counts()
    for k,v in x.items():
        if k=="per_pod":
            continue
        if isinstance(v,dict) and "log2" in v:
            print(k,v["approx"],"log2",v["log2"])
        else:
            print(k,v)
