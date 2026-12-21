"""Finite Hamming bounds for the turn-483 challenge. No logarithm for decisions."""
from fractions import Fraction as F
from math import comb
from itertools import combinations
from steering import count
BITS=(count("A0",483)*count("A1",483)).bit_length()-1


def ceiling(x,y):
    return -(-x//y)


def need_bits(length, eps):
    """Ceiling(length*(1-h2(eps))) computed by integer comparisons."""
    eps=F(eps)
    if not 0<=eps<=F(1,2):
        raise ValueError("error outside [0,1/2]")
    a,b=eps.numerator,eps.denominator
    A=((2**b)*a**a*(b-a)**(b-a))**length
    B=(b**b)**length
    q=ceiling(A,B)
    return ceiling((q-1).bit_length(),b)


SCALE=1<<112
def upper_tail(volume, length, bits):
    """Ceil an upper bound for the iid codebook's uncovered fraction.
    (1-v)^M <= exp(-Mv) <= (1 + Mv/2^64)^(-2^64)."""
    if volume == 1<<length:
        return 0
    D=1<<(length+64)
    t=ceiling(SCALE*D,D+(volume<<bits))
    if t==SCALE:
        return SCALE
    for _ in range(64):
        t=ceiling(t*t,SCALE)
    return t


def bounds(length, bits):
    if not 0<=bits<=length:
        raise ValueError("invalid retained bit count")
    n=1<<length
    low=high=ball=0
    layer=1
    sharp=bits in (0,1) or 2**(length-bits)<=length+1
    for r in range(length):
        ball+=layer
        low+=max(n-(ball<<bits),0)
        if not sharp:
            high+=upper_tail(ball,length,bits)
        layer=layer*(length-r)//(r+1)
    p=F(low,n*length)
    q=p if sharp else min(F(high,SCALE*length),F(length-bits,2*length))
    assert p<=q<=F(1,2)
    return p,q,sharp


def codeword(x, missing):
    """Nearest syndrome-zero word. Works when 2^missing-1 <= length."""
    s=0
    for p in range(1,1<<missing):
        if (x>>(p-1))&1:
            s^=p
    return x^(1<<(s-1)) if s else x


def finite_checks():
    trials=0
    for n in range(1,5):
        pts=range(1<<n)
        ds=[[ (x^y).bit_count() for y in pts] for x in pts]
        for s in range(n+1):
            v=1<<s
            costs=[]
            for book in combinations(pts,v):
                trials+=1
                costs.append(sum(min(d[y] for y in book) for d in ds))
            best=F(min(costs),n*(1<<n))
            lo,hi,sharp=bounds(n,s)
            assert lo<=best<=hi and (not sharp or lo==best==hi)
    syndrome=0
    for n in range(1,13):
        for k in range(1,(n+1).bit_length()):
            if (1<<k)-1>n: continue
            decoded=[codeword(x,k) for x in range(1<<n)]
            assert len(set(decoded))==1<<(n-k)
            assert sum((x^z).bit_count() for x,z in enumerate(decoded))==(1<<n)-(1<<(n-k))
            assert all(codeword(z,k)==z for z in decoded)
            syndrome+=len(decoded)
    return {"enumerated_codebooks":trials,"syndrome_inputs":syndrome}


def report():
    L=BITS
    rows=[]
    for s in (0,1,64,128,256,512,1024,1536,2048,2092,2560,3072,3584,L-12,L-11,L-1,L):
        a,b,sharp=bounds(L,s)
        # Outward rounding of the *probability* to 9 places after the decimal.
        rows.append({"bits":s,"lower_ppb":int(a*10**9),"upper_ppb":ceiling(b.numerator*10**9,b.denominator),
                     "sharp":sharp,"exact":str(a) if sharp else ""})
    requirements=[]
    for eps in (F(1,100), F(1,20), F(1,10), F(1,4)):
        entropy=need_bits(L,eps)
        def first(which):
            l,h=entropy-1,L
            while l+1<h:
                s=(l+h)//2
                if bounds(L,s)[which] <= eps:h=s
                else:l=s
            return h
        lo,hi=first(0),first(1)
        assert bounds(L,lo-1)[0]>eps and bounds(L,hi)[1]<=eps
        requirements.append({"error":str(eps),"entropy":entropy,"necessary":lo,"sufficient":hi})
    return {"L":L,"bounds":rows,"bits_required":requirements,"checks":finite_checks()}


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use ordinary Python, assertions are required.")
    for row in report()["bounds"]:
        print(row["bits"],row["lower_ppb"]*1e-9,row["upper_ppb"]*1e-9,row["sharp"])
