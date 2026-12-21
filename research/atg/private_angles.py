"""Sub-degree private messages with a universal 32-bit alphabet.
No third-party modules. Build a direction by rank, not by enumerating a list.
"""
from array import array
from fractions import Fraction as F
from functools import lru_cache
from math import tan,radians,gcd,isqrt,log2,prod
from decimal import Decimal,localcontext
from steering import PODS,field,bridges,big
from verify_words import vector_angle
from open_finish import cosine,sine
from contact_bounds import I,UNIT,initial,step1,boost_final
from free_projection import last_shield
from match_menu import SIN,COS
from itertools import product
from verify_rank import rank

Q=1000000
W=8000
N=2**32


def fs(n,m,a,b):
    """Sum floor((a*i+b)/m) for i=0..n-1, including negative a."""
    z=0
    while True:
        t,a=divmod(a,m)
        z+=n*(n-1)//2*t
        t,b=divmod(b,m)
        z+=n*t
        w=a*n+b
        if w<m:return z
        n,b=divmod(w,m)
        a,m=m,a


@lru_cache(None)
def mertens():
    m=array("i",[1])*(Q+1);m[0]=0
    prime=bytearray([1])*(Q+1)
    for i in range(2,Q+1):
        if not prime[i]:continue
        for j in range(i,Q+1,i):m[j]=-m[j];prime[j]=0
        if i*i<=Q:
            for j in range(i*i,Q+1,i*i):m[j]=0
    for i in range(1,Q+1):m[i]+=m[i-1]
    return m


def blocks(n):
    m=mertens()
    i=1
    while i<=n:
        t=n//i;j=n//t
        yield m[j]-m[i-1],t,j-i+1
        i=j+1


@lru_cache(None)
def center(d):
    assert 1<=d<=359
    k=(d+45)//90
    h=d-90*k
    z=round(Q*tan(radians(h)))
    assert abs(z)<=Q
    a,b=vector_angle(Q,z)
    m=round((h-a)/360)
    assert F(h)-F(1,10000)<a+m*360<=b+m*360<F(h)+F(1,10000)
    return z,k%4


def pairs(z,n):
    return sum(c*(fs(k,Q,z+W,z+W)-fs(k,Q,z-W,z-W))
               for c,k,_ in blocks(n)if c)


@lru_cache(None)
def direction(d,i):
    """Integer vector for the i-th primitive slope displaying d degrees."""
    assert 0<=i<N
    z,k=center(d)
    l,r=0,Q
    while r-l>1:
        u=(l+r)//2
        if pairs(z,u)>i:r=u
        else:l=u
    t=i-pairs(z,l)
    for p in range((z-W)*r//Q+1,(z+W)*r//Q+1):
        if gcd(p,r)>1:continue
        if t:
            t-=1;continue
        x,y=r,p
        for _ in range(k):x,y=-y,x
        a,b=vector_angle(x,y)
        h=round((d-a)/360)
        assert d-F(46,100)<a+h*360<=b+h*360<d+F(46,100)
        return x,y
    raise AssertionError((d,i,r))


def payload_id(d,xy):
    z,k=center(d);r,p=xy
    for _ in range(k):r,p=p,-r
    assert 0<r<=Q and gcd(p,r)==1 and (z-W)*r<Q*p<=(z+W)*r
    j=pairs(z,r-1)+sum(gcd(q,r)==1 for q in range((z-W)*r//Q+1,p))
    if j>=N:raise ValueError("not in selected first 2^32 values")
    return j


def alphabet():
    # The interval has length 0.016. Discretisation loses less than one
    # per denominator before inclusion/exclusion.
    size=sum(c*k*(k+1)//2 for c,k,w in blocks(Q))
    err=sum(k*w for c,k,w in blocks(Q))
    low=2*W*size//Q-err
    assert low>=N and F(W,Q)*180/F("3.14159")+F(1,10000)<F(46,100)
    for i in range(1,360):center(i)
    for i in range(1,80):
        for z in (0,123456,-987654,Q,-Q):
            direct=sum(int(gcd(p,k)==1)for k in range(1,i+1)
                       for p in range((z-W)*k//Q+1,(z+W)*k//Q+1))
            assert direct==pairs(z,i)
    examples=[]
    for d,i in [(1,0),(45,1),(90,2**32-1),(201,2**31),(359,90073349),(182,1700000000)]:
        x,y=direction(d,i)
        assert payload_id(d,(x,y))==i
        examples.append([d,i,x,y])
    size2=sum((mertens()[k]-mertens()[k-1])*(Q//k)*(Q//k+1)//2 for k in range(1,Q+1))
    assert size==size2==303963552392
    return dict(totient_sum=size,harmonic_sum=err,primitive_min=low,alphabet=N,
                direction_examples=examples)


@lru_cache(None)
def visible(n,h,w):
    """No zero or 360 reading between anchors. At most 17 degrees per step."""
    assert n>=1
    a=[int(i==h)for i in range(360)]
    for _ in range(n-1):
        a=[0]+[sum(a[(d+i)%360]for i in range(-17,18)) for d in range(1,360)]
    return sum(a[(w+i)%360]for i in range(-17,18))


def observe():
    counts=[];nfree=[];maxxy=0
    for p in PODS:
        spans=list(bridges(p))
        nfree.append(sum(b.n-1-int(b.end==498) for b in spans))
        counts.append(prod(visible(b.n-int(b.end==498),b.h,b.w)for b in spans))
        for t in range(498):
            maxxy=max(maxxy,abs(field(t,p,"x_after")+3600),abs(field(t,p,"y_after")+5000))
    assert all(counts) and nfree==[440,440,434,434] and maxxy+Q+W<=2**20-1
    return counts,nfree,maxxy


def legal_tags():
    low,high=-(2**20),2**20-1
    tags=[]
    for sign in (-1,1):
        for name,x,y in (("A",7156,5000+sign*6776),("B",8196,5000+sign*6764)):
            a,b=sorted((sign*(low-y),sign*(high-y)))
            D=high-x
            # local dy<=0 forces A from 18 degrees to 0,
            # local dy<=3 dx forces B from 90 degrees to 72.
            if name=="A":
                tags.append(dict(pod=name,sign=sign,dx=D,low=a,high=b,right=D*(1-a)))
            else:
                s=sum(1-a+min(b,3*j) for j in range(1,D+1))
                q=sum(1-a+min(b,isqrt(45*j*j)//2)for j in range(1,D+1))
                tags.append(dict(pod=name,sign=sign,dx=D,low=a,high=b,saturated=s,seven=q))
    assert COS.a>3*SIN.b and 7*SIN.a>2 and 7*SIN.b<F(11,5)
    # When 7*x/sqrt(x^2+y^2)>=2 the precise direction does not matter.
    v=I(2,7*SIN.b)
    w=(49-v.sq()).sr()
    assert v.rnd()==I(2) and w.rnd()==I(7)
    assert (v*F(17,20)).trunc()==I(1) and (w*F(17,20)).trunc()==I(5)
    assert w.b<12
    return tags


def exact_lane(i,z,ac,bc):
    state=initial(2,(z*SIN,z*COS,I(i)),1)
    ax,ay,u,v,bx,by,f,g=state
    assert (bx+f-ax-u).a>800 and (u-f).a>0
    st=step1(state,1,None,False)
    assert all(p.a==p.b for p in st)
    ax,ay,u,v,bx,by,f,g=st
    if ac==1:
        dx,dy=boost_final()
        u+=dx;v+=dy
    assert ((bx+f-ax-u).sq()+(by+g-ay-v).sq()).b<640000
    a,b=last_shield((ax,ay,u,v,bx,by,f,g),ac,bc)
    assert a.a==a.b and b.a==b.b
    return tuple(int(w.a)for w in st),(int(a.a),int(b.a))


def terminal():
    p={};states={};cases=[]
    for z in (7,13):
        for a,b in product([1,10],repeat=2):
            state,p[z,a,b]=exact_lane(2,z,a,b)
            assert states.setdefault(z,state)==state
        for a,c,b,d in product((1,10),repeat=4):
            x,y=p[z,a,b];u,v=p[z,c,d]
            diff=min(y,v)-min(x,u)
            if z==13:
                assert diff and (diff<0)==(min(a,c,b,d)==10)
            elif a==c==1:
                assert diff and (diff<0)==(min(b,d)==10)
            cases.append([z,a,c,b,d,diff])
    return dict(states=states,prices=[[z,a,b,*q]for (z,a,b),q in p.items()],tests=cases)


def large(n):
    with localcontext()as c:
        c.prec=45
        return {"digits":Decimal(n).adjusted()+1,"log2":log2(n),"approx":f"{Decimal(n):.13e}"}


def count_bound():
    c,s,h=observe()
    a,b=c[0]*c[1],c[2]*c[3];n=a*b
    ta,tb=2**(32*sum(s[:2])),2**(32*sum(s[2:]))
    tags=legal_tags()
    ij=prod(q.get("right",q.get("saturated"))for q in tags)
    H=tags[1]["seven"]*tags[3]["seven"]
    J=tags[1]["saturated"]*tags[3]["saturated"]
    B=202*2**42
    with localcontext()as ctx:
        ctx.prec=43
        sq=Decimal(n)*Decimal(ta*tb*ij).sqrt()
        tree=Decimal(a)*Decimal(b*tb*(H+2))**(Decimal(2)/3)
        marked=Decimal(n*tb)*(Decimal(J)**(Decimal(2)/3)+Decimal(H)*Decimal(B)**(Decimal(4)/3))
        assert ta*tb==1<<55936
        return dict(visible_A=big(a),visible_B=big(b),visible_N=big(n),independent_slots=s,
                    offset_bound=h,bits_A=32*sum(s[:2]),bits_B=32*sum(s[2:]),tags=tags,
                    seven_product=str(H),thirteen_product=str(J),combined_product=str(ij),
                    raw_square=large(n*(1<<27968)),raw_cross_rank=large(n*ta*tb),
                    raw_square_tags=f"{sq:.13e}",raw_cross_rank_tags=large(n*ta*tb*ij),
                    first_at_498=large(n*tb*J),records_at_499=large(n*tb*H),
                    first_at_499_ordinary=large(n*tb*H*B**2),
                    marked=f"{marked:.13e}",optimal_scalar_rank=large(n*tb*(H+2)),
                    optimal_triangle=f"{tree:.13e}")


def sample():
    # Compare literal four-way private consistency with the proposed
    # tensor of three equalities. Also test the table with the dummy row.
    slots=list(product(range(2),repeat=3))
    n=0
    def gate(i,a,b,c):
        return int(a[0]==b[0]==c and a[1]==b[1] and a[2]==b[2])
    for a,b,c,d in product(slots,repeat=4):
        observed=a[0]
        v=gate(0,a,b,observed)*gate(1,c,d,observed)
        assert v==int(a==b and c==d and a[0]==c[0])
        n+=1
    # Two flat flags for S/13, then deliberate equality labels for 7.
    M=[[1,1,0,0],[1,0,0,0],[0,0,1,0],[0,0,0,1]]
    assert rank(M)==4
    return dict(coherent_tuples=n,small_block_rank=rank(M))


def run():
    return dict(alphabet=alphabet(),physical=terminal(),compressed=count_bound(),small=sample())


if __name__=="__main__":
    if not __debug__:raise SystemExit("Keep assertions")
    r=run()
    print(r["alphabet"])
    print({k:v["approx"]if type(v)==dict else v for k,v in r["compressed"].items()})
    print(r["physical"])
