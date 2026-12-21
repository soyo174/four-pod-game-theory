"""Outward integer intervals for the 498-499 projection, Python 3.11+.
This checks the physical and finite combinatorial claims in 05-pairs.md.
No network, external library, game solver or arena. Run with assertions enabled.
"""
import csv
from collections import Counter
from itertools import product
from math import isqrt
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]/"data"
S = 10**12
def ceildiv(a,b):
    return -((-a)//b)

class Empty(Exception):
    pass

class I:
    __slots__=('l','h')
    def __init__(self,a,b=None,raw=False):
        if b is None: b=a
        assert isinstance(a,int) and isinstance(b,int)
        if b<a: raise Empty
        self.l,self.h = (a,b) if raw else (a*S,b*S)
    def __repr__(self):
        return f"[{self.l}/{S},{self.h}/{S}]"
    def __neg__(self):
        return raw(-self.h,-self.l)
    def __add__(self,o):
        o=iv(o)
        return raw(self.l+o.l,self.h+o.h)
    __radd__=__add__
    def __sub__(self,o):
        return self+(-iv(o))
    def __rsub__(self,o):
        return -self+o
    def __mul__(self,o):
        if isinstance(o,int):
            return raw(self.l*o,self.h*o) if o>=0 else raw(self.h*o,self.l*o)
        ends=(self.l*o.l,self.l*o.h,self.h*o.l,self.h*o.h)
        return raw(min(ends)//S,ceildiv(max(ends),S))
    __rmul__=__mul__
    def __truediv__(self,o):
        o=iv(o)
        assert o.l>0
        l=o.h if self.l>=0 else o.l
        h=o.l if self.h>=0 else o.h
        return raw((self.l*S)//l,ceildiv(self.h*S,h))
    def sq(self):
        a,b=self.l*self.l,self.h*self.h
        return raw(0 if self.l<=0<=self.h else min(a,b)//S,ceildiv(max(a,b),S))
    def root(self):
        if self.h<0: raise Empty
        return raw(isqrt(max(0,self.l)*S),isqrt(self.h*S)+1)
    def cap(self,o):
        o=iv(o)
        return raw(max(self.l,o.l),min(self.h,o.h))
    def rnd(self):
        return I(ceildiv(self.l-S//2,S),(self.h+S//2)//S)
    def trunc(self):
        def tr(a):return a//S if a>=0 else -((-a)//S)
        return I(tr(self.l),tr(self.h))
    def ints(self):
        return range(ceildiv(self.l,S),self.h//S+1)
    def split(self,integer=False):
        x=(self.l+self.h)//2
        if integer:
            x=(x//S)*S
            assert self.l<=x<self.h
            return raw(self.l,x),raw(x+S,self.h)
        assert self.l<x<self.h
        return raw(self.l,x),raw(x,self.h)
    def width(self):
        return self.h-self.l
    def num(self):
        assert self.l==self.h and self.h%S==0,self
        return self.l//S

def raw(a,b=None):return I(a,b,True)
def iv(x):return x if isinstance(x,I) else I(x)
def at_least(x,n):return x.l>=n*S
def at_most(x,n):return x.h<=n*S
T=(I(5).root()-1)/4
C=(10+2*I(5).root()).root()/4
T36=2*T*C
C36=1-2*T.sq()
FIX=I(1)/100000
def cost(x,y):return x.rnd().sq()+y.rnd().sq()-6764**2
def toward_zero(v):return (17*v/20).trunc()

def impulse(s,w,h,q,m,n):
    a=(s*h-w*q)*(m*n)/(m+n)
    return a+raw(max(a.l,120*S),max(a.h,120*S))

def flight(gap,dy,s,w):
    # The gap at time t is (gap-s*t, dy+w*t).
    dot=gap*s-dy*w
    k=gap.sq()+dy.sq()-640000
    disc=dot.sq()-(s.sq()+w.sq())*k
    if k.l<=0 or dot.l<=0 or disc.l<=0:
        raise ArithmeticError("need a smaller box")
    u=(k/(dot+disc.root())).cap(I(0,1))
    return u,(gap-s*u)/800,(dy+w*u)/800

def last(state,m,n,mode,wide=False):
    x,y,u,v,X,Y,U,V=state
    gap,dy=X-x,Y-y
    s,w=u-U,V-v
    if mode=='start':
        norm=(gap.sq()+dy.sq()).root().cap(I(798,800))
        t,h,q=I(0),gap/norm,dy/norm
        fix=(800-norm)/2+FIX
    elif wide:
        # Interval impact, with no assumption on the sign of velocity or on
        # which side the second contact happens. Used after a 498 hit.
        t=I(0,1)
        for _ in range(6):
            h=((gap-s*t)/800).cap(I(-1,1))
            q=((dy+w*t)/800).cap(I(-1,1))
            if h.l>=0:
                h=h.cap((1-q.sq()).root())
            if s.l>0:
                t=t.cap((gap-800*h)/s)
        fix=FIX
    else:
        # Contract an interval for the time using the positive horizontal separation.
        assert (gap-s).l>0 and s.l>0
        t=I(0,1)
        for _ in range(9):
            d=dy+w*t
            a=(640000-d.sq()).root()
            t=t.cap((gap-a)/s)
        q=(dy+w*t)/800
        h=(1-q.sq()).root().cap((gap-s*t)/800)
        fix=FIX
    if mode!="start" and (s*h-w*q).h<0:raise Empty
    J=impulse(s,w,h,q,m,n)*(1-t)
    dx,db=fix+J/m,fix+J/n
    xa,ya=x+u-dx*h,y+v-dx*q
    xb,yb=X+U+db*h,Y+V+db*q
    assert min(ya.l,yb.l,(y+t*v).l,(Y+t*V).l)>1200*S
    return cost(xa,ya),cost(xb,yb)

def shields(i,fee=200):
    # First B shield, first A horizontal i>0, last A thrust inward.
    assert i>=1
    t,h,q=flight(I(1040),I(-12),I(240+i),I(0))
    j=impulse(I(240+i),I(0),h,q,1,10)
    dx=FIX+j*(1-t)
    db=FIX+j*(1-t)/10
    x=(-604+i-h*dx).rnd()
    y=(6776-q*dx).rnd()
    X=(196+h*db).rnd()
    Y=(6764+q*db).rnd()
    u=toward_zero(240+i-j*h)
    v=toward_zero(-j*q)
    U=toward_zero(j*h/10)
    V=toward_zero(j*q/10)
    assert (X-x).l>800*S and (U-u).l>200*S
    return cost(x+u+fee*C,y+v-fee*T).num(),cost(X+U,Y+V).num()

# For K>=6: new guarantee for the paying lane. Applies to all angles in the W category.
CAP20=[61156,61156,61156,68217,71849,75489,79137]
LAST20=[200,200,200,197,198,198,199]

def nohit(i,z,b,k):
    b=b.cap(raw(-T.h*(z.h//S),T.h*(z.h//S)))
    w=(z.sq()-b.sq()).root().cap(raw((z*C).l,z.h))
    # Includes K>=k. The initial no-contact condition also requires K>=i.
    b=b.cap(raw((640000-(w-12).sq()).root().l+(max(i,k)-800)*S,64*S))
    w=w.cap((z.sq()-b.sq()).root())
    return (I(-604+i),I(6776),toward_zero(I(240+i)),I(0),
            196+b.rnd(),6764+w.rnd(),toward_zero(b),toward_zero(w))

def attack_case(i,k,fee,wmin,goal,mode):
    stats=Counter()
    def scan(z,b,depth):
        try:
            x,y,u,v,X,Y,U,V=nohit(i,z,b,k)
            Y=Y.cap(I(6764+wmin,6964))
            p=u+fee*C
            g=v-fee*T
            gap=X-x
            dy=Y-y
            s=p-U
            w=V-g
            cases=[]
            if (gap.sq()+dy.sq()).l<=640000*S:
                cases.append("start")
            if (gap.sq()+dy.sq()).h>640000*S:
                if ((gap-s).sq()+(dy+w).sq()).h>=640000*S:
                    cases.append("free")
                cases.append("hit")
            for case in cases:
                try:
                    if case=="free":a,d=cost(x+p,y+g),cost(X+U,Y+V)
                    else:a,d=last((x,y,p,g,X,Y,U,V),1,10,case)
                except Empty:
                    continue
                ok=(a.h<d.l and at_most(a,goal)) if mode=="cap" else (a.h<d.l or at_least(d,goal))
                if not ok:break
            else:
                stats['pass']+=1
                return
        except Empty:
            stats['empty']+=1
            return
        if depth>36:
            raise RuntimeError((i,k,fee,wmin,goal,z,b,Y,a,d,case))
        if z.width() and (z.width()>=b.width() or b.width()<2):
            for sub in z.split(True):scan(sub,b,depth+1)
        else:
            for sub in b.split():scan(z,sub,depth+1)
    scan(I(0,200),I(-64,64),0)
    return stats

def guard_case(i,k,n,goal):
    stats=Counter()
    def scan(z,b,w2,depth):
        try:
            x,y,u,v,X,Y,U,V=nohit(i,z,b,k)
            cap=min(120*S,ceildiv(3*w2.h,4))
            U+=raw(-cap,cap)
            V+=w2
            g,d=X-x,Y-y
            cost_list=[]
            if (g.sq()+d.sq()).l<=640000*S:
                try:cost_list.append(last((x,y,u,v,X,Y,U,V),10,n,"start")[1])
                except Empty:pass
            if (g.sq()+d.sq()).h>640000*S:
                if ((g-u+U).sq()+(d+V).sq()).h>=640000*S:
                    cost_list.append(cost(X+U,Y+V))
                try:cost_list.append(last((x,y,u,v,X,Y,U,V),10,n,"hit")[1])
                except Empty:pass
            if all(at_least(d0,goal) for d0 in cost_list):
                stats['pass']+=1
                return
        except Empty:
            stats['empty']+=1
            return
        if depth>42:raise RuntimeError((i,k,n,z,b,w2,cost_list))
        items=[z,b,w2]
        j=max(range(3),key=lambda u:items[u].width())
        for sub in items[j].split(j==0):
            args=items.copy()
            args[j]=sub
            scan(*args,depth+1)
    scan(I(0,200),I(-64,64),I(0,200 if n==1 else 0),0)
    return stats

def possible_states(i,fee):
    # Fixed B turns to the right as far as possible. A starts at 18 degrees and
    # can choose any first direction in [0,36], including all implementations of thrust 0.
    bx,by=fee*T,fee*C
    assert (800+bx-i).l>800*S or i==fee==0
    fixed=(196+bx.rnd(),6764+by.rnd(),toward_zero(bx),toward_zero(by))
    result=set()
    for j in range(128):
        try:
            dy=(I(i*j,i*(j+1))/128).cap(raw(0,(i*T36).h))
            dx=(i*i-dy.sq()).root().cap(raw((i*C36).l,i*S))
        except Empty:
            continue
        cols=(-604+dx.rnd(),6776+dy.rnd(),toward_zero(240+dx),toward_zero(dy),*fixed)
        result.update(product(*(col.ints() for col in cols)))
    return [tuple(map(I,r)) for r in sorted(result)]

def b_challenge(i,fee,low,b_cap=None,own=False):
    # Prove every final A response gives a>=low, and a prescribed cap on b if requested.
    # A final ordinary thrust is integer. Boxes between consecutive integer radii are impossible.
    counters=Counter()
    def prove(initial,m,dx,dy,depth):
        x,y,u,v,X,Y,U,V=initial
        if m==1:
            try:
                dy=dy.cap(raw((-(dx*T/C)).l,(200*C36).h))
                dx=dx.cap(raw(0,(40000-dy.sq()).root().h))
                r=(40000-dx.sq()).root().h
                dy=dy.cap(raw(-r,r))
                if not (dx.sq()+dy.sq()).root().ints():
                    counters['no_integer']+=1
                    return
            except Empty:
                counters['empty']+=1
                return
        state=x,y,u+dx,v+dy,X,Y,U,V
        D=X-x
        H=Y-y
        initial_dist2=(D.sq()+H.sq()).num()
        assert ((D+U-u-dx).sq()+(H+V-v-dy).sq()).h<640000*S
        a,b=last(state,m,10,"hit" if initial_dist2>640000 else "start")
        if at_least(a,low) and (b_cap is None or at_most(b,b_cap)) and (not own or a.l>b.h):
            counters["pass"]+=1
            counters["depth"]=max(depth,counters["depth"])
            return
        if depth>=42 or max(dx.width(),dy.width())<=1:
            raise RuntimeError((i,fee,"failed",m,tuple(k.num() for k in initial),dx,dy,a,b))
        if dx.width()>dy.width():
            for sx in dx.split():prove(initial,m,sx,dy,depth+1)
        else:
            for sy in dy.split():prove(initial,m,dx,sy,depth+1)
    for init in possible_states(i,fee):
        counters['states']+=1
        prove(init,10,I(0),I(0),0)
        prove(init,1,I(0,200),I(-62,162),0)
    return counters

def impact_first(p,g,b,w,n,t):
    # Starting from the exact position on 498, m_A=1. Horizontal
    # separation is strictly positive until the first hit.
    s=240+p-b
    d=w-g
    assert s.l>0 and (1040-s).l>0
    for _ in range(7):
        q=((-12+d*t)/800).cap(I(-1,1))
        h=((1040-s*t)/800).cap((1-q.sq()).root())
        t=t.cap((1040-800*h)/s)
    if (s*h-d*q).h<0:raise Empty
    J=impulse(s,d,h,q,1,n)
    dx,db=FIX+J*(1-t),FIX+J*(1-t)/n
    x,y=-604+p-h*dx,6776+g-q*dx
    X,Y=196+b+h*db,6764+w+q*db
    assert min(y.l,Y.l,(6776+g*t).l,(6764+w*t).l)>2000*S
    return x.rnd(),y.rnd(),toward_zero(240+p-J*h),toward_zero(g-J*q),X.rnd(),Y.rnd(),toward_zero(b+J*h/n),toward_zero(w+J*q/n)

def test_high(i):
    s0,t0=shields(i)
    lower=s0 if i<=128 else t0+1
    stats=Counter()
    xmax=[]
    for r in range(-62,1):
        v=raw(r*S+S//2) if r<0 else I(0)
        xmax.append((r,(40000-v.sq()).root().rnd().h//S))
    def scan(g,depth):
        p=(i*i-g.sq()).root().cap(raw((i*C36).l,i*S))
        assert ((800-p).sq()+(12+g).sq()).h<640000*S
        x,y,u,v,X,Y,U,V=impact_first(p,g,I(0),I(0),10,I(0,1))
        if (X-x).l>800*S and (U-u).l>200*S and (x+u).h<-200*S:
            assert (y+v-62).l>2000*S and (Y+V).l>2000*S
            a=min((x+u+j).sq().l+(y+v+r).sq().l for r,j in xmax)-6764**2*S
            b=cost(X+U,Y+V)
            if a>=S*lower and at_most(b,t0):
                stats["pass"]+=1
                return
        if depth>=36:raise RuntimeError(("high",i,g,x,y,a,b))
        for c in g.split():scan(c,depth+1)
    scan(raw(0,(i*T36).h),0)
    return stats

def regular(first_range,last_fee,hit,by_min=0):
    # B's first command has mass one. If it hits, allow both possible B
    # masses on 499. If it misses, B must be ordinary on 499 here.
    stats=Counter()
    def scan(f,b,w,t,n,addx,addy,depth):
        try:
            b=b.cap(raw(-min(64*S,ceildiv(w.h*34,100)),min(64*S,ceildiv(w.h*34,100))))
            if hit:
                x,y,u,v,X,Y,U,V=impact_first(f,I(0),b,w,1,t)
            else:
                if ((800-f+b).sq()+(w-12).sq()).h<640000*S:raise Empty
                x,y,u,v= -604+f,I(6776),toward_zero(240+f),I(0)
                X,Y,U,V=196+b.rnd(),6764+w.rnd(),toward_zero(b),toward_zero(w)
                Y=Y.cap(I(6764+by_min,6964))
            u+=last_fee*C
            v-=last_fee*T
            U+=addx
            V+=addy
            state=x,y,u,v,X,Y,U,V
            d2=(X-x).sq()+(Y-y).sq()
            found=[]
            if d2.l<=640000*S:
                try:found.append(last(state,1,n,"start",True))
                except Empty:pass
            if d2.h>640000*S:
                found.append((cost(x+u,y+v),cost(X+U,Y+V)))
                assert (y+v).l>1200*S and (Y+V).l>1200*S
                try:found.append(last(state,1,n,"hit",True))
                except Empty:pass
            if all(a.h<min(57000*S,d.l) for a,d in found):
                stats['pass']+=1
                return
        except Empty:
            stats['empty']+=1
            return
        if depth>45:raise RuntimeError(("regular",f,b,w,t,n,addx,addy,found))
        items=[f,b,w,t,addx,addy]
        weights=[1,1,1,600,1,1]
        j=max(range(6),key=lambda k:items[k].width()*weights[k])
        for sub in items[j].split(j==0):
            args=items.copy()
            args[j]=sub
            scan(*args[:4],n,*args[4:],depth+1)
    for n in ([1,10] if hit else [1]):
        extras=[(I(0),I(0))] if n==10 else [(I(-38,38),I(0,50)),(I(-120,120),I(50,200))]
        for addx,addy in extras:
            scan(first_range,I(-64,64),I(0,200),I(0,1) if hit else I(0),n,addx,addy,0)
    return stats

def attack_checks():
    # Cols: effective thrust, minimum K, last inward thrust, minimum
    # rounded outward displacement, bound, type of assertion.
    for f in range(3):
        yield f,0,200,7 if f==0 else 10,210000 if f==0 else 235921,'risk'
    for k,goals in [(3,[209999]*3),(5,[119424]*5),(6,CAP20)]:
        for f,goal in enumerate(goals):
            yield f,k,LAST20[f] if k==6 else 200,0,goal,'cap'
    yield 0,2,200,0,235920,'cap'
    for f in (3,4,5):
        yield f,0,LAST20[f],19,209999,'cap'
    for f in (3,4,5,6):
        yield f,0,199 if f==6 else 200,0,[209999,194999,139999,79137][f-3],'cap'
    yield 5,5,199,0,194999,'cap'
    yield 5,6,199,0,78960,'cap'
    # f>=7: K>=f when not hit. Impossible if f is too large.
    for f in range(7,201):
        yield f,0,200,0,56999,'cap'

def challenge_checks():
    yield 0,0,0,119425,True
    for i in (0,1):yield i,4,228467,228466,False
    for i in (0,1,2):yield i,7,228467,None,i in (1,2)
    for i in range(5):yield i,13,119426,None,False
    for i in range(6):yield i,17,119426 if i==5 else 86437,None,False
    for i in range(3,7):yield i,20,CAP20[i],None,False

def geometric_checks():
    assert (200*T).h<64*S and (T/C).h*100<34*S
    assert (200*T36).h<120*S and (T36/C36).h*4<3*S
    assert (200*T).h<62*S and (200*C36).h<162*S
    assert (246*800-120*730)*17<204*20*800
    assert 240*17>=204*20
    assert (800-124+64)**2+188**2<640000
    for k,minimum in enumerate([0,4,7,10,13,17,20]):
        for z in range(minimum):
            maxd=(800-k+z*T).sq()+(raw((z*C).l,z*S)-12).sq()
            assert maxd.h<640000*S
        if k:
            assert (minimum*C).rnd().l>=S*[0,4,7,10,12,16,19][k]
            for j in (k,k+1):
                d=(800-j+minimum*T).sq()+(minimum*C-12).sq()
                assert (d.l>640000*S if j==k else d.h<640000*S)
    for hit in (True,False):
        for f,fee in [(I(0,200),200),(I(5,6),199)]:
            yield f"regular, hit={hit}, last={fee}",regular(f,fee,hit)
    for f in (3,4,5):
        yield f"special {f}",regular(I(f),LAST20[f],False,19)
    yield "B shield v. arbitrary high",sum((test_high(i) for i in range(124,201)),Counter())
    yield "A attacks, B last shield",sum((attack_case(*c) for c in attack_checks()),Counter())
    total=Counter()
    for i in range(3):
        for k,goal in ([(0,119425),(1,210000)] if i==0 else [(0,210000),(2,235921)]):
            for n in [1,10]:total+=guard_case(i,k,n,goal)
    yield "A guards",total
    total=Counter()
    for args in challenge_checks():
        stats=b_challenge(*args)
        del stats['depth']
        total+=stats
    yield "B fixed tests v. arbitrary low",total

def projection():
    sh={i:shields(i,199 if i==6 else 200) for i in range(1,201)}
    assert sh[6]==(-245196,55225)
    assert all(a<b if i<=128 else a>b for i,(a,b) in sh.items())
    assert all(sh[i][0]<57000 for i in range(1,122))
    assert all(61157<=sh[i][1]<=86436 for i in range(129,201))
    assert not any(sh[i][1] in CAP20 for i in range(129,201))
    def safe(i,j):
        # A wins its lane with a<=cap, or any local non-win has b>=risk.
        def limits(f):
            if f<3:return None,119425 if f==0 else 210000
            if f>128:return None,sh[f][1]
            return max(sh[f][0],{3:209999,4:194999,5:139999,6:79137}.get(f,56999)),None
        return wins(limits(i),limits(j))
    def wins(u,v):
        a,b=u
        c,d=v
        return (a is not None and (d is None or a<d)) or (c is not None and (b is None or c<b))
    # S = -1, P=0 for K<=0 with ordinary first mass, 6 for all K>=6.
    def bounds(f,partner,k):
        if k==-1:
            if f==0:return None,119425
            if f>128:return None,sh[f][1]
            return (56999 if f<=6 else sh[f][0]),None
        if f>k and (f>=124 or f<=6):return 56999,None
        assert f<=6
        if f==0 and 3<=partner<=5:
            return None,(210000 if k>=1 else 119425)
        if k==6:
            if f==5 and partner==0:return 78960,None
            return CAP20[f],None
        if f<=2:
            if k==5:return 119424,None
            if k>=3:return 209999,None
            if k==2:
                return (235920,None) if f==0 else (None,235921)
            return None,(210000 if k==1 else 119425)
        if k==5 and f<5 and partner==0:return 119424,None
        return 209999,None
    def covering(p,q):
        if p==q==-1:return 0
        if q==-1 or q==0 and p>0:return covering(q,p)+3
        if p<=0:return 2 if q<=4 else (3 if q==5 else 4)
        if p>=3 or q>=3:return None
        return 1 if p==q==2 else (8 if p==1 else 9)
    H=set(range(129,201))
    D=H|{0}
    def c0(i,j):
        return i in D and j in D or 124<=i<=128 and j in H and sh[i][0]>sh[j][1]
    def asymmetric(i,j):
        return [i in D and j<=4,i in H and j<=5 or i==0 and j==5,
                i in H and 3<=j<=6 and sh[i][1]<CAP20[j]]
    def getrow(i,j):
        return tuple(map(int,[c0(i,j) or c0(j,i),i in (1,2) and j in (1,2),
                     *asymmetric(i,j),*asymmetric(j,i),i<=1 and j<=2,j<=1 and i<=2]))
    F={}
    for i,j in product(range(201),repeat=2):
        r=getrow(i,j)
        assert safe(i,j)==(not any(r)),(i,j,r)
        if any(r):F[i,j]=r
    assert len(F)==6223
    assert [sum(col) for col in zip(*F.values())]==[5421,4,365,433,69,365,433,69,6,6]
    assert all(c0(i,j)==(j>=192 or i==128 and j==184) for i in range(124,129) for j in H)
    for j,spans in [(3,[(192,200)]),(4,[(192,200)]),(5,[(184,200)]),(6,[(129,145),(184,200)])]:
        assert [i for i in range(129,201) if F.get((i,j),(0,)*10)[4]]==[i for l,h in spans for i in range(l,h+1)]
    count=0
    for p,q in product(range(-1,7),repeat=2):
        c=covering(p,q)
        for (i,j),r in F.items():
            if not wins(bounds(i,j,p),bounds(j,i,q)):
                assert c is not None and r[c],(i,j,p,q,r,c)
            count+=1
    assert count==6223*64
    witnesses=[(145,145),(2,2),(0,4),(145,5),(145,6),(4,0),(5,145),(6,145)]
    for k,p in enumerate(witnesses):
        assert F[p][k] and sum(F[p])==1
    assert getrow(30,30)==(0,)*10
    for p,k in [((1,2),8),((2,1),9)]:
        assert F[p][8:]==(int(k==8),int(k==9))
        assert [i for i,(a,b) in enumerate(zip(F[p],F[0,0])) if a+b==2]==[k]
    assert F[1,1][:8]==F[2,2][:8]
    assert max(map(sum,zip(F[0,0],F[1,1])))==2 and max(map(sum,zip(F[0,0],F[2,2])))==1
    assert len(set(F.values()))+1==25
    return F

def run():
    if not __debug__:raise SystemExit("Enable assertions.")
    for name,stats in geometric_checks():print(name,dict(stats),flush=True)
    F=projection()
    print("class checks",64*len(F),"profiles",len(set(F.values()))+1)
    print("covered",len(F),"safe",201**2-len(F))
    with (OUT/"ten-tests.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.writer(file,lineterminator="\n")
        writer.writerow(["A0","A1"]+[f"C{i}" for i in range(10)])
        for (i,j),row in F.items():writer.writerow([i,j,*row])

if __name__=="__main__":run()
