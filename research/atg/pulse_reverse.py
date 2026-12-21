"""Reverse orientation criterion for a 499 record to be present in optimal play."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pulse_records import first,high,records,grid,sqrt,slope,vec,orient,SHIFT,shield_risk,HQ
from contact_bounds import I,EPS,UNIT,Q,step1,Empty
from open_finish import cosine,sine
from free_projection import cost,check_low,low_approaches
from match_menu import SIN,COS
from pulse_physics import D,IX
from pulse_support import P,P2,V,second,tilt_escape
import math

# Only a turn-498 A record with a high-pod angle smaller than about 4° can possibly
# compensate if its first-thrust-6 partner cannot win against the reverse shield.
GOOD=F(665,10000)
L6=F(13,2)
P0=F(64545,HQ)


def sub(x):
    return x.cut((x.a+x.b)/2)


def maximize_state(y,s=IX):
    # Guaranteed lower price of A (negative x at the final point). A direction
    # may turn inward by at most 18° from its actual heading.
    ax,ay,u,v,bx,by,a,b=y
    return ax+u+s,ay+v,bx+a+s,by+b


def final_vector(p,t=200):
    a=grid(I(t)/sqrt(1+p.sq()))
    return grid(a*(COS+p*SIN)),grid(a*(p*COS-SIN))


def reverse_blocked(r):
    # If the low angle is >=6.5° (or >=7.5° on the positive side), it cannot
    # beat the low B shield even with free last controls.
    def low(a,s,depth=0):
        st=first(6,a)
        ax,ay,u,v,bx,by,w,z=st
        x,y,A,B=maximize_state(st,s)
        dx,dy=final_vector(a)
        # A free terminal horizontal velocity can be increased by changing
        # angle. Couple it with integer vertical displacement, as in §2.
        maxdown=min(0,int(dy.rnd().a))
        tests=[]
        for k in range(maxdown,1):
            q=max(0,F(-2*k-1,2))
            X=math.isqrt(int(4*(40000-q*q)))
            top=(X+1)//2
            tests.append((x.b+top)**2+(y.a+k)**2-6764**2)
        if (bx-ax).a>800 and (u+200).b<w.a and x.b<-200 and min(tests)>cost(A,B).b and cost(A,B).b<=60000:
            r["low_blocked"]+=1
            assert A.a>=225 and B.a>6700
            return
        if depth>28:raise ArithmeticError("low",a,s,st,tests[-1],min(tests),cost(A,B))
        if s.width()>0:
            for j in range(int(s.a),int(s.b)+1):low(a,I(j),depth+1)
        else:
            for t in sub(a):low(t,s,depth+1)
    low(I(slope(L6).a,slope(36).b),I(-D,0))
    low(I(slope(F(15,2)).a,slope(36).b),I(1,D))
    # Conversely any high-angle H record beyond the first 41 cannot be
    # compensated by this pod. A single supported reverse test suffices.
    def highbad(a,depth=0):
        try:
            st=first(200,a,20*SIN,20*COS,False)
            ax,ay,u,v,bx,by,w,z=st
            x,y,A,B=maximize_state(st,IX)
            dx,dy=final_vector(a)
            prices=[]
            for g in range(min(0,int(dy.rnd().a)),1):
                q=max(0,F(-2*g-1,2))
                top=(math.isqrt(int(4*(40000-q*q)))+1)//2
                prices.append((x.b+top)**2+(y.a+g)**2-6764**2)
            if ((bx-ax).a>800 and (u+200).b<w.a and x.b<-200 and min(prices)>60000):
                r["high_blocked"]+=1
                return
        except (ValueError,AssertionError,Empty):pass
        if depth>30:raise ArithmeticError("high",a)
        for t in sub(a):highbad(t,depth+1)
    highbad(I(GOOD,slope(36).b))


@lru_cache(None)
def limit_states():
    # All high-pod possibilities before the cutoff. Prove that only these
    # 41 of the 456 public records can occur there, and give an integer witness for each.
    available=high()
    h={k:p for k,p in available.items()if p<=64545}
    for k in available:
        if k[:5]==(4,-766,6798,-304,27):
            assert k in records_with_label(4,P0)
            h[k]=64545
    assert len(h)==41
    def cover(c,a,depth=0):
        st=first(200,a)
        if sum(x.width()for x in st)<14 and all((c,*k)in h for k in records(st)):return
        if depth>26:raise ArithmeticError(c,a)
        for t in sub(a):cover(c,t,depth+1)
    for c in range(5):
        cover(c,I(max(0,slope(F(2*c-1,2)).a),min(GOOD,slope(F(2*c+1,2)).b)))
    assert all(k[5:]==(232,6763,67,-1)for k in h)
    return h


@lru_cache(None)
def small(pod):
    return orient(pod,limit_states())


def records_with_label(c,p):
    return [(c,*v)for v in records(first(200,I(p)))]


def low_win(angle,r,den=HQ):
    # Positions shifted together by s. B shields this side; its second mass does not matter.
    p=I(F(angle,den))
    st=first(6,p)
    ax,ay,u,v,bx,by,w,z=st
    dx,dy=final_vector(p,199 if p.b<F(2,100)else 200)
    assert (bx-ax).a>800 and (u+200).b<w.a
    lo=0 if p.b<=F(1,10)else 1
    gaps=[]
    for s in range(-D if lo==0 else 1,D+1):
        x,y,A,B=maximize_state(st,I(s))
        aa=cost(x+dx.rnd(),y+dy.rnd())
        bb=cost(A,B)
        assert aa.b<bb.a<=bb.b<60000,(p,s,aa,bb)
        gaps.append(int(bb.a-aa.b))
    r["low_reverse"]+=1
    return min(gaps)


def dangerous(r):
    # What B must have done to beat one of the three core first headings
    # with a canonical high partner. Contact and two normal turns were
    # already excluded in the tilted proof.
    def search(z,u,depth=0):
        try:
            u=u.clamp(I(-z.b*SIN.b,z.b*SIN.b))
            w=I(z.a*COS.a,z.b).clamp((z.sq()-u.sq()).sr())
            req=(640000-(w-12-V).sq()).sr()
            u=u.clamp(I(req.a-800+P.a,500))
            w=w.clamp((z.sq()-u.sq()).sr())
            if z.a>=20 and z.b<=29 and u.a>=F(57,10):
                r["threat_boxes"]+=1;return
            state=I(-844)+IX,I(6776),240+P,V,I(196)+IX,I(6764),u,w
            ay=step1(state,1,None,False)
            ss=[]
            for case in ["free","touch","hit"]:
                try:ss.append(second(ay,1,10,case))
                except Empty:pass
            if all(q is not None and q[0].b<59973 and q[1].a>q[0].b for q in ss):
                r["not_threat"]+=1;return
        except Empty:
            r["threat_excluded"]+=1;return
        if depth>32:raise ArithmeticError(z,u,ss)
        if z.width()>u.width():
            t=(int(z.a)+int(z.b))//2
            search(I(z.a,t),u,depth+1);search(I(t+1,z.b),u,depth+1)
        else:
            for b in sub(u):search(z,b,depth+1)
    search(I(0,200),I(-64,64))


def high_check(r,need_small):
    # Cover ALL pressure directions. Either the B-side final price is >60,000,
    # or the selected 41 A high representatives beat the reverse B low shield.
    def test(p,z,x,depth=0):
        try:
            x=x.clamp(I(F(57,10),z.b*SIN.b))
            w=(z.sq()-x.sq()).sr()
        except Empty:return
        try:
            st=first(200,p,x,w,False)
            ax,ay,u,v,bx,by,b,g=st
            # Even at a maximum reverse acceleration of B the two cannot meet on 499.
            sep=(bx-ax).a>800 and (bx+b-120-ax-u-200).a>800
            X,Y,B,C=maximize_state(st,IX)
            if sep and cost(B-120,C).a>60000 and B.a>120 and C.a>5000:
                if not need_small:
                    r["high_other"]+=1;return
                dx,dy=final_vector(p)
                if all(cost(ax+u+dx.rnd()-s,ay+v+dy.rnd()).b<(234+s)**2
                       for s in SHIFT):
                    r["high_can_carry"]+=1;return
        except (ValueError,AssertionError,Empty):pass
        if depth>35:raise ArithmeticError("bounded",p,z,x,need_small)
        scores=[200*p.width(),z.width(),x.width()]
        i=scores.index(max(scores))
        if i==1:
            t=(int(z.a)+int(z.b))//2
            test(p,I(z.a,t),x,depth+1);test(p,I(t+1,z.b),x,depth+1)
        elif i==0:
            for k in sub(p):test(k,z,x,depth+1)
        else:
            for k in sub(x):test(p,z,k,depth+1)
    test(I(0,P0 if need_small else slope(36).b),I(20,29),I(F(57,10),10))


def low_shield_prices():
    # All angles on f=6, B immobile post-hit. A can rely on this lower bound
    # even when the first shield used a different steering target.
    def audit(p):
        st=first(6,p)
        ax,ay,u,v,bx,by,b,g=st
        if ((bx-ax).a>800 and (u+200).b<b.a and (by+g).a>=6764 and (bx+b).a>=234):return 1
        if p.width()<F(1,10**8):raise ArithmeticError(p,st)
        return sum(audit(k)for k in sub(p))
    return audit(I(0,slope(36).b))


def limits22(r):
    # The strongest third adversarial test for arbitrary initial A directions.
    states={(*p[:4],I(202),I(6785),I(5),I(17))for p in low_approaches(6,20)}
    u,w=vec(3,10,22)
    assert u.a>6 and u.rnd()==I(6) and w.rnd()==I(21)
    assert (F(17,20)*u).trunc()==I(5) and (F(17,20)*w).trunc()==I(17)
    for d in SHIFT:
        check_low(6,r,22,52309-1826*d+d*d,d,states)
        check_low(6,r,22,shield_risk(d)+1,d,states,angle_floor=F(49,100))


@lru_cache(None)
def run():
    r=Counter()
    reverse_blocked(r)
    q=limit_states()
    r["low_shield"]=low_shield_prices()
    dangerous(r)
    high_check(r,False)
    high_check(r,True)
    limits22(r)
    return dict(counts=dict(r),good=[len(small(i))for i in range(2)],all=[len(orient(i,high()))for i in range(2)])


if __name__=="__main__":
    if not __debug__:raise SystemExit("Keep assertions")
    print(run())
