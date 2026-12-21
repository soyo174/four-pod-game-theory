"""Projection of a pure two-turn win onto A's first thrust pair.
The initial heading in each lane is exact. Use all legal A directions and
commands in the converse; response witnesses depend only on the thrust label.
"""
from contact_bounds import *
from match_menu import SIN,COS,precise_evade,shield,split
from collections import Counter
from steering import HERE
import csv,io


def cost(x,y):
    return x.sq()+y.sq()-6764**2


def center_distance(ax,ay,u,v):
    """Minimum final squared distance if no further collision is possible.
    Includes zero thrust or shield. The horizontal displacement is negative
    after adding any last thrust. The last outward angle is at least -18.
    """
    x=ax+u
    y=ay+v
    assert x.b<-200 and y.a>1000
    results=[]
    for r in range(-62,1):
        jy=Q(2*r+1,2) if r<0 else Q(0)
        jx=down(sqhi(40000-jy*jy)+Q(1,2))
        results.append((x.b+jx)**2+(y.a+r)**2-6764**2)
    return min(results)


def check_shield_first(i,rpt,track_offset=0,limits=None):
    targetA,targetB=shield(i)
    lower=targetA if 122<=i<=128 else targetB+1
    if limits is not None:lower,targetB=limits
    def audit(g,depth):
        b=(i*i-g.sq()).sr().clamp(I(i*cosine(36)[0],i))
        z=I(-844),I(6776),240+b,g,I(196),I(6764),I(0),I(0)
        assert ((800-b).sq()+(12+g).sq()).b<640000
        ax,ay,u,v,bx,by,f,h=step1(z,10,UNIT,False)
        if track_offset:
            ax+=track_offset
            bx+=track_offset
        if (bx-ax).a>800 and u.b+200<f.a and (ax+u).b<-200:
            best=center_distance(ax,ay,u,v)
            q=cost(bx+f,by+h)
            assert min((by+h).a,(ay+v-62).a)>2000
            if best>=lower and q.b<=targetB:
                rpt["shield_boxes"]+=1;rpt["max_depth"]=max(rpt["max_depth"],depth)
                return
        if depth>30:
            raise ArithmeticError(i,g,z,(ax,ay,u,v,bx,by,f,h),lower,targetB)
        for s in split(g):audit(s,depth+1)
    audit(I(0,i*sine(36)[1]),0)


def last_shield(z,m,n=10,force_hit=False):
    """Final hit against B SHIELD, or with A SHIELD. Both have positive
    relative approach in x in the small boxes used, subject to the tests below.
    """
    ax,ay,u,v,bx,by,f,g=z
    D,Y=bx-ax,by-ay
    s,w=u-f,g-v
    assert D.a>0 and s.a>0
    k=D.sq()+Y.sq()-640000
    if k.a<=0 and not force_hit:
        r=I(LOW,800).clamp((D.sq()+Y.sq()).sr())
        h,q=cap_norm(D/r,Y/r)
        time=I(0)
        delta=(R-r)/2+EPS
    else:
        time=UNIT
        for _ in range(10):
            h,q=cap_norm((D-s*time)/800,(Y+w*time)/800)
            time=time.clamp(((D-800*h)/s).grid())
        delta=I(EPS)
    mu=ONE/m+ONE/n
    j0=(s*h-w*q)/mu
    j=I(j0.a+max(j0.a,120),j0.b+max(j0.b,120)).grid()
    xa=ax+u-h*(delta+j*(1-time)/m)
    ya=ay+v-q*(delta+j*(1-time)/m)
    xb=bx+f+h*(delta+j*(1-time)/n)
    yb=by+g+q*(delta+j*(1-time)/n)
    assert min(ya.a,yb.a,(ay+v*time).a,(by+g*time).a)>1200
    return cost(xa.rnd(),ya.rnd()),cost(xb.rnd(),yb.rnd())


def low_approaches(i,fee):
    """All post-498 states for the adversarial outward thrust at 18 degrees."""
    b=fee*SIN;w=fee*COS
    ret=set()
    def calculate(a,h):
        state=I(-844),I(6776),240+a,h,I(196),I(6764),b,w
        assert ((800+b-a).sq()+(w-h-12).sq()).a>640000
        assert ((800+b-a)*(240+a-b)-(w-h-12)*(w-h)).a>0
        st=step1(state,1,None,False)
        from itertools import product
        for s in product(*(range(int(r.a),int(r.b)+1) for r in st)):
            ret.add(tuple(I(k)for k in s))
    if not i:calculate(I(0),I(0))
    else:
        for j in range(256):
            h=I(Q(i*j,256),Q(i*(j+1),256))
            if h.a>i*sine(36)[1]:continue
            a=(i*i-h.sq()).sr().clamp(I(i*cosine(36)[0],i))
            calculate(a,h)
    return ret


def check_low(i,rpt,fee=None,blocked_cost=None,track_offset=0,states=None,angle_floor=0,angle_ceiling=36):
    if fee is None:fee=(0,4,7,10,13,17,20)[i]
    if states is None:states=low_approaches(i,fee)
    rpt["low_states"]+=len(states)
    def test(z,m,b,g,d):
        try:
            sa=Q(18)-angle_floor
            g=g.clamp(I(-b.b*sine(sa)[1]/cosine(sa)[0],200))
            b=b.clamp(I(max(0,-g.b*cosine(sa)[1]/sine(sa)[0]),200))
        except Empty:return
        ax,ay,u,v,bx,by,f,h=z
        x,y=u+b,v+g
        assert ((bx+f-ax-x).sq()+(by+h-ay-y).sq()).b<640000
        a,q=last_shield((ax,ay,x,y,bx,by,f,h),m)
        if blocked_cost is not None:
            good=a.a>=blocked_cost
        elif i<3:
            good=a.a>q.b and (i!=0 or q.b<=119425)
        else:
            good=a.a>=(119426 if i<6 else 79137)
        if good:
            rpt["low_boxes"]+=1
            rpt["max_depth"]=max(d,rpt["max_depth"])
            return
        if d>28 or b.width()+g.width()==0:
            raise ArithmeticError(i,z,m,b,g,a,q)
        if b.width()>=g.width():
            for e in split(b):
                try:p=g.clamp(I(-(40000-e.sq()).sr().b,(40000-e.sq()).sr().b))
                except Empty:continue
                test(z,m,e,p,d+1)
        else:
            for e in split(g):
                try:p=b.clamp(I(0,(40000-e.sq()).sr().b))
                except Empty:continue
                test(z,m,p,e,d+1)
    for z in states:
        if track_offset:
            z=list(z)
            z[0]+=track_offset
            z[4]+=track_offset
        test(z,10,I(0),I(0),0)
        test(z,1,I(0,200),I(-200*sine(Q(18)-angle_floor)[1],200*sine(angle_ceiling+18)[1]),0)
    return len(states)


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    rpt=Counter()
    for i in range(7):
        print(i,check_low(i,rpt),rpt)
    for i in range(122,201):check_shield_first(i,rpt)
    print(rpt)
