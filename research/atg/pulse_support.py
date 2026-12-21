"""Sharp dust-sized angular cutoffs and a six-plan covering strategy.
All proofs are interval or integer comparisons. Decimal text is display only.
"""
from collections import Counter
from itertools import product
from functools import lru_cache
from math import isqrt
from fractions import Fraction as F
from contact_bounds import I,Empty,UNIT,step1,last,initial,Q
from match_menu import SIN,COS,split
from free_projection import check_low,check_shield_first,low_approaches
from private_angles import fs
from open_finish import sine,cosine
from pulse_physics import D,GOAL,THREAT,IX,shield,evade
from verify_words import vector_angle

TARGETS={20:(237974,2093),21:(313001,3160)}
TESTS={20:(121707,389224),21:(256328,866201)}
BANDS={20:(F(50,100),F(51,100)),21:(F(57,100),F(59,100))}
SHIFT=range(-D,D+1)
AIMLIMIT=(2**20-1)-8196


def root(k):
    den=10**40
    q=isqrt(k*den*den)
    return I(F(q,den),F(q+1,den))


def vec(x,y,z):
    h=root(x*x+y*y)
    return I(x*z)/h,I(y*z)/h


def ok(z,p,q,wide=True):
    # A valid attacking direction must have strict no-contact for all A choices.
    a=(1600 if wide else 1588)*q-24*p
    c=(9492 if wide else 9420)-z*z
    return a>0 and (a*z)**2>c*c*(p*p+q*q)


def count_rect(k,q,a,b,strict=False,shift=0):
    # Number of targets with positive horizontal offset and local slope <= k/q.
    # If strict, count only slopes below k/q. The lower endpoint a is negative.
    dx=AIMLIMIT-shift
    t=min(dx,((b+1)*q-1+int(strict))//k)
    return dx*(1-a)+(dx-t)*b+fs(t,q,k,k-int(strict))


def target_limits(sign):
    y=5000+sign*6764
    a,b=sorted([sign*(-2**20-y),sign*(2**20-1-y)])
    return a,b


def boundary(z,sign,wide,shift=0):
    a,b=target_limits(sign)
    q=2**85
    l,r=3*q,4*q
    assert ok(z,l,q,wide)and not ok(z,r,q,wide)
    while r-l>1:
        m=(l+r)//2
        if ok(z,m,q,wide):l=m
        else:r=m
    lo=count_rect(l,q,a,b,False,shift)
    hi=count_rect(r,q,a,b,True,shift)
    assert lo==hi
    return lo,F(l,q),F(r,q)


def gap_first(X,Y,ua,va):
    return (800+X-ua).sq()+(Y-12-va).sq()-640000


def shield_risk(s):
    return (299-s)**2-27052


def possibilities(z):
    # A state possibilities are independent of the free motion of B.
    tmp=low_approaches(6,20)
    r=set()
    for st in tmp:
        for g in ([16] if z==20 else [16,17]):
            r.add((*st[:4],I(202),I(6763+z),I(5),I(g)))
    return r


def critical():
    r=Counter();bounds=[];pivots=[]
    # A small-angle case: contact is inevitable for B strengths <=19.
    assert (794+19*SIN.b)**2+144<640000
    for s in SHIFT:
        check_shield_first(200,r,-s,(THREAT+1,shield_risk(s)))
        assert shield(200,-s,-s)[1]==shield_risk(s)
    # A first thrust 6, B 22 or more, no hit then shield.
    evade(True,r,z=I(22,200),cap_equal=True)
    for z in [20,21]:
        a,b=TARGETS[z]
        assert a+14600<2**20 and b+14600<2**20
        h=vector_angle(a,b);j,k=BANDS[z]
        assert j<h[0]<=h[1]<k
        ua,va=vec(a,b,6)
        # Increasing r in (3,4) decreases u and increases w.
        # The distance from our tilted direction strictly decreases there.
        # More broadly, a first miss by the right-aim witness has u>5.9.
        assert 1588*F(59,10)-24*z*COS.a<9420-z*z
        assert 3*SIN.b<COS.a and 7*SIN.a>2
        u=I("5.9",z*SIN.b)
        w=(z*z-u.sq()).sr()
        assert u.rnd()==I(6) and (u*F(17,20)).trunc()==I(5)
        assert w.rnd()==I(z-1)
        assert (w*F(17,20)).trunc().a>=16 and (w*F(17,20)).trunc().b<=(16 if z==20 else 17)
        assert (800-6)*200>200*30  # horizontal closing dominates the y contribution
        assert 240-22>200
        # Collision bands from a legal target just beyond the universal boundary.
        x,y=TESTS[z]
        X,Y=vec(x,y,z)
        assert gap_first(X,Y,ua,va).b<0
        assert gap_first(X,Y,6,0).a>0
        for t in (j,k):
            g=gap_first(X,Y,6*I(*cosine(t)),6*I(*sine(t)))
            assert g.a>0
        assert (Y-12).a*cosine(j)[0]>(800+X.b)*sine(j)[1]
        assert (Y-12).b*cosine(k)[1]<(800+X.a)*sine(k)[0]
        for sign in [-1,1]:
            low,high=target_limits(sign)
            assert low<=y<=high and x<=AIMLIMIT-D
            U,l,h=boundary(z,sign,True)
            C,_,_=boundary(z,sign,False)
            # A single small tilt forces contact for EVERY target lost in the gap.
            # Pick a rational just above the threshold, with the same count below it.
            q=10**14
            p=int(h*q)+1
            by_shift=[]
            for d in SHIFT:
                UU,_,_=boundary(z,sign,True,d)
                CC,_,_=boundary(z,sign,False,d)
                assert count_rect(p,q,low,high,True,d)==UU
                by_shift.append(dict(shift=d,canonical_count=CC,universal_count=UU,difference=CC-UU))
            assert by_shift[D]["universal_count"]==U and by_shift[D]["canonical_count"]==C
            xx,yy=vec(q,p,z)
            assert gap_first(xx,yy,ua,va).b<0
            assert (800-6)*3>(21-12)
            bounds.append(dict(fee=z,sign=sign,canonical_count=C,universal_count=U,difference=C-U,
                               above=[p,q],tilt_clearance=str(-gap_first(xx,yy,ua,va).b),
                               by_shift=by_shift,root_low=str(l),root_high=str(h),tilt=[a,b],test=[x,y]))
        states=possibilities(z)
        for s in SHIFT:
            if z==20 or s<=2:
                check_low(6,r,z,shield_risk(s)+1,s,states)
            for g in ([16]if z==20 else [16,17]):
                st=I(-598+s),I(6776),I(209),I(0),I(202+s),I(6763+z),I(5),I(g)
                assert ((st[4]-st[0]).sq()+(st[5]-st[1]).sq()).a>640000
                assert ((800+5-209-189)**2+100**2)<640000
                p,q=last(2,st,1,10,"hit",True,True,final_thrust=199)
                assert p.a==p.b and q.a==q.b
                diff=int(p.a)-shield_risk(s)
                assert diff==(16788 if z==20 else 3373)-1228*s,(z,g,s,diff)
                pivots.append([z,g,s,int(p.a),shield_risk(s),diff])
    check_low(6,r,22,62350,0,angle_floor=F(49,100))
    return dict(stats=dict(r),bounds=bounds,pivots=pivots)


# The tilted candidates have a first angle at most .60 degrees.
P=I(6*cosine(F(3,5))[0],6)
V=I(0,6*sine(F(3,5))[1])
Y18=F(87,5)
P2=(I(199*cosine(18)[0],199*cosine(Y18)[1]),I(-199*sine(18)[1],-199*sine(Y18)[0]))


def first(x,u,w):
    return I(-844)+x,I(6776),I(240)+P,V,I(196)+x,I(6764),u,w


def second(st,m,n,case,e=None):
    return last(2,st,m,n,case,True,True,e,final_vector=P2)


def ordinary(t,n,case,e,r,x=IX,u=I(-64,64),w=I(0,200),depth=0):
    # B ordinary, with first hit, or both ordinary.
    try:
        u=u.clamp(I(-F(34,100)*w.b,F(34,100)*w.b))
        s=step1(first(x,u,w),1,t,case=="touch")
        z=second(s,1,n,case,e)
        if z is not None:
            a,b=z
            if a.b<b.a and a.b<GOAL:
                r["ordinary"]+=1;r["depth"]=max(r["depth"],depth)
                return
    except Empty:
        r["empty"]+=1;return
    vs=[x,u,w,t]
    widths=[v.width() if v else 0 for v in vs]
    widths[-1]*=550 if case!="touch" else 0
    j=widths.index(max(widths))
    if depth>35:raise ArithmeticError(vs,z,n,case)
    for p in split(vs[j],j==0):
        h=vs.copy();h[j]=p
        ordinary(h[3],n,case,e,r,*h[:3],depth+1)


def tilt_escape(r,x=IX,z=I(0,200),u=I(-64,64),depth=0):
    # B first avoids contact then shields. Here it suffices to beat the same lane.
    try:
        u=u.clamp(I(-SIN.b*z.b,SIN.b*z.b))
        w=I(z.a*COS.a,z.b).clamp((z.sq()-u.sq()).sr())
        req=(640000-(w-12-V).sq()).sr()
        u=u.clamp(I(req.a-800+P.a,500))
        w=w.clamp((z.sq()-u.sq()).sr())
        st=step1(first(x,u,w),1,None,False)
        ss=[]
        for case in ["touch","hit","free"]:
            try:
                val=second(st,1,10,case)
                if val is None:raise ArithmeticError(st)
                ss.append(val)
            except Empty:pass
        if all(a.b<b.a for a,b in ss):
            r["escape"]+=1;r["depth"]=max(r["depth"],depth);return
    except Empty:r["empty"]+=1;return
    vals=[x,z,u]
    j=max(range(3),key=lambda j:vals[j].width())
    if depth>32:raise ArithmeticError(vals,ss)
    for v in split(vals[j],j<2):
        h=vals.copy();h[j]=v
        tilt_escape(r,*h,depth+1)


def tilted():
    r=Counter()
    for t in (UNIT,None):
        for n in (1,10):
            if t is None and n==10:continue
            for case in ("touch","hit","free"):
                es=[None]if t is not None else [(I(-38,38),I(0,50)),(I(-120,120),I(50,200))]
                for e in es:ordinary(t,n,case,e,r)
    tilt_escape(r)
    for s in SHIFT:
        st=step1(first(I(s),I(0),I(0)),10,UNIT,False)
        assert st[4].a-st[0].b>800 and st[2].b+200<st[6].a
        a,b=second(st,10,10,"free")
        assert a.b<min(b.a,GOAL)
    return dict(r)


@lru_cache(None)
def run():
    d=critical()
    return dict(critical=d,tilted=tilted())


if __name__=="__main__":
    if not __debug__:raise SystemExit("Keep assertions")
    d=run()
    print(d["critical"]["stats"])
    print(d["critical"]["bounds"])
    print(d["tilted"])
