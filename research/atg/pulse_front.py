"""Full-support payoff frontier. Verify all physical price ranges against ordinary B commands."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
from math import comb,log2
from contact_bounds import I,Empty,UNIT,step1,last
from open_finish import cosine,sine
from match_menu import SIN,COS
from pulse_physics import D,IX
from pulse_records import first,slope,high,HQ,oriented_high
from pulse_reverse import sub,final_vector,maximize_state,P0
from pulse_final import counts
from pulse_history import backward


def components(z,u,group):
    u=u.clamp(I(-z.b*SIN.b,z.b*SIN.b))
    if group=="quiet":
        assert z.b<=24
        if z.a>=20:u=u.clamp(I(-10,"5.7"))
    if group=="attack"and z.b<=24:u=u.clamp(I("5.7",10))
    w=I(z.a*COS.a,z.b).clamp((z.sq()-u.sq()).sr())
    return u,w


def ranges(group):
    if group=="quiet":return [(I(0,19),I(-6,6)),(I(20,24),I(-8,"5.7"))]
    return [(I(20,24),I("5.7",8)),(I(25,200),I(-64,64))]


def bcube(v,axis,fn,depth):
    x=v[axis]
    if axis==1:
        m=(int(x.a)+int(x.b))//2
        seq=[I(x.a,m),I(m+1,x.b)]
    else:seq=sub(x)
    for u in seq:
        w=v.copy();w[axis]=u;fn(*w,depth+1)


def high_envelope(group,hdeg,price,r,small=False):
    """Exact 498 hit. Bound all B continuations, including two-turn steering."""
    name=group+str(hdeg)+("_carry"if small else "_B")
    def audit(p,z,u,depth=0):
        try:u,w=components(z,u,group)
        except Empty:return
        try:
            st=first(200,p,u,w,False)
            ax,ay,v,t,bx,by,b,g=st
            sep=(bx-ax).a>800 and (bx+b-120-ax-v-200).a>800
            X,Y,B,C=maximize_state(st,IX)
            # Added ordinary thrust (q,h) has q>=-.75h. Horizontal position
            # stays positive. Minimum B distance at h=0, including rounding.
            worst=(B.a-1)**2+C.a**2-6764**2
            if sep and B.a>120 and C.a>=5000 and B.b<1500 and worst>price:
                if not small or all((ax.a+v.a+final_vector(p)[0].rnd().a-s)**2
                                    +(ay.b+t.b+final_vector(p)[1].rnd().b)**2-6764**2<(234+s)**2
                                    for s in range(-D,D+1)) and X.b<-200:
                    r[name]+=1
                    r["high_depth"]=max(depth,r["high_depth"])
                    return
        except (Empty,ValueError,AssertionError):pass
        if depth>40:raise ArithmeticError(name,p,z,u,w)
        weights=[320*p.width(),z.width(),u.width()]
        bcube([p,z,u],weights.index(max(weights)),audit,depth)
    for z,u in ranges(group):
        audit(I(0,P0 if small else slope(F(str(hdeg))).b),z,u)


def high_bounds():
    r=Counter()
    high_envelope("attack",36,300000,r)
    high_envelope("attack",4,60000,r,True)
    high_envelope("quiet",36,-235000,r)
    high_envelope("quiet",14,155000,r)
    high_envelope("quiet",23,-40000,r)
    return dict(r)


def low_envelope(group,ang,tlast,cap,r,only_hit=False):
    """A6 score bounds against all final commands. The minor and evade tests are
    combined; a first hit honours the late-recontact test of the main proof."""
    p=I(6*cosine(ang)[0],6)
    v=I(0,6*sine(ang)[1])
    s=F(18)-ang
    final=(I(tlast*cosine(18)[0],tlast*cosine(s)[1]),
           I(-tlast*sine(18)[1],-tlast*sine(s)[0]))
    name=group+"_"+str(ang)+"_"+str(tlast)+("_hit"if only_hit else "")
    cases=["touch","hit","free"]
    # In Q the first free endpoint necessarily overlaps, for the whole angle range.
    if group=="quiet":
        assert (800-p.a+max(18*SIN.b,F("5.7")))**2+13**2<640000
        assert (800-p.a+19*SIN.b)**2+7**2<640000 and 19*COS.a>13
    def test(time,n,case,extra):
        def audit(pod,z,u,t=UNIT,depth=0):
            try:
                u,w=components(z,u,group)
                if not time:
                    req=(640000-(w-12-v).sq()).sr()
                    u=u.clamp(I(req.a-800+p.a,500))
                st=I(-844)+pod,I(6776),240+p,v,I(196)+pod,I(6764),u,w
                st=step1(st,1,t if time else None,case=="touch")
                sc=last(2,st,1,n,case,True,True,extra,final_vector=final)
                if sc is not None:
                    a,b=sc
                    if a.b<cap and a.b<b.a:
                        r[name]+=1
                        r["low_depth"]=max(depth,r["low_depth"])
                        return
            except Empty:
                r["excluded"]+=1;return
            if depth>38:raise ArithmeticError(name,pod,z,u,t,time,n,case,extra,sc)
            vlist=[pod,z,u,t]
            widths=[pod.width(),z.width(),u.width(),t.width()*500 if time and case!="touch"else 0]
            i=widths.index(max(widths))
            if i==0:
                m=int((pod.a+pod.b)//2)
                for g in [I(pod.a,m),I(m+1,pod.b)]:audit(g,z,u,t,depth+1)
            else:bcube(vlist,i,audit,depth)
        for z,u in ranges(group):audit(IX,z,u)
    for time,n,case in product([True,False],[1,10],cases):
        if (only_hit or group=="quiet")and not time:continue
        if n==10:
            test(time,n,case,None)
        else:
            if group=="quiet" and case=="hit":
                for j in range(0,200,10):
                    a=min(120,F(3*(j+10),4),I(40000-j*j).sr().b)
                    for start in range(-120,120,10):
                        lo,hi=max(-a,start),min(a,start+10)
                        if lo<=hi:test(time,n,case,(I(lo,hi),I(j,j+10)))
            else:
                for e in [(I(-38,38),I(0,50)),(I(-120,120),I(50,200))]:
                    test(time,n,case,e)


def low_bounds():
    r=Counter()
    a=F(6,10)
    for g,h,t,p,j in [
        ("attack",a,199,-45000,True),("attack",a,199,155000,False),
        ("attack",F("3.51"),200,300000,False),
        ("quiet",a,199,-235000,False),("quiet",F("4.81"),200,-45000,False),
        ("quiet",F("6.51"),200,60000,False)]:
        low_envelope(g,h,t,p,r,j)
    return dict(r)


def inventory():
    g=high()
    return [sum(F(v,HQ)<slope(k).a for c,v in g.items())for k in (14,23)]


def shield_bounds():
    from pulse_final import QUICK
    from pulse_support import TARGETS
    from free_projection import cost
    from pulse_reverse import first
    limits={"4":F("3.51"),"5b":F("4.81"),"7":F("6.51")}
    for k,(x,y) in list(QUICK.items())+[("1",TARGETS[21])]:
        p=I(F(y,x))
        if k in limits:assert p.b<slope(limits[k]).a
        if k in ("0","1","2","3","4","360"):
            st=first(6,p)
            dx,dy=final_vector(p,199 if k in ("0","1","360")else 200)
            a,b,u,v=maximize_state(st)
            assert cost(a+dx.rnd(),b+dy.rnd()).b<-45000
    return True


def near_right():
    # A0: a direction physically almost identical to due east but reading 360.
    # Against ordinary first, no impact, then SHIELD for z>=22.
    from pulse_support import SHIFT,shield_risk
    from match_menu import split
    a=I(F(1,HQ))
    b=I(6)/(1+a.sq()).sr()
    v=b*a
    final=final_vector(a,199)
    r=Counter()
    def audit(x=IX,z=I(22,200),u=I(-64,64),depth=0):
        try:
            u=u.clamp(I(-SIN.b*z.b,SIN.b*z.b))
            w=I(z.a*COS.a,z.b).clamp((z.sq()-u.sq()).sr())
            req=(640000-(w-12-v).sq()).sr()
            u=u.clamp(I(req.a-800+b.a,500))
            w=w.clamp((z.sq()-u.sq()).sr())
            z1=I(-844)+x,I(6776),240+b,v,I(196)+x,I(6764),u,w
            st=step1(z1,1,None,False)
            scores=[]
            for case in ("touch","hit","free"):
                try:
                    sc=last(2,st,1,10,case,True,True,final_vector=final)
                    assert sc is not None
                    scores.append(sc)
                except Empty:pass
            if all(p.b<q.a and p.b<59973 for p,q in scores):
                r["near_right"]+=1
                return
        except Empty:
            r["infeasible"]+=1
            return
        args=[x,z,u]
        i=max(range(3),key=lambda t:args[t].width())
        if depth>35:raise ArithmeticError(x,z,u)
        for subbox in split(args[i],i<2):
            h=args.copy();h[i]=subbox
            audit(*h,depth+1)
    audit()
    # z=21, d>=3. No hit implies u>5.9, hence the same rounded state as due east.
    assert (800+F('5.9')-b.a)**2+9**2<640000
    for d in (3,4):
        for g in (16,17):
            st=I(-598+d),I(6776),I(209),I(0),I(202+d),I(6784),I(5),I(g)
            a0,b0=last(2,st,1,10,"hit",True,True,final_vector=final)
            assert a0.b<min(b0.a,shield_risk(d))
            assert a0.b-shield_risk(d)==3373-1228*d
    return dict(r)


def constructing(total):
    from pulse_final import QUICK,HARD,many,eligible_k
    from pulse_reverse import small
    m=counts()
    rc=[{},{}]
    for pod,s in product((0,1),range(-D,D+1)):
        h=oriented_high(1-pod)
        C=small(1-pod)
        assert len(h)==456+pod and len(C)==41+pod
        rows=Counter()
        for k in [*QUICK,*HARD]:
            if not eligible_k(k,s,pod):continue
            g=h if many(k,s) else C
            for n,w in enumerate(sorted(g)):
                t=k
                if k=="1":t="a20" if n<228 or s>2 else "a21"
                if k in ("0","360") and w[5:]==(232,6763,67,-1):t="good0"
                rows[t]+=1
        assert sum(rows.values())==m[pod][s] and rows["good0"]==(2-pod)*(66+pod)
        extra=total-m[pod][s]
        assert extra>=0
        attack=min(rows["a20"],rows["a21"] if s<=2 else rows["a20"],rows["good0"]+extra)
        assert attack>=min((total-4218)//3,total-4674)
        assert sum(rows[k]for k in ("0","360","good0","a20","a21","2","3","4"))==(6-pod)*len(h)
        rc[pod][s]=dict(needed=m[pod][s],extra=extra,attack=attack)
    n14,n23=inventory()
    assert n14>=160 and n23>=260
    rows=[]
    for j,s in product((0,1),range(-D,D+1)):
        # Low side is at s in the first orientation. Interchanging lanes
        # changes it to -s. The counts below only use disjoint rows.
        e,f=rc[j][s]["extra"],rc[1-j][-s]["extra"]
        h,k=456+j,457-j
        ss=(6-j)*h+(5+j)*k+e+f
        qu=(9-j+(s>0))*h+e
        assert qu==total-(6 if s in (1,2) else 4 if s>2 else 5)*(41+j)
        lower={
          "UU":ss,"SS":ss,
          "QQ":(3-j)*h+(2+j)*k+10*260+e+f,
          "QS":(8-j)*h+(5+j)*260+e+f,
          "QU":qu+(2+j)*160+f,
          "US":total+rc[j][s]["attack"]}
        assert min(lower.values())>=total+min((total-4218)//3,total-4674),(s,j,lower)
        rows.append(lower)
    return dict(plans=rc,guaranteed={k:min(r[k] for r in rows)for k in rows[0]})


def frontier():
    m=counts();R=backward();base=R*2**81
    support=2**72*R*sum(comb(8,k)*(m[0][4-k]+m[1][k-4])for k in range(9))
    assert max(max(x.values())for x in m.values())==4806
    assert m[0][1]-456-132==4218 and m[0][1]-132==4674
    samples=[]
    for den in (0,48060,10000,5000,4902,4850,4806):
        j=F(1,den)if den else F(0)
        p=min(F(2,3)-703*j,1-2337*j)
        assert p==F(1,2)+min((1-4218*j)/3,1-4674*j)/2
        if den in (4902,4806):
            d=constructing(den)
            assert F(min(d["guaranteed"].values()),2*den)==p
        else:d=None
        samples.append(dict(eta=str(j),p=str(p),prob=float(p),evidence=d))
    assert F(2,3)-F(703,4902)==1-F(2337,4902)
    assert 2*(F(samples[-1]["p"])-F(1,2))==F(132,4806)
    return dict(reference=str(F(1,base)),rho_max=str(F(1,base*4806)),rho_float=1/(base*4806),
                breakpoint=str(F(1,base*4902)),min_support=str(support),support_log2=log2(support),
                equalized_support=str(base*4806),samples=samples)


@lru_cache(None)
def run():
    return dict(near=near_right(),short_angles=inventory(),shield=shield_bounds(),high=high_bounds(),low=low_bounds(),curve=frontier())


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    print(run())
