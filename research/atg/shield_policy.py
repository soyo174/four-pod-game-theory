"""Use A's last shield as a team action. Applied when A moved freely
on turn 498 with ordinary mass, as recognised from its next vx.
"""
from free_projection import *
from match_menu import minor,evade,mark


def defend(i,rpt,z,b,y,n,depth=0,avoid=0,goal=None):
    # B1: first ordinary acceleration (b,w) or zero. B2: mass n and
    # outward component y. The lateral component is relaxed independently.
    target=(81000 if i==0 else 210000) if goal is None else goal
    try:
        bound=SIN.b*z.b
        b=b.clamp(I(-bound,bound))
        w=I(z.a*COS.a,z.b).clamp((z.sq()-b.sq()).sr())
        req=(640000-(w-12).sq()).sr()
        b=b.clamp(I(req.a-800+max(i,avoid),500))
        w=w.clamp((z.sq()-b.sq()).sr())
        pos=initial(2,(b,w,I(i)),1)
        ax,ay,u,v,bx,by,f,g=step1(pos,1,None,False)
        lim=min(120,Q(3,4)*y.b)
        f+=I(-lim,lim)
        g+=y
        D,Y=bx-ax,by-ay
        assert (D-u+f).a>0 and (u-f).a>0
        classif=(D.sq()+Y.sq()-640000)
        out=[]
        state=ax,ay,u,v,bx,by,f,g
        if classif.a<=0:
            try:out.append(last_shield(state,10,n)[1].a)
            except Empty:pass
        if classif.b>0:
            if ((D-u+f).sq()+(Y+g).sq()).b>=640000:
                out.append(cost((bx+f).rnd(),(by+g).rnd()).a)
            try:out.append(last_shield(state,10,n,True)[1].a)
            except Empty:pass
        if all(t>=target for t in out):
            return mark("defend",rpt,depth)
    except Empty:
        return mark("impossible",rpt,depth)
    vals=[z,b,y]
    width=[v.width() for v in vals]
    if depth>32:raise ArithmeticError((i,depth,z,b,y,n,out,state))
    k=width.index(max(width))
    for sub in split(vals[k],k==0):
        data=vals[:];data[k]=sub
        defend(i,rpt,*data,n,depth+1,avoid,goal)


def check_selector():
    # When A's first thrust is in 0..2 and there was contact, its vx is
    # strictly below 204. The 498 postcontact impulse J.x is bounded below.
    # Here h >= (800-2-64)/800 and J>=120, for a genuine first strike.
    assert (242-120*Q(734,800))*F<204
    assert all(int(F*(240+i))>=204 for i in range(3))
    # A uses ordinary mass as its positive witness, including at i=0.
    # The converse separately covers all representations of zero.
    return True


def check_six(rpt):
    for t in [None,UNIT]:
        for n in [1,10]:
            if t is None and n==10:continue
            for case in ["free","touch","hit"]:
                extra=[None] if t is not None else [(I(-38,38),I(0,50)),(I(-120,120),I(50,200))]
                for e in extra:
                    minor(I(6),I(-64,64),I(0,200),t,n,case,e,rpt,final_thrust=199)
    evade(I(6),I(0,200),I(-64,64),rpt,final_thrust=199)
    a=step1(initial(2,(I(0),I(0),I(6)),10),10,UNIT,False)
    s=last(2,a,10,10,"free",True,True,final_thrust=199)
    assert s[0].b<=79137 and s[1].a>s[0].b


def run_cases():
    rpt=Counter()
    assert check_selector()
    check_six(rpt)
    for i in range(3):
        for n in (1,10):defend(i,rpt,I(0,200),I(-64,64),I(0,200 if n==1 else 0),n)
    return rpt


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    print(run_cases())
