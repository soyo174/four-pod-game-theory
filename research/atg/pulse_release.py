"""Turn 498 with unrestricted moves. Public recovery and conditional precommitment tests.
The larger public winning set uses independent boxes, not the constrained walking model.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
from contact_bounds import I,UNIT,Empty,step1,last
from open_finish import sine,cosine
from match_menu import split
from pulse_physics import IX,D
from free_projection import cost,check_low,center_distance


def winning(dx=4,dy=0,dv=0,da=0,db=0,thrust=30,target=1):
    # Aggregate maximum angular error in degrees, including half a degree from display.
    a=I(0,F(da)+F(1,2)).b
    b=F(db)+F(1,2)
    assert 0<a<18 and 0<b<40 and 200*sine(F("18.5"))[1]<64
    P=I(thrust*cosine(a)[0],thrust)
    V=I(0,thrust*sine(a)[1])
    final=(I(200*cosine(18)[0],200*cosine(18-a)[1]),I(-200*sine(18)[1],-200*sine(18-a)[0]))
    bx=200*sine(18+b)[1]
    x=200*sine(36+b)[1]
    slope=sine(18+b)[1]/cosine(18+b)[0]
    R=Counter();margins=[]
    def check(m,n,case,u,w,t,k=0):
        if m==10:u,w=I(0),I(0)
        try:
            u=u.clamp(I(-slope*w.b,slope*w.b))
            st=(I(-844-dx,-844+dx),I(6776-dy,6776+dy),I(240-dv,240+dv)+P,I(-dv,dv)+V,
                I(196-dx,196+dx),I(6764-dy,6764+dy),I(-dv,dv)+u,I(-dv,dv)+w)
            xy=step1(st,m,t,case=="touch")
            z=last(2,xy,m,n,case,False,False,(I(-x,x),I(0,200)),final_vector=final)
            if z>=target:
                margins.append(z)
                R["certified"]+=1
                R["depth"]=max(R["depth"],k)
                return
        except Empty:
            R["excluded"]+=1
            return
        v=[u,w,t];wd=[u.width(),w.width(),600*t.width()if t is not None and case!="touch"else 0]
        j=wd.index(max(wd))
        if k>=22 or not wd[j]:
            raise ArithmeticError("win",dx,dy,dv,da,db,thrust,m,n,case,u,w,t,z)
        for h in split(v[j]):
            a0=v.copy();a0[j]=h
            check(m,n,case,*a0,k+1)
    for m,n,case,t in product((1,10),(1,10),("free","touch","hit"),(None,UNIT)):
        check(m,n,case,I(-bx,bx),I(0,200),t)
    assert margins
    return dict(dx=dx,dy=dy,dv=dv,da=da,db=db,thrust=thrust,min_gap=min(margins),cases=dict(R))


def high_test(f=200,lo=0,hi=F("36.5"),threshold=64757):
    # Both horizontal coordinates vary independently over -4..4.
    assert lo in (0,F("-0.5")) and 200*sine(F("18.5"))[1]<64
    r=Counter()
    def test(x,y,w,depth=0):
        v=(f*f-w.sq()).sr().clamp(I(f*cosine(hi)[0],f))
        st=(-844+x,I(6776),240+v,w,196+y,I(6764),I(0),I(0))
        assert ((800+y-x-v).sq()+(w+12).sq()).b<640000
        a,b,u,t,p,q,c,h=step1(st,10,UNIT,False)
        # A is pushing after a first angle >=0, B is locked. Full last disk.
        if (p-a).a>800 and (u+200).b<c.a and (a+u).b<-200 and (b+t).a>2000 and (q+h).a>2000:
            price=center_distance(a,b,u,t) if lo==0 else ((a+u).b+200)**2+((b+t).a-64)**2-6764**2
            cap=cost(p+c,q+h)
            if price>threshold and cap.b<=threshold:
                r["verified"]+=1
                return
        if depth>26:raise ArithmeticError("high",f,x,y,w,price,cap)
        boxes=[x,y,w]
        i=max(range(3),key=lambda k:boxes[k].width())
        for m in split(boxes[i],i<2):
            z=boxes.copy();z[i]=m
            test(*z,depth+1)
    test(IX,IX,I(f*sine(lo)[0],f*sine(hi)[1]))
    return dict(r)


FEE=(20,17,14,10,7,4,0,0,0)


@lru_cache(None)
def approaches(gap,f,lo=0,hi=F("36.5")):
    # Relative coordinates set A offset to zero; B starts gap further right.
    z=FEE[gap]
    m=F(17,20);a,b=F(35,2),F(37,2)
    u=z*I(sine(a)[0],sine(b)[1])
    v=z*I(cosine(b)[0],cosine(a)[1])
    assert gap+u.a>=6
    if gap+u.a==6:assert z==0
    states=set()
    for i in range(16):
        l=lo+(hi-lo)*i/16; h=lo+(hi-lo)*(i+1)/16
        if not isinstance(l,F):raise AssertionError("rational intervals")
        p=I(f*cosine(h)[0],f if l<=0 else f*cosine(l)[1])
        q=I(f*sine(l)[0],f*sine(h)[1])
        st=(I(-844),I(6776),240+p,q,I(196+gap),I(6764),u,v)
        assert ((800+gap+u-p).sq()+(v-q-12).sq()).a>640000
        assert (800+gap+u-p).a*(240+p-u).a>40*40
        # No contact: a shield on A at zero effective thrust has the same motion.
        post=step1(st,1,None,False)
        for r in product(*(range(int(x.a),int(x.b)+1)for x in post)):
            assert r[4]-r[0]>=800 and r[0]+r[2]+200<0
            states.add(tuple(I(v)for v in r))
    return frozenset(states)


def low_test(gap,f,lo=0,hi=F("36.5"),cap=64757):
    # More positive shift is best for A. At any first contact with final D>=800,
    # A's final horizontal coordinate is strictly negative already before impulse.
    r=Counter()
    states=approaches(gap,f,F(lo),hi)
    check_low(f,r,FEE[gap],cap+1,4-gap,states,F(lo),hi)
    return dict(r)


@lru_cache(None)
def run():
    broad=winning(4,1,1,1,1,30)
    assert broad["min_gap"]>=935
    axes=winning(18,0,0,0,0,40)
    blind=winning(4,0,0,0,30,30)
    center=winning(4,0,0,0,0,30)
    # A's lower acceleration is between 0 and 6, inclusive. At a tied lane
    # restrict it to 5/6.  At a deficit of at least two even adverse hidden offsets work.
    hi=F("37.5");low_hi=F("36.5")
    high=[high_test(f,0,hi,64757)for f in range(192,201)]
    all_high=[high_test(f,F("-.5"),low_hi,96000)for f in range(168,201)]
    low={};adverse={}
    for k in range(9):
        for f in range(5 if not k else 0,7):
            low[k,f]=low_test(k,f,0,hi,64757)
            if k>=2:adverse[k,f]=low_test(k,f,F("-.5"),low_hi,96000)
    assert len(low)==58 and len(adverse)==49
    def aggregate(a):
        return dict(tests=len(a),boxes=sum(t["low_boxes"]for t in a.values()),
                    states=sum(t["low_states"]for t in a.values()),depth=max(t["max_depth"]for t in a.values()))
    return dict(public=[broad,axes,blind,center],public_cells=str((9*3**4)**4),
                attacks=list(FEE),high_boxes=sum(v["verified"]for v in high),
                high_adverse_boxes=sum(v["verified"]for v in all_high),
                normal=aggregate(low),adverse=aggregate(adverse))


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    print(run())
