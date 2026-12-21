"""Two free turns starting at a bounded walk of horizontal offsets.
The only A restriction is the unordered pair of thrusts {6,200} on turn 498.
"""
from collections import Counter
from itertools import product
from contact_bounds import I,Empty,UNIT,initial,step1,last,legal_angles,Q
from match_menu import SIN,COS,split
from free_projection import check_low,check_shield_first
from simulate import step,price,score,SH

D=4
IX=I(-D,D)
GOAL=59973
THREAT=64757


def shifted(f,x,y,u,w,n=1):
    s=list(initial(2,(u,w,I(f)),n))
    s[0]+=x
    s[4]+=y
    return s


def result(s,f,n,case,added=None,m=1):
    return last(2,s,m,n,case,True,True,added,199 if f==6 else 200)


def regular(f,t,n,case,e,r,x=IX,y=IX,u=I(-64,64),w=I(0,200),depth=0):
    # B ordinary first; include all first hits and no-hit ordinary finals.
    try:
        z=shifted(f,x,y,u,w)
        a=step1(z,1,t,case=="touch")
        sc=result(a,f,n,case,e)
        if sc is not None:
            p,q=sc
            if p.b<GOAL and q.a>p.b:
                r["regular"]+=1;r["depth"]=max(depth,r["depth"])
                return
    except Empty:
        r["excluded"]+=1;return
    vals=[x,y,u,w,t]
    wid=[v.width() if v else 0 for v in vals]
    wid[-1]*=550 if case!="touch" else 0
    i=wid.index(max(wid))
    if depth>36:raise ArithmeticError(f,n,case,vals,sc)
    for v in split(vals[i],i<2):
        h=vals.copy();h[i]=v
        regular(f,h[4],n,case,e,r,*h[:4],depth+1)


def evade(equal,r,x=IX,y=IX,z=I(0,200),u=I(-64,64),depth=0,cap_equal=False):
    # B evades the first contact and then shields. Only possible for f=6.
    # equal: x=y. Otherwise x>=y+1.
    try:
        x=x.clamp(I(y.a+(not equal),y.b if equal else D))
        y=y.clamp(I(x.a if equal else -D,x.b-(not equal)))
        bound=SIN.b*z.b
        u=u.clamp(I(-bound,bound))
        w=I(z.a*COS.a,z.b).clamp((z.sq()-u.sq()).sr())
        req=(640000-(w-12).sq()).sr()
        d=max(int(not equal),x.a-y.b)
        u=u.clamp(I(req.a-794+d,500))
        w=w.clamp((z.sq()-u.sq()).sr())
        a=step1(shifted(6,x,y,u,w),1,None,False)
        scores=[]
        for case in ("touch","hit","free"):
            try:
                s=result(a,6,10,case)
                if s is None:raise ArithmeticError("unexpected sign")
                scores.append(s)
            except Empty:pass
        if all(p.b<q.a and ((equal and not cap_equal) or p.b<GOAL)for p,q in scores):
            r["evade_equal" if equal else "evade_ahead"]+=1
            r["depth"]=max(depth,r["depth"])
            return
    except Empty:
        r["excluded"]+=1;return
    vals=[x,y,z,u]
    wid=[v.width()for v in vals]
    i=wid.index(max(wid))
    if depth>38:raise ArithmeticError(equal,vals,scores)
    for v in split(vals[i],i<3):
        h=vals.copy();h[i]=v
        evade(equal,r,*h,depth+1,cap_equal)


def shield(f,x,y):
    z=shifted(f,x,y,I(0),I(0),10)
    assert ((800-f+y-x)**2+144)<640000
    a=step1(z,10,UNIT,False)
    assert all(i.a==i.b for i in a)
    assert (a[4]-a[0]).a>800 and (a[6]-a[2]).a>200
    sc=result(a,f,10,"free",None,10)
    assert all(k.a==k.b for k in sc)
    return tuple(int(k.a) for k in sc)


def probes():
    # Direct replay of all shifts, both reflected lanes, both final assignments.
    c=Counter()
    def one(i,j,f,fee,sg):
        a=(-844+i,sg*6776,240,0);b=(196+j,sg*6764,0,0)
        a,b=step(a,b,(f,0,False),(fee,72,False),sg,c)
        a,b=step(a,b,(199 if f==6 else 200,-18,False),(SH,90,fee==SH),sg,c)
        return price(a),price(b)
    n=good=bad=0
    gaps=[10**9,10**9];examples=[]
    for a,b,w in product(range(-D,D+1),repeat=3):
        if b+w>0:continue
        # A offsets (a,-a), B offsets (b,w).
        same=a==b and -a==w
        n+=1
        for losing in (0,1):
            if not same and ((a<=b if losing==0 else -a<=w)):continue
            for defense in (0,1):
                fees=(20,SH) if defense==0 else (SH,20)
                choices=(6,200) if losing==0 else (200,6)
                p=one(a,b,choices[0],fees[0],-1)
                q=one(-a,w,choices[1],fees[1],1)
                gap=score(p,q)
                assert gap and (gap<0)==(same and defense==losing),(a,b,w,losing,defense,p,q)
                bad+=int(gap<0);good+=int(gap>0)
                gaps[gap<0]=min(gaps[gap<0],abs(gap))
                if (a,b,w) in [(0,0,0),(1,0,0),(-1,0,0),(0,-1,0),(0,0,-1)]:
                    examples.append([a,b,w,*choices,*fees,*p,*q,gap])
    return dict(shifted_states=n,test_wins=good,test_losses=bad,min_abs=gaps,examples=examples)


def run():
    assert legal_angles()
    # If f=200 the no-contact free position is strictly inside for any B.
    assert (600+2*D+64)**2+188**2<640000
    r=Counter()
    for f in (6,200):
        for t in (UNIT,None):
            if t is None and f==200:continue
            for n in (1,10):
                if t is None and n==10:continue
                for case in ("free","touch","hit"):
                    es=[None]if t is not None else [(I(-38,38),I(0,50)),(I(-120,120),I(50,200))]
                    for e in es:regular(f,t,n,case,e,r)
    for eq in (False,True):evade(eq,r)
    s=[shield(6,x,y)for x,y in product(range(-D,D+1),repeat=2)if x>=y]
    h=[shield(200,x,y)for x,y in product(range(-D,D+1),repeat=2)]
    assert all(a<min(b,GOAL)for a,b in s)
    assert all(b>=GOAL for a,b in h)
    assert max(shield(200,x,x)[1]for x in range(-D,D+1))==THREAT
    for x in range(-D,D+1):
        check_shield_first(200,r,x,(THREAT+1,THREAT))
        check_low(6,r,20,THREAT+1,x)
    return dict(bound=D,proof=dict(r),cap=GOAL,shield6_max=max(a for a,b in s),
                shield200_min=min(b for a,b in h),shield200_upper_equal=THREAT,replay=probes())


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    print(run())
