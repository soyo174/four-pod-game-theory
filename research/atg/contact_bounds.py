"""Two independent lanes in the two- and three-turn open endings.
Closed rational boxes with outward integer rounding. Universal B bounds,
including a forced hit at time zero with possibly negative total impulse.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from math import isqrt
from open_finish import cosine,sine,sqhi,up,down,certified_round,certified_trunc,F
from steering import field,PODS

ONE=Q(1)
S=10**7
LOW=Q(7985,10)
R=800
EPS=Q(1,10**5)


class Empty(Exception):pass


def q(a):
    if isinstance(a,float):raise TypeError("No binary floats in certificate")
    return Q(a)


@dataclass(frozen=True,init=False)
class I:
    a:Q
    b:Q
    def __init__(self,a,b=None):
        if b is None:b=a
        a,b=q(a),q(b)
        if b<a:raise Empty
        object.__setattr__(self,'a',a)
        object.__setattr__(self,'b',b)
    def __add__(self,w):
        w=box(w)
        return I(self.a+w.a,self.b+w.b)
    __radd__=__add__
    def __neg__(self):return I(-self.b,-self.a)
    def __sub__(self,w):return self+(-box(w))
    def __rsub__(self,w):return box(w)-self
    def __mul__(self,w):
        w=box(w)
        e=(self.a*w.a,self.b*w.b,self.a*w.b,self.b*w.a)
        return I(min(e),max(e))
    __rmul__=__mul__
    def __truediv__(self,w):
        w=box(w)
        assert w.a>0
        return self*I(1/w.b,1/w.a)
    def clamp(self,w):
        return I(max(w.a,self.a),min(w.b,self.b))
    def grid(self):
        return I(Q(down(self.a*S),S),Q(up(self.b*S),S))
    def sr(self):
        x=max(self.a,0)
        return I(Q(isqrt(down(x*S*S)),S),Q(isqrt(down(self.b*S*S))+1,S)) if self.b>=0 else I(1,0)
    def sq(self):
        k=self.a*self.a;l=self.b*self.b
        return I(0 if self.a<=0<=self.b else min(k,l),max(k,l))
    def rnd(self):
        # Both tie conventions allowed, since the upper lane is reflected.
        return I(up(self.a-Q(1,2)),down(self.b+Q(1,2)))
    def trunc(self):
        return I(int(self.a),int(self.b))
    def cut(self,c):
        return I(self.a,c),I(c,self.b)
    def width(self):return self.b-self.a
    def __repr__(self):return f"({float(self.a):.3f},{float(self.b):.3f})"


def box(x):return x if isinstance(x,I) else I(x)
UNIT=I(0,1)
SIGNED=I(-1,1)
POS=I(0,1000000)


def shift(d,m):
    # Exact J=J0+max(120,J0), including J0<0 on a compulsory initial hit.
    k=d/(1+ONE/m)
    return I(k.a+max(120,k.a),k.b+max(120,k.b)).grid()


def cap_norm(x,y):
    h,k=x.clamp(UNIT),y.clamp(SIGNED)
    h=h.clamp((1-k.sq()).sr())
    z=(1-h.sq()).sr()
    k=k.clamp(z if k.a>=0 else -z if k.b<=0 else I(-z.b,z.b))
    return h,k


def legal_angles():
    for a,limit in ((Q(37,2),64),(Q(73,2),120),(Q(109,2),164),
                    (Q(39,2),67),(Q(75,2),123)):
        assert 200*sine(a)[1]<limit and cosine(a)[0]>0
    assert sine(Q(37,2))[1]<Q(34,100)*cosine(Q(37,2))[0]
    assert sine(Q(39,2))[1]<Q(36,100)*cosine(Q(39,2))[0]
    assert 30*cosine(Q(1,2))[0]>Q('29.998')
    assert 30*sine(Q(1,2))[1]<Q('.262')
    assert 200*cosine(18)[0]>190 and 200*cosine(Q(35,2))[1]<191
    assert 200*sine(Q(35,2))[0]>60 and 200*sine(18)[1]<62
    for h in (2,3):
        for j,p in enumerate(PODS):
            s=2*(j%2)-1
            a,b,u,v,w=tuple(field(499-h,p,z) for z in
                           ["x_after","y_after","vx_after","vy_after","heading_after"])
            if j>=2:assert (a-4400,b*s,u,v,w)==(196,6764,0,0,(s*90)%360)
            else:assert (a-4400,b*s,u,v,w)==((-844,6776,240,0,(s*18)%360) if h==2 else (-1127,6776,282,0,0))
    # T=3 turn 497, cover the entire A display cell, including its reflection.
    x=I(282)+boost(1)[0];y=boost(1)[1]
    # Same-lane no hit using projection along (-.956,-.292).
    from open_finish import br
    n=(-956,-292)
    p=br(n,90,1)
    norm=sqhi(sum(i*i for i in n))
    assert (n[0]*-1127+n[1]*6776-p[0][0])/norm>800
    assert (n[0]*(-1127+x.b)+n[1]*(6776+y.b)-max(p[1]))/norm>800
    assert (n[0]*(-1127+x.rnd().b)+n[1]*(6776+y.rnd().b)-max(p[1]))/norm>800
    return True


def boost(step):
    """A's actual acceleration towards the center, with hidden angle uncertainty."""
    a=min(Q(90),18*step-Q(1,2))
    b=min(Q(90),18*step+Q(1,2))
    return (200*I(cosine(b)[0],cosine(a)[1])).grid(), (-200*I(sine(a)[0],sine(b)[1])).grid()


def initial(T,params,m):
    if T==2:
        ax,ay=I(-844),I(6776)
        # Possible A true angle is the entire display cell before turn 498.
        u,v=(I('269.998',270),I(0,'.262')) if len(params)==2 else (240+params[2],I(0))
        bx,by=I(196),I(6764)
        f,g=params[:2]
        slope=Q('.36') if len(params)==2 else Q('.34')
        f=f.clamp(I(-slope*g.b,slope*g.b))
        if m==10:f,g=I(0),I(0)
    else:
        x,y=boost(1);x+=282
        ax,ay=-1127+x.rnd(),6776+y.rnd()
        u=(F*x).trunc()+boost(2)[0]
        v=(F*y).trunc()+boost(2)[1]
        f0,g0,dx,dy=params
        f0=f0.clamp(I(-Q('.34')*g0.b,Q('.34')*g0.b))
        bx,by=196+f0.rnd(),6764+g0.rnd()
        if m==10:dx=dy=I(0)
        f=(F*f0).trunc()+dx
        g=(F*g0).trunc()+dy
    return (ax,ay,u,v,bx,by,f,g)


def step1(z,m,t,late):
    ax,ay,u,v,bx,by,f,g=z
    D,Y=bx-ax,by-ay
    s,w=u-f,g-v
    assert s.a>0 and (D-s).a>0
    if t is None:
        if ((D-s).sq()+(Y+w).sq()).b<R*R:raise Empty
        if late and ((D-s).sq()+(Y+w).sq()).a>Q('801.5')**2:raise Empty
        U,V,L,M=u,v,f,g
        X,Z,W,P=ax+u,ay+v,bx+f,by+g
    else:
        if late:
            # Relative normal speed immediately after a genuine hit is
            # at least 132. Recontact after rounding forces a very late hit.
            t=t.clamp(I(1-Q('1.5')/132,1))
        for _ in range(5):
            h,k=cap_norm((D-s*t)/R,(Y+w*t)/R)
            new=t.clamp(((D-R*h)/s).grid())
            if new==t:break
            t=new
        d=(s*h-w*k).clamp(POS)
        J=shift(d,m)
        jx=J*h;jy=J*k
        U,V,L,M=u-jx,v-jy,f+jx/m,g+jy/m
        X=ax+u-jx*(1-t)-EPS*h;Z=ay+v-jy*(1-t)-EPS*k
        W=bx+f+jx*(1-t)/m+EPS*h;P=by+g+jy*(1-t)/m+EPS*k
        assert min((ay+v*t).a,(by+g*t).a)>2000
    assert min(Z.a,P.a)>2000
    return X.rnd(),Z.rnd(),(U*F).trunc(),(V*F).trunc(),W.rnd(),P.rnd(),(L*F).trunc(),(M*F).trunc()


def last(T,z,m,n,case,exact=False,scores=False,added=None,final_thrust=200,final_vector=None):
    ax,ay,u,v,bx,by,f,g=z
    if final_vector is not None:
        u+=final_vector[0]
        v+=final_vector[1]
    elif T==2:
        u+=(boost_final(final_thrust)[0] if exact else I(190,191))
        v+=(boost_final(final_thrust)[1] if exact else I(-62,-60))
    else:
        u+=boost(3)[0]
        v+=boost(3)[1]
    if m==1 and n==1:
        lim=(120 if exact else 123) if T==2 else 164
        f+=I(-lim,lim) if added is None else added[0]
        g+=I(0,200) if added is None else added[1]
    D,Y=bx-ax,by-ay
    s,w=u-f,g-v
    if D.a<=0 or w.a<=0:
        return None if scores else -10**8
    X=ax+u;Z=ay+v;W=bx+f;P=by+g
    if case=="free":
        if (D.sq()+Y.sq()).b<=R**2:raise Empty
    else:
        if case=="touch":
            if (D.sq()+Y.sq()).a>R**2:raise Empty
            r=I(LOW,R).clamp((D.sq()+Y.sq()).sr())
            h,k=cap_norm(D/r,Y/r)
            delta=(R-r)/2+EPS
            J=shift(s*h-w*k,n)
            t=I(0)
        elif case=="hit":
            # With Y+t*w positive and increasing, a later genuine hit
            # must have h>0 (before x reaches 0). If the y gap may be
            # negative, directly check x stays positive for the whole step.
            if Y.a<0 and (D-s).a<=0:return None if scores else -10**8
            t=UNIT
            h,k=cap_norm((D-t*s)/R,(Y+t*w)/R)
            if s.a>0 and scores:
                for _ in range(6):
                    t=t.clamp(((D-R*h)/s).grid())
                    h,k=cap_norm((D-t*s)/R,(Y+t*w)/R)
            J=shift((s*h-w*k).clamp(POS),n)
            delta=I(EPS)
        else:raise ValueError(case)
        X-=h*(delta+J*(1-t));Z-=k*(delta+J*(1-t))
        W+=h*(delta+J*(1-t)/n);P+=k*(delta+J*(1-t)/n)
        if min((ay+t*v).a,(by+t*g).a)<=1200:return None if scores else -10**8
    if min(Z.a,P.a)<=1200:return None if scores else -10**8
    a=X.rnd().sq()+Z.rnd().sq()-6764**2
    b=W.rnd().sq()+P.rnd().sq()-6764**2
    G=b-a
    if scores:return a,b
    return int(G.a)


def test(T,params,m,t,late,n,case):
    try:
        z=initial(T,params,m)
        a=step1(z,m,t,late)
        return last(T,a,m,n,case,T==2 and len(params)==3)
    except Empty:
        return None


def boost_final(thrust=200):
    return (thrust*I(*cosine(18))).grid(),(-thrust*I(*sine(18))).grid()


def check(T,params,m,t,n,case,rpt,depth=0,target=None):
    if target is None:target=220000 if T==2 else 4300000
    r=test(T,params,m,t,case=="touch",n,case)
    if r is None:
        rpt["excluded"]+=1
        return
    if r>=target:
        rpt["verified"]+=1
        rpt["min_bound"]=min(rpt["min_bound"],r)
        rpt["max_depth"]=max(rpt["max_depth"],depth)
        return
    if depth>26:
        print(T,params,m,t,n,case,r)
        print(initial(T,params,m))
        print(step1(initial(T,params,m),m,t,case=="touch"))
        raise ValueError("box did not close")
    vals=list(params)+[t]
    widths=[e.width() if e is not None else 0 for e in vals]
    # Do not subdivide variables that do not affect this branch.
    if m==10:
        k=0 if T==2 else 2
        widths[k]=widths[k+1]=0
    widths[-1]*=(600 if case!="touch" else 0)
    i=widths.index(max(widths))
    assert widths[i]>0
    for sub in vals[i].cut((vals[i].a+vals[i].b)/2):
        a=vals.copy()
        a[i]=sub
        check(T,tuple(a[:-1]),m,a[-1],n,case,rpt,depth+1,target)


def verify():
    assert legal_angles()
    ans={}
    for T in (2,3):
        params=(I(-67,67) if T==2 else I(-64,64),I(0,200))
        if T==3:params+=I(-120,120),I(0,200)
        for m in (1,10):
            for t in (None,UNIT):
                for n in (1,10):
                    for case in ("free","touch","hit"):
                        rpt=dict(verified=0,excluded=0,min_bound=10**10,max_depth=0)
                        check(T,params,m,t,n,case,rpt)
                        if not rpt["verified"]:rpt["min_bound"]=None
                        ans[f"{T}_{m}_{int(t is not None)}_{n}_{case}"]=rpt
    return ans


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    for k,v in verify().items():print(k,v)
