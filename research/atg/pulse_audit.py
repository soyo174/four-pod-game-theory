"""Checks independent of the angle sweep, including small finite raw target boxes.
The floating-point replay is a diagnostic, not a substitution for interval proofs.
"""
from collections import Counter
from fractions import Fraction as F
from math import atan2,cos,sin,radians,degrees
from random import Random
from itertools import product
from pulse_final import angle,low,threshold
from pulse_atg import R,B,Sweep,cap,saturation,below,T0,T1
from pulse_exact import angles,cases,approximate_left
from pulse_sectors import tasks,init,classify,labels
from simulate import step,price


def direction(pod,x,y,u,v):
    # The incoming physical ray is (x, sign*y). Target is (u, sign*v).
    # Decide exact antipodes by an integer cross/dot product before taking angles.
    sign=2*pod-1
    a=degrees(atan2(sign*y,x))
    if u==v==0:return None
    if x*v==y*u and x*u+y*v<0:
        dp=18*sign
    else:
        dp=degrees(atan2(sign*v,u))-a
        if dp>=180:dp-=360
        elif dp<=-180:dp+=360
        dp=min(18,max(-18,dp))
    return (a+dp)*sign


def diagnostic():
    rng=Random(510801)
    r=Counter()
    # Formula for the number of terminal winners as a function of the first angle.
    # Use a deliberately small rectangle and count all 202 thrust commands
    # via replay, including an exhausted BOOST and zero target.
    for index,(k,z,g) in enumerate(tasks()):
        for pod in (0,1):
            sign=2*pod-1
            d=1 if k.startswith("11")else -2
            assert d in labels(k,z)
            dx,dy=(6,19)if z==20 else (3,10)if g==17 else (9,28)
            theta=degrees(atan2(dy,dx))
            from pulse_support import ok
            assert ok(z,dy,dx)
            assert 72<theta<73.6 and int(z*sin(radians(theta))*.85)==g
            l,h=(dx*B//dy,(dx*B+dy-1)//dy)
            X,V,W=14,12,12
            # At an exact antipode it is the outward turn that is applied.
            count=X*(V+W+1)+cap(W,F(dx*B,dy).numerator//F(dx*B,dy).denominator)
            assert count==X*(V+W+1)+sum(1 for a in range(X+1)for b in range(1,W+1) if a*dy<b*dx)
            expected=[]
            for fn in angles()[k,z,g][d]:
                u=Sweep(fn,V)
                i,j=u.where(saturation(l,False)),u.where(saturation(h,True))
                assert i==j
                a,b=u.states[i];expected.append(a+b*count)
            assert expected[0]==expected[1]
            ax,ay=angle(k)
            state=low(k)[0]
            a0=(-598+d,sign*6777,state[2],sign*state[3])
            b0=(202+d,sign*(6763+z),5,sign*g)
            aa=degrees(atan2(ay,ax))-18
            r["samples"]+=1
            wins=0;events=Counter()
            cache={}
            for i,j in product(range(-X,X+1),range(-W,V+1)):
                ang=direction(pod,dx,dy,i,j)
                if i*dy==j*dx and j<0:
                    assert abs(ang-theta-18)<1e-9
                    r["antipodes"]+=1
                if ang not in cache:
                    c=0
                    for f in range(201):
                        x,y=step(a0,b0,(200,aa,False),(f if ang is not None else 0,ang or 0,False),sign,events)
                        assert price(y)>64757
                        assert price(x)!=threshold(k,d)
                        c+=(1+(f==200))*(price(x)<threshold(k,d))
                    cache[ang]=c
                wins+=cache[ang]
            r["raw_commands"]+=(2*X+1)*(V+W+1)*202
            assert wins==expected[0],(k,z,g,pod,wins,expected)
            r["winners"]+=wins
    # Check the fixed-point region computation with separate direct replays.
    for k,z,g in tasks():
        a,b=angle(k)
        ax,ay=low(k)[0][2:]
        aa=degrees(atan2(b,a))-18
        for i in range(150):
            d=rng.choice(labels(k,z));ratio=rng.randint(0,R*726//1000)
            f=rng.randint(0,200)
            x0,x1,y0,y1=classify(init(k,z,g),f,ratio,ratio)
            s=1-2*(i%2)
            x,y=step((-598+d,s*6777,ax,s*ay),(202+d,s*(6763+z),5,s*g),
                     (200,aa,False),(f,degrees(atan2(R,ratio)),False),s,Counter())
            assert x0+d<=x[0]<=x1+d and y0<=x[1]*s<=y1
            r["second_replays"]+=1
    return dict(r)


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    print(diagnostic())
