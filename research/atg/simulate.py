"""Independent floating-point stress tests, separate from the rational proof.
Use unreflected world ordinates and the quadratic time of first intersection.
"""
import csv
from collections import Counter
from math import cos,sin,radians,floor,trunc,sqrt
from pathlib import Path
from random import Random

ROOT=Path(__file__).resolve().parent
R=800
SH=-1
Z=6764**2


def accel(f,a,sign,locked):
    a=radians(a)
    z=0 if f==SH or locked else f
    return z*cos(a),sign*z*sin(a),10 if f==SH else 1


def step(A,B,ac,bc,sign,counter):
    x,y,u,v=A
    X,Y,U,V=B
    a,b,m=accel(*ac[:2],sign,ac[2])
    c,d,n=accel(*bc[:2],sign,bc[2])
    u+=a;v+=b;U+=c;V+=d
    dx,dy=X-x,Y-y
    du,dv=U-u,V-v
    inside=dx*dx+dy*dy-R*R
    dot=dx*du+dy*dv
    speed2=du*du+dv*dv
    disc=dot*dot-speed2*inside
    t=0 if inside<=0 else 2
    if inside>0 and dot<0 and disc>0:
        t=inside/(sqrt(disc)-dot)
    if t<=1:
        counter['zero' if not t else 'hit']+=1
        x,y,X,Y=x+t*u,y+t*v,X+t*U,Y+t*V
        assert min(y*sign,Y*sign)>1200
        d=sqrt((x-X)**2+(y-Y)**2)
        nx,ny=(x-X)/d,(y-Y)/d
        impulse=((U-u)*nx+(V-v)*ny)/(1/m+1/n)
        impulse+=max(120,impulse)
        if impulse<0:counter["negative"]+=1
        u+=nx*impulse/m;v+=ny*impulse/m
        U-=nx*impulse/n;V-=ny*impulse/n
        assert nx*(u-U)+ny*(v-V)>0
        corr=(R-d)*0.5+0.00001
        x+=nx*corr;y+=ny*corr;X-=nx*corr;Y-=ny*corr
    else:t=0;counter["free"]+=1
    def end(x,y,u,v):
        a,b=floor(x+(1-t)*u+.5),floor(y+(1-t)*v+.5)
        assert b*sign>1200
        return a,b,trunc(u*17/20),trunc(v*17/20)
    return end(x,y,u,v),end(X,Y,U,V)


def price(A):return A[0]**2+A[1]**2-Z


def run_lane(sign,i,B1,B2,counts,policy="free",A1=None,A2=None):
    a=(-844,sign*6776,240,0)
    b=(196,sign*6764,0,0)
    if A1 is None:A1=(i,0)
    u,w=step(a,b,(*A1,False),(*B1,False),sign,counts)
    if A2 is None:
        A2=(200,-18)
        if policy=="free":
            if i==6:A2=(199,-18)
            if i<=2 and u[2]>=204:A2=(SH,0)
    x,y=step(u,w,(*A2,A1[0]==SH),(*B2,B1[0]==SH),sign,counts)
    return price(x),price(y)


def response(k,mode="free"):
    return (([0,4,7,10,13,17,20][k],72),(SH,90)) if k<7 else (
              (SH,90),(SH if mode=="free" else 0,90))


def score(v,w):return min(v[1],w[1])-min(v[0],w[0])


def run(n=16000):
    stats=Counter()
    rng=Random(127771)
    G={}
    samples=[]
    for filename,column,name in (("action_pairs","guaranteed_strict_win","fixed"),
                                ("free_pairs","value","free")):
        with (ROOT/"data"/(filename+".csv")).open() as file:
            G[name]=[int(row[column]) for row in csv.DictReader(file)]
        p=[[run_lane(sign,k,*response(k,name),stats,name) for k in range(201)]
           for sign in (-1,1)]
        margins=[]
        for i in range(201):
            for j in range(201):
                h=score(p[0][i],p[1][j])
                assert h!=0 and int(h>0)==G[name][201*i+j],(i,j,h)
                margins.append(abs(h))
        stats[name+"_cells"]=len(margins)
        stats[name+"_min_abs"]=min(margins)
        samples.append([name,*p[0][6],*p[1][146],score(p[0][6],p[1][146])])
    assert samples[0][-1]==-1440 and samples[1][-1]==387
    sh=[[run_lane(sign,k,(SH,90),(SH,90),stats)for k in range(201)] for sign in (-1,1)]
    loss=sum(score(v,w)<0 for v in sh[0]for w in sh[1])
    assert loss==5421 and all(score(v,w) for v in sh[0]for w in sh[1])
    stats["double_shield_loss"]=loss
    def force():
        return rng.choice([SH,0,1,2,4,7,12,20,100,199,200,rng.randrange(201)])
    def turn(a):
        return a+rng.choice([0,-18,18,rng.uniform(-18,18)])
    def fb():
        b1=turn(90)
        return (force(),b1),(force(),turn(b1))
    # Penultimate outward guarantee, extended B headings, arbitrary A responses,
    # fixed-label counterexamples and orientation/witness spot checks.
    lose=[divmod(i,201)for i,v in enumerate(G["free"]) if not v]
    good=[divmod(i,201)for i,v in enumerate(G["free"])if v]
    for _ in range(n):
        sign=rng.choice([-1,1])
        i=force()
        theta=rng.choice([15,18,20,36.5,rng.uniform(15,36.5)])
        h=run_lane(sign,max(0,i),(SH,90),(SH,90),stats,A1=(i,theta),A2=(force(),turn(theta)))
        assert h[0]-h[1]>=115673
        b=turn(rng.uniform(88.5,91.5))
        a=max(0,rng.uniform(-.5,.5))
        v=run_lane(sign,30,(force(),b),(force(),turn(b)),stats,A1=(30,a),A2=(200,a-18))
        assert v[1]-v[0]>=220906
        i,j=rng.choice(lose)
        def random_a(k,sig):
            angle=turn(18)
            z=rng.choice([SH,0])if k==0 else k
            return run_lane(sig,k,*response(k),stats,
                            A1=(z,angle),A2=(force(),turn(angle)))
        assert score(random_a(i,-1),random_a(j,1))<0
        i,j=rng.choice(good)
        assert score(run_lane(-1,i,*fb(),stats),run_lane(1,j,*fb(),stats))>0
        p,q=run_lane(sign,rng.randint(7,200),(rng.randrange(201),turn(90)),(SH,90),stats)
        assert p<57000 and p<q
    stats["trials_per_test"]=n
    # A separating compulsory hit whose total impulse is negative at the
    # baseline terminal state. Check both reflections and both mass choices.
    for sign in [-1,1]:
        for a,b in [(SH,SH),(SH,200),(0,SH),(0,200)]:
            step((-604,sign*6776,0,0),(196,sign*6776,204,sign*10),
                 (a,20,False),(b,72,False),sign,stats)
    assert stats["negative"]>=2
    return dict(summary=dict(stats),example=samples)


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    print(run())
