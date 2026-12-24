"""Two certified test cases. Commands use the referee's world coordinates."""
from fractions import Fraction as F
from math import floor,ceil,isqrt,sqrt,hypot,trunc,atan2,radians,remainder,pi
from pathlib import Path
import csv,json,itertools
HERE=Path(__file__).resolve().parent
FR=F(17,20)
def drag(x):return trunc(FR*x)
def interval(v):
    if v>0:return F(v)/FR,F(v+1)/FR
    if v<0:return F(v-1)/FR,F(v)/FR
    return -1/FR,1/FR
def candidates(v):
    a,b=interval(v)
    for d in range(floor(a)-1,ceil(b)+2):
        if max(a,d-F(1,2))<=min(b,d+F(1,2)): yield d
def OK(A,B,C,d):
    z=F(d)-F(124,21)
    return z<=0 or (z<1 and (A*z+B)*z+C>=0)
def table(delta):
    with (HERE/'table.csv').open() as f:
        for row in csv.DictReader(f):
            a,b,c=[int(row[k]) for k in ('A','B','C')]
            if OK(a,b,c,delta):yield row
def legal(v,theta,dir_,f):
    x,y=dir_
    den=hypot(x,y)
    if den==0 or not 0<=f<=200:return
    ang=atan2(y,x)
    if abs(remainder(ang-theta,2*pi))>radians(18):return
    u=[a+f*b/den for a,b in zip(v,dir_)]
    return tuple(floor(a+.5) for a in u),tuple(trunc(.85*a) for a in u),ang
def back2(start,goal,target,theta):
    # At most nine last displacement cells. Center-ray candidates are
    # validated forward. This proposal rule is sufficient, not complete.
    for d2 in itertools.product(*(candidates(v) for v in target)):
        p1=tuple(a-b for a,b in zip(goal,d2))
        d1=tuple(a-b for a,b in zip(p1,start))
        for f1 in range(ceil(hypot(*d1)-.708),floor(hypot(*d1)+.708)+1):
            r=legal((0,0),theta,d1,f1)
            if not r or r[0]!=d1:continue
            v1=r[1];b2=tuple(a-b for a,b in zip(d2,v1))
            for f2 in range(ceil(hypot(*b2)-.708),floor(hypot(*b2)+.708)+1):
                z=legal(v1,r[2],b2,f2)
                if z and z[:2]==(d2,target):
                    yield [(*p1,f1),(*(p+q for p,q in zip(p1,b2)),f2)],v1
def steps(x,u,a,v,n,lock=0):
    result=[(x,u,a,v)]
    for i in range(n):
        d=u+(200 if i>=lock else 0)
        x+=d;a+=v
        u,v=drag(d),drag(v)
        result.append((x,u,a,v))
    return result
def free_case():
    # Inverse slice in the first turn. h = westward speed at turn 2.
    strip=[]
    for h in range(165,171):
        for d in candidates(-h):
            if -200<=d<=-195 and drag(d)==-h:strip.append((-d,h))
    assert len(strip)==6
    choices=sorted((F(770-f,680+h),f,h) for f,h in strip)
    tmax,f,h=choices[0]
    assert (f,h,tmax)==(200,170,F(57,85))
    print("certified predecessors",[(f,h,str(t)) for t,f,h in choices])
    # Coverage at T=(770-f)/(680+h): |dy|<=dx, 0<=dx<=200+370*T<800.
    T=F(681,1000)
    assert all(t<T and 200+370*t<800 for t,f,h in choices)
    assert F(370,1220)>F(303,1000)
    from solve import solve
    for v in range(6):
        for d in range(325,331):
            a=solve(8200-v-d,v,"6")
            assert F(a["earliest_guarantee"])-1<T and F(a["first_possible"])>=F(159,122)
            assert a["x_before_hit_turn"]==8000-d and a["u_x"]==drag(v-200)
    # All nonshield B attacks.
    N=F(223,1000)
    assert (62+170*T)/800<N and 1-N*N>F(95,100) and 800**2*(1-N*N)>779**2
    Q=F(95,100)*845-2*N
    assert F(20,11)*(F(95,100)-N)>1
    assert 680-F(20,11)*Q<=-778 and -170+F(2,11)*Q>=-25
    assert -325-165*T-779-778*(1-T)<-1459
    assert -330-170*T-25*(1-T)>-457
    normal=steps(-1459,drag(-778),-457,drag(-25),6)
    assert all(x<-600 and a-x>800 for x,u,a,v in normal[:-1])
    assert normal[-1][0]<-600 and normal[-1][2]-normal[-1][0]>0
    # If contact recurs in turn 8 it pushes B back along x.
    N=F(123,1000)
    assert (62+52*T)/800<N and (1-N*N)*800**2>793**2
    assert -165+1020*N*N+52*N<=-143
    assert -325-793-143<=-1261 and -330-170*T+653*(1-T)>-240
    shield=steps(-1261,drag(-143),-240,drag(653),6,3)
    assert all(x<-600 and a-x>800 for x,u,a,v in shield)
    print("free, B no shield, turns 2..8",normal)
    print("free, B shield, turns 2..8",shield)
    # Lower bound on worst-case time: B coasts, then shields.
    # If A is light, A and B separate fast. B can enter before turn 4 ends.
    assert F(570,1050)>F(542,1000)
    assert (62+170*T)/800<F(223,1000)
    assert 1-F(223,1000)**2>F(974,1000)**2
    assert 1050**2+170**2<1064**2
    assert 680-F(2,11)*1064>486 and F(2,11)*1064*F(223,1000)<44
    assert 680+675*(F(20,11)*F(974,1000)**2-1)-F(20,11)*170*F(223,1000)>1100
    assert 779+420*(1-T)>910
    assert -1700+486+(680-486)*F(542,1000)>-1109
    lo=steps(-1109,drag(486),0,0,2,2)
    hi=steps(-1020,drag(680),0,0,2,2)
    assert lo[-1][0]>=-345 and hi[-1][0]<=49
    assert 345**2+132**2<600**2
    assert 910+735-578+424-491>800
    return dict(actions=[[0,4500,200],[0,4500,'SHIELD']]+[[0,4500,0]]*6,
                earliest_guaranteed=str(1+tmax),first_possible=str(1+F(370,1220)),
                delay_lower=str(8-F(13,7)),contact_A_x=[-444,float(-330-170*F(370,1220))])
def extended():
    # B was allowed two prior (powerless) rotations. Recheck the enlarged cone.
    lo,hi=F(508,1000),F(65,100)
    assert 1122*lo<570 and (1370-918*hi)**2+(200-14*hi)**2<800**2
    assert (200-346*hi)/800>F(-32,1000)
    assert (200-14*lo)/800<F(243,1000)
    n=F(243,1000)
    assert 1-n*n>F(97,100)**2
    assert (1-n*n)*918+n*F(97,100)*176>904
    assert 1-n*n-F(1377,1000)*n>F(6,10)
    assert (1-F(32,1000)**2)*918-F(32,1000)*346>904
    assert 800-F(20,11)*904<=-843 and F(20,11)*F(6,10)>1
    assert -122+F(2,11)*904>=42
    assert -330-118*hi-776-843*(1-hi)<-1476
    assert -330-122*hi+42*(1-hi)>-395
    z=steps(-1476,drag(-843),-395,drag(42),6)
    assert all(x<-600 and a-x>800 for x,u,a,v in z)
    x,u,a,v=z[-1];assert a-x+F(3,25)*(v-u-200)>800 and x+F(3,25)*(u+200)<-600
    print("two preparatory turns, B no shield",z)
    assert drag(1109)==942 and drag(942)==800
    assert 3751-125-1109-942-200-370>800
    rows=list(table('6.017'))
    assert len(rows)==1
    r=rows[0]; velocity=int(r['ux']),int(r['uy'])
    assert velocity==(-122,-182)
    allplans=list(back2((7875,5007),(7670,4700),velocity,radians(236)))
    print("backward solutions",allplans)
    plan,vel=allplans[0]
    # Envelope for possible first contacts after reaching the table.
    a,b=922,182;E=1370*a+200*b;G=1370**2+200**2-800**2
    def t(f):return G/(E+800*f+sqrt((E+800*f)**2-G*(a*a+b*b-f*f)))
    t0=t(0)
    assert .62331<t0<.62332 and 0<(200-182*t0)/800<.11
    assert 1600*.47>200*t0
    return dict(actions=plan+[[0,4500,'SHIELD']]+[[0,4500,0]]*7,
                precontact_velocity=velocity, delay=r['delay_display'],
                contact_interval=[2+t(200),2+t0],
                B_targets=[int(r['target'+str(i)]) for i in range(5,9)])
if __name__=='__main__':
    result={'free':free_case(),'approach':extended()}
    print(result)
    (HERE/'plans.json').write_text(json.dumps(result,indent=2)+'\n')
