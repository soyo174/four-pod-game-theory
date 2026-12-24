"""First-hit elimination for the oblique family. Integer signs in Q(sqrt(D))."""
from fractions import Fraction as F
from math import trunc
R=800
G=1370**2+200**2-R*R
def sign(a,b,d):
    if b==0 or d==0:return (a>0)-(a<0)
    if b<0:return -sign(-a,-b,d)
    if a>=0:return 1
    return (b*b*d>a*a)-(b*b*d<a*a)

def hit(u,v):
    # No contact time or normal variables. Opponent used SHIELD.
    wx,wy=800-u,-v
    E=1370*wx+200*wy
    D=E*E-G*(wx*wx+wy*wy)
    assert D>0 and sign(E-G,1,D)>=0
    assert D> (24*R)**2
    def add(x,y):return x[0]+y[0],x[1]+y[1]
    def scale(x,m):return x[0]*m,x[1]*m
    def mul(x,y):return x[0]*y[0]+D*x[1]*y[1],x[0]*y[1]+x[1]*y[0]
    def fl(x,y):
        lo,hi=-10000,10000
        def ge(n):return sign(x[0]-n*y[0],x[1]-n*y[1],D)>=0
        assert ge(lo) and not ge(hi)
        while hi-lo>1:
            m=(lo+hi)//2
            if ge(m):lo=m
            else:hi=m
        return lo
    P=(E,1); L=(E-G,1)
    def coord(x,w,r,dw,s):
        # Impulse displacement for equal inverse masses
        N=add(scale(P,r),(-G*dw,0))
        JN=scale(mul((0,1),N),s)
        den=scale(P,R*R)
        W=scale(add(scale(den,w),JN),17)
        vel=fl(W,scale(den,20)) if sign(*W,D)>=0 else -fl(scale(W,-1),scale(den,20))
        den=mul(den,P)
        Y=add(scale(den,2*x+2*w+1),scale(mul(L,JN),2))
        pos=fl(Y,scale(den,2))
        Y2=add(scale(Y,10**6),scale(mul(N,P),s*22*R))
        assert fl(Y2,scale(den,2*10**6))==pos
        return pos,vel
    x,vx=coord(-1700,800,1370,wx,-1)
    y,vy=coord(0,0,200,wy,-1)
    a,va=coord(-330,u,1370,wx,1)
    assert x< -600 and a-x>800
    for _ in range(3):
        x+=vx;y+=vy;a+=va
        vx,vy,va=[trunc(F(17*z,20)) for z in [vx,vy,va]]
        assert x< -600 and a-x>800
    xx,vv=x,vx
    # Exclude earlier goal and second contact through 7.12.
    for i in range(4):
        f=1 if i<3 else F(3,25)
        xx+=f*(vv+200);a+=f*va
        vv=trunc(F(17*(vv+200),20));va=trunc(F(17*va,20))
        assert a-xx>800
        if i<3:assert xx< -600
    return x,y,vx,vy

def ordinary():
    # Uniform geometric bound, same strip as prior study, extended to 7.12.
    lo,hi=F(508,1000),F(64,100)
    assert 1122*lo<570 and (1370-918*hi)**2+(200-114*hi)**2<R**2
    assert 1370>1122*hi and 200>246*hi
    m=F(178,1000)
    assert (200-114*lo)/R<m and 1-m*m>F(984,1000)**2
    assert 114*F(984,1000)>112 and 1-m*m>F(968,1000) and 112*m>F(199,10)
    q=F(968,1000)*918+F(199,10)
    assert 918>=q and 20*F(968,1000)>11
    assert 800-F(20,11)*q<=-850 and -122+F(2,11)*q>=43
    assert -330-118*hi-787-850*(1-hi)<-1497
    assert -330-122*hi+43*(1-hi)>-393
    x,v,a,u=-1497,-722,-393,36
    for i in range(7):
        assert a-x>800 and x<-600
        f=1 if i<6 else F(3,25)
        x+=f*(v+200);a+=f*u
        v=trunc(F(17*(v+200),20));u=trunc(F(17*u,20))
    assert a-x>800 and x<-600
    return x,a-x
