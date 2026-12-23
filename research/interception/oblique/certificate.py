"""Integer/rational certificate. No opponent-angle samples in the lower bound."""
from fractions import Fraction as F
from math import isqrt, floor, trunc
from pathlib import Path
import csv

def add(x,y):return x[0]+y[0],x[1]+y[1]
def neg(x):return -x[1],-x[0]
def I(x):return F(x),F(x)
def sub(x,y):return add(x,neg(y))
def mul(x,y):
    z=[a*b for a in x for b in y]
    return min(z),max(z)
def positive_div(x,y):
    assert y[0]>0
    return mul(x,(1/y[1],1/y[0]))
def sqrtbox(n):
    precision=10**18
    k=isqrt(n*precision**2)
    return F(k,precision), F(k+1,precision)
def integer(x,op):
    a,b=map(op,x)
    assert a==b,(a,b,x)
    return a
def rnd(z):return floor(z+F(1,2))
fr=F(17,20)
base=1+F(100,1050)
T=F(711,100)
def normal():
    # Uniform bound for the entire rectangular velocity set.
    lo=F(508,1000); hi=F(64,100)
    assert 1122*lo <570
    assert (1370-918*hi)**2+(200-114*hi)**2<800**2
    assert 1370>1122*hi and 200>246*hi
    N=F(178,1000)
    assert (200-114*lo)/800<N and 1-N*N>F(984,1000)**2
    # concavity in n_y, evaluate endpoints, then minimize over w_x
    assert 114*F(984,1000)>112
    assert 1-N*N>F(968,1000) and 112*N>F(199,10)
    q=F(968,1000)*918+F(199,10)
    assert 918>=q and 20*F(968,1000)>11
    assert 800-F(20,11)*q<=-850 and -122+F(2,11)*q>=43
    assert rnd(-330-118*hi-787-850*(1-hi))<=-1497
    assert rnd(-330-122*hi+43*(1-hi))>=-393
    x,v=-1497,trunc(fr*(-850))
    a,u=-393,trunc(fr*43)
    for j in range(2,9):
        assert a-x>800 and x< -600
        dx=v+200
        f=min(1,T-(j-1))
        x+=dx*f;a+=u*f
        v=trunc(fr*dx);u=trunc(fr*u)
    assert a-x>800 and x< -600
    print('ordinary through 7.11: gap >=',float(a-x),'last B.x <=',float(x))

def shield(h,k,release=False):
    # s_A velocity (-h,-k), s_B incoming velocity (800,0).
    a,b=800+h,k
    E=1370*a+200*b; W=a*a+b*b
    t=positive_div(sub(I(E),sqrtbox(E*E-W*(1370**2+200**2-800**2))),I(W))
    nx=positive_div(sub(I(1370),mul(t,I(a))),I(800))
    ny=positive_div(sub(I(200),mul(t,I(b))),I(800))
    c=add(mul(nx,I(a)),mul(ny,I(b)))
    assert c[0]>24
    # Inverse map must enclose zero thrust and the same closing speed.
    for n,r,w in [(nx,1370,a),(ny,200,b)]:
        z=positive_div(sub(I(r),mul(n,I(800))),t)
        assert z[0]<=w<=z[1]
    def body(px,v,n,sign):
        post=add(I(v),mul(I(sign),mul(c,n)))
        end=add(add(I(px),mul(I(v),t)),mul(sub(I(1),t),post))
        end=add(end,mul(I(sign),mul((F(0),F(11,1000000)),n)))
        return integer(end,rnd),integer(mul(I(fr),post),trunc)
    x,v=body(-1700,800,nx,-1)
    y,w=body(0,0,ny,-1)
    ax,u=body(-330,-h,nx,1)
    assert x< -600 and ax-x>800
    for step in range(3):
        x+=v;y+=w;v=trunc(fr*v);w=trunc(fr*w)
        ax+=u;u=trunc(fr*u)
        assert x< -600 and ax-x>800
    # Orbit after release. Verify separation on x throughout, independent
    # of the (4,1) support bound used to exclude gate entry.
    xx,vv=x,v
    for j in range(5,9):
        f=min(1,T-(j-1))
        dx=vv+200;xx+=f*dx;vv=trunc(fr*dx)
        ax+=f*u;u=trunc(fr*u)
        assert ax-xx>800
    if release:return x,y,v,w
    P=4*x+y;V=4*v+w
    M=sqrtbox(17)[1]
    row=[]
    for j in range(5,9):
        D=floor(V+200*M+F(5,2))
        row.append((j,P,V,D))
        assert P< -600*M and D>0
        if j==8:break
        P+=D;V=floor(fr*(V+200*M)+5)
    H=7+(-600*M-P)/D
    assert 7<H<T
    if (h,k)==(120,180):
        print('central t,n:',*[float(q[0]) for q in (t,nx,ny)])
        print('release',x,y,v,w,'then (turn,P,V,D)',row)
        print('delay lower',float(H-base))
    return H-base,t[0],nx[0],ny[0]

if __name__=='__main__':
    normal()
    rows=[]
    for h in range(118,123):
        for k in range(176,185):
            delay,t,nx,ny=shield(h,k)
            # Publish decimal lower bounds by rounding downward.
            rows.append([-h,-k,f'{float(t):.10f}',f'{float(nx):.10f}',f'{float(ny):.10f}',
                         floor(delay*10**9)/10**9,int(delay>=6)])
    print('min',min(x[5] for x in rows),'max',max(x[5] for x in rows),'at least 6:',sum(x[-1] for x in rows))
    print('certified pairs',[(r[0],r[1]) for r in rows if r[-1]])
    with Path(__file__).with_name('bounds.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['Ax','Ay','t_if_B_shields','nx_if_B_shields','ny_if_B_shields','delay_lower','certified_ge_6'])
        out.writerows(rows)


