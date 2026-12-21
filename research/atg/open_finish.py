"""Independent rational outer supports for the 4..13 turn endings.
There is no discretisation of B's commands. Angles may be anywhere in a
closed interval. Only Python 3.10+ and bundled sources are needed.
"""
import csv, io
from functools import lru_cache
from fractions import Fraction as Q
from math import isqrt
from steering import PODS,field,HERE,ROWS
from verify_words import PI

F=Q(17,20)
E=10**13
one=Q(1)
half=Q(1,2)
def up(x):
    return -((-x.numerator)//x.denominator)
def down(x):
    return x.numerator//x.denominator
def grid(a,b):
    return Q(down(a*E),E),Q(up(b*E),E)
def sqhi(x):
    x=Q(x)
    return Q(isqrt(x.numerator*E*E//x.denominator)+1,E)


@lru_cache(None)
def cosine(deg):
    """Outward bracket on cos(deg). Reduce to [0,90] and bound both endpoints."""
    d=abs((Q(deg)+180)%360-180)
    if not d:return one,one
    if d==90:return Q(0),Q(0)
    if d>90:
        lo,hi=cosine(180-d)
        return -hi,-lo
    a,b=grid(PI[0]*d/180,PI[1]*d/180)
    def poly(x,last):
        r=one
        for i in range(last,0,-1):
            r=1-x*x*r/((2*i)*(2*i-1))
        return r
    return grid(poly(b,13),poly(a,12))


def sine(deg):
    return cosine(90-deg)


def prod(x,a):
    return (x*a[0],x*a[1]) if x>=0 else (x*a[1],x*a[0])


def dot(v,deg):
    a,b=prod(v[0],cosine(deg));c,d=prod(v[1],sine(deg))
    return a+c,b+d


@lru_cache(None)
def thrust_bound(normal,h,t):
    """Max projection of a thrust over all headings within 18t+.5 degrees."""
    norm2=sum(x*x for x in normal)
    radius=18*t+half
    length=sqhi(norm2)
    if radius>=180:return 200*length
    a,b=cosine(radius)
    low=(length-1/Q(E))*a if a>=0 else length*a
    if dot(normal,h)[1]>=low:return 200*length
    return 200*max(Q(0),dot(normal,h-radius)[1],dot(normal,h+radius)[1])


def br(n,h,N,refine=False):
    # Upper supports for B's integer end points and the unrounded end points.
    p=196*n[0]+6764*n[1];v=Q(0)
    b=[(p,p)]
    err=sum(map(abs,n))
    for t in range(1,N+1):
        u=v+thrust_bound(n,h,t)
        end=p+u
        p=end+half*err
        v=F*u+err
        if refine:
            assert n==(-1,-2) and h==126 and N==4
            if t==1:
                assert thrust_bound(n,h,t)==0
                # For every f, -x <= .815 f and y >= .58 f. Rounding and
                # speed truncation are applied componentwise on both lanes.
                assert cosine(Q(289,2))[0]>-Q(815,1000)
                assert sine(Q(289,2))[0]>Q(58,100)
                for f in range(201):
                    x=Q(815,1000)*f;y=Q(58,100)*f
                    assert down(x+half)-2*down(y+half)<=0
                    assert down(F*x)-2*down(F*y)<=1
                p=end;v=one
            elif t in (2,3):
                # x velocity nonpositive: its truncation cannot help.
                # Positive x: for t<=3 the y velocity is >= -2 before
                # friction. A projected post-velocity <=4 suffices.
                assert sine(Q(361,2))[0]*200>-2
                v=F*u+2
                assert v>4
        # Integer normals give integer projections after both roundings.
        p,v=Q(down(p)),Q(down(v))
        b.append((end,p))
    return b


def certified_round(r):
    a,b=r
    i=down(a+half)
    assert i-half<a<=b<i+half,(r,i)
    return i


def certified_trunc(r):
    a,b=r
    assert int(a)==int(b)
    return int(a)


def a_path(T):
    t0=499-T
    x=field(t0,"A1","x_after")-4400
    y=field(t0,"A1","y_after")
    vx=field(t0,"A1","vx_after")
    vy=field(t0,"A1","vy_after")
    assert (x,y,vx,vy)==((-1459,6776,136,0) if T==4 else (-1619,6776,0,0))
    data=[(x,y,vx,vy,None,None)]
    for t in range(1,T+1):
        angle=-min(90,18*t)
        z=200 if 2<=t<=8 else 0
        u=tuple(vx+z*q for q in cosine(angle))
        v=tuple(vy+z*q for q in sine(angle))
        seg=((x+u[0],x+u[1]),(y+v[0],y+v[1]))
        x,y=x+certified_round(u),y+certified_round(v)
        vx=certified_trunc(tuple(F*q for q in u))
        vy=certified_trunc(tuple(F*q for q in v))
        assert min(y,seg[1][0])>=478
        data.append((x,y,vx,vy,seg,z))
    return data


LONG=((-998,-61),(-951,-309),(-581,-814),(-1,-2),(-301,-954),
      (9,-1000),(139,-990),(317,-948),(317,-948),(391,-921),
      (438,-899),(477,-879),(508,-862))
SHORT=((-993,-122),(-948,-317),(-804,-595),(-629,-777))


def early(T,out):
    """One common sequence of legal commands against every B continuation."""
    assert 4<=T<=13
    start=499-T
    for i,p in enumerate(PODS):
        s=(2*(i%2)-1)
        assert field(start,p,"gates")==6
        assert field(start,p,"heading_after")==((s*(max(T-11,0)*18+90))%360 if i>=2 else 0)
        if i>=2:
            assert [field(start,p,t) for t in ("x_after","y_after","vx_after","vy_after")]==[4596,s*6764,0,0]
        assert int(ROWS[start]["clock_"+"AB"[i//2]])>T
    seq=a_path(T)
    h=90+18*max(0,T-11)
    low=br((0,-1),h,T)
    normals=SHORT if T==4 else LONG
    min_margin=10**5
    for t in range(1,T+1):
        n=normals[t-1]
        if t==4 and T!=13 and T>4:n=(-629,-777)
        bounds=br(n,h,t,T==13 and t==4)
        x,y,vx,vy,seg,z=seq[t]
        a0=sum(i*j for i,j in zip(n,seq[t-1][:2]))-bounds[t-1][1]
        a1=sum(min(k[0]*w,k[1]*w) for k,w in zip(seg,n))-bounds[t][0]
        a2=x*n[0]+y*n[1]-bounds[t][1]
        norm=sqhi(sum(i*i for i in n))
        margin=min(a0,a1,a2)/norm-800
        table=low[t]
        assert margin>0 and max(table)<-800,(T,t,margin,n)
        min_margin=min(min_margin,margin)
        out.append([500-T,499-T+t,t,z,x,y,vx,vy,*n,down(margin*1000),down(-max(table)*1000)])
    assert T==13 or all(row[1]>600 for row in seq)
    assert (x*x+y*y<600**2)==(T==13)
    assert x*x+y*y<low[T][1]**2
    return dict(turn=500-T,T=T,x=x,y=y,A_distance_upper=up(sqhi(x*x+y*y)),
                B_abs_y_lower=down(-low[T][1]),min_slack_milli=down(min_margin*1000),
                next_gate=T==13)


def archive(lines,write):
    s=io.StringIO(newline="")
    w=csv.writer(s,lineterminator="\n")
    w.writerow(["start_turn","turn","step","thrust","A1_x_from_gate","A1_y_from_gate",
                "A1_vx","A1_vy","normal_x","normal_y","separation_slack_milli_floor",
                "B_abs_y_milli_floor"])
    w.writerows(lines)
    path=HERE/"data"/"open_finish.csv"
    if write:path.write_text(s.getvalue(),encoding="utf-8",newline="")
    else:assert path.read_text(encoding="utf8")==s.getvalue()


def run(write=False):
    lines=[]
    results=[early(T,lines) for T in range(13,3,-1)]
    archive(lines,write)
    return dict(separating_planes=len(lines),starts=results)


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use ordinary Python")
    print(run())
