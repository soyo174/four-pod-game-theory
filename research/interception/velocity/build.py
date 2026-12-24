"""Compile the finite family into exact velocity-only deadline predicates."""
from velocity import ordinary, hit
from math import isqrt,sqrt,hypot, floor,trunc,atan2,pi
from functools import lru_cache
import csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
S=10**6
def front():
    # upper grid corners and an integer target near the interior
    for i in range(6801):
        j=isqrt(6800**2+1-i*i)
        if i<6800 and isqrt(6800**2+1-(i+1)**2)==j:continue
        if i==0 or j==6800:dy=10**9
        else:
            dy=round(500000*(j/sqrt(6800**2-j*j)+sqrt(6800**2-i*i)/i))
        yield i,j,(i+17)//34,(j+17)//34,dy
corners=list(front())
@lru_cache(None)
def moves(v,w):
    out={}
    for i,j,dx,dy,cmd in corners:
        a=34*v+i;b=34*w+j
        out[v+dx,w+dy,a//40+int(a<0),b//40+int(b<0)]=cmd
    return [(x,y,v,w,c) for (x,y,v,w),c in out.items()]
def maximal(rows):
    p={}
    for i,j,dx,dy,c in rows:p[dx,dy]=c
    out=[];last=-1
    for (dx,dy),c in sorted(p.items(),reverse=True):
        if dy>last:
            out.append((dx,dy,c));last=dy
    return out
ends=maximal(corners)
def poly(x,y,a,b):
    return a*a+b*b,2*(a*x+b*y),x*x+y*y-600**2
def root(abc):
    A,B,C=abc
    return 2*C/(-B+sqrt(B*B-4*A*C))
def check_root(abc,uvw):
    A,B,C=abc;u,v,w=uvw
    L=A*v-u*B
    M=2*A*(A*w-u*C)-B*L
    N=-L
    disc=B*B-4*A*C
    if N>=0:return M>=0 or N*N*disc>=M*M
    return M>=0 and M*M>=N*N*disc
def seed(x,y,v,w):
    # A provisional cut only. Its validity is checked by the final proof.
    for n,c in enumerate([23906,23826,23906,23906]):
        f=200/hypot(100000,c)
        a=v+f*100000;b=w+f*c
        dx=floor(a+0.5);dy=floor(b+0.5)
        if n==3:return min(120000,5+int(S*root(poly(x,y,dx,dy))))
        x+=dx;y+=dy;v=trunc(.85*a);w=trunc(.85*b)
def run(state):
    cutoff=seed(*state)
    target=-isqrt(17*(600*S)**2)
    layer={state:()};counts=[]
    for h in range(3):
        alt={}
        for (x,y,v,w),path in layer.items():
            for dx,dy,u,t,cmd in moves(v,w):
                X=x+dx;Y=y+dy
                p=4*X+Y;V=4*u+t
                for _ in range(2-h):
                    p+=V+827;V=(85*(V+825))//100+5
                if p*S+cutoff*(V+827)>=target:
                    alt[X,Y,u,t]=path+(cmd,)
        layer=alt;counts.append(len(alt))
    options=[]
    for (x,y,v,w),path in layer.items():
        for dx,dy,c in ends:
            a=v+dx;b=w+dy
            assert a>=0 and b>=0 and x*S+cutoff*a<0 and y*S+cutoff*b<0
            if (x*S+a*cutoff)**2+(y*S+b*cutoff)**2 <= (600*S)**2:
                options.append((poly(x,y,a,b),(x,y,a,b),path+(c,)))
    abc,segment,cmds=min(options,key=lambda z:root(z[0]))
    assert all(check_root(abc,z[0]) for z in options)
    assert 0<cutoff<=120000 and abc[0]*cutoff**2+abc[1]*S*cutoff+abc[2]*S*S<0
    return abc,segment,cmds,counts
if __name__=='__main__':
    print('normal',ordinary(),'corners',len(corners),len(ends))
    cache={}
    with (HERE/'table.csv').open('w',newline='') as fp:
        out=csv.writer(fp)
        out.writerow('ux uy A B C x7 y7 dx8 dy8 target5 target6 target7 target8 n5 n6 n7 delay_display'.split())
        for u in range(-118,-123,-1):
            for v in range(-176,-185,-1):
                state=hit(u,v)
                if state not in cache:cache[state]=run(state)
                abc,p,cmds,counts=cache[state]
                out.writerow([u,v,*abc,*p,*cmds,*counts,6+root(abc)-2/21])
                print(u,v,p,cmds,counts)
    print(len(cache),'distinct releases')
