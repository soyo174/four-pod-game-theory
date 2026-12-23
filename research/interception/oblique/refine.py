"""Refine delay >=6 using a monotone acceleration cover, not angle samples.
The shield release states and no-recontact proof come from certificate.py.
"""
from math import isqrt, sqrt
from functools import lru_cache
from pathlib import Path
import csv
from certificate import shield, normal

# Every nonnegative acceleration <=200 is dominated at the integer
# thresholds by a pair in this set. One squared grid unit of extra radius.
@lru_cache(None)
def front():
    acc=[]
    for i in range(6801):
        j=isqrt(6800**2+1-i*i)
        if i<6800 and isqrt(6800**2+1-(i+1)**2)==j: continue
        acc.append((i,j,(i+17)//34,(j+17)//34))
    return acc

# At turn 7 + 2/21 a solo delay of 6 is attained. All turns through 7
# already exclude entry by the (4,1) support bound in certificate.py.
def optimistic(p,v,w,left):
    V=4*v+w
    for _ in range(left):
        p+=V+827
        V=(85*(V+825))//100+5
    return p*21+2*(V+827)
def safe(a):
    return a<0 and a*a>17*(600*21)**2

@lru_cache(None)
def next_steps(v,w):
    # Retain distinct upper states; no angular discretization.
    out=set()
    for i,j,dx,dy in front():
        a=v*34+i;b=w*34+j
        u=a//40+int(a<0);t=b//40+int(b<0)
        out.add((v+dx,w+dy,u,t))
    return sorted(out)
def poly(x,y,a,b):
    return a*a+b*b,2*(a*x+b*y),x*x+y*y-600**2
A,B,C=poly(-638,-152,580,113)
disc=B*B-4*A*C
assert B<0 and C>0 and disc>0
def nonnegative_at_root(x,y,a,b):
    # p(z) at z=(-B-sqrt(disc))/(2*A).
    # 2*A^2 p(z) = M + N sqrt(disc). Compare entirely with integers.
    u,v,w=poly(x,y,a,b)
    L=A*v-u*B
    M=2*A*(A*w-u*C)-B*L
    N=-L
    if N>=0:return M>=0 or N*N*disc>=M*M
    return M>=0 and M*M>=N*N*disc

def refine(h,k,sharp=False):
    layer={shield(h,k,True)}
    counts=[]
    for step in range(3):
        alt=set()
        for x,y,v,w in layer:
            for dx,dy,u,t in next_steps(v,w):
                X=x+dx;Y=y+dy
                if not safe(optimistic(4*X+Y,u,t,2-step)):
                    alt.add((X,Y,u,t))
        layer=alt
        counts.append(len(alt))
    found=False
    for x,y,v,w in layer:
        for _,_,ax,ay in front():
            a=v+ax;b=w+ay
            assert x*21+max(0,2*a)<0 and y*21+max(0,2*b)<0
            if sharp:
                assert a>=0 and b>=0
                if (x,y,a,b)==(-638,-152,580,113):found=True
                assert nonnegative_at_root(x,y,a,b)
            else:
                X=21*x+max(0,2*a);Y=21*y+max(0,2*b)
                if X*X+Y*Y <= (21*600)**2:return False,counts
    if sharp:assert found
    return True,counts

if __name__=='__main__':
    normal()
    print('acceleration corners',len(front()),'terminal polynomial',A,B,C)
    folder=Path(__file__).resolve().parent
    upper={}
    for line in (folder/'go.txt').read_text('utf-8-sig').splitlines():
        if 'GRID ' in line:
            h,k,t=line.split('GRID ')[-1].split()
            upper[int(h),int(k)]=float(t)
    assert len(upper)==45
    rows=[]
    for h in range(118,123):
        for k in range(176,185):
            lb,t,nx,ny=shield(h,k)
            reason='support'
            if lb<6:
                if upper[h,k]<6:
                    reason='Go counterexample'
                else:
                    result,counts=refine(h,k)
                    print(h,k,result,counts)
                    assert result
                    reason='integer cover'
            assert (reason=='Go counterexample')==(upper[h,k]<6)
            rows.append([-h,-k,int(reason!='Go counterexample'),reason,upper[h,k]])
    print('confirmed >=6',sum(r[2] for r in rows),'confirmed <6',sum(1-r[2] for r in rows))
    with (folder/'classification.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['Ax','Ay','guaranteed_6','evidence','delay_of_grid_response'])
        writer.writerows(rows)
    print('sharp',refine(120,180,True))
    z=2*C/(-B+sqrt(disc))
    print('exact central root',z,'delay',6+z-2/21)

