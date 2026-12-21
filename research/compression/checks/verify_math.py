"""Arithmetic for chapters 4, 4B, 6 and 7. Does not assume a numerical optimizer.
Python 3.11+. Run verify_pairs.py first if the table is absent.
"""
from pathlib import Path
from fractions import Fraction as Q
from math import comb
from collections import Counter
import csv

DATA=Path(__file__).resolve().parents[1]/'data'
def ceildiv(i,j):return -((-i)//j)

def dims(m,eta):
    assert m>=1 and eta>=0
    L=(m*eta.numerator)//eta.denominator
    lo=max(0,m//(L+1)-1)
    hi=max(0,ceildiv(m,L+1)-1)
    if lo%2 and (lo+1)*(L+1)<m:lo+=1
    if eta:
        hi=min(hi,max(0,2*ceildiv(eta.denominator,2*eta.numerator)-2))
    assert 0<=lo<=hi<=m-1 and hi-lo<=1
    return lo,hi

def test_dims():
    # Compare direct inversion with the separate width expressions, using
    # exact rational comparisons at and between the candidate transitions.
    for m in range(1,65):
        bounds=[]
        for k in range(1,m+1):
            upper=Q(ceildiv(m,k)-1,m)
            if k%2:
                lower=Q(m//(k+1),m)
                upper=min(upper,Q(1,k+1))
            else:lower=upper
            assert lower<=upper
            bounds.append((lower,upper))
            L=ceildiv(m,k)-1
            # Doubled integer coordinates check the cyclic half-grid shifts.
            anchor=[2*(j*m//k)+(L%2) for j in range(k)]
            for p in range(0,2*m,2):
                assert min(min((a-p)%(2*m),(p-a)%(2*m)) for a in anchor)<=L
        probes=sorted(set([Q(0),Q(1)]+[v for t in bounds for v in t]))
        probes+=[(a+b)/2 for a,b in zip(probes,probes[1:])]
        for eta in probes:
            lo=1+max((i for i,t in enumerate(bounds) if t[0]>eta),default=-1)
            hi=min(i for i,t in enumerate(bounds) if t[1]<=eta)
            assert dims(m,eta)==(lo,hi),(m,eta,lo,hi)
    m=2_000_000
    assert dims(m,Q(1,1000))==(998,998)
    assert m//999==2002 and m-998*2001==3002
    assert (comb(998,499)-1).bit_length()==993
    assert (comb(2000,1000)-1).bit_length()==1995
    assert Q(1,1000)/Q(1,2*m)==4000
    assert Q(2002,m)>Q(1,1000)
    with (DATA/'dimensions.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['m','tolerance_fraction','tolerance_approx','lower','upper','exact'])
        for m in [2_000_000,2_097_152]:
            for e in sorted({Q(0),Q(1,2*m),Q(1,m),Q(2,m),Q(3,m),Q(7,m),Q(11,m),
                   *[Q(1,i) for i in [10**7,4000000,2000000,10**6,500000,100000,50000,10000,
                         5000,4000,2000,1500,1100,1024,1002,1001,1000,999,998,997,800,500,250,200,
                         100,99,64,50,25,20,11,10,7,5,4,3,2,1]]}):
                lo,hi=dims(m,e)
                w.writerow([m,str(e),format(float(e),'.14g'),lo,hi,int(lo==hi)])
    print('dimension bounds verified, m=2000000 eta=1/1000: 998, finite bits 993..1995')

def test_priority():
    m=2_000_000
    beta,eta=Q(1,16),Q(1,1000)
    u=(1+beta)/(2*m)
    assert 2*(beta/2+Q(1,8000))/63<eta
    assert (m//63)*u>Q(1005,1000000)>eta
    assert 31*Q(1005,1000000)<beta/2
    assert m//531==3766 and 3766*u==Q(100034375,10**11)>Q(10001,10**7)>eta
    assert Q(530*465,66)<(Q(6211,100)-1)**2
    assert Q(6211,100)*Q(10001,10**7)<beta
    assert m*u/532<eta
    print('priority 15/16: 62 continuous, mixed width between 465 and 530')

def inverse(a):
    n=len(a)
    g=[[Q(x) for x in row]+[Q(j==i) for j in range(n)] for i,row in enumerate(a)]
    for j in range(n):
        k=next(i for i in range(j,n) if g[i][j])
        g[j],g[k]=g[k],g[j]
        g[j]=[x/g[j][j] for x in g[j]]
        for i in range(n):
            if i!=j:g[i]=[x-g[i][j]*y for x,y in zip(g[i],g[j])]
    assert all(g[i][j]==int(i==j) for i in range(n) for j in range(n))
    return [row[n:] for row in g]
def apply(a,x):return [sum(u*v for u,v in zip(row,x)) for row in a]

def test_bases():
    def bits(s,indices=range(10)):return [int(str(i) in s) for i in indices]
    with (DATA/'ten-tests.csv').open(encoding='utf-8') as f:
        r=csv.reader(f);next(r)
        labels=Counter(''.join(str(i) for i,v in enumerate(z[2:]) if v=='1') for z in r)
    labels['']=40401-sum(labels.values())
    assert len(labels)==25 and labels['']==34178
    Q0='0 1 2 3 4 5 6 7 28 59'.split()
    Q1='0 2 3 4 5 6 7 18 19 289'.split()
    Qb='0 3 4 6 7 23 56'.split()
    assert all(labels[x]>=u for x,u in Counter(Q0+Q1).items())
    assert min(labels[x] for x in Qb)>=34
    for seq,norm in [(Q0,12),(Q1,13),(Qb,9)]:
        idx=[0,2,3,4,5,6,7] if seq==Qb else list(range(10))
        base=list(zip(*(bits(x,idx) for x in seq)))
        inv=inverse(base)
        assert sum(sum(map(abs,row)) for row in inv)==norm
        if seq==Qb:continue
        whole,half=(('0 3 4 6 7','1 2 5 189 28 59') if seq==Q0 else ('0 3 4 5 6 7','2 18 19 289'))
        w={x:Q(1) for x in whole.split()}
        w.update({x:Q(1,2) for x in half.split()})
        assert sum(w.values())==8 and all(w[x]>=Q(1,2) for x in seq)
        assert all(sum(v for name,v in w.items() if str(i) in name)==1 for i in range(10))
        for label in labels:
            y=bits(label)
            z=apply(inv,y)
            assert max(map(abs,z))<=1 and sum(z)==sum(y[:8])
            assert apply(base,z)==y
            u=w.copy()
            for x,b in zip(seq,z):u[x]-=b/2
            u[label]=u.get(label,0)+Q(1,2)
            assert min(u.values())>=0 and 1<=sum(u.values())<=Q(17,2)
            assert all(sum(v for name,v in u.items() if str(i) in name)==1 for i in range(10))
        print('basis',seq,'inverse entrywise sum',norm,'all 25 profiles verified')
    assert 51*13==663 and 3*Q(17,2)/51==Q(1,2)
    assert all(1+max(7,10-t)+min(3,t)==11 for t in range(11))
    for m in (6,7,8,512):
        assert 2**(m-3)-1>m
        eps=Q(1,8*m**3)
        assert 1/(4*m*m*(1+m*eps))>m*eps
    print('inequality counts 40412, 1025 and 18: arithmetic checks passed')

if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions.')
    test_dims()
    test_priority()
    test_bases()
