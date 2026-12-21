"""Verify the sharp 10-to-9 threshold of 05-threshold.md. Python 3.11+, -O forbidden.
Only integer arithmetic and rational polynomials. No LP solver is required.
"""
import csv
from fractions import Fraction as Q
from pathlib import Path

DATA=Path(__file__).resolve().parents[1]/"data"
I=range(10)
PROFILES=['','0','023','02589','056','1','18','189','19','2','23','234',
          '28','289','3','34','4','5','56','567','589','59','6','67','7']
POLY=[Q(n) for n in (-24,174,-165,143,-22,2)]
def evalp(p,x):
    r=0
    for c in reversed(p):r=r*x+c
    return r
def trim(p):
    while p and not p[-1]:p.pop()
    return p
def diff(a,b):
    u=a[:]+[Q(0)]*max(0,len(b)-len(a))
    for j,v in enumerate(b):u[j]-=v
    return trim(u)
def mul(a,b):
    r=[Q(0)]*(len(a)+len(b))
    for i,x in enumerate(a):
        for j,y in enumerate(b):r[i+j]+=x*y
    return trim(r)
def divide(a,b):
    assert b and b[-1]
    r=a[:]; q=[Q(0)]*max(0,len(a)-len(b)+1)
    while len(r)>=len(b):
        h=len(r)-len(b)
        z=r[-1]/b[-1]
        q[h]=z
        for i,x in enumerate(b):r[i+h]-=z*x
        trim(r)
    return trim(q),r
def inv(a):
    r,s=POLY,a
    u,v=[],[Q(1)]
    while s:
        q,t=divide(r,s)
        r,s=s,t
        u,v=v,diff(u,mul(q,v))
    assert len(r)==1 and r[0]
    return [x/r[0] for x in u]
lo,hi=Q(158,1000),Q(159,1000)
assert evalp(POLY,lo)<0<evalp(POLY,hi)
assert 174-330*hi-88*hi**3>0
for _ in range(110):
    mid=(lo+hi)/2
    if evalp(POLY,mid)<0:lo=mid
    else:hi=mid

class A:
    __slots__=('p',)
    def __init__(self,a):
        if isinstance(a,A):self.p=a.p
        elif isinstance(a,list):
            self.p=divide(trim([Q(x) for x in a]),POLY)[1]
        else:self.p=trim([Q(a)])
    def __neg__(self):return A([-x for x in self.p])
    def __sub__(self,w):return A(diff(self.p,A(w).p))
    def __rsub__(self,w):return A(w)-self
    def __add__(self,w):return self-(-A(w))
    __radd__=__add__
    def __mul__(self,w):return A(mul(self.p,A(w).p))
    __rmul__=__mul__
    def __truediv__(self,w):return self*A(inv(A(w).p))
    def __rtruediv__(self,w):return A(w)/self
    def __eq__(self,w):return self.p==A(w).p
    def __ge__(self,w):
        # Ordered evaluation at the isolated positive root. No zero
        # inferred from an approximate sign: a zero must reduce exactly.
        p=(self-w).p
        if not p:return True
        l=sum(min(v*lo**i,v*hi**i) for i,v in enumerate(p))
        h=sum(max(v*lo**i,v*hi**i) for i,v in enumerate(p))
        if l>0:return True
        if h<0:return False
        raise ArithmeticError((p,l,h))
    def __le__(self,w):return A(w)>=self
    def __repr__(self):return str(self.p)

e=A([0,1])
def check_profiles():
    profiles={''}
    with (DATA/'ten-tests.csv').open(encoding='utf8') as file:
        rows=csv.reader(file)
        assert next(rows)==["A0","A1"]+[f"C{i}" for i in I]
        for row in rows:profiles.add(''.join(str(i) for i in I if row[2+i]=='1'))
    assert profiles==set(PROFILES)

def check_dual(mask,dual,eps,limit,exact):
    # Larger objective is worse. Each out inequality is
    # sum_{j notin S} v_ij - eps x_i <= 0   (i in S)
    # Each profile inequality is l.h.s. <= d_group.
    one=e*0+1 if exact else 1
    sg=[(mask>>i)&1 for i in I]
    x=[0]*10
    v=[[0]*10 for i in I]
    cost=[0,0]
    for key,z in dual.items():
        assert z>=0
        if z==0:continue
        typ,t,s=key.split('_')
        assert s in PROFILES
        u=int(t)
        B=set(map(int,s))
        if typ=='out':
            assert u in B and u in I
            x[u]-=eps*z
            for j in I:
                if j not in B:v[u][j]+=z
        else:
            assert typ=='prof' and u in (0,1)
            cost[u]+=z
            for i in I:
                if i in B:x[i]+=z if sg[i]==u else -z
                if sg[i]!=u:
                    for j in I:v[i][j]+=z*((i in B)-(j in B))
    assert all(v[i][j]>=0 for i in I for j in I if i!=j),(mask,'transfers')
    if exact:
        assert all(t==one for t in x),(mask,x)
        assert all(t==limit for t in cost),(mask,cost)
    else:
        assert min(x)>0 and max(cost)<=limit*min(x),(mask,x,cost)
        return max(cost)/min(x)

def easy():
    masks=set(range(512))-{182,329,438}
    ratios=[]
    with (DATA/'width9-weights.csv').open(encoding='utf8') as file:
        for row in csv.DictReader(file):
            mask=int(row.pop('mask'))
            masks.remove(mask)
            ratios.append(check_dual(mask,{k:int(v) for k,v in row.items()},Q(159,1000),Q(628,100),False))
    assert not masks and len(ratios)==509
    assert Q(628,100)*Q(159,1000)<1
    print('509 sign patterns, largest certified bound',max(ratios))

def hard():
    b=(22-16*e)/(3*(4-2*e+7*e*e))
    h=(1/e-2-5*e*b/2)/2
    a=1+e*b
    d=1+e*h
    c=(1+b-h)/(1-e)
    j=Q(1,3)+e*b/2
    r=b-c
    for mask in [182,438,329]:
        # Reversing all signs is immaterial. Orient group 1 to contain index 1.
        if mask==329:mask^=1023
        p=[i for i in (8,9) if mask>>i&1]
        plus={'1' if not p else '1'+str(p[0]):b,'2':c,'234':r,'4':d-r,'5':c,'567':r,'7':d-r}
        lines={182:['189','289','589'],438:['19','289','59'],694:['18','28','589']}
        minus={'0':a,'3':h,'6':h,**{k:j for k in lines[mask]}}
        weights={f'prof_{t}_{key}':val for t,group in enumerate((minus,plus)) for key,val in group.items()}
        for i,w in enumerate([b,h-j,h-j,c,h,h-j,c,h]):weights[f'out_{i}_{i}']=w
        for i,labels in [(8,['18','28','589']),(9,['19','289','59'])]:
            if i in p:weights[f'out_{i}_1{i}']=h-j
            else:
                for label in labels:weights[f'out_{i}_{label}']=b/2
        check_dual(mask,weights,e,1/e,True)
    print('3 remaining patterns: exact bound 1/e')

def primal():
    def terms(b):
        a=1-b
        c=b/(1-e)
        X=2*(c-a-e*b)/(3*e)
        z=a+(1-e)*X
        return a,c,X,z,X-b-e*(a+2*c)/3-e*z/2
    b=terms(0)[4]/(terms(0)[4]-terms(1)[4])
    a,c,X,z,gap=terms(b)
    assert gap==0
    x=[a,X,X,c,b,X,c,b,z,0]
    assert sum(x)==1/e and a+b==1 and all(t>=0 for t in x)
    pos=[1,2,4,5,7]
    neg=[0,3,6,8,9]
    v=[[x[i] if i==j else 0 for j in I] for i in I]
    for i in I:
        targets=[3,6] if i in pos else [1,2,5]
        for j in targets:
            t=e*x[i]/(2 if i in pos or i==8 else 3)
            v[i][j]+=t
            v[i][i]-=t
        assert sum(v[i])==x[i] and all(t>=0 for t in v[i])
    # Build the actual replacement matrix, one column per observed profile.
    gamma=b-e*sum(x[i] for i in pos)
    for name in PROFILES:
        S=set(map(int,name))
        l=[int(i in S)-e for i in I]
        h=[sum(v[i][j] for j in S)/x[i] if x[i]!=0 else int(i in S) for i in I]
        assert all(l[i]<=h[i] for i in I)
        left=sum(x[i]*l[i] for i in pos)-sum(x[i]*h[i] for i in neg)
        right=sum(x[i]*h[i] for i in pos)-sum(x[i]*l[i] for i in neg)
        assert left<=gamma<=right,(name,left,gamma,right)
        u=0 if left==right else (gamma-left)/(right-left)
        assert u>=0 and u<=1
        B=[(1-u)*l[i]+u*h[i] if i in pos else (1-u)*h[i]+u*l[i] for i in I]
        assert all(l[i]<=B[i] and B[i]<=h[i] for i in I)
        assert sum(x[i]*B[i] for i in pos)-sum(x[i]*B[i] for i in neg)==gamma
    print('9-coordinate construction: all 25 columns, exact affine dependence')

if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions.')
    check_profiles()
    easy()
    hard()
    primal()
    n=10**16
    print('root between',int(lo*n),'and',int(hi*n)+1,'times 1e-16')
