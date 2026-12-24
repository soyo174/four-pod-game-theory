"""Check the elimination identities and degrees on a non-axis instance."""
from sympy import symbols,expand,Poly,rem,QQ,cancel
x,y,b,t=symbols('x y b t')
R=800
r=(1370,200)
G=sum(v*v for v in r)-R*R
def dot(a,b):return sum(p*q for p,q in zip(a,b))
e=(4,1)
def check(wx,wy,kappa,beta):
    w=wx,wy
    E=dot(r,w)
    D=E*E-G*dot(w,w)
    L=E+b
    N=[L*z-G*f for z,f in zip(r,w)]
    def reduce(expr):return rem(expand(expr),b*b-D,b)
    assert reduce(dot(N,N)-R*R*L*L)==0
    assert reduce(dot(w,N)-b*L)==0
    # Y + ell W, expressed after clearing R*L^2.
    k=QQ(11,3)
    eps=QQ(1,100000)
    J=kappa*b+beta
    F=R*L**2*(k*dot(e,(x+wx,y+wy))-1234)-((k*L-G)*J+eps*L)*dot(e,N)
    f=reduce(F)
    P=f.subs(b,0)
    Q=f.coeff(b,1)
    T=expand(P*P-D*Q*Q)
    degs=[Poly(p,x,y).total_degree() for p in (P,Q,T)]
    assert all(a<=d for a,d in zip(degs,[3,2,6]))
    print('degrees in u for fixed enemy velocity:',degs)
    return P,Q,T
for kappa,beta in [(QQ(1,440),0),(QQ(1,880),120)]:
    check(987-x,35-y,kappa,beta)
# Verify the 12-degree angular bound at fixed u with t=tan(theta/2).
P,Q,T=check(800+200*(1-t*t)/(1+t*t)+120,400*t/(1+t*t)+180,QQ(1,880),120)
out=[Poly(cancel(f*(1+t*t)**d),t).degree() for f,d in zip([P,Q,T],[3,2,6])]
print('angular degrees after clearing denominators:',out)
assert all(a<=d for a,d in zip(out,[6,4,12]))
