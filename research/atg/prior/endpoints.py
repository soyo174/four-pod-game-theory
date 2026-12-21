"""Edge inspection on J with exact integer brackets for the algebraic values."""
from math import radians, acos, sqrt, tan, isqrt
S = 10**42
C = isqrt(10*S*S+2*isqrt(5*S**4))//4
D = (isqrt(5*S*S)-S)//4
# A loose independent bracket of width 3 units is sufficient.
def bracket(f,a,b,K=27_00002):
    t = isqrt((a*a+b*b)*S*S)
    if f==0:
        return (11*(b*(C-1)+a*(D-1))*S//(t+1),11*(b*(C+2)+a*(D+2))*S//t+1)
    r=K*(S//100000)
    return (r-f*a*S*S//t-1, r-f*a*S*S//(t+1)+1)
lo,hi=1098960*S//100000,1099040*S//100000
def extreme(f,n,K=27_00002,top=True):
    v=(hi if top else lo)
    x=v/S
    if not f:
        y=tan(acos(x/11)+radians(18))
    else:
        z=(K/1e5-x)/f
        y=z/sqrt(1-z*z)
    a,b=0,1
    p,q=1,1
    while b+q<=n:
        if (a+p)<y*(b+q): a+=p;b+=q
        else:p+=a;q+=b
    # Correct any initial floating point misplacement with exact brackets.
    def above(a,b):
        l,r=bracket(f,a,b,K)
        assert r<v or l>v
        return l>v
    while not above(a,b):
        t=(n+q)//b
        a,b,p,q=t*a-p,t*b-q,a,b
    while above(p,q):
        t=(n+b)//q
        a,b,p,q=p,q,t*p-a,t*q-b
    assert b*p-a*q==1 and b+q>n
    while True:
        i,j=(p,q) if top else (a,b)
        l,r=bracket(f,i,j,K)
        yield ((v-l if top else l-v)*1e12/S,(f,i,j),l,r)
        if top:
            t=(n+b)//q
            a,b,p,q=p,q,t*p-a,t*q-b
        else:
            t=(n+q)//b
            a,b,p,q=t*a-p,t*b-q,a,b
def inspect():
    for top in [True,False]:
        print("top",top)
        for f,n,K in [(0,1041419,0),(4,1046800,1099998),(4,1036799,1099998)]:
            it=extreme(f,n,K,top)
            print([next(it)[:2] for _ in range(7)])
        for K,start in [(2700002,52),(2900002,59),(5100002,130)]:
            print("K",K,sorted(next(extreme(f,1036799,K,top))[:2] for f in range(start,201))[:5])
if __name__=="__main__":
    inspect()
