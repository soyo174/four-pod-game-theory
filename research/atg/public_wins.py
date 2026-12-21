"""Open continuation from a public certificate. No restriction on B's moves.
Intervals cover even unknown A locks at starts 488..495.
"""
from open_finish import Q,F,sqhi,br,SHORT,down,up
from contact_bounds import boost,I
from steering import PODS,field,ROWS,HERE
from math import isqrt

DELAY=((-996,-87),(-964,-267),(-834,-552),(-799,-602),(-581,-814),
       (-500,-866),(-301,-954),(-52,-999),(9,-1000),(17,-1000),(165,-986),(225,-974))
VERT=(0,-1)


def verify_public(T):
    assert 4<=T<=12
    normals=SHORT if T==4 else DELAY
    start=499-T
    h=90+18*max(T-11,0)
    for i,p in enumerate(PODS):
        s=2*(i%2)-1
        init=(-1459,6776,136,0,0) if T==4 else (-1619,6776,0,0,0)
        pre=tuple(field(start,p,k) for k in ("x_after","y_after","vx_after","vy_after","heading_after"))
        assert pre==(4596,s*6764,0,0,s*h%360) if i>=2 else pre==(init[0]+4400,s*init[1],init[2],0,0)
        assert field(start,p,"gates")==6 and int(ROWS[start]["clock_"+"AB"[i//2]])>T
    x,y,u,v=map(I,init[:4])
    cs=br(VERT,h,T)
    gap=[]
    for t,n in enumerate(normals[:T],1):
        test=br(n,h,t)
        raw=(n[0]*x+n[1]*y).a-test[t-1][1]
        wait=1 if T==4 else 3
        if t>wait:
            a,b=boost(t)
            u+=a;v+=b
        X=x+u;Y=y+v
        beg=(n[0]*X+n[1]*Y).a-test[t][0]
        x=X.rnd();y=Y.rnd()
        end=(n[0]*x+n[1]*y).a-test[t][1]
        u=(F*u).trunc();v=(F*v).trunc()
        assert min(Y.a,y.a)>600 and -max(cs[t])>800
        margin=min(raw,beg,end)/sqhi(n[0]**2+n[1]**2)-800
        assert margin>0,(T,t,margin)
        gap.append(down(1000*margin))
    sa=(x.sq()+y.sq()).b;sb=cs[-1][1]**2
    assert sa<sb
    return dict(start=500-T,T=T,coast=wait,minimum_slack_milli=min(gap),
                horizontal=[int(x.a),int(x.b)],vertical=[int(y.a),int(y.b)],
                A_distance_upper=up(sqhi(sa)),B_abs_y_lower=down(-cs[-1][1]),
                score_gap_lower=int(sb-sa))


def public_facts():
    """Check the public tests allowing all completions at these records.
    The sufficient class uses no speed over 950, at most 3 gates per turn.
    """
    largest=max(field(t,p,"vx_after")**2+field(t,p,"vy_after")**2
        for p in PODS for t in range(499))
    # Independent symmetric ceiling, including all collision circuits.
    assert largest<=950**2
    # 79 events, four pods, no need to use the exact acceleration direction.
    cap=28800*79+4*max(10*950**2,(950+650)**2)
    assert cap<(7600-145)**2
    assert 79*Q("1.81")+1<145
    # Common frame 0 implies no mass-10, then no unused boosts.
    assert 13*552>F*3*650+40 and 4*552>F*(3*650+200)+4
    for j in [495,496,497]:
        for k,p in enumerate(PODS[:2]):
            b=PODS[k+2]
            r=field(j-1,b,"x_after")-field(j-1,p,"x_after")
            v=field(j-1,p,"vx_after")
            u=field(j,p,"x_after")-field(j-1,p,"x_after")-v
            assert u>0 and r-v-64>800
            assert field(j-1,b,"heading_after")==[270,90][k]
    # The old terminal public vector, including both reflected headings.
    last=[]
    for i,p in enumerate(PODS):
        v=[field(498,p,k) for k in ("x_after","y_after","vx_after","vy_after","heading_after")]
        v[0]-=4400;last.append(v)
    assert last==[[-604,-6776,0,0,340],[-604,6776,0,0,20],
                  [196,-6776,204,-10,270],[196,6776,204,10,90]]
    return dict(max_speed_squared=largest,common_cap=950,travel_bound=int(up(sqhi(cap)))+145,
                clear_lock=[496,497,498],terminal=last)


def run():
    return dict(public=public_facts(),guarantees=[verify_public(T) for T in range(12,3,-1)])


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    print(run())
