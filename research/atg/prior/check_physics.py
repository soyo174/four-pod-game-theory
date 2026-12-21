"""Checks specific to the public four-pod trajectory and the fixed-force samples."""
from pathlib import Path
from itertools import combinations
import csv
import math
import sys
from endpoints import bracket,S,lo

def rows(file):
    with file.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def distance(x,y,u,v):
    a=u*u+v*v
    d=max(0,min(1,-(x*u+y*v)/a)) if a else 0
    return (x+d*u)**2+(y+d*v)**2

def replay(data):
    r=rows(data/'paired-contact-trajectory.csv')
    assert len(r)==499
    name=['A0','A1','B0','B1']
    x=[0]*4;y=[-500,500,-1500,1500];vx=[0]*4;vy=[0]*4
    angle=[None]*4;passed=[[] for _ in name]
    clock=[100,100]
    prior=10**20; minclock=100
    R=lambda z:math.floor(z+0.5)
    for i,row in enumerate(r):
        assert int(row['t'])==i
        def field(j,k):return int(row[name[j]+'_'+k])
        for j in range(4):
            dx,dy,f=[field(j,z) for z in ('target_dx','target_dy','force')]
            assert -2**20<=x[j]+3600+dx<2**20 and -2**20<=y[j]+5000+dy<2**20
            assert f==650 if not i else 0<=f<=200
            target=math.degrees(math.atan2(dy,dx))
            if not i:angle[j]=target%360
            else:
                # Compare signed headings in (-180,180] before display wrapping.
                diff=target-(angle[j]-360 if angle[j]>180 else angle[j])
                if diff>=180:diff-=360
                elif diff<=-180:diff+=360
                angle[j]=(angle[j]+max(-18,min(18,diff)))%360
            assert R(angle[j])==field(j,'heading_after'),(i,j,angle[j],field(j,'heading_after'))
            if f and angle[j]%90==0:
                c,s=[(1,0),(0,1),(-1,0),(0,-1)][int(angle[j]/90)]
                vx[j]+=c*f;vy[j]+=s*f
            elif f:
                assert i==497 and j<=1 and f==1
                vx[j]+=math.cos(math.radians(angle[j]))
                vy[j]+=math.sin(math.radians(angle[j]))
        hit=[]
        for j,k in combinations(range(4),2):
            d=distance(x[j]-x[k],y[j]-y[k],vx[j]-vx[k],vy[j]-vy[k])
            if i<498:prior=min(prior,d)
            if d<=800**2:hit.append((j,k))
        assert hit==([(0,2),(1,3)] if i==498 else [])
        X=[a+b for a,b in zip(x,vx)];Y=[a+b for a,b in zip(y,vy)]
        for j,k in hit:
            assert x[k]-x[j]==1040 and vx[j]-vx[k]==240
            assert X[k]-X[j]==800 and Y[k]==Y[j]
            # Before the last instant, x separation alone exceeds 800.
            impulse=(vx[j]-vx[k])/2
            impulse+=max(120,impulse)
            vx[j]-=impulse;vx[k]+=impulse;X[j]-=1e-5;X[k]+=1e-5
        for j in range(4):
            X[j],Y[j]=R(X[j]),R(Y[j])
            gate=(len(passed[j])+1)%3
            d=distance(x[j]-4400*gate,y[j],X[j]-x[j],Y[j]-y[j])
            assert abs(math.sqrt(d)-600)>5.81
            # One segment is shorter than the distance between gate discs.
            assert (X[j]-x[j])**2+(Y[j]-y[j])**2<3200**2
            if d<600**2:passed[j].append(i)
            vx[j]=math.trunc(17*vx[j]/20);vy[j]=math.trunc(17*vy[j]/20)
            assert [X[j],Y[j],vx[j],vy[j],len(passed[j])]==[field(j,z) for z in
                 ('x_after','y_after','vx_after','vy_after','gates')],(i,j)
        x,y=X,Y
        for j,s in enumerate(['A','B']):
            clock[j]=101 if any(i in passed[k] for k in (2*j,2*j+1)) else clock[j]-1
            minclock=min(minclock,clock[j])
            assert clock[j]==int(row['clock_'+s])
    assert minclock==6 and clock==[12,6] and prior==844705
    assert passed[0]==passed[1]==[5,72,167,239,317,409]
    assert passed[2]==passed[3]==[29,79,161,245,324,403]
    return dict(turns=len(r),precontact_min_squared=int(prior),end_clocks=clock,
                gates_A=passed[0],gates_B=passed[2])

def samples(data):
    index=rows(data/'rational-bin-index.csv')
    count=first=0; flags=[]
    for k,r in enumerate(index):
        v=int(r['flags_hex_low_bit_is_first'],16)
        n=int(r['nbins'])
        assert int(r['block'])==k and int(r['first_bin'])==first and int(r['rank0'])==count
        assert v>>n==0 and v.bit_count()==int(r['naccepted'])
        flags.append((v,count))
        count+=v.bit_count();first+=n
    assert (count,first)==(2099014,2380952)
    r=rows(data/'command-samples.csv')
    assert len(r)==1024
    axes=[[],[]]
    def solve_anchor(l,h):return (l+S//2)//S,(h+S//2)//S
    for x in r:
        rank=int(x['rank0'])
        for j in range(2):
            sign=2*j-1
            a,b='A'+str(j),'B'+str(j)
            z=int(x[a+'_bin'])
            v,prev=flags[z//256]
            jbit=z%256
            assert (v>>jbit)&1
            assert prev+(v%2**jbit).bit_count()==(rank if not j else 2**21-1-rank)
            p=sign*int(x['old_'+a+'_dy']);q=int(x['old_'+a+'_dx'])
            u=int(x[b+'_dx']);w=sign*int(x[b+'_dy']);f=int(x[b+'_force'])
            assert 0<p<q<=10**6 and 0<u<w<=10**6 and f==(4,54)[j]
            assert 37175*q<=100000*p<=37375*q
            assert math.gcd(p,q)==math.gcd(u,w)==1
            assert u*1000 < 309*math.sqrt(u*u+w*w)
            assert int(f*w/math.sqrt(u*u+w*w)+0.5)==(4,52)[j]
            al,ah=bracket(0,p,q)
            k=1099998 if not j else 2700002
            bl,bh=bracket(f,u,w,k)
            low=lo+336*z*(S//10**12)
            assert low<bl<bh<low+320*(S//10**12)<al<ah<low+336*(S//10**12)
            axes[j].append((al,ah,bl,bh))
        assert int(x['own_gap'])==36
        assert x['previous_rank_gap']==('-811' if rank else '')
        assert x['next_rank_gap']==('-1181' if rank!=2**21-1 else '')
    # Verify all combinations of A and B on either axis by integer enclosures.
    for j,arr in enumerate(axes):
        scores=((368853,369700),(370881,369664))[j]
        for i,(al,ah,_,__) in enumerate(arr):
            for k,(_,__,bl,bh) in enumerate(arr):
                assert ah<bl or al>bh
                if not j:
                    # z = round(418+(a+b)/2+1e-5), b=10.99998-P.
                    L=418*S+(al+1099998*S//100000-bh)//2+S//100000
                    H=418*S+(ah+1099998*S//100000-bl+1)//2+S//100000
                    bias=189924
                else:
                    L=-622*S+(al+2700002*S//100000-bh)//2-S//100000
                    H=-622*S+(ah+2700002*S//100000-bl+1)//2-S//100000
                    bias=0
                l,h=solve_anchor(L,H)
                assert l==h and l*l+bias==scores[i>=k if not j else i<=k]
    return dict(bitmap_count=count,command_pairs=len(r),axis_comparisons=2*len(r)**2)

def check_original(repo):
    data=repo/'data'
    return dict(trajectory=replay(data),commands=samples(data))

if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions must be enabled.')
    print(check_original(Path(sys.argv[1]) if len(sys.argv)>1 else Path('tmp/race')))
