"""Certificate for the 36 independent simultaneous choice times. Witness CSVs start at launch."""
from fractions import Fraction as F
from math import floor,cos,sin,radians,trunc
from itertools import combinations,product
from collections import Counter
import io,csv
from steering import PODS,HERE,field,delta
from open_finish import cosine,sine
from private_angles import direction,payload_id
from race_replay import heading
from simulate import step,price,SH
from pulse_game import N,D

# Start of a stationary interval, last stationary turn, first impulse, count.
WINDOWS=((33,67,41,4),(83,148,84,8),(170,231,178,8),(249,312,250,8),(328,390,329,8))
PULSES=[s+7*j for l,h,s,n in WINDOWS for j in range(n)]
assert len(PULSES)==N
LABELS=((151,152),(28,29))
W={t:(l,h,s,n)for l,h,s,n in WINDOWS for t in range(l,h+1)}
R=lambda v:floor(v+.5)
RAY={0:(1,0),90:(0,1),180:(-1,0),270:(0,-1)}


def min_d2(x,y,dx,dy):
    t=max(0,min(F(1),F(-x*dx-y*dy,dx**2+dy**2)))if dx or dy else 0
    return (x+dx*t)**2+(y+dy*t)**2


def geometry():
    # Independent integer proof from the base path. Each segment moves by
    # at most 5 in x and 1/2 in y compared to the base segment.
    sep=10**12
    inside=0;outside=10**12
    for t in range(498):
        steps=[]
        for i,p in enumerate(PODS):
            x=field(t-1,p,"x_after")if t else 0
            y=field(t-1,p,"y_after")if t else (-500,500,-1500,1500)[i]
            dx=field(t,p,"x_after")-x
            dy=field(t,p,"y_after")-y
            steps.append((x,y,dx,dy))
            assert dx**2+dy**2<3000**2  # less than the gap between distinct disks
            prev=field(t-1,p,"gates")if t else 0
            gate=4400*((prev+1)%3)
            dist=min_d2(x-gate,y,dx,dy)
            if field(t,p,"gates")==prev:
                outside=min(outside,dist);assert dist>F(6058,10)**2
            else:
                inside=max(inside,dist)
                assert field(t,p,"gates")==prev+1 and dist<F(5942,10)**2
            if t in W:
                assert dx==dy==field(t,p,"force")==field(t-1,p,"vx_after")==field(t-1,p,"vy_after")==0
            if t==497:
                assert abs(y)>6500
                if i<2:
                    assert dx==283 and dy==0
                    assert 282+cosine(18)[0]>F(565,2) and sine(18)[1]<F(1,2)
                    assert (282+cosine(18)[0])*17/20>=240 and 283*17<241*20
            # Other segments have cardinal thrust, or no thrust.
            elif field(t,p,"force"):
                assert field(t,p,"heading_after")%90==0
        for a,b in combinations(steps,2):
            sep=min(sep,min_d2(*(x-y for x,y in zip(a,b))))
    assert sep>919**2 and 25+F(1,4)<F(58,10)**2
    err=F(46,100)
    assert sine(29+err)[1]<F(1,2) and cosine(29+err)[0]>F(1,2)
    # Before the first pulse aim at (-2,1), angle 153.43...  From a
    # given start all but possibly the last turn go toward that ray.
    from verify_words import vector_angle
    a,b=vector_angle(-2,1)
    assert 153<a<=b<154
    for l,h,s,n in WINDOWS:
        last=s+(n-1)*7
        assert last<=h and n%2==0
        for p in PODS:
            u=field(l-1,p,"heading_after");v=field(h+1,p,"heading_after")
            assert v in (0,180)
            assert u in (0,90,180,270)
            for d in LABELS[0]:
                assert abs(delta(u,d))+err<18*(s-l+1)
            for d in LABELS[1]:
                assert abs(delta(d,v))+err<18*(h+1-last)
    # In each of the six intermediate turns, aim at (+/-2,1).
    # All six saturate: the minimum total separation from that aim is >120.
    # The seventh turn goes straight to the new chosen angle. Readings depend
    # only on the two integer labels, never on the hidden sub-degree symbols.
    for a,b in product(*LABELS):
        assert a-b+2*err<126 and a-b-2*err>108
    return dict(base_d2=str(sep),min_no_pass_d2=str(outside),max_pass_d2=str(inside),
                stages=PULSES,windows=WINDOWS,perturbation_squared_max="101/4")


def cmd(t,i,seed,defect):
    pod=PODS[i]
    if t in W:
        l,h,s,n=W[t]
        if t<s:return -2,1,0
        j,k=divmod(t-s,7)
        if j<n and not k:
            idx=PULSES.index(t)
            d=LABELS[j%2][(i+seed+idx)%2]
            msg=(0,2**32-1)[(seed+i+idx//2)%2]
            x,y=direction(d,msg)
            assert payload_id(d,(x,y))==msg
            f=int(i%2==0)
            if t==defect and i==3:f=1
            return x,y,f
        if j<n-1:return (2 if j%2==0 else -2),1,0
        return (*RAY[field(h+1,pod,"heading_after")],0)
    if t==498:
        if i<2:return 1,0,(200,6)[i]
        return 1,0,(SH,20)[i-2]
    if t==499:
        if i<2:return 0,1 if i==0 else -1,(200,199)[i]
        return 1,0,SH
    return tuple(field(t,pod,k)for k in ("target_dx","target_dy","force"))


def replay(seed=0,defect=None,save=None,write=False):
    body=[(0,y,0,0)for y in (-500,500,-1500,1500)]
    angles=[None]*4
    delta_x=[0]*4
    lines=[];c=Counter()
    for t in range(500):
        row=dict(turn=t)
        commands=[]
        for i,p in enumerate(PODS):
            dx,dy,f=cmd(t,i,seed,defect)
            x,y,u,v=body[i]
            tx=x+3600+dx;ty=y+5000+dy
            assert -2**20<=tx<2**20 and -2**20<=ty<2**20
            row[p+"_target_x"]=tx;row[p+"_target_y"]=ty
            row[p+"_thrust"]="BOOST"if not t else "SHIELD"if f<0 else f
            h=heading(angles[i],dx,dy)
            angles[i]=h
            if t<498:
                if t in PULSES:
                    assert R(h)in LABELS[PULSES.index(t)%2]
                    if f:delta_x[i]+=1 if h<90 else -1
                    assert -D-1<=delta_x[i]<=D
                if t not in W:assert R(h)==field(t,p,"heading_after")
                if h in RAY:a,b=RAY[h]
                else:a,b=cos(radians(h)),sin(radians(h))
                u+=f*a;v+=f*b
                values=(R(x+u),R(y+v),trunc(u*17/20),trunc(v*17/20))
                expected=[field(t,p,k)for k in ("x_after","y_after","vx_after","vy_after")]
                expected[0]+=delta_x[i]
                assert values==tuple(expected),(p,t,h,values,expected)
                body[i]=values
            else:
                commands.append((f,h*(1 if i%2 else -1),False))
        if t>=498:
            for i in (0,1):
                def wrap(st,k):return st[0]+k,*st[1:]
                # B first shield locks propulsion but the next command is also shield.
                a,b=step(wrap(body[i],-4400),wrap(body[i+2],-4400),commands[i],commands[i+2],2*i-1,c)
                body[i],body[i+2]=wrap(a,4400),wrap(b,4400)
        for i,p in enumerate(PODS):
            for k,v in zip(("x","y","vx","vy","heading"),body[i]+(R(angles[i]),)):
                row[p+"_"+k]=v
            row[p+"_gates"]=field(min(t,497),p,"gates")
        for team in ("A","B"):
            row["clock_"+team]=field(min(t,497),"clock",team)-max(0,t-497)
        lines.append(row)
    prices=[price((x-4400,y))for x,y,u,v in body]
    gap=min(prices[2:])-min(prices[:2])
    assert gap==(-16788 if defect is None else 572224),(defect,gap)
    if save:
        z=io.StringIO(newline="")
        writer=csv.DictWriter(z,list(lines[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(lines)
        file=HERE/"data"/save
        if write:file.write_bytes(z.getvalue().encode("ascii"))
        else:assert file.read_bytes()==z.getvalue().encode("ascii")
    return dict(offsets=delta_x,margin=gap,prices=prices,collisions=dict(c))


def run(write=False):
    g=geometry()
    a=replay(save="pulse_hold.csv",write=write)
    b=replay(defect=PULSES[0],save="pulse_missed.csv",write=write)
    for h in PULSES[::2]:
        s=replay(1,h)
        assert s==b
    return dict(geometry=g,centered=a,one_extra_b=b,full_replays=2+N//2)


if __name__=="__main__":
    if not __debug__:raise SystemExit("Keep assertions")
    print(run(True))
