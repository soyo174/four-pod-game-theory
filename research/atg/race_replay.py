"""500 actual simultaneous commands. Replay is specific to this certified path family.
Idle-angle bridges, an optional collision menu, then a final calibrated contact.
"""
import csv,math,random
from itertools import combinations
from pathlib import Path
from steering import HERE, PODS, field, ROWS, encode, decode, message, query_index
from steering import lift, count, target, delta
import collisions as col
from prior.endpoints import bracket,S
R=lambda v:math.floor(v+.5)
RAD=((1,0),(0,1),(-1,0),(0,-1))
A_OLD=((265750,-99077,0),(450827,168020,0))
P_GOOD=(1619,-623890,4)
P_BAD=(1797,-750311,4)
Q_FIXED=(116579,777707,108)


def clean_plan():
    actions=[[tuple(field(t,p,k) for k in ("target_dx","target_dy","force")) for p in PODS]
             for t in range(499)]
    angles=[[field(t,p,"heading_after") for p in PODS] for t in range(499)]
    actions[498][:2]=A_OLD
    return actions,angles


def overlay(actions,views,i,word):
    cmd,obs=word
    for t,z in cmd.items():
        actions[t][i]=(*z,actions[t][i][2])
        views[t][i]=obs[t]


def simple(variant):
    actions,angles=clean_plan()
    word=[0,1+variant]+list(range(18,181,18))
    cmds=lift(word)
    for t,v in enumerate(cmds,4):
        actions[t][0]=(*v,actions[t][0][2])
        angles[t][0]=word[t-3]
    return actions,angles


def collision_plan(seed,variant=None):
    rng=random.Random(seed)
    actions,angles=clean_plan()
    for i,p in enumerate(PODS):
        idx=rng.randrange(col.angular_count(p))
        z=col.coasts(p,idx)
        assert col.decode_coasts(p,z[1])==idx
        overlay(actions,angles,i,z)
    Rn=col.stats()[0]
    for s in col.STARTS:
        options=[col.approach(rng.randrange(Rn)) for _ in range(4)]
        if variant is not None and s==37:
            options[0]=col.approach(variant)
        for i,p in enumerate(PODS):
            # Last four thrusts are selected only after post-contact position and
            # speed are public. "opposite" here computes those two integers.
            opposite=options[(i+2)%4]
            d,v=col.outgoing(opposite)
            index=rng.randrange(col.return_table()[v][d])
            back=col.brake(d,v,index)
            for t,force in enumerate(options[i]+back,s):
                actions[t][i]=(-1 if i<2 else 1,0,force)
                angles[t][i]=180 if i<2 else 0
    return actions,angles


def heading(h,dx,dy):
    a=math.degrees(math.atan2(dy,dx))
    if h is None:return a%360
    raw=a-(h-360 if h>180 else h)
    if raw>=180:raw-=360
    elif raw<=-180:raw+=360
    if abs(raw)<=18+1e-10:
        result=a%360
    else:
        result=(h+(18 if raw>0 else -18))%360
    if abs(result-round(result))<1e-10:result=round(result)%360
    return result


def min_sq(x,y,u,v):
    a=u*u+v*v
    h=0 if a==0 else min(1,max(0,-(u*x+v*y)/a))
    return (x+h*u)**2+(y+h*v)**2


def final_targets(sharp=True,challenge=None):
    if challenge is None:
        return [(1,0,11),(1,0,11),P_GOOD if sharp else P_BAD,Q_FIXED]
    real,guess=challenge
    low_or_high=200 if real else 11
    return [(1,0,low_or_high),(1,0,low_or_high),(0,-1,-1 if guess else 0),
            (0,1,-1 if guess else 0)]


def replay(plan, mode, challenge=None):
    actions,heads=plan
    x=[0]*4;y=[-500,500,-1500,1500]
    vx=[0]*4;vy=[0]*4; a=[None]*4
    gates=[0]*4;clock=[100,100];passed=[[] for _ in PODS]
    has_loops=mode.startswith("collision")
    cycle={s+j:(s,j) for s in col.STARTS for j in range(7)} if has_loops else {}
    contacts=[];data=[];hidden=[];min_range=10**30;current_resets=0
    for t in range(500):
        if t==499:
            # Same history-dependent B response in the two variants.
            if mode=="early": good=(data[4]["A0_heading"] == 1)
            elif mode=="collision": good=(data[37]["A0_x"]==10200-98)
            else:good=True
            choices=final_targets(good,challenge)
        else:choices=actions[t]
        line={"turn":t}
        mass=[]
        for i,(dx,dy,f) in enumerate(choices):
            p=PODS[i]
            tx=3600+x[i]+dx;ty=5000+y[i]+dy
            assert -2**20<=tx<2**20 and -2**20<=ty<2**20 and dx*dx+dy*dy>0
            assert f==650 if t==0 else (0<=f<=200 or f==-1 and t==499)
            line[p+"_target_x"]=tx;line[p+"_target_y"]=ty
            line[p+"_thrust"]="BOOST" if not t else ("SHIELD" if f<0 else f)
            old=a[i]
            a[i]=heading(old,dx,dy)
            if t<499:assert R(a[i])==heads[t][i],(mode,t,i,old,a[i],heads[t][i])
            mass.append(10 if f==-1 else 1)
            if f>0:
                if a[i]%90==0:
                    c,s=RAD[int(a[i]//90)]
                else:
                    assert (t==497 and i<2) or t==499,(t,i,a[i],dx,dy)
                    c,s=math.cos(math.radians(a[i])),math.sin(math.radians(a[i]))
                vx[i]+=c*f;vy[i]+=s*f
        X=[x[i]+vx[i] for i in range(4)]
        Y=[y[i]+vy[i] for i in range(4)]
        times={}
        if t in cycle and cycle[t][1]==2:
            # No pair shares a pod; cross-lane separation is fixed at 1000.
            for i in (0,1):
                j=i+2
                assert y[i]==y[j] and vy[i]==vy[j]==0 and x[i]-x[j]>800
                dt=(x[i]-x[j]-800)/(vx[j]-vx[i])
                assert 0<dt<1
                times[i,j]=dt
        elif t==498:
            for i in (0,1):
                j=i+2
                assert x[j]-x[i]==1040 and vx[i]-vx[j]==240 and Y[i]==Y[j]
                times[i,j]=1.0
        elif t==499:
            for i in (0,1):
                j=i+2
                assert x[j]-x[i]==800 and y[i]==y[j]
                times[i,j]=0.0
        for i,j in combinations(range(4),2):
            if (i,j) in times:continue
            if times:
                assert abs(y[i]-y[j])==1000 and vy[i]==vy[j]==0 or (
                       t>=498 and abs(y[i]-y[j])>=13528 and abs(vy[i])+abs(vy[j])<500)
            else:
                ds=min_sq(x[i]-x[j],y[i]-y[j],vx[i]-vx[j],vy[i]-vy[j])
                assert ds>640000,(mode,t,i,j,ds)
                min_range=min(min_range,ds)
        for (i,j),dt in times.items():
            px=x[i]+vx[i]*dt;py=y[i]+vy[i]*dt
            qx=x[j]+vx[j]*dt;qy=y[j]+vy[j]*dt
            sign=1 if px>qx else -1
            assert abs(abs(px-qx)-800)<1e-6 and abs(py-qy)<1e-9
            v=(vx[j]-vx[i])*sign/(1/mass[i]+1/mass[j])
            J=v+max(120,v)
            vx[i]+=J*sign/mass[i];vx[j]-=J*sign/mass[j]
            assert (vx[i]-vx[j])*sign>0
            X[i]=px+sign*1e-5+vx[i]*(1-dt);Y[i]=py+vy[i]*(1-dt)
            X[j]=qx-sign*1e-5+vx[j]*(1-dt);Y[j]=qy+vy[j]*(1-dt)
            if t<498:
                assert abs(R(X[i])-R(X[j]))>=802
            contacts.append((t,i,dt))
        for i,pod in enumerate(PODS):
            X[i],Y[i]=R(X[i]),R(Y[i])
            vx[i]=math.trunc(17*vx[i]/20);vy[i]=math.trunc(17*vy[i]/20)
            gate=4400*((gates[i]+1)%3)
            if times:
                if t<498:
                    assert min(abs(x[i]-gate),abs(X[i]-gate))>=1500
                    assert (x[i]-gate)*(X[i]-gate)>0
                else:
                    assert abs(y[i])>6500 and abs(Y[i])>6000
            else:
                ds=min_sq(x[i]-gate,y[i],X[i]-x[i],Y[i]-y[i])
                assert abs(math.sqrt(ds)-600)>5.81
                if ds<360000:gates[i]+=1;passed[i].append(t)
            values=[X[i],Y[i],vx[i],vy[i]]
            if t<499 and (t not in cycle or cycle[t][1]==6):
                assert values==[field(t,pod,k) for k in ("x_after","y_after","vx_after","vy_after")],(t,i,values)
            if t<499:assert gates[i]==field(t,pod,"gates")
            if t in cycle:
                assert a[i]==(180 if i<2 else 0)
                start,j=cycle[t]
                if j==2:
                    # Repeat the post-impact prediction from pre-impact *observations*.
                    idx=(i+2)%4
                    opp=tuple(actions[h][idx][2] for h in range(start,start+3))
                    old=field(start-1,pod,"x_after")
                    d,v=abs(X[i]-old),abs(vx[i])
                    assert col.outgoing(opp)==(d,v)
                    b=tuple(actions[h][i][2] for h in range(start+3,start+7))
                    z=col.brake_id(d,v,b)
                    assert col.brake(d,v,z)==b
            for k,w in zip(("x","y","vx","vy","heading","gates"),
                           (X[i]+3600,Y[i]+5000,vx[i],vy[i],R(a[i]),gates[i])):
                line[pod+"_"+k]=w
        x,y=X,Y
        for q in (0,1):
            clock[q]=101 if any(t in passed[i] for i in (q*2,q*2+1)) else clock[q]-1
            if t<499: assert clock[q]==int(ROWS[t]["clock_"+"AB"[q]])
            assert clock[q]>0
            line["clock_"+"AB"[q]]=clock[q]
        line["contacts"]=len(times)
        if t in cycle and cycle[t][1]==6:current_resets+=1
        data.append(line)
        hidden.append(tuple(a))
    assert len(contacts)==(58 if has_loops else 4)
    assert current_resets==(27 if has_loops else 0)
    assert gates==[6]*4 and clock==[11,5]
    scores=[(x[i]-4400)**2+y[i]**2 for i in range(4)]
    gap=min(scores[2:])-min(scores[:2])
    if challenge is None:
        assert gap==(36 if good else -811),(mode,good,gap)
    else:
        assert (gap>0)==(challenge[0]!=challenge[1]) and gap
    return data,hidden,gap


def verify_directions():
    pairs=0
    # An integer interval per radical; a boundary hit never defaults to a float.
    for b in (P_GOOD,P_BAD,Q_FIXED):
        old=A_OLD[0] if b[2]==4 else A_OLD[1]
        al,ah=bracket(0,abs(old[1]),old[0])
        force=b[2]
        bl,bh=bracket(force,b[0],abs(b[1]),1099998 if force==4 else 2700002)
        assert 1098960*S//100000<min(al,bl)<=max(ah,bh)<1099040*S//100000
        assert ah<bl if b==P_BAD else al>bh
        pairs+=1
    return pairs


def save(name,data,write):
    import io
    s=io.StringIO(newline="")
    f=csv.DictWriter(s,fieldnames=list(data[0]),lineterminator="\n")
    f.writeheader();f.writerows(data)
    path=HERE/"data"/(name+".csv")
    if write:path.write_bytes(s.getvalue().encode("utf-8"))
    else:assert s.getvalue()==path.read_text(encoding="utf8")


def run(write=False):
    rng=random.Random(3985166)
    verified=verify_directions()
    records={}
    for mode in ("early","collision"):
        outputs=[]
        for i in (0,1):
            z=simple(i) if mode=="early" else collision_plan(1988,i)
            a,h,g=replay(z,mode)
            save(mode+("_won" if g>0 else "_lost"),a,write)
            outputs.append((a,h,g))
        a,h,g=outputs[0];b,k,f=outputs[1]
        assert g==36 and f==-811
        flags=[t for t in range(499) if h[t]!=k[t] or any(a[t][key]!=b[t][key] for key in a[t]
                  if "_target_" not in key and not key.endswith("_thrust"))]
        assert flags==([4] if mode=="early" else [37,38]),flags
        assert a[498]==b[498]
        records[mode]={"different_frames":flags,"post_state_identical_from":flags[-1]+1,
                       "win_gap":g,"loss_gap":f,"pair_events":sum(l["contacts"] for l in a)}
    for z in range(8):replay(collision_plan(2018+z),"collision_random")
    for _ in range(6):
        commands,displays=clean_plan()
        for i,p in enumerate(PODS):
            q=rng.randrange(count(p))
            encoded=encode(p,q)
            overlay(commands,displays,i,encoded)
            assert decode(p,encoded[1])==q
        replay((commands,displays),"random")
    L=(count("A0",483)*count("A1",483)).bit_length()-1
    tests=[(0,0),(2**L-1,L-1),(2**(L-1),L-1)]
    tests += [(rng.randrange(1<<L),rng.randrange(L)) for _ in range(8)]
    observed=set()
    for r,i in tests:
        e=message(r,i)
        recovered=decode("A0",e[0][1],483)*count("A1",483)+decode("A1",e[1][1],483)
        idx=query_index([p[1] for p in e])
        assert r==recovered and i==idx
        bit=(r>>i)&1
        for guess in (0,1):
            actions,displays=clean_plan()
            for j,word in enumerate(e):overlay(actions,displays,j,word)
            a,h,g=replay((actions,displays),"index",(bit,guess))
            observed.add(tuple(a[483][k] for k in a[483] if "_target_" not in k)+tuple(h[483]))
            assert h[483]==(0,0,180,180)
            assert (g>0)==(guess!=bit)
    assert len(observed)==1
    return dict(pairs=records,root_games=4+8+6+2*len(tests),index_challenges=len(tests),
                interval_thresholds=verified,index_cut_true_headings=[0,0,180,180])


if __name__=="__main__":
    if not __debug__:raise SystemExit("Assertions required")
    print(run(False))
