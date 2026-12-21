"""Classify all 201 x 201 initial thrust pairs in the open two-turn ending.
A: turn toward +x with force l, then inwards at 200. Both headings
are exact at the start. Any B reply on both turns is allowed.
"""
import csv,io
from functools import lru_cache
from collections import Counter
from contact_bounds import *
from steering import HERE

GMIN=(57000,140000,210000)
AMAX=(209999,194999,139999,80964)
EARLY=tuple((i,200) for i in range(8))
SIN=I(*sine(18))
COS=I(*cosine(18))


def split(z,integer=False):
    if integer:
        assert z.width()>=1
        v=down((z.a+z.b)/2)
        return I(z.a,v),I(v+1,z.b)
    return z.cut((z.a+z.b)/2)


def mark(family,rpt,depth):
    rpt[family]+=1
    rpt["depth"]=max(rpt["depth"],depth)


def minor(l,b,g,t,n,case,added,rpt,depth=0,final_thrust=200):
    # Normal in the first step. If no 498 hit, this branch requires n=1.
    try:
        z=initial(2,(b,g,l),1)
        a=step1(z,1,t,case=="touch")
        scores=last(2,a,1,n,case,True,True,added,final_thrust)
        if scores is not None:
            x,y=scores
            if x.b<GMIN[0] and y.a>x.b:
                return mark("regular",rpt,depth)
    except Empty:
        return mark("impossible",rpt,depth)
    vals=[l,b,g,t]
    width=[e.width() if e else 0 for e in vals]
    width[3]*=600 if case!="touch" else 0
    i=width.index(max(width))
    if depth>36:raise ArithmeticError((l,b,g,t,n,case,added,scores))
    for sub in split(vals[i],i==0):
        v=vals.copy();v[i]=sub
        minor(*v,n,case,added,rpt,depth+1,final_thrust)


def evade(l,z,b,rpt,depth=0,final_thrust=200,avoid=0,own_cap=None,risk_min=None):
    # B uses thrust index z on 498. Assume it avoids contact and shields on 499.
    try:
        bound=SIN.b*z.b
        b=b.clamp(I(-bound,bound))
        w=I(z.a*COS.a,z.b).clamp((z.sq()-b.sq()).sr())
        # If free at t=1, horizontal separation cannot be below this.
        req=(640000-(w-12).sq()).sr()
        b=b.clamp(I(req.a-800+max(l.a,avoid),500))
        w=w.clamp((z.sq()-b.sq()).sr())
        a=initial(2,(b,w,l),1)
        y=step1(a,1,None,False)
        boxes=[]
        for k in ["touch","hit","free"]:
            try:
                sc=last(2,y,1,10,k,True,True,final_thrust=final_thrust)
                if sc is None:raise ArithmeticError("bad sign")
                boxes.append(sc)
            except Empty:pass
        if own_cap is not None:
            if all(p.b<=own_cap and q0.a>p.b for p,q0 in boxes):
                return mark("own_cap",rpt,depth)
        elif risk_min is not None:
            if all(p.b<q0.a or q0.a>=risk_min for p,q0 in boxes):
                return mark("risk_min",rpt,depth)
        elif l.a<=2:
            if all(p.b<q0.a or q0.a>=GMIN[int(l.a)] for p,q0 in boxes):
                return mark("small",rpt,depth)
        else:
            goal=GMIN[0]-1 if l.a>=7 else AMAX[int(l.a)-3]
            if final_thrust==199:
                assert l==I(6)
                goal=79137
            if all(p.b<=goal and q0.a>p.b for p,q0 in boxes):
                return mark("evaded",rpt,depth)
    except Empty:
        return mark("impossible",rpt,depth)
    vals=[l,z,b]
    # Avoid subdividing b when its only width is from an outward enclosure.
    widths=[v.width() for v in vals]
    if depth>34:raise ArithmeticError((l,z,b,w,boxes))
    i=widths.index(max(widths))
    for sub in split(vals[i],i<2):
        data=vals.copy();data[i]=sub
        evade(*data,rpt,depth+1,final_thrust,avoid,own_cap,risk_min)


def shield(i):
    assert 1<=i<=200
    z=initial(2,(I(0),I(0),I(i)),10)
    # Before contact, x gap >=600. At t=1 free flight overlaps, so a hit exists.
    assert (800-i)**2+12**2<R**2
    a=step1(z,10,UNIT,False)
    assert all(q.a==q.b for q in a)
    assert a[4].a-a[0].a>800 and a[2].b+boost_final()[0].b<a[6].a
    v,w=last(2,a,10,10,"free",True,True)
    assert v.width()==w.width()==0
    return int(v.a),int(w.a)


def precise_evade(i,t):
    # B aims right (saturating its turn at 18 degrees) then shields.
    # The first approach is monotone all the way to the endpoint.
    b=t*SIN;w=t*COS
    assert ((800-i+b).sq()+(w-12).sq()).a>640000
    assert ((800-i+b)*(240+i-b)-(w-12)*w).a>0
    z=initial(2,(b,w,I(i)),1)
    a=step1(z,1,None,False)
    assert all(q.width()==0 for q in a)
    ax,ay,u,v,bx,by,f,g=a
    D,Y=bx-ax,by-ay
    s=(u+boost_final()[0]-f)
    h=g-v-boost_final()[1]
    k=D.sq()+Y.sq()-640000
    d=D*s-Y*h
    assert (d.a>0 and (d.sq()-(s.sq()+h.sq())*k).a>0 and
            ((D-s).sq()+(Y+h).sq()).b<640000)
    case="touch" if k.b<=0 else "hit"
    x,y=last(2,a,1,10,case,True,True)
    assert x.width()==y.width()==0,(i,t,a,x,y)
    return int(x.a),int(y.a)


def verify_branches():
    rpt=Counter()
    # At the final turn with both ordinary, |vx| <= .75 vy for the added thrust.
    assert sine(Q(73,2))[1]<Q(3,4)*cosine(Q(73,2))[0]
    for t in [None,UNIT]:
        for n in [1,10]:
            if t is None and n==10:continue
            for case in ["free","touch","hit"]:
                extra=[None] if t is not None else [(I(-38,38),I(0,50)),(I(-120,120),I(50,200))]
                for e in extra:
                    minor(I(0,200),I(-64,64),I(0,200),t,n,case,e,rpt)
    for l in [I(i) for i in range(7)]+[I(7,200)]:
        evade(l,I(0,200),I(-64,64),rpt)
    return dict(rpt)


def run(write=False):
    assert legal_angles()
    evidence=verify_branches()
    trials=[0,4,7,10,13,17,20]
    lower=[precise_evade(i,t) for i,t in enumerate(trials)]
    sh=[None]+[shield(i) for i in range(1,201)]
    assert all((a>b)==(i<3) for i,(a,b) in enumerate(lower))
    assert all((sh[i][0]>sh[i][1])==(i>=129) for i in range(1,201))
    assert all(sh[i][0]!=sh[i][1] for i in range(1,201))
    assert all(sh[i][1]>=GMIN[0] for i in range(129,201))
    lower.extend(sh[7:])
    # For i=0, opening shield leaves B immobile, covered by the no-hit
    # z=0 branch, irrespective of final mass. Movement with thrust disabled
    # is included in the second normal envelope.
    threats=[min(GMIN[i],lower[i][1]) if i<=2 else
             (sh[i][1] if i>=129 else None) for i in range(201)]
    amax=[None]*3+[max(AMAX[i-3] if i<7 else GMIN[0]-1,sh[i][0]) for i in range(3,129)]
    s=io.StringIO(newline="")
    w=csv.writer(s,lineterminator="\n")
    w.writerow(["A0_thrust","A1_thrust","guaranteed_strict_win","B0_witness","B1_witness","gap_if_lost"])
    rows=[];pairs=0;counts=Counter()
    for i in range(201):
        line=[]
        for j in range(201):
            proof=all(threats[q] is None or (3<=p<=128 and threats[q]>amax[p]) for q,p in ((i,j),(j,i)))
            gap=min(lower[i][1],lower[j][1])-min(lower[i][0],lower[j][0])
            assert proof or gap<0,(i,j,threats[i],threats[j],gap)
            assert not proof or gap>0
            def reply(k):return "right_"+str(trials[k])+"_then_shield" if k<7 else "shield_then_coast"
            w.writerow([i,j,int(proof),"" if proof else reply(i),"" if proof else reply(j),"" if proof else gap])
            line.append(int(proof));pairs+=int(proof)
            if proof:counts[sum(3<=v<=128 for v in (i,j))]+=1
        rows.append(line)
    assert rows==list(map(list,zip(*rows)))
    assert [i for i in range(201) if rows[i][i]]==list(range(3,129))
    path=HERE/"data"/"action_pairs.csv"
    if write:path.write_text(s.getvalue(),encoding="utf8",newline="")
    else:assert path.read_text(encoding="utf8")==s.getvalue()
    from verify_rank import rank
    unique=list(dict.fromkeys(tuple(r) for r in rows))
    patterns=[]
    for r in unique:
        def pieces(seq):
            out=[]
            for v in seq:
                if out and out[-1][-1]+1==v:out[-1][-1]=v
                else:out.append([v,v])
            return out
        patterns.append([pieces(i for i in range(201) if tuple(rows[i])==r),
                         pieces(i for i in range(201) if r[i])])
    return dict(evidence=evidence,witness_scores=lower[:7],verified_pairs=201**2,
                winning_pairs=pairs,losing_pairs=201**2-pairs,by_safe_pods=dict(counts),
                patterns=patterns,rank=rank(unique),shield_first=sh[1:])


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    print({k:v for k,v in run(True).items() if k!="shield_first"})
