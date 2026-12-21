"""Exact size of the arrival polytope for the specified root protocols.
Verified separately by expanding every deterministic strategy on tiny protocols.
"""
from fractions import Fraction as F
from math import prod,log2
from itertools import product
from steering import big,counts,PODS
import collisions as co
from verify_rank import rank

n=128424321
m=64811368


def dimension(aa,L,T,coast_classes,lanes=2):
    r=len(coast_classes)
    opt=aa*L**(lanes*r)
    inc=[aa*b*L**(lanes*(r-j))*T**(2*lanes*j)*(T**lanes-L**lanes)
         for j,b in enumerate(coast_classes)]
    return opt-1+sum(inc),inc


def describe(P,N,h):
    w=(202*2**42)
    good=197*(2**42-1)
    assert good<w
    assert F(good,w)**4>F(96713,100000)**3
    return dict(coverage_denominator=big(P),histories=big(N),d_arrival=big(h),
                d_fixed=big((n-1)*N),d_all_canonical=big((n-1)*N+h),
                forced_first_directions=big(N*n),mandatory_scalar_B_rank=big(N*m),
                minimum_global_support=big(P*(n+1)),uniform_label_support=big(2*n*P),
                top_only_support=big(2*P),gamma_denominator=big(2*n*P),
                minimum_entropy_bits=log2(P)+1+log2(n)/2,
                uniform_label_entropy_bits=log2(P)+1+log2(n),
                maximal_pair_entropy_bits=log2(P)+1,
                all_ordinary_per_axis=w,large_per_axis=good,marked_fraction_floor="0.96713",
                marked_lower_log2=log2(N)+4*log2(good)/3,
                marked_upper_log2=log2(N)+4*log2(w)/3)


def tiny(bsizes,r,aa,bfun,expected=None):
    """One lane. Complete commitment to all entries, then brake at each loop.
    A pure policy is reduced to those B records consistent with its own choices.
    A different action can be taken for each observed b prefix and past return.
    """
    L=len(bsizes)
    T=sum(bsizes)
    B=2
    cls=[len({bfun(i,b)for b in range(B)})for i in range(r)]
    dim=dimension(aa,L,T,cls,lanes=1)[0]
    A=tuple(product(range(L),repeat=r))
    cols={};rows=[]
    for pre in product(range(aa),A):
        a,u=pre
        bs=list(product(*(range(bsizes[z])for z in u)))
        cells=list(product(range(B),A,bs))
        inputs=sorted({(i,bfun(i,b),v[:i+1],e[:i]) for b,v,e in cells for i in range(r)})
        masks=[range(bsizes[obs[2][-1]])for obs in inputs]
        for choices in product(*masks):
            act=dict(zip(inputs,choices))
            out=[]
            for b,v,e in cells:
                w=tuple(act[i,bfun(i,b),v[:i+1],e[:i]] for i in range(r))
                h=(a,u,w,b,v,e)
                out.append(cols.setdefault(h,len(cols)))
            rows.append(out)
    assert len(cols)==aa*B*T**(2*r)
    M=[[int(j in row)for j in range(len(cols))]for row in rows]
    got=rank(M)-1
    assert got==dim and (expected is None or expected==dim)
    Mx=aa*(L*max(bsizes))**r
    full={k for (a,u,w,b,v,e),k in cols.items() if b==0 and
          all(bsizes[z]==max(bsizes)for z in v) and not any(e)}
    # Require a unique most flexible opposing triple for this check.
    assert len(full)==Mx and all(len(set(q)&full)==1 for q in rows)
    lib=[]
    for a,u,t in product(range(aa),A,product(range(max(bsizes)),repeat=r)):
        rep={k for (a0,u0,w,b,v,e),k in cols.items()if a0==a and u0==u and
             all(w[i]==min(t[i],bsizes[v[i]]-1) for i in range(r))}
        assert list(sorted(rep)) in [sorted(g) for g in rows]
        lib.append(rep)
    assert len(lib)==Mx and min(sum(k in g for g in lib)for k in cols.values())==1
    return dict(rounds=r,classes=cls,plans=len(rows),histories=len(cols),dimension=dim,P=Mx)


def run():
    z=counts()
    a=int(z["A"]["decimal"]);N=int(z["N"]["decimal"])
    straight=describe(a,N,a-1)
    c=co.results();aa=int(c["coast_A"]["decimal"]);b=int(c["coast_B"]["decimal"])
    L,T,M=c["approaches"],c["weighted"],c["maximum"]
    N1=aa*b*T**108
    P=aa*(L*M)**54
    assert P==int(c["cover_denominator"]["decimal"]) and N1==int(c["joint"]["decimal"])
    bb=[prod(t.count for p in PODS[2:]for t in co.spans(p)if t.end<=s)for s in co.STARTS]
    assert len(bb)==27 and bb==sorted(bb)
    assert all(b%q==0 for q in bb)
    h,inc=dimension(aa,L,T,bb)
    assert P-1<=h<N1
    hit=describe(P,N1,h)
    hit["observed_B_coast_prefixes"]=[str(k) for k in bb]
    hit["dimension_increments"]=[str(k) for k in inc]
    hit["initial_choices"]=big(aa*L**54)
    one=tiny([1,2],1,2,lambda i,b:b,12-1)
    two=tiny([1,2],2,1,lambda i,b:0)
    return {"angular":straight,"impact":hit,"tiny":[one,two]}


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    z=run()
    for key,v in z.items():
        if key=="tiny":print(v);continue
        print(key, {k:q["approx"] if type(q)==dict else q for k,q in v.items() if type(q)!=list})
