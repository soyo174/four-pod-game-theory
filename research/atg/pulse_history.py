"""Count active histories, exact early deviations and coverage denominators."""
from collections import Counter
from itertools import product
from math import log2
from fractions import Fraction as F
from decimal import Decimal,localcontext
from functools import lru_cache
import io,csv
from steering import HERE
from pulse_game import D,N,L,moves,reach,width,actual,fixed,value
from pulse_support import run as support
from verify_rank import rank

H=2**33
M=2**42
O=202*M
T=203*M
PAIRS=4*H**2


def backward():
    # Full feasible paths until the critical phase.
    g={D:1}
    layers=[]
    for n in range(L+1,N+1):
        ng={}
        for i in range(L+1+n%2):
            s=sum(g.get(k,0) for k in moves(n,i))
            assert bool(s)==(reach(n,i)==(0,L))
            if s:ng[i]=s
        layers.append(ng)
        g=ng
    return g[D]


def active(out=None):
    counts={D:1};r=1
    events=rec=selected=0
    detail=[]
    for n in range(N,0,-1):
        s=N-n
        next_counts=Counter();total=sum(counts.values())
        if n==L:
            r=total
            assert counts=={D:r} and r==backward()==40075650
        multiple=total if n>L else r
        active_paths=total*multiple
        wrong=excluded=0
        for i,k in counts.items():
            # The B-only deficit action is admissible when both new offsets are legal.
            orig=actual(i,n)
            a,b=tuple(t-(not n%2)for t in orig)
            if max(a,b)>=-D and min(a,b)>=-D-((n-1)%2) and max(a,b)<=D:
                wrong+=k
            A=[]
            for h in moves(n,i):
                if width(reach(n-1,h))==min(n-1,L):
                    next_counts[h]+=k;A.append(h)
                else:
                    excluded+=k
                    assert n>L
            assert A
            if n<=L:assert len(A)==2
        # For n>L each admissible A-history may match each B-history independently.
        # For n<=L the last L-n moves must be identical or pursuit has already failed.
        records=active_paths*PAIRS**s
        extra=(wrong+excluded)*multiple*PAIRS**s*H**2
        assert extra
        assert wrong>=1
        events+=extra
        rec+=records
        # For the marked selection B pulses the same lane on both signs; keep all A paths up to mixing.
        count=total if n>L else r
        selected+=count*PAIRS**s
        detail.append([s,n,total,active_paths,wrong,excluded,str(records),str(extra)])
        if out:out.writerow(detail[-1])
        counts=next_counts
    assert sum(counts.values())==r*2**L
    coverage=r*2**(2*N+L+1)
    end=r**2*2**L*PAIRS**N
    assert all(2**(2*s+max(0,s-(N-L)))<=2**(2*N+L)for s in range(N))
    return dict(paths=r,early_records=str(rec),early_E=str(events),selection_records=str(selected),
                terminal_records=str(end),coverage_denominator=str(coverage),coverage_bits=log2(coverage),
                coverage_approx=1/coverage,terminal_offsets=dict(counts))


def approx(n):
    return f"{Decimal(n):.12e}"


def ending(a):
    b=support()["critical"]["bounds"]
    tallies={(d["fee"],d["sign"]):d for d in b}
    r=a["paths"];cycles=PAIRS**N
    def targets(f,sg,d,key):
        row=tallies[f,sg]["by_shift"][d+D]
        assert row["shift"]==d
        return row[key]
    K=sum(targets(20,sg,0,"universal_count")for sg in (-1,1))
    ans={}
    for version,key in (("narrow","canonical_count"),("full","universal_count")):
        first=hit=0
        for i,count in a["terminal_offsets"].items():
            assert width(reach(0,i))==0
            off=D-i
            eligible=0
            for sg in (-1,1):
                z=-off*sg
                p=targets(20,sg,z,key)+(targets(21,sg,z,key)if z<=2 else 0)
                eligible+=p*M
            first+=(T*T-eligible)*count*r*cycles
            hit+=eligible*count*r*cycles
        assert first+hit==T*T*int(a["terminal_records"])
        ans[version]=dict(first_E=str(first),first_E_approx=approx(first),supported_498=str(hit),
                          all_through_498=str(first+int(a["early_E"])))
        if version=="narrow":
            last=hit*O*T
            ans[version].update(last_E=str(last),last_E_approx=approx(last),
                                all_E=str(last+first+int(a["early_E"])))
    # Selected 499 records for the broad game: z=20 on the low side, public 0-degree
    # readings on A including the right-aim scheme. Both final commands ordinary.
    with localcontext()as ctx:
        ctx.prec=47
        freq=r*cycles
        marked=(Decimal(int(a["selection_records"]))*Decimal(H*(H-1))**(Decimal(2)/3)
                +Decimal(freq*(1+K*M))*Decimal(O)**(Decimal(4)/3))
        mat=r*2**(68*N+43)
        exact=Decimal(r)*Decimal(2)**(Decimal(2*N)+Decimal(66*N+43)*2/3)
    ans["selected"]=dict(ordinary=O,shield=M,low_attacks=str(K),marked_cost=f"{marked:.12e}",
                       scalar_rank=str(mat),rank_approx=approx(mat),triangle_cost=f"{exact:.12e}",
                       cap_early=str(1<<9),narrow_rho_gamma=str(F(1,int(a["coverage_denominator"]))))
    return ans


def witness():
    # Full 498 test classification under the unrestricted A directions.
    # Each orientation has three independent certificates. Each bad test strikes at
    # most two rows, and three shock tests for this orientation attain the bound.
    M0=[[int(i//3==j//3 and i!=j) for j in range(6)]for i in range(6)]
    assert list(map(sum,M0))==[2]*6 and list(map(sum,zip(*M0)))==[2]*6
    # Small analogue of unmarked exact equality by both teams, including a raw S index.
    # Policies choose attack/S only on a matching prefix. Attack must also see its
    # chosen teammate target on the final turn.
    A=range(2)
    slots=list(product(range(2),repeat=5))  # A public, B0 word, B1 word, attack bit, S target
    def pay(a,p,q):
        c=(a,p[1],q[2])
        x=p[:3]==c
        y=q[:3]==c
        return int(x and y and p[3]!=q[3] and p[4]==q[4])
    M1=[[sum(pay(a,p,q)for a in A) for q in slots]for p in slots]
    assert all(sum(row)==1 for row in M1)
    assert rank(M1)==len(slots)
    return dict(stress_rows=M0,small_unmarked_rank=len(slots))


def run(write=False):
    s=io.StringIO(newline="")
    out=csv.writer(s,lineterminator="\n")
    out.writerow(("stage","remaining","one_team_paths","live_pairs","B_extra_prefixes",
                  "B_exits_by_standard_action","active_records","first_deviations"))
    d=active(out)
    f=HERE/"data"/"pulse_counts.csv"
    if write:f.write_bytes(s.getvalue().encode("ascii"))
    else:assert f.read_bytes()==s.getvalue().encode("ascii")
    z=ending(d)
    d["early_E_approx"]=approx(int(d["early_E"]))
    return dict(history=d,ending=z,small=witness())


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    d=run(True)
    print({k:v for k,v in d["history"].items()if len(str(v))<150})
    for k,x in d["ending"].items():print(k,{i:j for i,j in x.items()if len(str(j))<100})
