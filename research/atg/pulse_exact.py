"""Exact counts for every active record and every first departure.
Integrate the remaining variation with a strict two-slope counting identity.
The chamber sums are reconstructed by pulse_moments.cpp on --certificate.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import comb
import io,os,shutil,subprocess,csv
from pathlib import Path
from pulse_atg import (B,T0,T1,B17,SMALL,R,O,T,H,M,PAIRS,Sweep,saturation,below,cap,
                       extents,active,ending,active_early,charge,addmul,finish,power)
from pulse_sectors import critical,labels,tasks,HD
from pulse_support import boundary,SHIFT
from pulse_final import counts,QUICK,many
from open_finish import down,up
from steering import HERE

RES=2048
ZERO=Counter()
RAW=HERE/"data"/"pulse_moments.csv"


def approximate_left(x,q):
    if x.denominator<=q:return x
    a,b,c,d=0,1,1,0
    n,m=x.numerator,x.denominator
    while True:
        j=n//m
        if b+j*d>q:break
        a,b,c,d=c,d,a+j*c,b+j*d
        n,m=m,n-j*m
    k=(q-b)//d
    u,v=F(a+k*c,b+k*d),F(c,d)
    return min(u,v)


@lru_cache(None)
def angles():
    return {task:critical(*task)[0]for task in tasks()}


def first_bounds(pod,z):
    h,l,u=boundary(z,2*pod-1,True)
    a,b=down(B/u),up(B/l)
    n,w=extents(pod,6764)
    assert below(n,a)==below(n,b)
    assert below(n,T0)==below(n,T1)
    assert h==(2**20-1-8196)*2**21-below(n,a)
    return n,a


def cuts(pod,z):
    A,start=first_bounds(pod,z)
    V,W=extents(pod,6763+z)
    points={start,T0}
    if z==21:
        assert below(A,B17)==below(A,B17+1)
        points.add(B17)
    for i in range(1,RES):points.add(start+(T0-start)*i//RES)
    changes=set()
    for (k,f,g),p in angles().items():
        if f!=z:continue
        for pair in p.values():
            for jumps in pair:
                for q,delta in jumps:changes.add(q)
    cert=0
    for x in changes:
        def undo(t):
            return F(B*(x*B-t*R),B*R+x*t)
        a,b=down(undo(T1)),up(undo(T0))
        if b<=start or a>=T0:continue
        assert below(A,a)==below(A,b),(pod,z,a,b)
        # No legal first target has an ambiguous turning-limit crossing.
        points.add(max(start,a))
        cert+=1
    pts=sorted(points)
    cache=[]
    for t in pts:
        q=approximate_left(F(t,B),max(A,W))
        assert q<=F(t,B)
        assert below(max(A,W),t)==below(max(A,W),q.numerator,q.denominator)
        cache.append(q)
    return dict(pod=pod,z=z,A=A,W=W,steps=pts,cut=cache,turns=cert)


@lru_cache(None)
def cases():
    return [cuts(i,z)for i in (0,1)for z in (20,21)]


def build():
    name="pulse_moments"
    temp=HERE/"tmp"
    temp.mkdir(exist_ok=True)
    path=os.environ.get("CXX")or shutil.which("g++")
    if not path:
        path=str(Path.home()/"w64devkit"/"bin"/"g++.exe")
        if not Path(path).is_file():raise RuntimeError("Set CXX to g++ or clang++ with unsigned __int128.")
    env=os.environ.copy()
    if Path(path).is_file():env["PATH"]=str(Path(path).resolve().parent)+os.pathsep+env["PATH"]
    exe=temp/(name+(".exe"if os.name=="nt"else ""))
    subprocess.run([path,"-std=c++17","-O3","-Wall","-Wextra","-pthread",name+".cpp","-o",str(exe)],
                   cwd=HERE,env=env,check=True)
    return exe,env


def generate(threads=3):
    exe,env=build()
    items=cases()
    tests=[];reference=[]
    # Independently compare every ordered denominator limit up to 14.
    for a in range(1,15):
        for b in range(1,15):
            cut=sorted({F(x,max(a,b)) for x in range(max(a,b)+1)}|{F(1,min(a,b))})
            tests.append((a,b,cut))
            r=[F(x,i)for i in range(1,a+1)for x in range(1,i+1)]
            t=[F(y,i)for i in range(1,b+1)for y in range(1,i+1)]
            for l,h in zip(cut,cut[1:]):
                current=[v for v in r if l<v<=h]
                reference.append((len(current),sum(u<v for v in current for u in t)))
    buf=io.StringIO()
    for a,b,cut in tests+[(x["A"],x["W"],x["cut"])for x in items]:
        buf.write(f"{a} {b} {len(cut)}\n")
        for t in cut:buf.write(f"{t.numerator} {t.denominator}\n")
    p=subprocess.run([str(exe),str(threads)],cwd=HERE,env=env,input=buf.getvalue(),
                     text=True,stdout=subprocess.PIPE,check=True)
    rows=[tuple(map(int,s.split()))for s in p.stdout.splitlines()]
    assert rows[:len(reference)]==reference
    return iter(rows[len(reference):])


def table(full=False,write=False):
    if full:
        records=generate()
    else:
        with RAW.open("r",encoding="ascii") as g:
            records=iter([(int(r["first_count"]),int(r["ordered_pairs"]))for r in csv.DictReader(g)])
    out=io.StringIO(newline="")
    dest=csv.writer(out,lineterminator="\n")
    dest.writerow(["pod","fee","left","right","first_count","ordered_pairs"])
    data={}
    for item in cases():
        a,b=item["A"],item["W"]
        pair=item["pod"],item["z"]
        data[pair]=rows=[]
        for left,right in zip(item["steps"],item["steps"][1:]):
            n,v=next(records)
            assert n==below(a,right)-below(a,left)
            assert n*(cap(b,left)-b)<=v<=n*(cap(b,right)-b)
            dest.writerow([*pair,left,right,n,v])
            if n:rows.append((left,right,n,v))
    assert next(records,None)is None
    if write and full:RAW.write_bytes(out.getvalue().encode("ascii"))
    else:assert RAW.read_bytes()==out.getvalue().encode("ascii")
    return data


def cube_ceil(n):
    if n==0:return 0
    a=1<<((n.bit_length()+2)//3)
    while True:
        b=(2*a+n//(a*a))//3
        if b>=a:break
        a=b
    assert a**3<=n<(a+1)**3
    return a+(a**3!=n)


def integrate(q,n,lo,hi,s):
    assert n>=1 and 0<=lo<=hi<=O and lo*n<=s<=hi*n
    assert (s==0 and hi==0)or lo>0
    q["first"]+=n
    q["positive_lo"]+=n*(lo>0)
    q["positive_hi"]+=n*(hi>0)
    q["edges_lo"]+=s*T
    q["edges_hi"]+=s*T
    if lo==hi:
        q["budget_lo"]+=n*power(lo*(T-1))
    else:
        u,v=power(lo*(T-1)),power(hi*(T-1))
        q["budget_lo"]+=((n*hi-s)*u+(s-n*lo)*v)//(hi-lo)
    q["budget_hi"]+=cube_ceil(n*(s*T)**2)


def group(pod,d,z,k,rows,validation):
    # K=fixed + strict comparison count at the first ray.
    V,W=extents(pod,6763+z)
    A,start=first_bounds(pod,z)
    X=2**20-1-(8202+d)
    K=X*2**21+W
    assert X*100>max(V,W)*73 and (X+6)*100>A*33
    sweeps={g:[Sweep(j,V) for j in angles()[k,z,g][d]]for g in ([16] if z==20 else [16,17])}
    q=Counter()
    sat=(X+6)*2**21-below(A,T0)
    assert cap(W,T0)==cap(W,T1)
    for l,h,n,v in [*rows,(T0,T1,sat,sat*(cap(W,T0)-W))]:
        vel=17 if z==21 and h<=B17 else 16
        assert z==20 or h<=B17 or l>=B17
        r0=saturation(l,False);r1=saturation(h,True)
        # Within the tiny transition bracket there was no first ray, by cuts().
        # If a boundary is close, test the greatest legal first slope,
        # whose membership was certified by its floor sum.
        def at(s):
            if s.where(r0)==s.where(r1):
                return s.states[s.where(r0)]
            if l==T0:raise ArithmeticError("saturation ambiguous")
            cut=approximate_left(F(h,B),A)
            assert F(l,B)<cut<=F(h,B)
            a0=saturation(down(cut*B),False);a1=saturation(up(cut*B),True)
            assert s.where(a0)==s.where(a1)
            validation["resolved"]+=1
            return s.states[s.where(a0)]
        p1=at(sweeps[vel][0])
        p2=at(sweeps[vel][1])
        assert p1==p2,(pod,d,z,k,l,h,n,p1,p2)
        x,b=p1
        lower=x+b*(K+cap(W,l)-W)
        upper=x+b*(K+cap(W,h)-W)
        integrate(q,n,lower,upper,n*(x+b*K)+b*v)
        validation["summed"]+=1
    assert q["first"]==boundary(z,2*pod-1,True,d)[0]
    return q


def run(full=False,write=False):
    data=table(full,write)
    a=active();e=ending(a)["full"]
    validation=Counter()
    val=Counter()
    tallies=[]
    for pod in (0,1):
        for d in SHIFT:
            h=SMALL+pod
            easy=sum((456+pod if many(k,d)else h)for k in QUICK if k!="360"or pod==0)
            assert easy+(4 if d in (1,2)else 2)*h==counts()[pod][d]
            hits=a["paths"]**2*comb(8,4+d)*PAIRS**36
            for z in ((20,21) if d<=2 else (20,)):
                n=boundary(z,2*pod-1,True,d)[0]
                q=Counter()
                integrate(q,n*easy,O,O,n*easy*O)
                for k in HD:
                    if d not in labels(k,z):continue
                    w=group(pod,d,z,k,data[pod,z],validation)
                    addmul(q,w,h)
                addmul(val,q,hits*M)
                tallies.append([pod,d,z,str(n),str(q["positive_lo"]),str(q["edges_lo"]//T)])
    last=finish(val)
    first=active_early()
    nr=int(a["terminal_records"])
    for t in ("lo","hi"):
        val["positive_"+t]+=nr+first["with_exits"]
        val["edges_"+t]+=int(e["first_E"])+first["edges"]
    val["budget_lo"]+=nr*power(O*O)+first["lower"]
    val["budget_hi"]+=nr*(power(T*T)+1)+first["upper"]
    assert val["edges_lo"]==val["edges_hi"]
    assert val["positive_lo"]==val["positive_hi"]
    report=finish(val)
    assert 0<(val["budget_hi"]-val["budget_lo"])*10**15<val["budget_lo"]
    return dict(last=last,all=report,stats=dict(validation),tallies=tallies,
                first_cells=[dict(pod=j["pod"],z=j["z"],n=j["A"],m=j["W"],cuts=len(j["cut"]),
                                  thresholds=j["turns"])for j in cases()])


if __name__=="__main__":
    import sys
    if not __debug__:raise SystemExit("Use assertions")
    print([(x["A"],x["W"],len(x["cut"]),x["turns"])for x in cases()],flush=True)
    r=run(True,"--write"in sys.argv)
    print(r["stats"])
    for k,z in r["all"].items():print(k,z["interval"],z["relative_gap"])
