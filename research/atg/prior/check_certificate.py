"""Check the finite witness. The default checks the actual physical sequence too."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import argparse
from math import isqrt
from endpoints import S, bracket, extreme, lo, hi

BASE = Path(__file__).resolve().parent
CERT = BASE/'certificate'
TMP = BASE/'tmp'
M = 128424319
COUNTS = 64811368, 63612951
HASH = '69e3bd42a0d779cd72e172c00dfc694b22a0186f447313b7e4810393694d9b9b'

def readcsv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.reader(f))

def check_signs():
    for k in (64,):
        x=1<<k
        c=isqrt(10*x*x+isqrt(20*x**4))//4
        s=(isqrt(5*x*x)-x)//4
        assert (c,s)==(17543896155730475763,5700357409661599242)
    min_gap = S
    keys=set()
    rows=readcsv(CERT/'near.csv')
    for r in rows:
        a,b,p,q,sign=map(int,r)
        xl,xh=bracket(0,a,b)
        yl,yh=bracket(4,p,q,1099998)
        assert xh<yl or yh<xl
        assert sign==int(yh<xl)
        keys.add((a,b,p,q))
        min_gap=min(min_gap,max(xl-yh,yl-xh))
    assert len(rows)==20938
    return dict(rows=len(rows),unique=len(keys),smallest_certified_clearance=str(min_gap)+'e-42')

def check_extremes():
    a=next(extreme(0,1041419,top=False))
    b=next(extreme(0,1041419,top=True))
    assert a[1]==(0,295061,789526) and b[1]==(0,115681,311158)
    p=bracket(4,1797,750311,1099998)
    last=bracket(0,261529,703459)
    r=bracket(178,207767,900688,5100002)
    assert lo<a[2]<a[3]<p[0]<p[1]<last[0]<last[1]<r[0]<r[1]<b[2]<b[3]<hi
    # 178 fits, and turning at most 18 degrees permits this unsaturated direction.
    assert (5100002*S//100000-r[0])*1000 < 178*309*S
    assert 178**2-41**2>170**2
    def w(k):return 135620+13572*k+k*k
    assert 596**2<423**2+w(3)<=424**2+w(3)<597**2
    assert 607**2<423**2+w(4)<608**2<424**2+w(4)<609**2
    return dict(distance_from_top_1e12=dict(max_A=(hi-b[2])*1e12/S,
                 sentinel=(hi-r[0])*1e12/S,final_P_witness=(hi-last[0])*1e12/S),
                first_A_above_low_1e12=(a[2]-lo)*1e12/S)

def check_bits():
    data=(CERT/'weave.bin').read_bytes()
    assert len(data)==(M+7)//8 and data[-1]>>(M%8)==0
    assert hashlib.sha256(data).hexdigest()==HASH
    ones=int.from_bytes(data,'little').bit_count()
    assert (M-ones,ones)==COUNTS and data[0]&1 and not (data[-1]>>(M%8-1))
    rows=readcsv(CERT/'weave.csv')[1:]
    # Verify every prefix count separately from the construction.
    prev=total=0
    for row in rows:
        n,i,j,L,R,run,h1,h2=map(int,row)
        assert n==min(M,prev+262144) and n==i+j and prev%8==0
        total+=int.from_bytes(data[prev//8:(n+7)//8],'little').bit_count()
        assert j==total and L*R==0
        prev=n
    assert prev==M and (h1,h2,run)==(467849149,811519918,1705)
    return dict(bit_count=M,axis0_P=M-ones,axis1_P=ones,segments=len(rows),
                longest_run_reported=run,sha256=HASH)

def check_samples(file):
    # Sort the two independently verified streams into the rank of the complete game.
    both={}
    for row in readcsv(file)[1:]:
        i,axis,a,b,f,p,q=map(int,row)
        assert 2<=i<=M+1 and axis in (0,1)
        assert 0<a<b<=1041419 and 0<p<q<=(1046800,1036799)[axis]
        assert f==4 or 52<=f<=200
        A=bracket(0,a,b)
        B=bracket(f,p,q,1099998 if f==4 else 2700002)
        assert lo<B[0]<B[1]<A[0]<A[1]<hi
        assert (i,axis) not in both
        both[i,axis]=(A,B,f,a,b,p,q)
    ranks=sorted(set(i for i,_ in both))
    assert len(ranks)*2==len(both)
    for i in ranks:assert (both[i,0][2]==4)!=(both[i,1][2]==4)
    for axis in [0,1]:
        order=ranks if not axis else ranks[::-1]
        for i,j in zip(order,order[1:]):
            assert both[i,axis][0][1]<both[j,axis][1][0]
    return len(ranks)

def compile_target(name):
    compiler=os.environ.get('CXX') or shutil.which('g++')
    if not compiler:
        p=Path.home()/'w64devkit'/'bin'/'g++.exe'
        if not p.is_file():raise RuntimeError('C++17 with __uint128_t required. Set CXX to g++ or clang++.')
        compiler=str(p)
    exe=TMP/(name+('.exe' if os.name=='nt' else ''))
    params=['-O3','-Wall','-Wextra','-ffp-contract=off','-std=c++17']
    if name=='events':params+=['-fopenmp']
    env=os.environ.copy()
    if Path(compiler).is_file():env['PATH']=str(Path(compiler).resolve().parent)+os.pathsep+env['PATH']
    subprocess.run([compiler,*params,name+'.cpp','-o',str(exe)],cwd=BASE,env=env,check=True)
    return exe,env

def run_cpp(name,*args):
    exe,env=compile_target(name)
    result=subprocess.run([str(exe),*args],cwd=BASE,env=env,check=True,stdout=subprocess.PIPE,text=True)
    return result.stdout.splitlines()

def main():
    if not __debug__:raise SystemExit('Assertions must be enabled.')
    opt=argparse.ArgumentParser(description=__doc__)
    opt.add_argument('--quick',action='store_true',help='Skip the full scan, check certificate metadata, samples and signs only.')
    opt.add_argument('--rebuild',action='store_true',help='Also generate a fresh bit path and compare it to the bundled one.')
    opt.add_argument('--repo',type=Path,help='Also rebuild original round-22 CSVs and check the input trajectory and samples.')
    opts=opt.parse_args()
    TMP.mkdir(exist_ok=True)
    report={'signs':check_signs(),'extremes':check_extremes(),'witness':check_bits(),
            'sampled_interior_pairs':check_samples(CERT/'selected.csv')}
    print('Signs, extremes and witness metadata passed.',flush=True)
    if not opts.quick:
        report['integer_scan']=run_cpp('audit')
        assert readcsv(TMP/'selected.csv')==readcsv(CERT/'selected.csv')
        assert report['integer_scan'][-1]=='Interior 128424319, endpoints 2, total 128424321'
        print('\n'.join(report['integer_scan']),flush=True)
    if opts.rebuild:
        run_cpp('effective')
        for f in ('near.csv','cuts.csv'):assert readcsv(TMP/f)==readcsv(CERT/f)
        run_cpp('weave')
        assert (TMP/'weave.bin').read_bytes()==(CERT/'weave.bin').read_bytes()
        assert readcsv(TMP/'weave.csv')==readcsv(CERT/'weave.csv')
        report['regeneration']='identical'
    if opts.repo:
        from check_physics import check_original
        repo=opts.repo.resolve()
        report['original']=check_original(repo)
        run_cpp('events')
        for file,source in [('axis','axis-events'),('matches','matching-replay')]:
            orig=readcsv(repo/'data'/(source+'.csv'))[1:]
            assert readcsv(TMP/(file+'.csv'))==orig
            report['original'][source]=len(orig)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    suffix='quick' if opts.quick else 'audit'
    (TMP/(suffix+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':main()
