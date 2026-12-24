from query import *
import subprocess,random,os,shutil
compile_masks()
out=HERE.parents[2]/'bin/speed_eliminate'
out.mkdir(parents=True,exist_ok=True)
binpath=out/('check.exe' if os.name=='nt' else 'check')
gcc=os.getenv('CXX') or shutil.which('g++') or str(Path.home()/'w64devkit/bin/g++.exe')
os.environ['PATH']=str(Path(gcc).parent)+os.pathsep+os.environ['PATH']
subprocess.run([gcc,'-std=gnu++17','-O3',str(HERE/'check.cpp'),'-o',str(binpath)],check=True)
expected=HERE.parent/'oblique/classification.csv'
if not expected.is_file():expected=HERE/'prior.csv'
with expected.open() as stream:
    old={(int(r['Ax']),int(r['Ay'])):int(r['guaranteed_6']) for r in csv.DictReader(stream)}
assert len(old)==45 and old=={(u,v):int(ok(a,b,c,6)) for u,v,a,b,c in rows()}
print('45/45 historical labels matched')
rng=random.Random(610)
tests=[(x,10**6) for x in range(5975000,6020001,25)]
tests.extend((rng.randrange(2**32),rng.randrange(1,2**32)) for _ in range(100))
tests.extend([(0,1),(6,1),(124,21),(2**32-1,1),(1,2**32-1)])
for u,v,a,b,c in rows():
    l=0;r=2**32-1
    while r-l>1:
        m=(l+r)//2
        if ok(a,b,c,F(m,700000000)):l=m
        else:r=m
    tests.extend([(l,700000000),(r,700000000)])
db=list(rows())
data=''.join(f'{p} {q} {sum(bit(u,v) for u,v,a,b,c in db if ok(a,b,c,F(p,q)))}\n' for p,q in tests)
subprocess.run([str(binpath)],input=data,text=True,check=True)
