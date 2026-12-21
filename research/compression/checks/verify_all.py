"""Rebuild the numerical certificates in an independent temporary tree and compare.
Run as: python -B checks/verify_all.py --jobs 10
This does not download anything or modify the input tables.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from subprocess import run
from tempfile import TemporaryDirectory
import csv
import io
import sys

ROOT=Path(__file__).resolve().parents[1]

def execute(root,name,*args):
    r=run([sys.executable,"-B",str(root/"checks"/name),*args],cwd=root,
          stdout=-1,stderr=-1)
    if r.returncode!=0:
        raise RuntimeError(name+"\n"+r.stdout.decode("utf8",errors="replace")+
                           "\n"+r.stderr.decode("utf8",errors="replace"))
    return r.stdout.replace(b'\r\n',b'\n')

def check_equal(name,data):
    old=(ROOT/'data'/name).read_bytes().replace(b'\r\n',b'\n')
    if old!=data:
        raise AssertionError("certificate mismatch: "+name)
    print("MATCH",name,sha256(data).hexdigest(),flush=True)

def main():
    parser=ArgumentParser()
    parser.add_argument("--jobs",type=int,default=8)
    jobs=parser.parse_args().jobs
    assert jobs>=1
    with TemporaryDirectory(prefix='podproof-') as tmp:
        dst=Path(tmp)
        (dst/'checks').mkdir()
        (dst/'data').mkdir()
        for name in ["verify_angles.py","verify_pairs.py","verify_math.py","verify_width.py"]:
            copyfile(ROOT/'checks'/name,dst/'checks'/name)
        copyfile(ROOT.parents[1]/'data'/'rational-bin-index.csv',dst/'data'/'rational-bin-index.csv')
        copyfile(ROOT/'data'/'width9-weights.csv',dst/'data'/'width9-weights.csv')
        with ThreadPoolExecutor(2) as ex:
            angles=ex.submit(execute,dst,'verify_angles.py','--jobs',str(jobs),
                             '--index',str(dst/'data'/'rational-bin-index.csv'))
            print(execute(dst,'verify_pairs.py').decode('ascii'),end='',flush=True)
            check_equal('ten-tests.csv',(dst/'data'/'ten-tests.csv').read_bytes())
            for name in ('verify_width.py','verify_math.py'):
                print(execute(dst,name).decode("ascii"),end='',flush=True)
            check_equal('dimensions.csv',(dst/'data'/'dimensions.csv').read_bytes())
            a=angles.result()
            rows=list(csv.DictReader(io.StringIO(a.decode('ascii'))))
            assert len(rows)==100 and int(rows[-1]['end_rank_excl'])==2000000
            check_equal('angle-certificate.csv',a)
    print("All numerical checks passed. Earlier reachability and structural theorems remain explicit inputs.")

if __name__=='__main__':
    if not __debug__:raise SystemExit("Enable assertions.")
    main()
