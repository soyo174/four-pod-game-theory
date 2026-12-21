"""Reconstruct legal integer witnesses for the selected bins, without floating point acceptance.
Run with Python 3.11+ from any directory. No network, bot or game executable is used.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import math
import os
import struct
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
S = 10**12
D = 10**24
DEN = 10**6
BASE = 10_989_600_000_000
COS = 951056516295153572116439
SIN = 309016994374947424102293
XP = (10_999_980_000_000, 27_000_020_000_000)
SHA = "f5f3ff5e273d7dd929dababa3b8f34daa5817282464f2c3a21c298afef16dfbd"


def check_root_constants():
    # sin 18 = (sqrt(5)-1)/4, cos 18 = sqrt(10+2 sqrt(5))/4.
    assert (4*SIN+D)**2 < 5*D*D < (4*(SIN+1)+D)**2
    a, b = 16*COS*COS-10*D*D, 16*(COS+1)**2-10*D*D
    assert a > 0 and a*a < 20*D**4 < b*b
    assert DEN + 12000 < 2**20
    # Integer comparisons for sin(alpha-18) on the whole A interval.
    for p,q in ((37175,100000),(37375,100000)):
        a = p*COS-q*(SIN+1)
        b = p*(COS+1)-q*SIN
        assert 0 < a and (22*b)**2 < D**2*(p*p+q*q) < (24*a)**2
    # Legal ray relative to the vertical and exact rounded vertical accelerations.
    for p,q,f,k in ((239,100000,4,4),(260,100000,4,4),
                    (310430,1000000,54,52),(310450,1000000,54,52)):
        assert p*(COS+1) < q*SIN
        assert (2*k-1)**2*(p*p+q*q) < (2*f*q)**2 < (2*k+1)**2*(p*p+q*q)


def verify(kind, p, q, lo, hi):
    """Return 1 above, -1 below, 0 for strict inclusion. Each target decreases in p/q."""
    norm = p*p+q*q
    if kind == 0:
        small = (11*S*(q*COS+p*SIN))**2
        big = (11*S*(q*(COS+1)+p*(SIN+1)))**2
        if small > (hi*D)**2*norm:
            return 1
        if big < (lo*D)**2*norm:
            return -1
        assert (lo*D)**2*norm < small and big < (hi*D)**2*norm, (kind, p, q, lo)
        return 0
    u = XP[kind-1]
    w = (S*(4 if kind == 1 else 54)*p)**2
    if w <= (u-hi)**2*norm:
        return 1
    if w >= (u-lo)**2*norm:
        return -1
    return 0


def candidate(kind, lo, hi):
    mid = (lo+hi)/(2*S)
    if kind == 0:
        guess = math.tan(math.pi/10+math.acos(mid/11))
    else:
        v = (XP[kind-1]/S-mid)/(4 if kind == 1 else 54)
        guess = v/math.sqrt(1-v*v)
    a = Fraction(guess).limit_denominator(DEN)
    p,q = a.numerator,a.denominator
    if verify(kind,p,q,lo,hi) == 0:
        return p,q,0
    # Independent fallback on the correct decreasing branch.
    l,r = ((1,3),(1,2)) if kind == 0 else ((0,1),(1,1))
    while True:
        p,q = l[0]+r[0],l[1]+r[1]
        if q > DEN:
            raise ArithmeticError((kind,lo,hi,l,r))
        side = verify(kind,p,q,lo,hi)
        if side == 0:
            return p,q,1
        if side > 0:
            l = p,q
        else:
            r = p,q


def recheck(block):
    start_rank, end_rank, bins = block
    digest = hashlib.sha256()
    count = extra = 0
    first = last = None
    max_den = [0]*3
    for b in bins:
        l = BASE+336*b
        data = [b]
        for k,lo,hi in ((0,l+320,l+336),(1,l,l+320),(2,l,l+320)):
            p,q,slow = candidate(k,lo,hi)
            assert 0 < p < q <= DEN
            if k == 0:
                assert 37175*q <= 100000*p <= 37375*q
            elif k == 1:
                assert 239*q <= 100000*p <= 260*q
            else:
                assert 310430*q <= 1000000*p <= 310450*q
            max_den[k] = max(max_den[k],q)
            data.extend((p,q))
            extra += slow
        if first is None:
            first = data
        last = data
        digest.update(struct.pack("<7I",*data))
        count += 1
    assert end_rank-start_rank == count
    return start_rank,end_rank,first[0],last[0],*max_den,extra,digest.hexdigest()


def read_bins(path,n):
    assert hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest() == SHA
    done = rank = 0
    group = []
    with path.open(encoding="utf-8-sig",newline="") as fp:
        for block,row in enumerate(csv.DictReader(fp)):
            start,nbits,rank0,take = map(int,(row["first_bin"],row["nbins"],row["rank0"],row["naccepted"]))
            flags = int(row["flags_hex_low_bit_is_first"],16)
            assert block == int(row["block"]) and start == done and rank0 == rank
            assert take == flags.bit_count() and flags < (1<<nbits)
            done += nbits
            rank += take
            prev = rank0
            while flags and prev < n:
                b = (flags & -flags).bit_length()-1
                group.append(start+b)
                flags ^= 1<<b
                prev += 1
                if len(group)==20000 or prev == n:
                    yield prev-len(group),prev,group
                    group = []
    assert done == 2380952 and rank == 2099014 and not group and n <= rank


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--index",type=Path,default=HERE.parents[1]/"data"/"rational-bin-index.csv")
    parser.add_argument("--n",type=int,default=2000000)
    parser.add_argument("--jobs",type=int,default=min(8,os.cpu_count() or 1))
    args=parser.parse_args()
    assert 1 <= args.n <= 2099014
    check_root_constants()
    writer = csv.writer(__import__('sys').stdout,lineterminator='\n')
    writer.writerow(["start_rank","end_rank_excl","first_bin","last_bin","max_qA","max_qB0","max_qB1","fallback","witness_sha256"])
    end = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(recheck,read_bins(args.index,args.n)):
            assert end==row[0]
            end=row[1]
            writer.writerow(row)
    assert end==args.n


if __name__=="__main__":
    main()
