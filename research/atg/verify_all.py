"""Reproduce the multiround proofs and compare all results to the shipped files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

if not __debug__:
    raise SystemExit("Assertions are part of this certificate. Omit -O and PYTHONOPTIMIZE.")
import steering
import verify_words
import collisions
import verify_impacts
import race_replay
import open_finish
import public_wins
import contact_bounds
import outward
import match_menu
import projection
import simulate
import verify_tensor
import singular_bounds
import verify_game
import verify_rank
import memory_bounds
import root_protocol
import build_map
import blind
import private_angles
import pulse_physics
import pulse_game
import pulse_drive
import pulse_support
import pulse_history
import pulse_reverse
import pulse_final
import pulse_front
import pulse_entropy
import pulse_release
import pulse_atg
import pulse_exact
import pulse_audit
HERE=Path(__file__).resolve().parent
PRIOR=HERE/"prior"


def process(name,value,write):
    # Canonicalise integer map keys before mixing with ordinary string keys.
    data=json.loads(json.dumps(value,ensure_ascii=False,allow_nan=False))
    path=HERE/"results"/(name+".json")
    s=json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n"
    if write:path.write_bytes(s.encode("utf8"))
    elif path.read_bytes()!=s.encode("utf8"):
        old=json.loads(path.read_bytes())
        def check(x,y,loc):
            if type(x)==type(y)==dict:
                assert sorted(x)==sorted(y),loc
                for k in x:check(x[k],y[k],loc+"."+str(k))
            elif type(x)==type(y)==list:
                assert len(x)==len(y),loc
                for j,(u,v)in enumerate(zip(x,y)):check(u,v,loc+"."+str(j))
            elif type(x)==type(y)==float:
                assert abs(x-y)<=2e-14*max(1,abs(x)),loc
            else:assert x==y,loc
        check(data,old,name)
    return hashlib.sha256(s.encode("utf8")).hexdigest()[:16]


def verify_inclusion(full,write):
    a=pulse_atg.run()
    b=pulse_exact.run(full,write)
    for group in ("last","all"):
        for k in ("positive","edges","budget"):
            p,q=a[group][k],b[group][k]
            assert int(p["lower"])<=int(q["lower"])<=int(q["upper"])<=int(p["upper"])
    return b


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write",action="store_true",help="Regenerate the derived CSVs and JSONs.")
    ap.add_argument("--certificate",action="store_true",help="Rebuild the joint direction moments and compile the C++17 full last-turn verifier.")
    ap.add_argument("--rebuild",action="store_true",help="Regenerate the previous integer path in prior/tmp and compare.")
    ap.add_argument("--repo",type=Path,help="Also verify upstream CSVs from a checkout of four-pod-game-theory.")
    args=ap.parse_args()
    w=args.write
    if w:(HERE/"results").mkdir(exist_ok=True)
    jobs=[("angular",steering.counts),("words",lambda:verify_words.run(w)),
          ("collisions",collisions.results),("impacts",verify_impacts.verify),
          ("replay",lambda:race_replay.run(w)),("planes",lambda:open_finish.run(w)),
          ("public",public_wins.run),("contacts",contact_bounds.verify),
          ("outward",outward.verify),("fixed",lambda:match_menu.run(w)),
          ("projection",lambda:projection.run(w)),("simulate",simulate.run),
          ("tensor",verify_tensor.run),("singular",singular_bounds.run),
          ("game",verify_game.run),("rank",verify_rank.run),
          ("root",root_protocol.run),("memory",memory_bounds.report),
          ("map",lambda:build_map.run(w)),("blind",lambda:blind.run(w)),
          ("private",private_angles.run),("pulse_physics",pulse_physics.run),
          ("pulse_game",lambda:pulse_game.run(w)),("pulse_drive",lambda:pulse_drive.run(w)),
          ("pulse_support",pulse_support.run),("pulse_history",lambda:pulse_history.run(w)),
          ("pulse_reverse",pulse_reverse.run),("pulse_final",lambda:pulse_final.run(w)),
          ("pulse_front",pulse_front.run),("pulse_entropy",pulse_entropy.run),
          ("pulse_release",pulse_release.run),("pulse_atg",pulse_atg.run),
          ("pulse_exact",lambda:verify_inclusion(args.certificate or args.rebuild or args.repo is not None,w)),
          ("pulse_audit",pulse_audit.diagnostic)]
    start=time.monotonic()
    for name,fn in jobs:
        t=time.monotonic()
        sig=process(name,fn(),w)
        print("%-13s %s %6.2f s"%(name,sig,time.monotonic()-t),flush=True)
    cmds=[sys.executable,"-B","check_certificate.py"]
    if not (args.certificate or args.rebuild or args.repo):cmds.append("--quick")
    if args.rebuild:cmds.append("--rebuild")
    if args.repo:
        up=args.repo.resolve()
        path=up/"data"/"paired-contact-trajectory.csv"
        def rows(p):
            with p.open(encoding="utf-8-sig",newline="")as f:return list(csv.reader(f))
        assert rows(path)==rows(steering.SOURCE)
        cmds.extend(["--repo",str(up)])
    res=subprocess.run(cmds,cwd=PRIOR,text=True,stdout=subprocess.PIPE)
    if res.returncode:
        print(res.stdout)
        res.check_returncode()
    if "--quick" not in cmds:
        assert "Interior 128424319, endpoints 2, total 128424321" in res.stdout
        print("Prior: all 128424321 tests reconstructed; see prior/tmp/audit.json")
    else:print("Prior: quick check only. Use --certificate for the full 128424321 scan.")
    if args.rebuild:
        assert '"regeneration": "identical"' in res.stdout
        print("Prior: regenerated bit path is identical.")
    if args.repo:print("Checked upstream reference trajectory and event/evidence CSVs.")
    print("PASS: %d multiround groups in %.2f s"%(len(jobs),time.monotonic()-start))


if __name__=="__main__":main()
