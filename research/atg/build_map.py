"""Build or verify the self-contained search page using certified results."""
import json,sys
from pathlib import Path
from collections import Counter
from simulate import response,run_lane,score,step
from projection import read,parts
from verify_tensor import matrix
ROOT=Path(__file__).resolve().parent


def render():
    counter=Counter()
    rows=read()
    fixed=matrix()
    scores=[[[run_lane(sign,k,*response(k),counter,policy=mode)for k in range(201)]
        for sign in (-1,1)] for mode in ("fixed","free")]
    for a,g in enumerate([fixed,rows]):
        for i in range(201):
            for j in range(201):
                z=score(scores[a][0][i],scores[a][1][j])
                assert z and int(z>0)==g[i][j]
    def command(k):
        u,v=step((-844,6776,240,0),(196,6764,0,0),(k,0,False),(*response(k)[0],False),1,counter)
        return ("开盾" if k<=2 and u[2]>=204 else "向内推 199" if k==6 else "向内推 200")
    bundle={"map":"".join(str(g*2-h) for r,s in zip(rows,fixed)for g,h in zip(r,s)),
            "scores":scores,"last":[command(i)for i in range(201)],
            "limits":[" 或 ".join(str(a)if a==b else f"{a} 至 {b}"
                for a,b in parts(i for i,x in enumerate(r)if x))for r in rows]}
    assert Counter(bundle["map"])=={'0':6223,'1':34140,'2':38}
    src=(ROOT/"templates"/"pair_map.txt").read_text(encoding="utf8")
    assert src.count("__MAP_DATA__")==1
    return src.replace("__MAP_DATA__",json.dumps(bundle,ensure_ascii=False,separators=(",",":")))


def run(write=False):
    text=render().encode("utf8")
    p=ROOT/"pair_map_zh.html"
    if write:p.write_bytes(text)
    assert p.read_bytes()==text
    return dict(verified_cells=40401,bytes=len(text))


if __name__=="__main__":
    if not __debug__:raise SystemExit("Use assertions")
    print(run("--write" in sys.argv))
