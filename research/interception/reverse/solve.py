"""Closed-form earliest robust contact for the certified head-on family."""
from fractions import Fraction as F
from pathlib import Path
import argparse, csv, json
def solve(ax=7870,av=0,delta='6'):
    # World gate (8000,4500), A faces west on the axis, B starts (5500,4500)
    # at (800,0), faces east. Both have spent BOOST, neither is shield locked.
    if not (isinstance(ax,int) and isinstance(av,int)):raise ValueError('integer inputs only')
    D=200-av
    d=8000-ax+D
    if not (195<=D<=200 and 325<=d<=330 and F(15,7)<=F(delta)<=F(43,7)):
        raise ValueError('outside certified family; feasibility unknown')
    h=17*D//20
    lower=F(700-d,1050+h)
    upper=F(900-d,680+h)
    return {'xA':ax,'vxA':av,'x_before_hit_turn':8000-d,'u_x':-h,
            'first_possible':str(1+lower),'earliest_guarantee':str(1+upper),
            'A_x_min':str(8000-d-h*upper),'A_x_max':str(8000-d-h*lower),
            'delay_lower':'43/7','commands':['0 4500 200','0 4500 SHIELD']+['0 4500 0']*6}
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--ax',type=int,default=7870)
    ap.add_argument('--av',type=int,default=0)
    ap.add_argument('--delta',default='6')
    ap.add_argument('--all',action='store_true')
    args=ap.parse_args()
    print(json.dumps(solve(args.ax,args.av,args.delta),indent=2))
    if args.all:
        rows=[solve(8000+200-v-d,v,args.delta) for v in range(6) for d in range(325,331)]
        with Path(__file__).with_name('family.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])[:-1],extrasaction='ignore')
            writer.writeheader();writer.writerows(rows)
