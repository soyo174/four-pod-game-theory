"""Read the result offline. For example: python query.py 6 or 6.01 or 601/100."""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict
import csv,sys
HERE=Path(__file__).resolve().parent
def rows():
    with (HERE/'table.csv').open(encoding='utf8') as stream:
        for d in csv.DictReader(stream):
            yield tuple(int(d[k]) for k in ('ux','uy','A','B','C'))
def ok(A,B,C,d):
    z=F(d)-F(124,21)
    if z<=0:return True
    if z>=1:return False
    x,y=z.as_integer_ratio()
    return (A*x+B*y)*x+C*y*y>=0
def velocities(delta):
    return [(u,v) for u,v,A,B,C in rows() if ok(A,B,C,delta)]
def bit(u,v):
    return 1<<((-u-118)*9+(-v-176))
def compile_masks():
    groups=defaultdict(int)
    for u,v,A,B,C in rows():
        assert C>0 and 2*A+B<0 and A+B+C<0
        groups[A,B,C]|=bit(u,v)
    def lo(abc):
        A,B,C=abc
        left,right=0,10**12
        while right-left>1:
            m=(left+right)//2
            if (A*m+B*10**12)*m+C*10**24>=0:left=m
            else:right=m
        return left
    order=sorted(groups,key=lo)
    assert len(order)==len(set(map(lo,order)))==37
    mask=2**45-1
    with (HERE/'velocity_set.hpp').open('w',encoding='utf8') as f:
        f.write("""#pragma once
#include <cstdint>
// Specific to the fixed oblique trial in README.md. GNU C++17.
// Bit i = 9*(-ux-118)+(-uy-176), where ux=-118..-122, uy=-176..-184.
// Query delta=p/q with unsigned 32-bit arguments, q>0.
namespace oblique {
struct Level {int a,b,c; std::uint64_t mask;};
inline constexpr Level levels[]={
""")
        for A,B,C in order:
            f.write('    {%d,%d,%d,0x%xULL},\n'%(A,B,C,mask))
            mask^=groups[A,B,C]
        assert mask==0
        f.write("""};
inline std::uint64_t velocities(std::uint32_t p,std::uint32_t q) {
    if(!q) return 0;
    using I=__int128;
    const I x=I(p)*21-I(q)*124, y=I(q)*21;
    if(x<=0) return levels[0].mask;
    if(x>=y) return 0;
    unsigned lo=0,hi=sizeof(levels)/sizeof(Level);
    while(lo<hi) {
        unsigned m=(lo+hi)/2;
        const auto& r=levels[m];
        if((r.a*x+r.b*y)*x+r.c*y*y>=0) hi=m;
        else lo=m+1;
    }
    return lo==sizeof(levels)/sizeof(Level)?0:levels[lo].mask;
}
}
""")
    print(len(order),'levels rebuilt')
if __name__=='__main__':
    if sys.argv[1:]==['--compile']:compile_masks()
    else:
        for d in sys.argv[1:] or ['5.98','5.99','6','6.005','6.01','6.015','6.017','6.018']:
            vs=velocities(d)
            print('delta',d,'count',len(vs))
            if sys.argv[1:]:
                for x in range(-118,-123,-1):
                    print(x,[v for u,v in vs if u==x])
