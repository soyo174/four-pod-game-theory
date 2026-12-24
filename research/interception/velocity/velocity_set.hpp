#pragma once
#include <cstdint>
// Specific to the fixed oblique trial in README.md. GNU C++17.
// Bit i = 9*(-ux-118)+(-uy-176), where ux=-118..-122, uy=-176..-184.
// Query delta=p/q with unsigned 32-bit arguments, q>0.
namespace oblique {
struct Level {int a,b,c; std::uint64_t mask;};
inline constexpr Level levels[]={
    {351045,-760080,52480,0x1fffffffffffULL},
    {350786,-761464,53578,0x1fffffffff7fULL},
    {350786,-761706,53705,0x1fffffffff6fULL},
    {350786,-761694,53865,0x1fffffffff0fULL},
    {350324,-761736,54137,0x1fffffffff07ULL},
    {350324,-762208,54685,0x1fffffffff03ULL},
    {350324,-764548,57349,0x1fffffffff00ULL},
    {350089,-765860,58856,0x1ffffffffd00ULL},
    {350089,-767020,60125,0x1ffffffffc00ULL},
    {350089,-767956,61181,0x1ffffffcfc00ULL},
    {349856,-767920,61556,0x1ffffffc7c00ULL},
    {349856,-768152,61837,0x1ffffffc5c00ULL},
    {349856,-768384,62120,0x1ffffffc4c00ULL},
    {349856,-768848,62692,0x1ffffffc4400ULL},
    {349856,-769080,62825,0x1ffffffc4000ULL},
    {349856,-770008,63961,0x1ffffffc0000ULL},
    {349625,-771100,65725,0x1ffffff40000ULL},
    {349169,-773558,68770,0x1ffffff00000ULL},
    {349169,-774462,69930,0x1ffffbf00000ULL},
    {349169,-774432,70148,0x1ffff8f00000ULL},
    {348930,-775272,70762,0x1ffff8b00000ULL},
    {348930,-775740,71330,0x1ffff8900000ULL},
    {349169,-775592,71425,0x1ffff8800000ULL},
    {348930,-776898,72613,0x1ffff8000000ULL},
    {348697,-778236,74664,0x1fffc8000000ULL},
    {348237,-780462,77378,0x1fffc0000000ULL},
    {348237,-781374,78490,0x1ff7c0000000ULL},
    {347773,-781848,79504,0x1ff1c0000000ULL},
    {348010,-782448,80218,0x1ff100000000ULL},
    {347773,-783004,80801,0x1ff000000000ULL},
    {347773,-783472,81365,0x1e7000000000ULL},
    {348237,-784164,81544,0x1e3000000000ULL},
    {348237,-784848,82381,0xe3000000000ULL},
    {348010,-784764,82810,0x63000000000ULL},
    {348008,-785148,82949,0x43000000000ULL},
    {348008,-785384,83236,0x41000000000ULL},
    {348010,-785922,84109,0x40000000000ULL},
};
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
