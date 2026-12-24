#include "velocity_set.hpp"
#include <cstdio>
#include <chrono>
#include <cassert>
using namespace oblique;
int main(){
    unsigned p,q; unsigned long long want;
    int tests=0;
    while(scanf("%u %u %llu",&p,&q,&want)==3){
        assert(want==velocities(p,q));++tests;
    }
    printf("%d exact mask tests passed\n",tests);
    unsigned long long total=0;
    constexpr int N=2000000;
    auto t=std::chrono::steady_clock::now();
    for(int i=0;i<N;++i)total+=velocities(5975000u+(unsigned(i)*2654435761u)%45000u,1000000);
    double ns=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-t).count();
    printf("mask lookup %.2f ns/query checksum %llu\n",ns/N,total);
}
