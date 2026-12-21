// Ordered pairs of fractions.  C++17, GCC or Clang with unsigned 128-bit integers.
// Inputs A,B <= 1,100,000 and rational cuts in [0,1], denominators <= max(A,B).
// Each output counts instances in a first-slope bin (l,r] and the sum over them of
// the number of STRICTLY smaller positive slopes of denominator <= B.
#include <cstdint>
#include <iostream>
#include <cassert>
#include <algorithm>
#include <string>
#include <vector>
#include <thread>
using u64=std::uint64_t;
using u128=__uint128_t;
constexpr int MAX=1100000;
std::string dec(u128 x){
    if(!x)return "0";
    std::string b;
    while(x){b.push_back(char('0'+x%10));x/=10;}
    std::reverse(b.begin(),b.end());
    return b;
}
struct Ray{
    u64 x,y;
    int at(int d)const{return int(x*d/y);}
};
u64 fs(u64 n,u64 m,u64 a,u64 b){
    u64 r=0;
    while(true){
        if(a>=m){r+=n*(n-1)/2*(a/m);a%=m;}
        if(b>=m){r+=n*(b/m);b%=m;}
        u64 w=a*n+b;
        if(w<m)return r;
        n=w/m;b=w%m;
        std::swap(m,a);
    }
}
u64 less_equal(int n,Ray t){return fs(n,t.y,t.x,t.x);}
int mu[MAX+1];
void init(){
    mu[1]=1;
    for(int i=1;i<=MAX;i++)if(mu[i])
        for(int j=i+i;j<=MAX;j+=i)mu[j]-=mu[i];
    for(int i=1;i<=MAX;i++)mu[i]+=mu[i-1];
}
u64 coprime(int a,int b){
    std::int64_t w=0;
    for(int i=1,j;i<=std::min(a,b);i=j+1){
        const int x=a/i,y=b/i;
        j=std::min(a/x,b/y);
        w+=std::int64_t(mu[j]-mu[i-1])*x*y;
    }
    assert(0<w&&u64(w)<=u64(a)*b);
    return u64(w);
}
struct Group{
    int end;
    u64 weight;
};
struct Equal{
    std::vector<Group> v;
    Equal(int a,int b){
        u64 tot=0;
        for(int i=1,j;i<=std::min(a,b);i=j+1){
            const int x=a/i,y=b/i;
            j=std::min(a/x,b/y);
            u64 w=coprime(x,y);
            tot+=w*(j-i+1);
            v.push_back({j,w});
        }
        assert(tot==u64(a)*b);
    }
    u64 ties(Ray t)const{
        u64 n=0,z=0;
        for(auto r:v){
            u64 b=less_equal(r.end,t);
            n+=(b-z)*r.weight;
            z=b;
        }
        return n;
    }
};
void solve(int a,int b,int k,int threads){
    assert(a>0&&a<=MAX&&b>0&&b<=MAX&&k>=2&&k<100000&&threads>=1&&threads<=8);
    int l=std::min(a,b),h=std::max(a,b);
    std::vector<Ray> cuts(k);
    for(int i=0;i<k;i++){
        auto &t=cuts[i];
        std::cin>>t.x>>t.y;
        assert(t.y&&t.y<=u64(h)&&t.x<=t.y);
        if(i)assert(t.x*cuts[i-1].y>=cuts[i-1].x*t.y);
    }
    // Split the larger denominator range into a square and a thin residue.
    std::vector<std::vector<u128>> slab(threads,std::vector<u128>(k,0));
    std::vector<std::thread> jobs;
    for(int t=0;t<threads;t++)jobs.emplace_back([&,t](){
        auto &v=slab[t];
        for(int i=l+1+t;i<=h;i+=threads){
            int j=cuts[0].at(i)+1;
            for(int u=1;u<k;u++){
                const int end=cuts[u].at(i);
                u64 s=0;
                for(;j<=end;j++)s+=fs(l,i,j,j-1);
                v[u]+=s;
            }
        }
    });
    Equal square(l,l),both(a,b);
    std::vector<u64> f(k),g(k);
    std::vector<u128> sym(k),all(k);
    for(int i=0;i<k;i++){
        auto t=cuts[i];
        f[i]=less_equal(l,t);
        g[i]=less_equal(h,t);
        u64 eq=square.ties(t);
        u128 d=u128(f[i])*f[i];
        assert(d>=eq&&((d-eq)&1)==0);
        sym[i]=(d-eq)/2;
        if(a<b)all[i]=u128(g[i])*f[i]-both.ties(t);
    }
    for(auto &j:jobs)j.join();
    for(int i=1;i<k;i++){
        u128 v=sym[i]-sym[i-1];
        for(auto &w:slab)v+=w[i];
        if(a<b){assert(v<=all[i]-all[i-1]);v=all[i]-all[i-1]-v;}
        const auto &seq=a<b?f:g;
        u64 n=seq[i]-seq[i-1];
        assert(v<=u128(n)*less_equal(b,cuts[i]));
        std::cout<<n<<" "<<dec(v)<<"\n";
    }
}
int main(int argc,char **argv){
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    init();
    int a,b,k,threads=argc==2?std::stoi(argv[1]):3;
    while(std::cin>>a>>b>>k)solve(a,b,k,threads);
    return 0;
}
