// Rebuild the ordered physical witnesses in chapters 21-22. C++17.
// Compile without fast-math, with binary64 arithmetic and no FMA contraction.
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <vector>
#include <algorithm>
#include <string>
#include <limits>
#include <fstream>
#include <iostream>
#include <sstream>
using namespace std;
using i64=long long;
constexpr int D=1041419,B0=1046800,B1=1036799;
constexpr double base=10.98960, C=0.9510565162951536,S=0.30901699437494745;
constexpr i64 W=1LL<<24, total=(1LL<<44)/1250;
constexpr int blocks=(total+W-1)/W;
struct Farey {
    int a=0,b=1,p=1,q=1,N;
    // p/q is the least fraction with denominator <= N strictly above x.
    Farey(long double x,int n):N(n){
        assert(0<x && x<1);
        while(b+q<=N){
            if((a+p)<=x*(b+q)){ int t=(N-b)/q; if(a+t*p>x*(b+t*q)) t=int((x*b-a)/(p-x*q)); t=max(1,t);a+=t*p;b+=t*q; }
            else {int t=(N-q)/b; if(p+t*a<=x*(q+t*b)) t=int((p-x*q)/(x*b-a));t=max(1,t);p+=t*a;q+=t*b; }
        }
        assert(1LL*b*p-1LL*a*q==1 && b+q>N && a<=x*b+1e-10L && p>=x*q-1e-10L && b<=N && q<=N);
    }
    void next(){int t=(N+b)/q;int c=t*p-a,d=t*q-b;a=p;b=q;p=c;q=d;}
    void prev(){int t=(N+q)/b;int c=t*a-p,d=t*b-q;p=a;q=b;a=c;b=d;}
};
static long double inv(int f,long double x){
    if(f==0) return tanl(acosl(x/11)+acosl(-1.L)/10);
    long double y=((f==4?10.99998L:27.00002L)-x)/f;
    return y/sqrtl(1-y*y);
}
struct Bits{
    vector<uint64_t> v;
    Bits():v(W/64,0){}
    void mark(int i){v[i>>6]|=uint64_t(1)<<(i&63);}
    int after(int i) const{
        if(i>=W)return W;
        int j=i>>6; auto w=v[j] & (~uint64_t(0)<<(i&63));
        while(!w){if(++j==W/64)return W;w=v[j];}
        return 64*j+__builtin_ctzll(w);
    }
    int count() const{int n=0;for(auto w:v)n+=__builtin_popcountll(w);return n;}
};
void generate(Bits& bits,int f,int n,int block){
    i64 start=W*block,end=min(total,start+W);
    long double high=base+ldexpl(end,-44)+2e-12L;
    long double low=base+ldexpl(start,-44)-2e-12L;
    auto last=inv(f,low);
    for(Farey it(inv(f,high),n);it.p<=last*it.q;it.next()){
        double p=it.p,q=it.q,h=sqrt(p*p+q*q);
        double x=f==0 ? 11*(C*q+S*p)/h : (f==4?10.99998:27.00002)-f*p/h;
        i64 pos=i64(floor(ldexp(x-base,44)));
        if(start+8<=pos && pos<end-8)bits.mark(int(pos-start));
    }
}
struct Block{
    int na=0,nq=0,qa=0;
    i64 cnt[2]={};
    vector<unsigned char> g[2];
};
Block makeblock(int b){
    Bits a,q;Block out;
    generate(a,0,D,b);
    for(int f=52;f<=200;++f)generate(q,f,B1,b);
    out.na=a.count();out.nq=q.count();
    // Independent Q-A pairs with no P occupying this axis.
    for(int i=0;;){
        int j=q.after(i);int k=a.after(j+2);
        if(k==W)break;
        ++out.qa;i=k+2;
    }
    for(int t=0;t<=1;t++){
        Bits p;generate(p,4,t?B1:B0,b);
        for(int i=0;;){
            int j=p.after(i);int k=a.after(j+2);
            if(k==W)break;
            int avail=0;
            for(int h=i;;){
                int z=q.after(h); if(z+4>j)break;
                int v=a.after(z+2);if(v+2>j)break;
                ++avail;h=v+2;
            }
            out.cnt[t]+=avail;out.g[t].push_back(min(avail,15));i=k+2;
        }
    }
    return out;
}
using Gap=vector<unsigned char>;
void match(const Gap& g0,const Gap& g1,ostream &out){
    int n0=g0.size(),n1=g1.size();
    struct State{int i=0,j=0,L=0,R=0;};
    struct Hist{State s;int alt=-1;};
    State s;s.L=g0[0];
    vector<unsigned char> path;
    Hist hist[64];
    int depth=0,ptr=0,furthest=-1,budget=256,backtracks=0;
    i64 hashes[2]={};int counts[4]={};int last=0;
    auto apply=[&](int c){
        path.push_back(c);
        if(c==0||c==2){
            if(c==0){assert(s.R>0);--s.R;}
            ++s.i;s.L=s.i<n0?g0[s.i]:0;
        }else{
            if(c==1){assert(s.L>0);--s.L;}
            ++s.j;s.R=g1[n1-s.j];
        }
    };
    // Separate replay state: only the move stream and the two gap vectors are used.
    int ri=0,rj=0,left=0,right=0;
    auto flush=[&](){
        for(int c:path){
            if(c==0){assert(rj>0 && right<g1[n1-rj]);++right;}
            if(c==1){assert(ri<n0 && left<g0[ri]);++left;}
            if(c==0||c==2){++ri;left=0;}else{++rj;right=0;}
            assert(ri<=n0 && rj<=n1);
            ++counts[c];hashes[0]=(65537*hashes[0]+c+1)%1000000007;
            hashes[1]=(8191*hashes[1]+c+1)%1000000009;
        }
        assert(ri==s.i && rj==s.j);
        out<<ri<<','<<rj<<','<<counts[0]<<','<<counts[1]<<','<<counts[2]<<','<<counts[3]<<','<<backtracks<<','<<hashes[0]<<','<<hashes[1]<<'\n';
        path.clear();depth=0;ptr=0;last=ri+rj;
    };
    while(s.i<n0 && s.j<n1){
        if(s.i+s.j-last>=262144)flush();
        i64 d=1LL*s.i*n1-1LL*s.j*n0,bound=384LL*n0;
        if(!s.L && !s.R){
            if(s.i+s.j>furthest){furthest=s.i+s.j;budget=256;}
            bool ok=false;
            while(budget>0 && depth>0){
                --depth;ptr=(ptr+63)%64;
                auto h=hist[ptr];
                if(h.alt<0)continue;
                --budget;++backtracks;
                s=h.s;path.resize(s.i+s.j-last);
                hist[ptr].alt=-1;ptr=(ptr+1)%64;++depth;
                apply(h.alt);ok=true;break;
            }
            if(ok)continue;
            int a=1,b=1;
            while(s.i+a<n0 && !g0[s.i+a])++a;
            while(s.j+b<n1 && !g1[n1-s.j-b])++b;
            if(a<b || (a==b && d<=0)){while(a--)apply(2);}
            else {while(b--)apply(3);}
            depth=ptr=0;continue;
        }
        int c=0;
        if(!s.R)c=1;
        else if(s.L){
            bool dead0=s.R==1 && (s.i+1==n0||g0[s.i+1]==0);
            bool dead1=s.L==1 && !g1[n1-s.j-1];
            c=(d < -bound)?0:(d>bound)?1:(dead0!=dead1)?int(dead0):s.R>s.L?0:s.L>s.R?1:int(d>0);
        }
        hist[ptr]={s,s.R&&s.L?1-c:-1};ptr=(ptr+1)%64;depth=min(64,depth+1);
        apply(c);
    }
    while(s.i<n0)apply(s.R?0:2);
    while(s.j<n1)apply(s.L?1:3);
    if(!path.empty())flush();
    cerr<<"paired "<<counts[0]<<' '<<counts[1]<<" total "<<counts[0]+counts[1]<<" checks "<<hashes[0]<<' '<<hashes[1]<<'\n';
}
#ifndef EVENTS_LIBRARY
int main(int argc,char** argv){
    static_assert(numeric_limits<double>::is_iec559 && numeric_limits<long double>::digits>=64);
    int n=argc>1?atoi(argv[1]):blocks;assert(n>0&&n<=blocks);
    vector<Block> data(n);
    #pragma omp parallel for schedule(dynamic) num_threads(3)
    for(int i=0;i<n;i++)data[i]=makeblock(i);
    ofstream out("tmp/axis.csv"),log("tmp/matches.csv");
    i64 qcnt[2]={},qa=0;Gap gaps[2];
    for(int i=0;i<n;++i){
        auto &a=data[i];
        for(int t=0;t<2;++t){gaps[t].insert(gaps[t].end(),a.g[t].begin(),a.g[t].end());qcnt[t]+=a.cnt[t];}
        qa+=a.qa;
        out<<i<<','<<a.na<<','<<a.nq<<','<<a.g[0].size()<<','<<a.g[1].size()<<','<<gaps[0].size()<<','<<gaps[1].size()<<','<<qcnt[0]<<','<<qcnt[1]<<'\n';
    }
    cerr<<"unmixed P0 "<<gaps[0].size()<<" P1 "<<gaps[1].size()<<" Q "<<qa<<'\n';
    match(gaps[0],gaps[1],log);
}
#endif
