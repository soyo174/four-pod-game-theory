// A standalone verifier for the 128,424,321 lower bound. No search code.
// Compile with GCC or Clang in C++17, assertions enabled. Run from this directory.
#ifdef NDEBUG
#error This checker requires active assertions
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
using namespace std;
using U=uint64_t;
using W=__uint128_t;
using Byte=unsigned char;
constexpr U scale=U(1)<<59, err=8;
constexpr U lo=W(1098960)*scale/100000,hi=W(1099040)*scale/100000;
constexpr int DA=1041419, DP[]={1046800,1036799}, N[]={64811368,63612951};
constexpr int M=N[0]+N[1];
static_assert(M==128424319);
constexpr U C64=17543896155730475763ULL,S64=5700357409661599242ULL;
static map<array<int,4>,int> signs;
static int used_signs=0;
static vector<Byte> trace;
struct Dir{int p=0,q=1;};
// Choose the precision from the size of the integer norm. Only the guess
// uses floating point. Two integer squares certify the final floor.
struct Norm{
    U r;
    int k;
    Norm(Dir d){
        U n=U(d.p)*d.p+U(d.q)*d.q;
        k=63-((65-__builtin_clzll(n))/2);
        W w=W(n)<<(2*k);
        r=U(sqrtl((long double)w));
        while(W(r)*r>w)--r;
        while(W(r+1)*(r+1)<=w)++r;
        assert(r>=(U(1)<<62) && r<(U(1)<<63) && W(r)*r<=w && W(r+1)*(r+1)>w);
    }
};
U lift(Dir a){
    Norm n(a);
    W x=11*(W(C64)*a.q+W(S64)*a.p);
    int s=n.k-5;
    assert(s>0 && ((x<<s)>>s)==x);
    return U((x<<s)/(n.r+1));
}
// Lower endpoint for a threshold, truncated down with one extra unit.
U cut(Dir a,int f,int K){
    Norm n(a);
    W x=W(f)*a.p;
    int s=n.k+59;
    assert(s<128 && ((x<<s)>>s)==x);
    W v=W(K)*scale/100000-(x<<s)/n.r-1;
    assert(v<(W(1)<<64));
    return U(v);
}
struct Walk{
    // a/b, c/d are neighbours; visit a/b and move towards smaller slopes.
    int a,b,c,d,bound,force;
    Walk(int n,int f):a(f?0:1),b(f?1:3),c(1),d(f?1:2),bound(n),force(f){
        auto above=[&](int p,int q){
            if(f){
                // K - f*p/h > 10.98960 iff (K-lo)^2*h^2 > (10^5*f*p)^2.
                W x=f==4?1038:1601042;
                W y=W(100000)*f*p;
                W t=x*x*(U(q)*q+U(p)*p);
                assert(t!=y*y);
                return t>y*y;
            }
            auto v=lift({p,q});
            assert(v+err<lo || v>lo+1);return v>lo+1;
        };
        assert(above(a,b) && !above(c,d));
        while(b+d<=n){
            if(above(a+c,b+d)){a+=c;b+=d;}
            else {c+=a;d+=b;}
        }
        assert(above(a,b)&&!above(c,d));
        test();
    }
    Dir point()const{return {a,b};}
    void test() const{
        assert(a>0&&b<=bound&&d<=bound&&b+d>bound&&a<b&&c<=d&&
               U(b)*c==1+U(a)*d);
    }
    void step(){
        int t=(bound+d)/b;
        int p=t*a-c,q=t*b-d;
        c=a;d=b;a=p;b=q;
        test();
    }
    U value()const{
        return force?cut({a,b},force,force==4?1099998:2700002):lift({a,b});
    }
};
struct Slot{U x;Dir a;};
bool le(const Walk &p,U v,const Slot &s){
    if(v+err<s.x)return true;
    if(s.x+err<v)return false;
    auto key=array<int,4>{s.a.p,s.a.q,p.a,p.b};
    auto it=signs.find(key);assert(it!=signs.end());++used_signs;
    return it->second==1;
}
int digit(int i){assert(0<=i&&i<M);return (trace[i/8]>>(i%8))&1;}
struct Direction{Dir d;int f=0;};
struct Side{
    int axis;
    Walk p;
    U v;
    int all=0,distinct=0,used=0,reps=0,multi=0;
    Side(int j):axis(j),p(DP[j],4),v(p.value()){assert(v>lo+1);}
    int order()const{return axis?M-1-used:used;}
    bool wantsP() const{return digit(order())==axis;}
    void push(Dir a,Direction w,ostream &out){
        int idx=order();
        assert((w.f==4)==wantsP());
        assert(a.q<=DA && a.p>0 && a.p<a.q && w.d.q<=DP[axis] &&
               w.d.p>0 && w.d.p<w.d.q);
        if(idx<5 || idx>=M-5 || idx%1000000==0)
            out<<idx+2<<','<<axis<<','<<a.p<<','<<a.q<<','<<w.f<<','<<w.d.p<<','<<w.d.q<<'\n';
        ++used;
    }
    void visit(const Slot &s,const Direction &q,bool interior,ostream &out){
        int k=0;Dir first=p.point();
        while(le(p,v,s)){
            assert(v>lo+1 && v+err<hi);
            ++k;p.step();v=p.value();
        }
        if(k){
            all+=k;++distinct;reps=max(reps,k);multi+=k>1;
            assert(interior&&used<M&&wantsP());
            push(s.a,{first,4},out);
        }else if(interior && q.f && used<M && !wantsP())push(s.a,q,out);
    }
    void finish()const{
        assert(used==M && distinct==N[axis] && v>hi+1);
        cout<<"axis "<<axis<<", P raw "<<all<<", cuts "<<distinct
            <<", multiple "<<multi<<", max "<<reps<<", Q used "<<used-distinct<<'\n';
    }
};
void read_witness(){
    ifstream bits("certificate/weave.bin",ios::binary|ios::ate);
    assert(bits && bits.tellg()==(M+7)/8);bits.seekg(0);trace.resize((M+7)/8);
    bits.read((char*)trace.data(),trace.size());assert(bits);
    assert((trace.back()>>(M%8))==0 && digit(0)==1 && digit(M-1)==0);
    ifstream input("certificate/near.csv");assert(input);
    int a,b,p,q,x;char c;
    while(input>>a>>c>>b>>c>>p>>c>>q>>c>>x){
        auto k=array<int,4>{a,b,p,q};
        if(signs.count(k))assert(signs[k]==x);
        assert(x==0||x==1);signs[k]=x;
    }
    assert(input.eof());
}
int main(){
    read_witness();
    // Single-axis endpoint, using the k=3 test on the opposite axis.
    const U extreme=cut({207767,900688},178,5100002);
    Walk a(DA,0);
    assert(a.a==295061&&a.b==789526&&a.value()>lo+1);
    const U minimum=a.value();
    const U maximum=lift({115681,311158});
    assert(maximum+err<hi && maximum>extreme+err && minimum+err<extreme);
    Side left(0),right(1);
    vector<Walk> q;vector<U> v;
    for(int f=52;f<=200;f++){q.emplace_back(DP[0],f);v.push_back(q.back().value());}
    ofstream out("tmp/selected.csv");assert(out);
    out<<"rank1,axis,A_p,A_q,B_force,B_p,B_q\n";
    U prev=lo+1,visits=0,scanned=0;
    Dir last;
    while(true){
        vector<Slot> slots;slots.reserve(1<<17);
        for(int i=0;i<(1<<17);++i){
            U x=a.value();assert(x+err<hi||x>hi+1);
            if(x>hi+1)break;
            assert(x>(i?slots.back().x:prev)+err);
            last=a.point();slots.push_back({x,last});a.step();
        }
        if(slots.empty())break;
        const U limit=slots.back().x;
        vector<array<Direction,2>> witness(slots.size());
        // An integer bucket table only locates candidates. Each accepted
        // threshold is strictly bracketed between two successive A values.
        auto bin=[&](U x){return (x-prev)>>20;};
        vector<int> start(bin(limit)+1);
        assert(start.size()<=10000000);
        for(int i=0,j=0;i<(int)start.size();++i){
            while(bin(slots[j].x)<U(i))++j;
            start[i]=j;
        }
        for(size_t f=0;f<q.size();++f){
            auto &stream=q[f];
            while(v[f]<limit){
                U z=v[f];Dir d=stream.point();
                assert(z>=prev);++scanned;
                int s=start[bin(z)];
                while(slots[s].x<z)++s;
                U lower=s?slots[s-1].x:prev;
                if(z>lower+err && z+err<slots[s].x){
                    Direction w{d,stream.force};
                    witness[s][0]=w;
                    if(d.q<=DP[1])witness[s][1]=w;
                }
                stream.step();v[f]=stream.value();
            }
        }
        for(size_t i=0;i<slots.size();++i){
            const auto &s=slots[i];
            bool ok=s.x>minimum+err && s.x+err<extreme;
            left.visit(s,witness[i][0],ok,out);right.visit(s,witness[i][1],ok,out);
            ++visits;
        }
        prev=limit;
    }
    assert(last.p==115681&&last.q==311158&&prev==maximum);
    assert(visits==640675970 && out.good());
    left.finish();right.finish();
    cout<<"A "<<visits<<", Q considered "<<scanned<<", exact sign lookups "<<used_signs<<"\n";
    cout<<"Interior "<<M<<", endpoints 2, total "<<M+2<<"\n";
}
