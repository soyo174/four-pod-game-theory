// Strict A/P comparisons, conservative Q candidates. See the verification note.
#define EVENTS_LIBRARY
#include "events.cpp"
#include <iomanip>
using ld=long double;
constexpr ld lo=10.98960L,hi=10.99040L;
static const ld c18=sqrtl(10+2*sqrtl(5.L))/4,s18=(sqrtl(5.L)-1)/4;
static ofstream nearfile;
static i64 nearcount=0;
using quad=__float128;
quad root(quad x){
    quad r=sqrtl(ld(x));return (r+x/r)/2;
}
bool refine(int a,int b,int p,int q){
    const quad C=root(10+2*root(5))/4,S=(root(5)-1)/4;
    const quad X=11*(C*b+S*a)/root(quad(a)*a+quad(b)*b);
    const quad Y=quad(1099998)/100000-4*p/root(quad(p)*p+quad(q)*q);
    return X>=Y;
}
struct Stream{
    int f; Farey fr;
    ld value;
    Stream(int f,int bound):f(f),fr(inv(f,lo-1.e-9L),bound) {
        calc();assert(value<lo-1.e-10L);
        // Check that the first bracket is on the increasing-value side.
        ld a=fr.p,b=fr.q,h=sqrtl(a*a+b*b);
        ld prev=f ? 10.99998L-4*a/h : 11*(c18*b+s18*a)/h;
        assert(prev<lo && fr.a>0);
        while(value<lo){assert(lo-value>1.e-16L);step();}
        assert(value-lo>1.e-16L);
    }
    void calc(){
        ld a=fr.a,b=fr.b,h=sqrtl(a*a+b*b);
        value=f ? 10.99998L-4*a/h : 11*(c18*b+s18*a)/h;
    }
    void step(){fr.prev();calc();}
    bool inside()const{assert(fabsl(value-hi)>1.e-16L);return value<hi;}
    bool le(const Stream& A)const{
        assert(f==4 && A.f==0);
        bool good=value<=A.value;
        if(fabsl(value-A.value)<1.e-16L){
            good=refine(A.fr.a,A.fr.b,fr.a,fr.b);
            nearfile<<A.fr.a<<','<<A.fr.b<<','<<fr.a<<','<<fr.b<<','<<good<<'\n';
            ++nearcount;
        }
        return good;
    }
};
struct Axis{
    Stream P;
    int amount=0,all=0,dups=0,multi=0,maximum=0;
    int run=0,maxrun=0;
    int qcount=0;
    vector<unsigned short> gaps;
    Axis(int n):P(4,n){gaps.reserve(67000000);}
    void consume(const Stream& A,bool hasQ){
        int k=0;
        while(P.inside() && P.le(A)){++k;P.step();}
        if(k){
            all+=k;dups+=k-1;multi+=k>1;maximum=max(maximum,k);
            gaps.push_back(min(amount,65535));
            run=amount?0:run+1;maxrun=max(run,maxrun);amount=0;
        } else if(hasQ){++amount;++qcount;}
    }
    void write(int t,ostream &out){
        assert(!P.inside());
        gaps.push_back(min(amount,65535));
        auto file=string("tmp/g")+char('0'+t)+".bin";
        ofstream data(file,ios::binary);
        data.write(reinterpret_cast<char*>(gaps.data()),gaps.size()*2);
        assert(data.good());
        out<<t<<','<<all<<','<<multi<<','<<maximum<<','<<dups<<','<<gaps.size()-1<<','<<qcount<<','<<maxrun<<','<<*max_element(gaps.begin(),gaps.end())<<','<<gaps.front()<<','<<gaps.back()<<'\n';
    }
};
int main(){
    static_assert(numeric_limits<double>::is_iec559 && numeric_limits<ld>::digits>=64);
    nearfile.open("tmp/near.csv");
    Stream A(0,D); Axis x(B0),y(B1);
    ofstream sums("tmp/cuts.csv");
    sums<<"axis,p,multiple,largest,duplicates,distinct,q,zero_run,maxgap,start,end\n";
    i64 count=0;
    ld prev=lo;
    vector<ld> slots;
    vector<int> index;
    vector<unsigned char> flags;
    for(int block=0;block<blocks;block++){
        ld end=lo+ldexpl(ld(block+1),-20);
        Stream B=A;
        slots.clear();slots.push_back(prev);
        while(B.inside() && B.value<end){
            assert(B.value>slots.back()+1.e-14L);
            slots.push_back(B.value);B.step();
        }
        if(slots.size()==1)continue;
        flags.assign(slots.size(),0);
        auto bin=[&](ld v){return int((v-prev)*(1LL<<39));};
        index.assign(bin(slots.back())+1,1);
        for(int t=1;t<(int)slots.size();++t)index[bin(slots[t])]=t;
        for(int t=int(index.size())-2;t>=0;--t)if(index[t]==1)index[t]=index[t+1];
        for(int f=52;f<=200;++f){
            ld last=inv(f,prev-2e-12L);
            for(Farey it(inv(f,slots.back()+2e-12L),B0);it.p<=last*it.q;it.next()){
                ld p=it.p,q=it.q;
                ld z=27.00002L-f*p/sqrtl(p*p+q*q);
                if(z<=prev || z>=slots.back())continue;
                int s=index[bin(z)];
                while(s>1 && slots[s-1]>=z)--s;
                while(slots[s]<z)++s;
                if(z>slots[s-1]+1.e-16L && z<slots[s]-1.e-16L)
                    flags[s]|=it.q<=B1?3:1;
            }
        }
        for(int s=1;s<(int)slots.size();++s){
            assert(A.value==slots[s]);++count;
            x.consume(A,flags[s]&1);
            y.consume(A,flags[s]&2);
            A.step();
        }
        prev=slots.back();
    }
    assert(!A.inside());
    x.write(0,sums);y.write(1,sums);
    cerr<<"A count "<<count<<" near comparisons "<<nearcount<<"\n";
    assert(nearfile.good() && sums.good());
    return 0;
}
