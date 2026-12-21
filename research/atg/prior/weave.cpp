// Monotone path using all P events. 0 = pick P0,Q1 and 1 = pick Q0,P1.
// If a narrow strip fails, retry a wider strip, then remove the waypoint.
#include <cstdio>
#include <cassert>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <algorithm>
#include <iostream>
#include <string>
#include <cstdint>
using namespace std;
using ll=long long;
using U=unsigned char;
using G=vector<short>;
G g,h;
int n,m;
G readgap(int axis){
    ifstream f(string("tmp/g")+char('0'+axis)+".bin",ios::binary|ios::ate);
    assert(f);
    ll sz=f.tellg();assert(sz>0&&sz%2==0);
    vector<unsigned short> v(sz/2);f.seekg(0);f.read((char*)v.data(),sz);assert(f);
    G x(v.size());
    for(size_t i=0;i<x.size();i++){assert(v[i]<32767);x[i]=v[i];}
    return x;
}
struct Pt{int i,j;};
vector<U> moves;
ll work=0;
int tries[20]={},fails[20]={};
bool path(Pt a,Pt b,int bits){
    int p=b.i-a.i,q=b.j-a.j,T=p+q;
    assert(p>=1&&q>=1);
    // l = available vertical moves, r = available horizontal moves.
    const int w=1<<bits,W=w+2,mid=w/2;
    assert(ll(W)*(T+1)<1500000000);
    vector<U> from(size_t(W)*(T+1),0);
    G l(W,0),r(W,0),nl(W,0),nr(W,0);
    vector<int> base(T+1);
    l[mid]=g[a.i]; // this piece must start vertically, thus reset the previous H run
    base[0]=-mid;
    for(int t=1;t<=T;t++){
        int left=base[t]=int(ll(t)*p/T)-mid;
        int shift=left-base[t-1];
        assert(shift==0 || shift==1);
        int first=max(1,max(0,t-q)-left),last=min(w,min(t,p)-left);
        U *here=from.data()+size_t(t)*W;
        fill(nl.begin(),nl.end(),0);fill(nr.begin(),nr.end(),0);
        int live=0;
        for(int s=first;s<=last;s++){
            int k=s+shift,x=a.i+left+s,y=a.j+t-left-s;
            int u=l[k],v=r[k-1]; // incoming V from above or H from left
            nl[s]=v?g[x]:max(u-1,0);
            nr[s]=u?h[y]:max(v-1,0);
            here[s]=(v>0)+2*(u>0);
            live|=here[s];
        }
        work+=last-first+1;
        if(!live)return false;
        swap(l,nl);swap(r,nr);
    }
    if(!(from[size_t(T)*W+mid]&1))return false; // finish H so the next piece can start V
    size_t start=moves.size();moves.resize(start+T);
    int x=p,d=0;
    for(int t=T;t>0;t--){
        int s=x-base[t];assert(s>=1&&s<=w);
        int z=from[size_t(t)*W+s];
        assert(z&(1<<d));moves[start+t-1]=d;x-=d==0;
        // Prefer a turn, as it leaves the entire capacity at this point.
        if(t>1){
            int prev=from[size_t(t-1)*W+x-base[t-1]];
            if(prev&(1<<(1-d)))d=1-d;
        }
    }
    assert(x==0 && d==1);return true;
}
int anchor(const G &x,int center,int radius){
    auto solid=[&](int z){
        if(x[z]<6 || x[z]>60)return false;
        for(int side:{-1,1}){
            int score=0;
            for(int k=1;k<=96;++k){
                score+=min<int>(x[z+side*k],4);
                if(k==12&&score<21)return false;
            }
            if(score<196)return false;
        }
        return true;
    };
    for(int d=0;d<radius;d++){
        if(solid(center+d))return center+d;
        if(solid(center-d))return center-d;
    }
    return -1;
}
bool solve(Pt a,Pt b,int level=0){
    size_t before=moves.size();
    int T=b.i+b.j-a.i-a.j;
    if(T>3800){
        int radius=min({3000,(b.i-a.i)/8,(b.j-a.j)/8});
        Pt c{anchor(g,(a.i+b.i)/2,radius),anchor(h,(a.j+b.j)/2,radius)};
        if(c.i>=0&&c.j>=0 && solve(a,c,level+1) && solve(c,b,level+1))return true;
        moves.resize(before);
    }
    for(int k=T<=3800?4:7;k<=(T<3800?8:T<7600?10:12) && (ll(1<<k)+2)*(T+1)<350000000;k++){
        ++tries[k];if(path(a,b,k))return true;
        ++fails[k];
        if((1<<k)>2*T+2)break;
    }
    if(level==0)cerr<<"cannot join overall endpoints\n";
    return false;
}
int main(){
    g=readgap(0);h=readgap(1);reverse(h.begin(),h.end());
    n=g.size()-1;m=h.size()-1;
    moves.reserve(n+m);
    bool ok=solve({0,0},{n,m});
    for(int k=0;k<20;k++)if(tries[k])cerr<<"width "<<(1<<k)<<" attempts "<<tries[k]<<" failures "<<fails[k]<<'\n';
    cerr<<"searched "<<work<<" cells\n";
    if(!ok)return 1;
    assert(int(moves.size())==n+m);
    int i=0,j=0,L=0,R=0,longest=0;ll a=0,b=0;
    ofstream log("tmp/weave.csv");
    log<<"steps,P0,P1,used_Q0,used_Q1,max_run,hash1,hash2\n";
    vector<U> bytes((n+m+7)/8,0);
    for(int t=0;t<n+m;t++){
        int c=moves[t];assert(c<=1);
        if(c==0){++R;assert(R<=h[j]);L=0;++i;}
        else {++L;assert(L<=g[i]);R=0;++j;}
        longest=max(longest,L+R);
        assert(i<=n&&j<=m);bytes[t/8]|=c<<(t%8);
        a=(a*65537+1+c)%1000000007;b=(b*8191+1+c)%1000000009;
        if((t+1)%262144==0|| t+1==n+m)log<<t+1<<','<<i<<','<<j<<','<<L<<','<<R<<','<<longest<<','<<a<<','<<b<<'\n';
    }
    ofstream proof("tmp/weave.bin",ios::binary);
    proof.write((char*)bytes.data(),bytes.size());assert(proof&&log);
    cerr<<"success "<<i<<" + "<<j<<" = "<<i+j<<" checks "<<a<<' '<<b<<" longest "<<longest<<"\n";
}
