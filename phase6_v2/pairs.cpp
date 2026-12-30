// Native slide search. The input order is frame, template, tick.
// Output has the NumPy PAIR on-disk layout used throughout phases 2-5.
#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>
using namespace std;
using Clock=chrono::steady_clock;
constexpr int K=1000, seconds=4096, S=200, offsets=2*S+1;
struct Single {int16_t trial,k; int32_t t; double rho,chi,rw;};
#pragma pack(push,1)
struct Pair {int16_t shift,k; int32_t h,l; double rank;};
#pragma pack(pop)
static_assert(sizeof(Single)==32 && sizeof(Pair)==20);
struct Trigger {int t; bool rejected; double rho,rw;};
using Bank=array<vector<Trigger>,K>;
struct Match {int k,h,l; double raw,weighted;};
using Groups=array<vector<Match>,offsets>;
using Mask=array<uint8_t,seconds>;

static Bank read_bank(const string& path) {
    ifstream f(path+".bin",ios::binary|ios::ate), r(path+".reject",ios::binary|ios::ate);
    assert(f && r && r.tellg()>0 && f.tellg()==r.tellg()*32);
    size_t n=r.tellg();
    f.seekg(0);r.seekg(0);
    Bank bank;
    for(auto& b:bank)b.reserve(n/K+256);
    vector<Single> input(16384);
    vector<unsigned char> flags(input.size());
    for(size_t i=0;i<n;i+=input.size()){
        size_t m=min(n-i,input.size());
        f.read((char*)input.data(),m*32);
        r.read((char*)flags.data(),m);
        assert(f && r);
        for(size_t j=0;j<m;j++){
            auto a=input[j];
            assert(a.trial==-1 && a.k>=0 && a.k<K && (unsigned)a.t<seconds*1024 &&
                   flags[j]<=1 && a.rho>=4 && isfinite(a.rho) && isfinite(a.rw));
            auto& list=bank[a.k];
            assert(list.empty() || a.t>list.back().t);
            list.push_back({a.t,bool(flags[j]),a.rho,a.rw});
        }
    }
    return bank;
}
// Compensated two-component norm. Inputs are bounded, finite SNR values.
inline double norm2(double a,double b) {
    if(a<b)swap(a,b);
    const double aa=a*a,bb=b*b,s=aa+bb,z=sqrt(s);
    const double e=((aa-s)+bb)+(fma(a,a,-aa)+fma(b,b,-bb))+fma(-z,z,s);
    return z+e/(2*z);
}
// A ±12-tick window intersects at most two cyclic 32-tick bins.
// Left cursors only advance, since each list is chronological.
static void match(int k,const vector<Trigger>& h,const vector<Trigger>& l,
                  const Mask& live,const Mask& blind,Groups& result) {
    vector<Trigger> bins[32];
    size_t first[32]={};
    for(auto& x:l)bins[(x.t>>5)&31].push_back(x);
    for(auto x:h){
        int lo=(x.t-12)>>5, hi=(x.t+12)>>5;
        for(int i=lo;i<=hi;i++){
            auto& list=bins[i&31];
            auto& start=first[i&31];
            while(start<list.size() && list[start].t<x.t-S*1024-12)++start;
            for(size_t j=start;j<list.size();j++){
                auto y=list[j];
                int diff=x.t-y.t;
                if(diff < -S*1024-12)break;
                int s=((diff+S*1024+512)>>10)-S;
                if(abs(diff-s*1024)>12)continue;
                int u=x.t>>10,v=y.t>>10;
                const auto& m=s?blind:live;
                if((unsigned)(u-s)>=seconds || (unsigned)(v+s)>=seconds ||
                   !(m[u] && m[v] && m[u-s] && m[v+s]))continue;
                double raw=norm2(x.rho,y.rho);
                double w=x.rejected||y.rejected ? 0. :
                        x.rho==x.rw && y.rho==y.rw ? raw : norm2(x.rw,y.rw);
                result[s+S].push_back({k,x.t,y.t,raw,w});
            }
        }
    }
}
static vector<Pair> cluster(const vector<Groups>& parts,int i,bool veto){
    vector<Pair> pairs,kept;
    size_t n=0;for(auto& p:parts)n+=p[i].size();
    pairs.reserve(n);
    for(auto& p:parts)for(auto& m:p[i]){
        double score=veto?m.weighted:m.raw;
        if(score>0.)pairs.push_back({int16_t(i-S),int16_t(m.k),m.h,m.l,score});
    }
    sort(pairs.begin(),pairs.end(),[](const Pair& a,const Pair& b){
        if(a.rank!=b.rank)return a.rank>b.rank;
        if(a.k!=b.k)return a.k<b.k;
        return a.h!=b.h?a.h<b.h:a.l<b.l;
    });
    // At most one accepted H time in each 256-tick cell.
    array<int,seconds*4+2> cell;
    cell.fill(-1024);
    for(const auto& p:pairs){
        int t=p.h, c=1+(t>>8);
        if(cell[c]>=0 || abs(t-cell[c-1])<=256 || abs(t-cell[c+1])<=256)continue;
        cell[c]=t;
        kept.push_back(p);
    }
    return kept;
}
static string number(double v){
    char buf[64];
    auto w=to_chars(buf,buf+sizeof buf,v,chars_format::general);
    assert(w.ec==errc());
    return string(buf,w.ptr);
}
using Lists=array<vector<Pair>,offsets>;
static void save(const string& stem,const Lists& rows,int exposure) {
    ofstream bin(stem+".bin",ios::binary),csv(stem+".csv");
    vector<double> background;
    for(int i=0;i<offsets;++i){
        auto& v=rows[i];
        bin.write((const char*)v.data(),v.size()*sizeof(Pair));
        if(i!=S)for(const auto& p:v)background.push_back(double(p.rank));
    }
    sort(background.begin(),background.end());
    csv<<"k,h,l,rank,tail,far_day\n";
    for(const auto& p:rows[S]){
        double rank=p.rank;
        auto tail=background.end()-lower_bound(background.begin(),background.end(),rank);
        double far=(tail+1)*86400.0/exposure;
        csv<<p.k<<','<<p.h<<','<<p.l<<','<<number(rank)<<','<<tail<<','<<number(far)<<'\n';
    }
    bin.close();csv.close();assert(bin && csv);
}
int main(int argc,char** argv){
    assert(argc==4);
    string in=string(argv[1])+"/",out=string(argv[2])+"/";
    int threads=stoi(argv[3]);
    assert(threads==1 || threads==2);
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    auto t0=Clock::now();
    Mask live{},blind{};
    ifstream mask(out+"mask.bin",ios::binary);
    mask.read((char*)live.data(),seconds);
    mask.read((char*)blind.data(),seconds);
    assert(mask);
    auto h=read_bank(in+"H1"), l=read_bank(in+"L1");
    auto t1=Clock::now();
    vector<Groups> parts(threads);
    #pragma omp parallel for schedule(static)
    for(int k=0;k<K;k++)match(k,h[k],l[k],live,blind,parts[omp_get_thread_num()]);
    auto t2=Clock::now();
    Lists raw,veto;
    int exposure[offsets]={};
    #pragma omp parallel for schedule(dynamic,4)
    for(int i=0;i<offsets;i++){
        auto& m=i==S?live:blind;
        int shift=abs(i-S);
        for(int j=shift;j<seconds;j++)exposure[i]+=m[j]&m[j-shift];
        raw[i]=cluster(parts,i,false);
        veto[i]=cluster(parts,i,true);
    }
    auto t3=Clock::now();
    int total=0;
    size_t candidates=0;
    ofstream csv(out+"slides.csv");
    csv<<"shift_s,seconds,raw,veto\n";
    for(int i=0;i<offsets;i++){
        if(i!=S)total+=exposure[i];
        for(auto& p:parts)candidates+=p[i].size();
        csv<<i-S<<','<<exposure[i]<<','<<raw[i].size()<<','<<veto[i].size()<<'\n';
    }
    csv.close();
    assert(csv && total==1342120);
    save(out+"raw",raw,total);
    save(out+"veto",veto,total);
    auto t4=Clock::now();
    auto sec=[](auto a,auto b){return chrono::duration<double>(b-a).count();};
    cout<<"{\"threads\":"<<threads<<",\"load_s\":"<<sec(t0,t1)<<",\"join_s\":"<<sec(t1,t2)
        <<",\"cluster_s\":"<<sec(t2,t3)<<",\"far_write_s\":"<<sec(t3,t4)
        <<",\"total_s\":"<<sec(t0,t4)<<",\"candidates\":"<<candidates
        <<",\"slide_s\":"<<total<<",\"live_s\":"<<exposure[S]<<"}\n";
}
