// Reuse the sealed dense FP64 kernels unchanged. C++17, RDNA wave32.
#include "peaks.hip"
#include <algorithm>
#include <cstring>
#include <cassert>
#include <vector>
namespace hybrid {
constexpr int K=1000, cap=64, db=8;
constexpr float cut=3.99f, guard=.021f;
struct F32{float x,y;};
struct Job{int k,t;};
struct Span{int start,n;};
struct Refined{C z; double rho,chi,rw;};
struct Info{
    Status status;
    int jobs,dense,admitted,active;
    int lost,local_lost,near_lost,above,locals,errors32,errors64,nonfinite;
    unsigned long long worst32,worst64;
};
static_assert(sizeof(Info)==80);
__global__ void cast_bank(const C* h,F32* h32){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<K*STRIDE)h32[i]={float(h[i].x),float(h[i].y)};
}
__global__ void product32(const F32* __restrict__ h,const C* __restrict__ x,F32* __restrict__ q){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    F32 w{0,0};
    if(i>=LO && i<LO+M){
        F32 u=h[blockIdx.y*STRIDE+i-LO];
        C b=x[i-LO];
        float r=float(b.x),s=float(b.y);
        w={u.x*r+u.y*s,u.x*s-u.y*r};
    }
    q[blockIdx.y*N+i]=w;
}
__device__ inline float power(F32 v){return v.x*v.x+v.y*v.y;}
// Optional fused dominance test. Only skip a definitely weaker point when
// neither neighbor could be tied. A retained but dominated point can still
// be needed to resolve a near tie with its other neighbor.
__device__ inline int classify(const F32* row,int t,bool prune){
    float a=power(row[t]);
    if(a<cut*cut)return 0;
    if(!prune || t==0 || t==N-1)return 1;
    float v=sqrtf(a),left=sqrtf(power(row[t-1])),right=sqrtf(power(row[t+1]));
    if(v+guard>=fmaxf(left,right))return 1;
    return (fabsf(v-left)<=guard || fabsf(v-right)<=guard)?2:0;
}
__global__ void screen(const F32* z,int first,int* cnt,int* ticks,Info* st,bool prune){
    int j=blockIdx.y,t=blockIdx.x*blockDim.x+threadIdx.x;
    const F32* row=z+j*N;
    if(!isfinite(row[t].x)||!isfinite(row[t].y)){atomicAdd(&st->status.bad,1);return;}
    int keep=classify(row,t,prune);
    if(keep){
        int k=first+j,at=atomicAdd(cnt+k,1);
        if(at<cap)ticks[k*cap+at]=t|((keep-1)<<16);
    }
}
// Reconstruction by rank removes any dependency on atomic ordering. A gap
// of 103 ticks separates components of the distance competition exactly.
__global__ void schedule(const int* cnt,const int* ticks,Job* jobs,Span* spans,
                         int* overflow,Info* st,int limit){
    int k=blockIdx.x,i=threadIdx.x,n=cnt[k];
    if(!i){
        atomicAdd(&st->admitted,n);
        if(n>0)atomicAdd(&st->active,1);
    }
    if(n>limit){
        if(!i){overflow[atomicAdd(&st->dense,1)]=k;spans[k]={0,-1};}
        return;
    }
    if(!n){if(!i)spans[k]={0,0};return;}
    __shared__ int sorted[cap];
    __shared__ int lo,hi,base;
    if(i<n){
        int t=ticks[k*cap+i],pos=0;
        for(int r=0;r<n;r++)pos+=(ticks[k*cap+r]&65535)<(t&65535);
        sorted[pos]=t;
    }
    __syncthreads();
    if(!i){
        int a=0,b=n;
        while(a<n && (sorted[a]&65535)<begin_tick)++a;
        while(b>a && (sorted[b-1]&65535)>=end_tick)--b;
        if(a<b){
            while(a && (sorted[a]&65535)-(sorted[a-1]&65535)<distance_ticks)--a;
            while(b<n && (sorted[b]&65535)-(sorted[b-1]&65535)<distance_ticks)++b;
        }
        lo=a;hi=b;base=atomicAdd(&st->jobs,b-a);
        spans[k]={base,b-a};
    }
    __syncthreads();
    if(i>=lo && i<hi)jobs[base+i-lo]={k,sorted[i]};
}
__device__ inline C sum_wave(C v){
    for(int s=16;s;s/=2){
        v.x+=__shfl_down(v.x,s,32);v.y+=__shfl_down(v.y,s,32);
    }
    return v;
}
__device__ inline C term(C a,C b,C root){
    double qr=a.x*b.x+a.y*b.y,qi=a.x*b.y-a.y*b.x;
    return {qr*root.x-qi*root.y,qr*root.y+qi*root.x};
}
// No FP32 value enters a final statistic. Each admitted time receives an
// inverse Fourier sum from the resident *original* FP64 spectra and phasors.
// With fusion, retain the eight partial sums in LDS and reuse them for chi².
template<bool Fuse>
__global__ void exact(const Job* jobs,const C* h,const C* x,const C* roots,
                      const int* cuts,const double* weight,Refined* dst,Info* st){
    int tid=threadIdx.x,lane=tid%32,g=tid/32;
    __shared__ C part[8];
    __shared__ C total;
    __shared__ double resid[8];
    for(int idx=blockIdx.x;idx<st->jobs;idx+=gridDim.x){
        Job p=jobs[idx];
        int t=p.t&65535,band=8*p.k+g;
        const C* wave=h+p.k*STRIDE;
        int lo=Fuse?cuts[band]:0,hi=Fuse && g<7?cuts[band+1]:int(M);
        C v{0.,0.};
        for(int i=lo+(Fuse?lane:tid);i<hi;i+=Fuse?32:256){
            C u=term(wave[i],x[i],roots[((i+int(LO))*t)&(N-1)]);
            v.x+=u.x;v.y+=u.y;
        }
        v=sum_wave(v);
        if(!lane)part[g]=v;
        __syncthreads();
        if(g==0){
            C s=sum_wave(lane<8?part[lane]:C{0.,0.});
            if(!tid)total=s;
        }
        __syncthreads();
        if(Fuse && !lane){
            double w=weight[band];
            double r=part[g].x-w*total.x,i=part[g].y-w*total.y;
            resid[g]=(r*r+i*i)/w;
        }
        __syncthreads();
        if(!tid){
            double rho=magnitude(total),c=0.,rw=rho;
            if(Fuse){
                c=((resid[0]+resid[1])+(resid[2]+resid[3])+
                   ((resid[4]+resid[5])+(resid[6]+resid[7])))/14.;
                rw=c>1.?rho*pow((1.+c*c*c)*.5,-1./6.):rho;
            }
            if(!isfinite(rho)||!isfinite(c)||!isfinite(rw))atomicAdd(&st->status.bad,1);
            dst[idx]={total,rho,c,rw};
        }
        __syncthreads();
    }
}
// One wave per sparse row. A missing adjacent point is either below the
// guarded cut or provably dominated. Resolve all ambiguous neighbors in FP64.
__global__ void choose(const Job* jobs,const Span* spans,const Refined* data,
                       int* kept,Peak* seeds,int* ids,Info* info){
    int k=blockIdx.x,lane=threadIdx.x;
    Span r=spans[k];
    if(r.n<=0){if(!lane)kept[k]=0;return;}
    __shared__ int tick[cap],win[cap],index[cap];
    __shared__ double score[cap];
    for(int i=lane;i<r.n;i+=32){
        tick[i]=jobs[r.start+i].t&65535;
        score[i]=data[r.start+i].rho;
    }
    __syncthreads();
    double val[2]={0.,0.};
    int at[2]={-1,-1};
    for(int i=lane;i<r.n;i+=32){
        double rho=score[i];int t=tick[i];
        if(rho<4. || !t || t==N-1 || jobs[r.start+i].t>65535)continue;
        if(i && tick[i-1]==t-1 && score[i-1]>=rho)continue;
        int a=i+1;
        while(a<r.n && tick[a]==tick[a-1]+1 && score[a]==rho)++a;
        if(a<r.n && tick[a]==tick[a-1]+1 && score[a]>rho)continue;
        if(tick[a-1]==N-1)continue;
        if(a>i+1)atomicAdd(&info->status.plateaus,1);
        at[i/32]=(i+a-1)/2;val[i/32]=rho;
    }
    int n=0;
    for(;;){
        int idx=val[1]>=val[0]?1:0;
        double best=val[idx];int q=at[idx];
        for(int j=16;j;j/=2){
            double v=__shfl_xor(best,j,32);
            int b=__shfl_xor(q,j,32);
            if(v>best || (v==best && b>q)){best=v;q=b;}
        }
        if(best==0.)break;
        int t=tick[q];
        if(t>=begin_tick && t<end_tick){
            if(!lane){win[n]=t;index[n]=r.start+q;}
            ++n;
        }
        for(int j=0;j<2;++j)if(val[j]>0. && abs(tick[at[j]]-t)<distance_ticks){
            if(at[j]!=q && val[j]==best)atomicAdd(&info->status.ties,1);
            val[j]=0.;
        }
    }
    if(!lane)kept[k]=n;
    __syncthreads();
    for(int j=lane;j<n;j+=32){
        int p=0;for(int i=0;i<n;i++)p+=win[i]<win[j];
        Refined a=data[index[j]];
        seeds[k*capacity+p]={k,win[j],a.z,a.rho};
        ids[k*capacity+p]=index[j];
    }
}
__global__ void emit(const int* kept,const Peak* seeds,const int* ids,const Refined* values,
                     int base,Hit* out,unsigned char* flags,Info* st){
    if(st->dense)return;
    __shared__ int sums[1024];
    int k=threadIdx.x,n=k<K?kept[k]:0;
    sums[k]=n;__syncthreads();
    for(int d=1;d<1024;d*=2){
        int y=k>=d?sums[k-d]:0;
        __syncthreads();sums[k]+=y;__syncthreads();
    }
    if(k==K-1)st->status.n=sums[k];
    for(int j=0;j<n;j++){
        int i=k*capacity+j,p=sums[k]-n+j;
        Refined v=values[ids[i]];
        out[p]={-1,int16_t(k),base+seeds[i].tick,v.rho,v.chi,v.rw};
        flags[p]=v.chi>3.;
    }
}

// Diagnostics only. Compare every lag before masking or suppression. The
// reference is the unchanged Phase 5 rocFFT FP64 transform (batch of 8).
__device__ inline void max_error(unsigned long long* p,double x){
    for(int delta=16;delta;delta>>=1)x=fmax(x,__shfl_down(x,delta,32));
    if((threadIdx.x&31)==0)atomicMax(p,(unsigned long long)__double_as_longlong(x));
}
__global__ void audit_grid(const F32* z,const C* ref,Info* st,bool prune){
    int j=blockIdx.y,t=blockIdx.x*blockDim.x+threadIdx.x;
    const F32* row=z+j*N;
    const C* y=ref+j*N;
    double r=magnitude(y[t]),err=hypot(double(row[t].x)-y[t].x,double(row[t].y)-y[t].y);
    if(!isfinite(err)||!isfinite(r))atomicAdd(&st->nonfinite,1);
    max_error(&st->worst32,err);
    if(err>5.e-5+1.e-5*r)atomicAdd(&st->errors32,1);
    if(r>=4.){
        atomicAdd(&st->above,1);
        if(power(row[t])<16.f)atomicAdd(&st->near_lost,1);
        if(power(row[t])<cut*cut)atomicAdd(&st->lost,1);
        if(t>0 && t<N-1 && r>magnitude(y[t-1]) && r>=magnitude(y[t+1])){
            atomicAdd(&st->locals,1);
            if(classify(row,t,prune)!=1)atomicAdd(&st->local_lost,1);
        }
    }
}
__global__ void audit_jobs(const Job* jobs,const Refined* values,const C* ref,Info* st){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    double err=0.;
    if(i<st->jobs){
        Job p=jobs[i];C v=values[i].z,u=ref[p.k*N+(p.t&65535)];
        err=hypot(u.x-v.x,u.y-v.y);
        if(!isfinite(err)||err>2.e-10+2.e-11*magnitude(u))atomicAdd(&st->errors64,1);
    }
    max_error(&st->worst64,err);
}
// Validate the FP64 replacement at *every* lag of every dense row.
__global__ void audit_dense(const C* z,const C* ref,const int* index,Info* st){
    int j=blockIdx.y,t=blockIdx.x*blockDim.x+threadIdx.x;
    C u=ref[index[j]*N+t],v=z[j*N+t];
    double err=hypot(u.x-v.x,u.y-v.y);
    if(!isfinite(err)||err>2.e-10+2.e-11*magnitude(u))atomicAdd(&st->errors64,1);
    max_error(&st->worst64,err);
}
__global__ void dense_product(const C* h,const C* x,const int* index,C* q,int rows){
    int i=blockIdx.x*blockDim.x+threadIdx.x,j=blockIdx.y;
    C v{0.,0.};
    if(j<rows && i>=LO && i<LO+M){
        C a=h[index[j]*STRIDE+i-LO],b=x[i-LO];
        v={a.x*b.x+a.y*b.y,a.x*b.y-a.y*b.x};
    }
    q[j*N+i]=v;
}
__global__ void scatter(const int* index,const int* count,const Peak* dense,int* kept,Peak* seeds){
    int j=blockIdx.x,k=index[j];
    if(!threadIdx.x)kept[k]=count[j];
    for(int i=threadIdx.x;i<count[j];i+=blockDim.x){
        Peak p=dense[j*capacity+i];p.k=k;seeds[k*capacity+i]=p;
    }
}
struct Pool {
    std::vector<void*> dev,host;
    size_t bytes=0,pinned_bytes=0;
    template<class U> void alloc(U*& p,size_t n,const U* from=nullptr){
        H(hipMalloc(&p,n*sizeof(U)));dev.push_back(p);bytes+=n*sizeof(U);
        if(from)H(hipMemcpy(p,from,n*sizeof(U),hipMemcpyHostToDevice));
    }
    template<class U> void pin(U*& p,size_t n){
        H(hipHostMalloc(&p,n*sizeof(U)));host.push_back(p);pinned_bytes+=n*sizeof(U);
    }
    ~Pool(){for(void* p:dev)H(hipFree(p));for(void* p:host)H(hipHostFree(p));}
};
struct Transform {
    rocfft_plan plan;
    rocfft_execution_info info;
    void init(Pool& pool,hipStream_t stream,rocfft_precision prec,int b){
        F(rocfft_plan_create(&plan,rocfft_placement_notinplace,rocfft_transform_type_complex_inverse,
               prec,1,&N,b,nullptr));
        F(rocfft_execution_info_create(&info));
        F(rocfft_execution_info_set_stream(info,(void*)stream));
        size_t n;F(rocfft_plan_get_work_buffer_size(plan,&n));
        if(n){
            unsigned char* work;pool.alloc(work,n);
            F(rocfft_execution_info_set_work_buffer(info,work,n));
        }
    }
    void run(void* in,void* out){F(rocfft_execute(plan,&in,&out,info));}
    void close(){F(rocfft_execution_info_destroy(info));F(rocfft_plan_destroy(plan));}
};
struct Slot {
    hipStream_t s;
    Transform fft32,fft64;
    C *input,*x,*qd,*zd,*ref=nullptr;
    F32 *q,*z,*saved=nullptr;
    int *cnt,*ticks,*overflow,*kept,*ids,*countsD,*keptD;
    Job* jobs;Span* spans;Refined* values;
    Candidate* candidates;
    Peak *seeds,*seedsD,*packed;
    Info *st,*report;
    Hit *out,*hits;
    unsigned char *flags,*reject;
    int base;bool blind,busy=false;
    void init(Pool& p,int b,bool audit){
        H(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
        fft32.init(p,s,rocfft_precision_single,b);fft64.init(p,s,rocfft_precision_double,db);
        p.pin(input,M);p.pin(report,1);p.pin(hits,K*capacity);p.pin(reject,K*capacity);
        p.alloc(x,M);p.alloc(q,b*N);p.alloc(z,b*N);p.alloc(qd,db*N);p.alloc(zd,db*N);
        p.alloc(cnt,K);p.alloc(ticks,K*cap);p.alloc(overflow,K);p.alloc(kept,K);p.alloc(ids,K*capacity);
        p.alloc(jobs,K*cap);p.alloc(spans,K);p.alloc(values,K*cap);p.alloc(st,1);
        p.alloc(countsD,K);p.alloc(keptD,K);p.alloc(candidates,db*max_local);
        p.alloc(seeds,K*capacity);p.alloc(seedsD,K*capacity);p.alloc(packed,K*capacity);
        p.alloc(out,K*capacity);p.alloc(flags,K*capacity);
        if(audit){p.alloc(ref,K*N);p.alloc(saved,K*N);}
    }
    void checkpoint(){H(hipMemcpyAsync(report,st,sizeof(Info),hipMemcpyDeviceToHost,s));}
    void wait(){H(hipStreamSynchronize(s));}
    void close(){wait();fft32.close();fft64.close();H(hipStreamDestroy(s));}
};
struct Search {
    Pool mem;
    C *h,*roots;
    F32 *h32;
    int* cuts;
    double* weights;
    int b,streams,limit;
    bool prune,fuse,audit;
    Slot slots[2];
    Search(const C* wave,const C* r,const int* c,const double* w,int batch,int mode,int count,int check,int threshold):
       b(batch),streams(count),limit(threshold),prune(mode&1),fuse(mode&2),audit(check){
        assert(b>0 && b%db==0 && K%b==0 && streams>=1 && streams<=2 && limit>=1 && limit<=cap);
        H(hipSetDevice(0));F(rocfft_setup());
        mem.alloc(h,K*STRIDE,wave);mem.alloc(h32,K*STRIDE);mem.alloc(roots,N,r);
        mem.alloc(cuts,K*8,c);mem.alloc(weights,K*8,w);
        cast_bank<<<(K*STRIDE+255)/256,256>>>(h,h32);
        H(hipGetLastError());H(hipDeviceSynchronize());
        for(int j=0;j<streams;j++)slots[j].init(mem,b,audit);
    }
    ~Search(){for(int j=0;j<streams;j++)slots[j].close();F(rocfft_cleanup());}
    void submit(Slot& u,const C* data,int base,bool blind,bool snapshot){
        assert(!u.busy && (!snapshot || audit));
        u.busy=true;u.base=base;u.blind=blind;
        auto s=u.s;
        std::memcpy(u.input,data,M*sizeof(C));
        H(hipMemcpyAsync(u.x,u.input,M*sizeof(C),hipMemcpyHostToDevice,s));
        H(hipMemsetAsync(u.st,0,sizeof(Info),s));
        if(blind)H(hipMemsetAsync(u.cnt,0,K*sizeof(int),s));
        for(int i=0;i<K;i+=b){
            dim3 grid(N/256,b);
            product32<<<grid,256,0,s>>>(h32+i*STRIDE,u.x,u.q);
            u.fft32.run(u.q,u.z);
            if(blind)screen<<<grid,256,0,s>>>(u.z,i,u.cnt,u.ticks,u.st,prune);
            if(audit){
                for(int j=i;j<i+b;j+=db){
                    multiply<<<dim3(N/256,db),256,0,s>>>(h+j*STRIDE,u.x,u.qd);
                    u.fft64.run(u.qd,u.ref+j*N);
                }
                audit_grid<<<grid,256,0,s>>>(u.z,u.ref+i*N,u.st,prune);
                if(snapshot)H(hipMemcpyAsync(u.saved+i*N,u.z,b*N*sizeof(F32),hipMemcpyDeviceToDevice,s));
            }
        }
        if(blind){
            schedule<<<K,cap,0,s>>>(u.cnt,u.ticks,u.jobs,u.spans,u.overflow,u.st,limit);
            if(fuse)exact<true><<<4096,256,0,s>>>(u.jobs,h,u.x,roots,cuts,weights,u.values,u.st);
            else exact<false><<<4096,256,0,s>>>(u.jobs,h,u.x,roots,cuts,weights,u.values,u.st);
            if(audit)audit_jobs<<<K*cap/256,256,0,s>>>(u.jobs,u.values,u.ref,u.st);
            choose<<<K,32,0,s>>>(u.jobs,u.spans,u.values,u.kept,u.seeds,u.ids,u.st);
            if(fuse)emit<<<1,1024,0,s>>>(u.kept,u.seeds,u.ids,u.values,base,u.out,u.flags,u.st);
        }
        H(hipGetLastError());u.checkpoint();
    }
    void finish(Slot& u){
        assert(u.busy);
        auto s=u.s;
        u.wait();u.busy=false;
        int d=u.report->dense;
        if(!u.blind || u.report->status.bad)return;
        assert(d>=0 && d<=K && u.report->jobs>=0 && u.report->jobs<=K*cap);
        if(!fuse || d){
            if(d){
                H(hipMemsetAsync(u.countsD,0,d*sizeof(int),s));
                for(int j=0;j<d;j+=db){
                    int n=std::min(db,d-j);
                    dense_product<<<dim3(N/256,db),256,0,s>>>(h,u.x,u.overflow+j,u.qd,n);
                    u.fft64.run(u.qd,u.zd);
                    if(audit)audit_dense<<<dim3(N/256,n),256,0,s>>>(u.zd,u.ref,u.overflow+j,u.st);
                    local_maxima<<<dim3(N/256,n),256,0,s>>>(u.zd,u.candidates,u.countsD+j,&u.st->status);
                    suppress<<<n,32,0,s>>>(u.zd,u.candidates,u.countsD+j,j,u.keptD,u.seedsD,&u.st->status);
                }
                scatter<<<d,64,0,s>>>(u.overflow,u.keptD,u.seedsD,u.kept,u.seeds);
            }
            pack_peaks<<<1,1024,0,s>>>(K,u.kept,u.seeds,u.packed,&u.st->status);
            H(hipGetLastError());u.checkpoint();u.wait();
            int n=u.report->status.n;
            if(!n || u.report->status.bad)return;
            assert(n>0 && n<=K*capacity);
            chi_veto<<<n,256,0,s>>>(u.packed,h,u.x,roots,cuts,weights,u.base,u.out,u.flags,&u.st->status);
            H(hipGetLastError());u.checkpoint();
        }
        int n=u.report->status.n;
        assert(n>=0 && n<=K*capacity);
        if(n){
            H(hipMemcpyAsync(u.hits,u.out,n*sizeof(Hit),hipMemcpyDeviceToHost,s));
            H(hipMemcpyAsync(u.reject,u.flags,n,hipMemcpyDeviceToHost,s));
            u.wait();
        }
    }
};
extern "C" {
Search* hybrid_create(const C* wave,const C* r,const int* c,const double* w,int b,int mode,int streams,int audit,int limit){
    return new Search(wave,r,c,w,b,mode,streams,audit,limit);
}
void hybrid_destroy(Search* e){delete e;}
size_t hybrid_bytes(Search* e,int host){return host?e->mem.pinned_bytes:e->mem.bytes;}
void hybrid_submit(Search* e,int j,const C* data,int base,int blind,int snapshot){e->submit(e->slots[j],data,base,blind,snapshot);}
Info* hybrid_finish(Search* e,int j){auto& u=e->slots[j];e->finish(u);return u.report;}
void* hybrid_results(Search* e,int j,int flags){auto& u=e->slots[j];return flags?(void*)u.reject:(void*)u.hits;}
void hybrid_snapshot(Search* e,int j,F32* saved,Job* jobs,Refined* values,C* ref){
    auto& u=e->slots[j];assert(e->audit && !u.busy);
    int n=u.report->jobs;
    H(hipMemcpy(saved,u.saved,K*N*sizeof(F32),hipMemcpyDeviceToHost));
    H(hipMemcpy(jobs,u.jobs,n*sizeof(Job),hipMemcpyDeviceToHost));
    H(hipMemcpy(values,u.values,n*sizeof(Refined),hipMemcpyDeviceToHost));
    H(hipMemcpy(ref,u.ref,K*N*sizeof(C),hipMemcpyDeviceToHost));
}
}
} // namespace hybrid
