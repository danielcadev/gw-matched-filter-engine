// Build against the exact, read-only phase 3 implementation of GPU::batch.
// The Python owner keeps that phase's plan, products and transform buffers alive.
#include "gpu.hip"
#include <cmath>
#include <cstdint>
constexpr int begin_tick=8192, end_tick=24576, distance_ticks=103;
constexpr int capacity=(end_tick-begin_tick+distance_ticks-1)/distance_ticks;
constexpr int max_local=N/2;
struct Candidate { double rho; int tick; };
struct Peak { int k,tick; C z; double rho; };
struct Hit { int16_t trial,k; int32_t tick; double rho,chi,rw; };
struct Status { int n,bad,ties,plateaus; };
static_assert(sizeof(Hit)==32 && sizeof(C)==16 && capacity==160);
__device__ inline double magnitude(C u) { return hypot(u.x,u.y); }

// Find all eligible local maxima, including the parts outside the output mask.
// An even plateau is represented by its earlier midpoint, as in SciPy.
__global__ void local_maxima(const C* z,Candidate* candidates,int* cnt,Status* status) {
    int j=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
    const C* row=z+j*N;
    C v=row[i];
    if(!isfinite(v.x)||!isfinite(v.y)){atomicAdd(&status->bad,1);return;}
    if(!i || i==N-1)return;
    // This square lies strictly inside the circle of radius 4.
    if(fabs(v.x)<2.0 && fabs(v.y)<2.0)return;
    double rho=magnitude(v);
    if(rho<4. || magnitude(row[i-1])>=rho)return;
    int r=i+1;
    double right=magnitude(row[r]);
    while(right==rho && r<N-1)right=magnitude(row[++r]);
    if(right>=rho)return;
    if(r>i+1)atomicAdd(&status->plateaus,1);
    int at=atomicAdd(cnt+j,1);
    if(at>=max_local){atomicAdd(&status->bad,1);return;}
    candidates[j*max_local+at]={rho,(i+r-1)/2};
}

// One wave per template. A candidate is suppressed only by a *retained*
// stronger peak. An exact priority tie prefers the later tick and is logged.
__global__ void suppress(const C* z,Candidate* candidates,const int* cnt,
                         int first,int* kept,Peak* seeds,Status* status) {
    int j=blockIdx.x, k=first+j, lane=threadIdx.x;
    int n=cnt[j];
    if(n>max_local){if(!lane)kept[k]=0;return;}
    Candidate* list=candidates+j*max_local;
    __shared__ int ticks[capacity];
    int selected=0,previous=-distance_ticks;
    double previous_rho=0.;
    for(;;) {
        double best=0.; int at=-1;
        for(int i=lane;i<n;i+=32){
            Candidate c=list[i];
            if(c.rho==0.)continue;
            if(abs(c.tick-previous)<distance_ticks){
                if(c.tick!=previous && c.rho==previous_rho)atomicAdd(&status->ties,1);
                list[i].rho=0.;
            }else if(c.rho>best || (c.rho==best && c.tick>at)){
                best=c.rho;at=c.tick;
            }
        }
        for(int a=16;a;a/=2){
            double y=__shfl_xor(best,a,32);
            int t=__shfl_xor(at,a,32);
            if(y>best || (y==best && t>at)){best=y;at=t;}
        }
        if(at<0)break;
        previous=at;previous_rho=best;
        if(at>=begin_tick && at<end_tick){
            if(selected>=capacity){if(!lane)atomicAdd(&status->bad,1);break;}
            if(!lane)ticks[selected]=at;
            ++selected;
        }
    }
    __syncthreads();
    if(!lane)kept[k]=selected;
    // Restore chronological order deterministically, regardless of atomic arrival.
    for(int a=lane;a<selected;a+=32){
        int t=ticks[a],pos=0;
        for(int i=0;i<selected;i++)pos+=ticks[i]<t;
        C u=z[j*N+t];
        seeds[k*capacity+pos]={k,t,u,magnitude(u)};
    }
}

// The bank fits in one workgroup. Emit peaks in (template, tick) order.
__global__ void pack_peaks(int k,const int* kept,const Peak* seeds,Peak* dense,Status* status) {
    __shared__ int sum[1024];
    int i=threadIdx.x,n=i<k?kept[i]:0;
    sum[i]=n;
    __syncthreads();
    for(int d=1;d<blockDim.x;d*=2){
        int y=i>=d?sum[i-d]:0;
        __syncthreads();
        sum[i]+=y;
        __syncthreads();
    }
    if(i==k-1)status->n=sum[i];
    int start=sum[i]-n;
    for(int j=0;j<n;j++)dense[start+j]=seeds[i*capacity+j];
}

// Eight 32-lane waves per peak, one per band. Re-form the identical in-band
// product from resident h and x so q and z can be reused after every FFT batch.
__global__ void chi_veto(const Peak* peaks,const C* h,const C* x,const C* roots,
                         const int* cuts,const double* weights,int base,
                         Hit* hits,unsigned char* reject,Status* status) {
    int a=threadIdx.x, g=a/32,lane=a%32;
    Peak p=peaks[blockIdx.x];
    int band=p.k*8+g,lo=cuts[band],hi=g<7?cuts[band+1]:int(M);
    const C* wave=h+p.k*STRIDE;
    double re=0.,im=0.;
    for(int i=lo+lane;i<hi;i+=32){
        C u=wave[i], v=x[i], r=roots[((i+int(LO))*p.tick)&(N-1)];
        double qr=u.x*v.x+u.y*v.y, qi=u.x*v.y-u.y*v.x;
        re+=qr*r.x-qi*r.y;
        im+=qr*r.y+qi*r.x;
    }
    for(int d=16;d;d/=2){
        re+=__shfl_down(re,d,32);
        im+=__shfl_down(im,d,32);
    }
    __shared__ double residual[8];
    if(!lane){
        double w=weights[band];
        double dr=re-w*p.z.x,di=im-w*p.z.y;
        residual[g]=(dr*dr+di*di)/w;
    }
    __syncthreads();
    if(a==0){
        double c=((residual[0]+residual[1])+(residual[2]+residual[3])+
                 ((residual[4]+residual[5])+(residual[6]+residual[7])))/14.;
        double rw=c>1.?p.rho*pow((1.+c*c*c)*.5,-1./6.):p.rho;
        if(!isfinite(c)||!isfinite(rw)||!isfinite(p.rho))atomicAdd(&status->bad,1);
        hits[blockIdx.x]={-1,int16_t(p.k),base+p.tick,p.rho,c,rw};
        reject[blockIdx.x]=c>3.;
    }
}

struct Post {
    GPU* f;
    C* roots;
    int *cuts,*counts,*kept;
    double* weights;
    Candidate* candidates;
    Peak *seeds,*dense;
    Status* state;
    Hit *out,*host;
    size_t bytes=0;
    template<class U> void allocate(U*& ptr,size_t count,const U* src=nullptr){
        size_t n=count*sizeof(U);
        H(hipMalloc(&ptr,n));bytes+=n;
        if(src)H(hipMemcpy(ptr,src,n,hipMemcpyHostToDevice));
    }
    Post(GPU* filter,const C* r,const int* c,const double* w):f(filter) {
        int k=f->k;
        if(k>1024 || k<=0 || f->b<=0 || k%f->b){fprintf(stderr,"Invalid bank\n");exit(4);}
        allocate(roots,N,r);allocate(cuts,k*8,c);allocate(weights,k*8,w);
        allocate(counts,k);allocate(kept,k);allocate(candidates,f->b*max_local);
        allocate(seeds,k*capacity);allocate(dense,k*capacity);allocate(state,1);
        size_t transfer=k*capacity*(sizeof(Hit)+1);
        H(hipMalloc(&out,transfer));bytes+=transfer;
        H(hipHostMalloc(&host,transfer));
    }
    ~Post(){
        H(hipFree(roots));H(hipFree(cuts));H(hipFree(weights));H(hipFree(counts));
        H(hipFree(kept));H(hipFree(candidates));H(hipFree(seeds));H(hipFree(dense));
        H(hipFree(state));H(hipFree(out));H(hipHostFree(host));
    }
    // check is an optional full-lag buffer used only by the separate validation.
    // synthetic bypasses the FFT only for standalone peak unit tests.
    void frame(int base,bool blind,Status* report,C* check,const C* synthetic){
        auto& g=*f;
        *report={};
        if(blind){
            H(hipMemsetAsync(state,0,sizeof(Status)));
            H(hipMemsetAsync(counts,0,g.k*sizeof(int)));
        }
        for(int i=0;i<g.k;i+=g.b){
            if(synthetic)H(hipMemcpy(g.z,synthetic+i*N,g.b*N*sizeof(C),hipMemcpyHostToDevice));
            else g.batch(i,nullptr);
            if(check)H(hipMemcpy(check+i*N,g.z,g.b*N*sizeof(C),hipMemcpyDeviceToHost));
            if(!blind)continue;
            local_maxima<<<dim3(N/256,g.b),256>>>(g.z,candidates,counts+i,state);
            H(hipGetLastError());
            suppress<<<g.b,32>>>(g.z,candidates,counts+i,i,kept,seeds,state);
            H(hipGetLastError());
        }
        if(!blind){H(hipDeviceSynchronize());return;}
        pack_peaks<<<1,g.k<=32?32:1024>>>(g.k,kept,seeds,dense,state);
        H(hipGetLastError());
        H(hipMemcpy(report,state,sizeof(Status),hipMemcpyDeviceToHost));
        int n=report->n;
        if(n<0 || n>g.k*capacity || report->bad){report->bad++;return;}
        if(!n)return;
        auto reject=reinterpret_cast<unsigned char*>(out+n);
        chi_veto<<<n,256>>>(dense,g.h,g.x,roots,cuts,weights,base,out,reject,state);
        H(hipGetLastError());
        H(hipMemcpy(host,out,n*(sizeof(Hit)+1),hipMemcpyDeviceToHost));
        H(hipMemcpy(report,state,sizeof(Status),hipMemcpyDeviceToHost));
    }
};
extern "C" {
Post* make_post(GPU* f,const C* r,const int* c,const double* w){return new Post(f,r,c,w);}
void destroy_post(Post* p){delete p;}
size_t post_bytes(Post* p){return p->bytes;}
Hit* post_results(Post* p){return p->host;}
void run_frame(Post* p,int base,int blind,Status* s,C* check,const C* synthetic){
    p->frame(base,blind,s,check,synthetic);
}
}
