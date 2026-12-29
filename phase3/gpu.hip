// rocFFT out of place, unscaled, positive physical frequencies only.
#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#define H(expr) do{auto err=(expr);if(err!=hipSuccess){fprintf(stderr,"%s: %s\n",#expr,hipGetErrorString(err));exit(2);}}while(0)
#define F(expr) do{auto err=(expr);if(err!=rocfft_status_success){fprintf(stderr,"%s: %d\n",#expr,int(err));exit(3);}}while(0)
#ifdef SINGLE
using T=float;
#else
using T=double;
#endif
struct C { T x,y; };
constexpr size_t N=32768, M=13441, LO=960, STRIDE=13448;
__global__ void multiply(const C* __restrict__ h,const C* __restrict__ x,C* __restrict__ q){
    int i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y;
    if(i<N){
        C r={0,0};
        if(i>=LO && i<LO+M){
            C a=h[j*STRIDE+i-LO], b=x[i-LO];
            r.x=a.x*b.x+a.y*b.y; r.y=a.x*b.y-a.y*b.x;
        }
        q[j*N+i]=r;
    }
}
__global__ void gather(const C* z,C* out,int count){
    if(threadIdx.x<count)out[threadIdx.x]=z[threadIdx.x*N+N/2];
}
struct GPU {
    int k,b;
    C *h,*x,*q,*z,*centers,*host;
    void* work=nullptr;
    size_t scratch=0;
    rocfft_plan plan;
    rocfft_execution_info info;
    GPU(const C* bank,int rows,int batch): k(rows),b(batch) {
        H(hipSetDevice(0));
        H(hipMalloc(&h,k*STRIDE*sizeof(C)));H(hipMalloc(&x,M*sizeof(C)));
        H(hipMalloc(&q,b*N*sizeof(C)));H(hipMalloc(&z,b*N*sizeof(C)));
        H(hipMalloc(&centers,k*sizeof(C)));H(hipHostMalloc(&host,b*N*sizeof(C)));
        H(hipMemcpy(h,bank,k*STRIDE*sizeof(C),hipMemcpyHostToDevice));
        F(rocfft_plan_create(&plan,rocfft_placement_notinplace,rocfft_transform_type_complex_inverse,
              sizeof(T)==4?rocfft_precision_single:rocfft_precision_double,1,&N,b,nullptr));
        F(rocfft_execution_info_create(&info));
        F(rocfft_plan_get_work_buffer_size(plan,&scratch));
        if(scratch){
            H(hipMalloc(&work,scratch));
            F(rocfft_execution_info_set_work_buffer(info,work,scratch));
        }
        H(hipDeviceSynchronize());
    }
    ~GPU(){
        F(rocfft_execution_info_destroy(info));F(rocfft_plan_destroy(plan));
        if(work)H(hipFree(work));
        H(hipFree(centers));H(hipFree(z));H(hipFree(q));H(hipFree(x));H(hipFree(h));H(hipHostFree(host));
    }
    void batch(int first,C* saved) {
        multiply<<<dim3(N/256,b),256>>>(h+size_t(first)*STRIDE,x,q);
        H(hipGetLastError());
        if(saved)H(hipMemcpy(saved,q,b*N*sizeof(C),hipMemcpyDeviceToHost));
        void *in=q,*out=z;
        F(rocfft_execute(plan,&in,&out,info));
    }
};
extern "C" {
void setup_fft(){F(rocfft_setup());}
void cleanup_fft(){F(rocfft_cleanup());}
GPU* make_gpu(const C* h,int k,int b){return new GPU(h,k,b);}
void destroy_gpu(GPU* g){delete g;}
C* pinned(GPU* g){return g->host;}
size_t gpu_bytes(GPU* g){return (g->k*STRIDE+M+2*g->b*N+g->k)*sizeof(C)+g->scratch;}
void upload(GPU* g,const C* data){H(hipMemcpy(g->x,data,M*sizeof(C),hipMemcpyHostToDevice));}
void full(GPU* g,int first,C* saved){
    g->batch(first,saved);
    H(hipMemcpy(g->host,g->z,g->b*N*sizeof(C),hipMemcpyDeviceToHost));
}
void compact(GPU* g,C* dest){
    for(int i=0;i<g->k;i+=g->b){
        g->batch(i,nullptr);
        gather<<<1,32>>>(g->z,g->centers+i,g->b);
        H(hipGetLastError());
    }
    H(hipMemcpy(dest,g->centers,g->k*sizeof(C),hipMemcpyDeviceToHost));
}
}
