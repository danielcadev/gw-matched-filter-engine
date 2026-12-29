#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <vector>
#define H(expr) do{auto e=(expr); if(e!=hipSuccess){fprintf(stderr,"%s: %s\n",#expr,hipGetErrorString(e));exit(2);}}while(0)
#define F(expr) do{auto e=(expr); if(e!=rocfft_status_success){fprintf(stderr,"%s: %d\n",#expr,(int)e);exit(3);}}while(0)
constexpr size_t N=32768, B=8;
template<typename T>
__global__ void tones(T* buf) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B*N)return;
    int b=i/N;
    bool pick=(i%N)==(b%2?14400:960);
    buf[2*i]=pick?1:0;
    buf[2*i+1]=pick?(b+1)*.125:0;
}
template<typename T>
void test(){
    T *a,*b;
    size_t bytes=2*N*B*sizeof(T);
    H(hipMalloc(&a,bytes));H(hipMalloc(&b,bytes));
    tones<T><<<B*N/256,256>>>(a);
    H(hipGetLastError());H(hipDeviceSynchronize());
    std::vector<T> x(2*N*B);
    H(hipMemcpy(x.data(),a,bytes,hipMemcpyDeviceToHost));
    for(size_t i=0;i<N*B;++i){
        size_t j=i/N;
        bool nonzero=i%N==(j%2?14400:960);
        if(x[2*i]!=int(nonzero) || x[2*i+1]!=double(nonzero)*(j+1)*.125)exit(4);
    }
    printf("HIP FP%zu kernel and copy OK\n",8*sizeof(T)); fflush(stdout);
    rocfft_plan plan;
    F(rocfft_plan_create(&plan,rocfft_placement_notinplace,rocfft_transform_type_complex_inverse,
          sizeof(T)==4?rocfft_precision_single:rocfft_precision_double,1,&N,B,nullptr));
    void *in=a,*out=b;
    F(rocfft_execute(plan,&in,&out,nullptr));
    H(hipDeviceSynchronize());H(hipMemcpy(x.data(),b,bytes,hipMemcpyDeviceToHost));
    double worst=0;
    for(size_t i=0;i<N*B;++i){
        size_t j=i/N;
        double th=2*M_PI*(((j%2?14400:960)*i)%N)/N,c=cos(th),s=sin(th),v=.125*(j+1);
        double err=hypot(x[2*i]-c+s*v,x[2*i+1]-s-c*v);
        if(!std::isfinite(err) || err>(sizeof(T)==4?5e-5+1e-5*hypot(1,v):2e-10+2e-11*hypot(1,v)))exit(5);
        worst=fmax(worst,err);
    }
    printf("rocFFT FP%zu IFFT 8x32768, bins 960 and 14400: max |delta| %.12g OK\n",8*sizeof(T),worst);
    F(rocfft_plan_destroy(plan));H(hipFree(a));H(hipFree(b));
}
int main(){
    int count,ver;hipDeviceProp_t p;
    H(hipGetDeviceCount(&count));H(hipSetDevice(0));H(hipGetDeviceProperties(&p,0));H(hipRuntimeGetVersion(&ver));
    printf("HIP runtime %d devices=%d %s %s VRAM=%zu\n",ver,count,p.name,p.gcnArchName,p.totalGlobalMem);
    F(rocfft_setup());char name[256];F(rocfft_get_version_string(name,sizeof name));printf("rocFFT %s\n",name);
    test<float>();test<double>();F(rocfft_cleanup());
}
