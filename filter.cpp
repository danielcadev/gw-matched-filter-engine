// Fixed-grid, out-of-place complex matched filtering. Inputs are contiguous,
// interleaved real/imaginary, h scaled by 4df/sigma and x by 1/PSD.
// Compile this translation unit once for each precision (see build.sh).
#include <fftw3.h>
#include <algorithm>
#include <cstddef>
#include <new>
#ifdef SINGLE
using Real = float;
#define F(name) fftwf_##name
#else
using Real = double;
#define F(name) fftw_##name
#endif

namespace {
constexpr int N = 32768, first = 960, bins = 14400 - first + 1;
struct Batch {
    const int count;
    F(complex) *q, *z;
    F(plan) plan = nullptr;
    explicit Batch(int howmany) : count(howmany),
        q(F(alloc_complex)(size_t(count)*N)), z(F(alloc_complex)(size_t(count)*N)) {
        if (!q || !z) return;
        const int shape[] = {N};
        plan = F(plan_many_dft)(1,shape,count,q,nullptr,1,N,z,nullptr,1,N,
                                FFTW_BACKWARD,FFTW_ESTIMATE | FFTW_PRESERVE_INPUT);
        // Bins outside the band stay zero for the entire lifetime of the plan.
        for (size_t i=0; i<size_t(count)*N; ++i) q[i][0]=q[i][1]=0;
    }
    ~Batch() {
        if (plan) F(destroy_plan)(plan);
        F(free)(q);
        F(free)(z);
    }
    void filter(const Real* __restrict__ h, const Real* __restrict__ x, int stride) {
        for(int b=0;b<count;++b) {
            auto* __restrict__ dst=q+b*N+first;
            const auto* row=h+size_t(2)*b*stride;
            for(int j=0;j<bins;++j) {
                const Real a=row[2*j], c=row[2*j+1], u=x[2*j], v=x[2*j+1];
                dst[j][0]=a*u+c*v;
                dst[j][1]=a*v-c*u;
            }
        }
        F(execute)(plan);
    }
};
}
extern "C" {
void* create(int n) {
    if (n<1 || n>1024) return nullptr;
    auto* b=new(std::nothrow) Batch(n);
    if (b && !b->plan) {delete b; return nullptr;}
    return b;
}
void release(void* ctx) {delete static_cast<Batch*>(ctx);}
void* output(void* ctx) {return static_cast<Batch*>(ctx)->z;}
void* products(void* ctx) {return static_cast<Batch*>(ctx)->q;}
void apply(void* ctx, const Real* h, const Real* x, int stride) {
    static_cast<Batch*>(ctx)->filter(h,x,stride);
}
}
