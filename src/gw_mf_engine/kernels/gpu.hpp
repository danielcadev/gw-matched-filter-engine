#pragma once

#include "search.hpp"
#include <stdexcept>
#include <string>
#include <type_traits>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#include <rocfft/rocfft.h>
#define GW_RT(name) hip##name
#else
#include <cuda_runtime.h>
#include <cufft.h>
#define GW_RT(name) cuda##name
#endif

// Only this header depends on vendor APIs. The two runtimes use the same
// suffixes for stream, transfer and allocation calls except for pinned memory.
namespace gpu {
using Stream = GW_RT(Stream_t);

inline bool available() {
    int count = 0;
    return GW_RT(GetDeviceCount)(&count) == GW_RT(Success) && count > 0;
}
inline void check(GW_RT(Error_t) code) {
    if (code != GW_RT(Success))
        throw std::runtime_error(GW_RT(GetErrorString)(code));
}
#ifdef __HIPCC__
inline void check(rocfft_status code) {
    if (code != rocfft_status_success)
        throw std::runtime_error("rocFFT status " + std::to_string(int(code)));
}
#else
inline void check(cufftResult code) {
    if (code != CUFFT_SUCCESS)
        throw std::runtime_error("cuFFT status " + std::to_string(int(code)));
}
#endif

inline void select_device() {
    check(GW_RT(SetDevice)(0));
#ifdef __HIPCC__
    struct Runtime {
        Runtime() { check(rocfft_setup()); }
        ~Runtime() { rocfft_cleanup(); }
    };
    static Runtime runtime;
#endif
}

// Declared before the plans in each slot so the stream outlives both plans.
struct StreamOwner {
    Stream handle = nullptr;
    StreamOwner() { check(GW_RT(StreamCreateWithFlags)(&handle, GW_RT(StreamNonBlocking))); }
    StreamOwner(const StreamOwner &) = delete;
    StreamOwner &operator=(const StreamOwner &) = delete;
    void drain() const { (void)GW_RT(StreamSynchronize)(handle); }
    ~StreamOwner() { (void)GW_RT(StreamDestroy)(handle); }
};
inline void check_launch() { check(GW_RT(GetLastError)()); }
inline void wait(Stream s) { check(GW_RT(StreamSynchronize)(s)); }
inline void clear(void *dst, size_t bytes, Stream s) {
    check(GW_RT(MemsetAsync)(dst, 0, bytes, s));
}
inline void upload(void *dst, const void *src, size_t bytes, Stream s) {
    check(GW_RT(MemcpyAsync)(dst, src, bytes, GW_RT(MemcpyHostToDevice), s));
}
inline void download(void *dst, const void *src, size_t bytes, Stream s) {
    check(GW_RT(MemcpyAsync)(dst, src, bytes, GW_RT(MemcpyDeviceToHost), s));
}

struct Memory {
    std::vector<void *> device, host;
    template <class T> void allocate(T *&p, size_t n, const void *src = nullptr) {
        check(GW_RT(Malloc)(&p, n * sizeof(T)));
        device.push_back(p);
        if (src) check(GW_RT(Memcpy)(p, src, n * sizeof(T), GW_RT(MemcpyHostToDevice)));
    }
    template <class T> void pin(T *&p, size_t n) {
#ifdef __HIPCC__
        check(hipHostMalloc(&p, n * sizeof(T)));
#else
        check(cudaMallocHost(&p, n * sizeof(T)));
#endif
        host.push_back(p);
    }
    ~Memory() {
        for (auto p : device)
            (void)GW_RT(Free)(p);
        for (auto p : host) {
#ifdef __HIPCC__
            (void)hipHostFree(p);
#else
            (void)cudaFreeHost(p);
#endif
        }
    }
};
#undef GW_RT

// Each slot owns its plans. Both libraries compute unscaled, out-of-place
// complex inverse transforms of contiguous rows on that slot's stream.
template <typename Real> struct Transform {
    static constexpr bool single = std::is_same_v<Real, float>;
#ifdef __HIPCC__
    rocfft_plan plan = nullptr;
    rocfft_execution_info info = nullptr;

    void init(Memory &mem, Stream stream, int batch) {
        const size_t length = N;
        const auto prec = single ? rocfft_precision_single : rocfft_precision_double;
        check(rocfft_plan_create(&plan, rocfft_placement_notinplace,
                                 rocfft_transform_type_complex_inverse, prec, 1, &length, batch,
                                 nullptr));
        check(rocfft_execution_info_create(&info));
        check(rocfft_execution_info_set_stream(info, stream));
        size_t n;
        check(rocfft_plan_get_work_buffer_size(plan, &n));
        if (n) {
            unsigned char *work;
            mem.allocate(work, n);
            check(rocfft_execution_info_set_work_buffer(info, work, n));
        }
    }
    void run(void *in, void *out) { check(rocfft_execute(plan, &in, &out, info)); }
    ~Transform() {
        if (info) rocfft_execution_info_destroy(info);
        if (plan) rocfft_plan_destroy(plan);
    }
#else
    cufftHandle plan = 0;

    void init(Memory &, Stream stream, int batch) {
        check(cufftPlan1d(&plan, N, single ? CUFFT_C2C : CUFFT_Z2Z, batch));
        check(cufftSetStream(plan, stream));
    }
    void run(void *in, void *out) {
        if constexpr (single)
            check(cufftExecC2C(plan, static_cast<cufftComplex *>(in),
                               static_cast<cufftComplex *>(out), CUFFT_INVERSE));
        else
            check(cufftExecZ2Z(plan, static_cast<cufftDoubleComplex *>(in),
                               static_cast<cufftDoubleComplex *>(out), CUFFT_INVERSE));
    }
    ~Transform() {
        if (plan) cufftDestroy(plan);
    }
#endif
};

// Each call is reached by all 32 threads of a single-warp block.
template <class T> __device__ inline T exchange(T x, int delta) {
#ifdef __HIPCC__
    return __shfl_xor(x, delta, 32);
#else
    return __shfl_xor_sync(0xffffffffu, x, delta, 32);
#endif
}
__device__ inline double down(double x, int delta) {
#ifdef __HIPCC__
    return __shfl_down(x, delta, 32);
#else
    return __shfl_down_sync(0xffffffffu, x, delta, 32);
#endif
}
__device__ inline double broadcast(double x) {
#ifdef __HIPCC__
    return __shfl(x, 0, 32);
#else
    return __shfl_sync(0xffffffffu, x, 0, 32);
#endif
}
} // namespace gpu
