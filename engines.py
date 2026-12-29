"""The same weighted inputs drive both filters. No PyCBC imports in C++ workers."""
import ctypes as ct
import weakref
import numpy as np

N,LO,HI=32768,960,14401
M=HI-LO
DF=1/32
SCALE=1.e22
STRIDE=(M+7)//8*8
def dtype(bits):
    assert bits in (32,64)
    return np.complex64 if bits==32 else np.complex128

def pycbc_cpu():
    from pycbc.fft import fftw
    from pycbc.fft.backend_support import get_backend
    import pycbc.scheme
    assert get_backend() is fftw and pycbc.scheme.mgr.state.num_threads==1
    fftw.set_measure_level(0)
    if not fftw._fftw_threaded_set:
        fftw.set_threads_backend('unthreaded')

def weights(bank,psd):
    # Compute norms in FP64 in small blocks, independently of PyCBC.sigmasq.
    assert bank.shape[1]==M and psd.shape==(M,) and np.all(psd>0)
    norm=np.empty(len(bank))
    for i in range(0,len(bank),16):
        norm[i:i+16]=np.sqrt(np.sum(4*DF*abs(bank[i:i+16])**2/psd,axis=1))
    assert np.isfinite(norm).all() and (norm>0).all()
    return norm

def prepare_bank(bank, norm, bits):
    # Aligned, padded row pitch permits PyCBC.BatchCorrelator to use SIMD loads.
    dt=dtype(bits)
    k=len(bank)
    buf=np.empty(k*STRIDE+8,dtype=dt)
    offset=(-buf.ctypes.data%64)//buf.itemsize
    h=buf[offset:offset+k*STRIDE].reshape(k,STRIDE)
    h[:,M:]=0
    for i in range(0,k,16):
        h[i:i+16,:M]=bank[i:i+16]*((4*DF*SCALE)/norm[i:i+16,None])
    return h

def prepare_x(x,psd,bits):
    return np.ascontiguousarray((x/SCALE)/psd,dtype=dtype(bits))

def view(ptr,b,dt):
    array=(ct.c_uint8*(b*N*np.dtype(dt).itemsize)).from_address(ptr)
    return np.frombuffer(array,dtype=dt).reshape(b,N)

class Native:
    def __init__(self,h,b):
        bits=h.itemsize*4
        lib=ct.CDLL(f'./filter{bits}.so')
        p=ct.c_void_p
        lib.create.argtypes=[ct.c_int]
        lib.create.restype=p
        lib.release.argtypes=[p]
        lib.release.restype=None
        lib.apply.argtypes=[p,p,p,ct.c_int]
        lib.apply.restype=None
        lib.output.argtypes=lib.products.argtypes=[p]
        lib.output.restype=lib.products.restype=p
        ctx=lib.create(b)
        if not ctx: raise MemoryError('FFTW plan')
        self.release=weakref.finalize(self,lib.release,ctx)
        self.q=view(lib.products(ctx),b,h.dtype)
        self.z=view(lib.output(ctx),b,h.dtype)
        self.h=h
        self.ptrs=[h.ctypes.data+i*h.strides[0] for i in range(0,len(h),b)]
        self.apply=lib.apply
        self.ctx=ctx
        self.x=np.empty(M,dtype=h.dtype)
        self.xptr=self.x.ctypes.data
    def execute(self,i):
        self.apply(self.ctx,self.ptrs[i],self.xptr,STRIDE)
        return self.z

class PyCBC:
    def __init__(self,h,b):
        pycbc_cpu()
        from pycbc.types import zeros,Array
        from pycbc.fft import IFFT
        from pycbc.filter.matchedfilter import BatchCorrelator
        from pycbc.filter.matchedfilter_cpu import correlate
        self.h=h
        self.y=zeros(M,dtype=h.dtype)
        self.x=self.y.data
        q=zeros(b*N,dtype=h.dtype)
        z=zeros(b*N,dtype=h.dtype)
        self.q=q.data.reshape(b,N)
        self.z=z.data.reshape(b,N)
        self.plan=IFFT(q,z,nbatch=b,size=N)
        hs=[Array(row[:M],copy=False) for row in h]
        qs=[q[j*N+LO:j*N+HI] for j in range(b)]
        self.groups=[]
        self.single=h.dtype==np.complex64
        self.correlate=correlate
        for i in range(0,len(h),b):
            # BatchCorrelator is documented for complex64 only. For FP64
            # invoke the compiled CPU operation on pre-bound views per row.
            self.groups.append(BatchCorrelator(hs[i:i+b],qs,M) if self.single
                               else list(zip(hs[i:i+b],qs)))
    def execute(self,i):
        if self.single:
            self.groups[i].execute(self.y)
        else:
            for h,q in self.groups[i]:
                self.correlate(h,self.y,q)
        self.plan.execute()
        return self.z

def engine(kind,h,b):
    assert h.flags.c_contiguous and h.dtype in (np.complex64,np.complex128)
    assert h.shape[1]==STRIDE and b>0 and len(h)%b==0
    return {'cpp':Native,'pycbc':PyCBC}[kind](h,b)
