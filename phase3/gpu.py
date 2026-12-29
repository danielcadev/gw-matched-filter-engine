"""Bindings to the local image build. Pinned output is valid until the next batch."""
import ctypes as ct
import numpy as np
import weakref
from engines import N,M,STRIDE,view,weights,prepare_bank,prepare_x,LO,HI,DF
from pathlib import Path

P=Path('phase3')
count=0
def open_gpu(bits):
    global count
    lib=ct.CDLL(str(P/f'gpu{bits}.so'))
    p,i=ct.c_void_p,ct.c_int
    for name,args,result in [('setup_fft',[],None),('cleanup_fft',[],None),
              ('make_gpu',[p,i,i],p),('destroy_gpu',[p],None),('pinned',[p],p),
              ('gpu_bytes',[p],ct.c_size_t),('upload',[p,p],None),
              ('full',[p,i,p],None),('compact',[p,p],None)]:
        f=getattr(lib,name)
        f.argtypes=args
        f.restype=result
    if not count:lib.setup_fft()
    count+=1
    return lib

def release(lib,ctx):
    global count
    lib.destroy_gpu(ctx)
    count-=1
    if not count:lib.cleanup_fft()

class GPU:
    def __init__(self,h,b,save=False):
        assert h.flags.c_contiguous and h.dtype in (np.complex64,np.complex128)
        assert h.shape[1]==STRIDE and 1<=b<=32 and len(h)%b==0
        self.b=b
        self.k=len(h)
        self.lib=open_gpu(h.itemsize*4)
        self.ctx=self.lib.make_gpu(h.ctypes.data,len(h),b)
        self.close=weakref.finalize(self,release,self.lib,self.ctx)
        self.z=view(self.lib.pinned(self.ctx),b,h.dtype)
        self.q=np.empty_like(self.z) if save else None
        self.ptr=self.q.ctypes.data if save else None
        self.centers=np.empty(len(h),dtype=h.dtype)
        self.vram=self.lib.gpu_bytes(self.ctx)
    def upload(self,row):
        assert row.dtype==self.z.dtype and row.flags.c_contiguous and row.shape==(M,)
        self.lib.upload(self.ctx,row.ctypes.data)
    def execute(self,i):
        assert 0<=i<self.k//self.b
        self.lib.full(self.ctx,i*self.b,self.ptr)
        return self.z
    def compact(self):
        self.lib.compact(self.ctx,self.centers.ctypes.data)
        return self.centers

def edges():
    from numeric import Stats
    s=Stats()
    p=np.full(M,1e-44)
    x=np.full(M,1e-22*(1+2j))
    for b in (5,8):
        h=np.zeros((b*2,M),complex)
        h[::2,0]=1e-22
        h[1::2,-1]=1e-22
        for bits in (64,32):
            e=GPU(prepare_bank(h,weights(h,p),bits),b,True)
            for sign in (1,-1):
                e.upload(prepare_x(x*sign,p,bits))
                c=e.compact()
                for i in range(2):
                    z=e.execute(i)
                    np.testing.assert_array_equal(c[b*i:b*i+b],z[:,N//2])
                    assert np.count_nonzero(e.q)==b
                    assert not e.q[:,:LO].any() and not e.q[:,HI:].any()
                    for j in range(b):
                        k=LO if (i*b+j)%2==0 else HI-1
                        assert e.q[j,k]!=0
                        phase=np.exp(2j*np.pi*((k*np.arange(N))%N)/N)
                        ref=sign*(1+2j)*(4*DF)**.5*phase
                        s.add('gpu'+str(bits),z[j],ref,bits,[b,i,j,k,sign])
            e.close()
    s.save(P/'edges.json')
    print(s.data)
    assert all(not a['bad'] for a in s.data.values())
if __name__=='__main__':edges()
