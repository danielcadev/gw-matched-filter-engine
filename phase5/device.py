"""FP64 bindings. Results are views valid until the next call or close()."""
import ctypes as ct
import weakref
import numpy as np
from compare import a,make_bands
from gpu import GPU
from engines import N,M,prepare_bank,weights
from phase2 import SINGLE

def release(lib,ctx,fft):
    lib.destroy_post(ctx)
    fft.close()

class Device:
    def __init__(self,h,b,bands):
        assert h.dtype==np.complex128 and 0<len(h)<=1024 and len(bands)==len(h)
        assert SINGLE.itemsize==32 and a.ROOTS.dtype==np.complex128 and a.ROOTS.flags.c_contiguous
        self.k=len(h)
        self.b=b
        self.fft=GPU(h,b)
        self.lib=lib=ct.CDLL('phase5/peaks.so')
        p,i=ct.c_void_p,ct.c_int
        for name,args,res in [('make_post',[p,p,p,p],p),('destroy_post',[p],None),
                  ('post_bytes',[p],ct.c_size_t),('post_results',[p],p),
                  ('run_frame',[p,i,i,p,p,p],None)]:
            fun=getattr(lib,name)
            fun.argtypes=args
            fun.restype=res
        cuts=np.ascontiguousarray([r[0] for r in bands],dtype=np.int32)
        w=np.ascontiguousarray([r[1] for r in bands],dtype=np.float64)
        assert cuts.shape==w.shape==(self.k,8) and (w>0).all()
        assert (cuts[:,0]==0).all() and (cuts[:,-1]<M).all() and (np.diff(cuts)>0).all()
        self.ctx=lib.make_post(self.fft.ctx,a.ROOTS.ctypes.data,cuts.ctypes.data,w.ctypes.data)
        self.close=weakref.finalize(self,release,lib,self.ctx,self.fft)
        self.vram=self.fft.vram+lib.post_bytes(self.ctx)
        self.buf=(ct.c_ubyte*(160*self.k*33)).from_address(lib.post_results(self.ctx))
        self.state=(i*4)()
        self.ties=self.plateaus=self.d2h=self.queries=0
    @classmethod
    def from_bank(cls,bank,psd):
        return cls(prepare_bank(bank,weights(bank,psd),64),5 if len(bank)==15 else 8,
                   [make_bands(h,psd) for h in bank])
    def warm(self,data):
        total=0j
        for row in data[:2]:
            self.fft.upload(row)
            for r in self.fft.compact().reshape(-1,self.b):
                total+=complex(r.sum(dtype=np.complex128))
        return [total.real,total.imag]
    def frame(self,x,start,blind=True,check=None,synthetic=None):
        assert self.close.alive and x.dtype==np.complex128
        for z in (check,synthetic):
            if z is not None:
                assert z.shape==(self.k,N) and z.dtype==np.complex128 and z.flags.c_contiguous
        self.fft.upload(x)
        self.lib.run_frame(self.ctx,int(start)*1024,blind,ct.byref(self.state),
                           check.ctypes.data if check is not None else None,
                           synthetic.ctypes.data if synthetic is not None else None)
        n,bad,ties,flat=self.state
        if bad or not 0<=n<=self.k*160:raise ArithmeticError((n,bad,ties,flat))
        self.ties+=ties
        self.plateaus+=flat
        self.queries+=1
        self.d2h+=n*33+16*(int(blind)+int(n>0))
        hit=np.frombuffer(self.buf,dtype=SINGLE,count=n)
        reject=np.frombuffer(self.buf,dtype='u1',count=n,offset=n*32)
        return hit,reject
