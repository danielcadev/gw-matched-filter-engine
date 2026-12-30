"""Two reusable pinned slots. Results are views until the slot is resubmitted."""
import ctypes as ct
import weakref
import numpy as np
from compare import a
from engines import M,N,STRIDE
from phase2 import SINGLE

K=1000
INFO=np.dtype([(s,'i4') for s in ('n bad ties plateaus jobs dense admitted active lost local_lost '
                'near_lost above locals errors32 errors64 nonfinite').split()]+[('worst32','f8'),('worst64','f8')])
assert INFO.itemsize==80 and SINGLE.itemsize==32
def buffer(ptr,count,dtype):
    raw=(ct.c_ubyte*(count*np.dtype(dtype).itemsize)).from_address(ptr)
    return np.frombuffer(raw,dtype=dtype,count=count)

class Hybrid:
    def __init__(self,h,bands,batch=200,mode=3,streams=2,audit=False,limit=64):
        assert h.shape==(K,STRIDE) and h.dtype==np.complex128 and h.flags.c_contiguous
        assert 0<=mode<=3 and streams in (1,2) and 1<=limit<=64 and batch in (8,40,200,1000)
        self.streams,self.mode,self.audit=streams,mode,audit
        self.lib=lib=ct.CDLL('phase6_v2/hybrid.so')
        p,i=ct.c_void_p,ct.c_int
        for name,args,res in [('create',[p]*4+[i]*5,p),('destroy',[p],None),('bytes',[p,i],ct.c_size_t),
              ('submit',[p,i,p,i,i,i],None),('finish',[p,i],p),('results',[p,i,i],p),
              ('snapshot',[p,i,p,p,p,p],None)]:
            f=getattr(lib,'hybrid_'+name)
            f.argtypes=args
            f.restype=res
        cuts=np.ascontiguousarray([r[0] for r in bands],dtype=np.int32)
        w=np.ascontiguousarray([r[1] for r in bands],dtype=np.float64)
        assert cuts.shape==w.shape==(K,8) and (w>0).all() and (cuts[:,0]==0).all()
        assert (cuts[:,-1]<M).all() and (np.diff(cuts)>0).all()
        assert a.ROOTS.dtype==np.complex128 and a.ROOTS.flags.c_contiguous and len(a.ROOTS)==N
        self.ctx=c=lib.hybrid_create(h.ctypes.data,a.ROOTS.ctypes.data,cuts.ctypes.data,
                                      w.ctypes.data,batch,mode,streams,audit,limit)
        self.close=weakref.finalize(self,lib.hybrid_destroy,c)
        self.device_bytes,self.pinned_bytes=[lib.hybrid_bytes(c,i) for i in (0,1)]
        self.hits=[buffer(lib.hybrid_results(c,j,0),160*K,SINGLE) for j in range(streams)]
        self.flags=[buffer(lib.hybrid_results(c,j,1),160*K,'u1') for j in range(streams)]
        self.busy=[False]*streams
        self.keep=[False]*streams
    def submit(self,j,row,start,keep=True,snapshot=False):
        assert self.close.alive and 0<=j<self.streams and not self.busy[j] and (not snapshot or self.audit)
        assert row.dtype==np.complex128 and row.shape==(M,) and row.flags.c_contiguous
        self.lib.hybrid_submit(self.ctx,j,row.ctypes.data,int(start)*1024,keep,snapshot)
        self.busy[j]=True
        self.keep[j]=keep
    def finish(self,j):
        assert self.close.alive and 0<=j<self.streams and self.busy[j]
        addr=self.lib.hybrid_finish(self.ctx,j)
        st=dict(zip(INFO.names,buffer(addr,1,INFO)[0].tolist()))
        self.busy[j]=False
        n=st['n']
        if st['bad'] or st['nonfinite'] or not 0<=n<=160*K:raise ArithmeticError(st)
        st['d2h']=80+33*n+80*self.keep[j]*(not (self.mode&2) or st['dense']>0)*(1+int(n>0))
        return self.hits[j][:n],self.flags[j][:n],st
    def scan(self,data,starts,keep):
        assert len(data)==len(starts)
        for i in range(len(starts)+self.streams):
            j=i%self.streams
            if i>=self.streams:yield self.finish(j)
            if i<len(starts):self.submit(j,data[i],starts[i],starts[i] in keep)
    def warm(self,data):
        for _ in self.scan(data[:2],[0,16],set()):pass
    def snapshot(self,j,n):
        assert self.close.alive and self.audit and not self.busy[j]
        z=np.empty((K,N),np.complex64)
        ref=np.empty((K,N),np.complex128)
        jobs=np.empty((n,2),np.int32)
        values=np.empty(n,[('z','c16'),('snr','f8'),('chi','f8'),('rw','f8')])
        self.lib.hybrid_snapshot(self.ctx,j,z.ctypes.data,jobs.ctypes.data,values.ctypes.data,ref.ctypes.data)
        jobs[:,1]&=65535
        return z,ref,jobs,values
