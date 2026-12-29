"""Check both sides of the chi-square cut on the production HIP code outside timing."""
import numpy as np
from device import Device
from engines import M,N
from numeric import bounds
from summary import save
from pathlib import Path

def test():
    bank=np.load('hour/bank.npy',mmap_mode='r')[:15]
    p=np.load('hour/H1_psd.npy')
    g=Device.from_bank(bank,p)
    # Zero product gives residual = -w_j z and thus c = |z|²/14.
    x=np.zeros(M,np.complex128)
    z=np.zeros((15,N),np.complex128)
    at=np.array([8192,8704,9216,9728])
    targets=np.array([3.-1e-9,3.+1e-9,2.,4.])
    amp=np.sqrt(14.*targets)
    z[:,at]=amp
    h,flags=g.frame(x,0,synthetic=z)
    expected=np.tile(targets,len(bank))
    assert np.array_equal(h['t'],np.tile(at,len(bank)))
    assert np.array_equal(flags,expected>3)
    assert np.array_equal(flags,h['chi']>3)
    want_rw=np.tile(amp*((1.+targets**3)/2.)**(-1./6.),len(bank))
    data=dict(count=len(h),reject=int(flags.sum()),min_rejected=float(h['chi'][flags==1].min()),
              max_accepted=float(h['chi'][flags==0].max()))
    for field,q in [('snr',np.tile(amp,len(bank))),('chi',expected),('rw',want_rw)]:
        atol,rtol=bounds(64,field=='chi')
        delta=abs(h[field]-q)
        assert np.all(delta<=atol+rtol*abs(q))
        data[field+'_max_abs']=float(delta.max())
    z[2,9501]=np.nan
    try:g.frame(x,0,synthetic=z)
    except ArithmeticError:data['nonfinite_rejected']=True
    else:raise AssertionError('nonfinite lag accepted')
    g.close()
    save(Path('phase5/veto_boundary.json'),data)
    print(data)
if __name__=='__main__':test()
