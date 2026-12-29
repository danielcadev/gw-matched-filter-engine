"""Feed independently measured trigger lists through the copied locked pipeline."""
from pathlib import Path
import hashlib
import numpy as np
from compare import a,NAMES,Stats,Validator
from replay_check import efficiency
D=Path('phase1')
stats=Stats()
cache={}
def key(arr):
    return hashlib.sha256(np.ascontiguousarray(arr)).digest()
class AllFilters:
    def __init__(self,bank,psd):
        self.id=key(psd)
        self.val=Validator(bank,psd,stats,self.id.hex()[:12])
        self.norm=self.val.norm
    def triggers(self,x,t):
        item=(self.id,t,key(x))
        assert item not in cache
        streams=self.val.run(x,t,len(cache),full_direct=True)
        cache[item]=streams
        return streams['pycbc64']
class Saved:
    def __init__(self,bank,psd):
        self.id=key(psd)
        self.norm=weights(bank,psd)
    def triggers(self,x,t):
        return cache[self.id,t,key(x)][name]

if __name__=='__main__':
    from engines import weights
    for name in NAMES:
        print(name,flush=True)
        a.Filter=AllFilters if name=='pycbc64' else Saved
        a.OUT=D/name
        a.main()
        efficiency()
        stats.save(D/'numeric.json')
    print('Distinct spectra:',len(cache))
    print('Failed samples:',{k:v['bad'] for k,v in stats.data.items()})
