"""Independent check of the long-stream coincidence code using every audit pair."""
from coincidence import candidates,cluster,SINGLE
from differences import table
from pathlib import Path
import numpy as np,json
base=Path('results')
singles=table(base/'singles.csv')
pairs=table(base/'pairs.csv')
run=json.loads((base/'run.json').read_text())
n=0
for event in run['slices']:
    name=event['event']
    live=np.zeros(512,dtype=bool)
    for t in event['blind_frames']:live[t+8:t+24]=True
    dets=[]
    for d in ('H1','L1'):
        arr=np.array([(-1,int(r['template']),int(r['tick']),float(r['snr']),float(r['chi']),float(r['reweighted']))
                      for r in singles if r['event']==name and r['detector']==d],dtype=SINGLE)
        dets.append(arr[arr['k'].argsort(kind='stable')])
    idx=candidates(*dets,live)
    seen=[]
    for s in range(-200,201):
        for mode in ('raw','veto'):
            out=cluster(*dets,idx[idx[:,0]==s],s,mode=='veto')
            for shift,k,h,l,rank in out:
                seen.append((mode,int(shift),int(k),event['origin']+int(h)/1024,event['origin']+int(l)/1024,float(rank)))
    expected=[(r['mode'],int(r['shift_s']),int(r['template']),float(r['h_gps']),float(r['l_gps']),float(r['rank']))
              for r in pairs if r['event']==name]
    assert seen==expected,name
    n+=len(seen)
print('All',n,'pairs identical in identity, order and rank (5 x 401 offsets, both modes).')
