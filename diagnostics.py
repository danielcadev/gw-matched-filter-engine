"""Post-hoc descriptions of the background. No feedback to cuts or masks."""
import json
from pathlib import Path
import numpy as np
from phase2_compare import records
from coincidence import stream,D
origin=json.loads(Path('hour/metadata.json').read_text())['origin']
out={}
for name in ('pycbc64','cpp32'):
    p=records(name,'raw')
    # Examine the raw high-rank tail without changing any part of the test.
    top=p[(p['s']!=0)&(p['rank']>9)]
    l=stream(name,'L1')
    h=stream(name,'H1')
    seconds,counts=np.unique(top['l']//1024,return_counts=True)
    loc=l[(l['trial']==-1)&np.isin(l['t']//1024,seconds)]
    lookup={(int(r['k']),int(r['t'])):float(r['chi']) for r in loc}
    values=[lookup[int(q['k']),int(q['l'])] for q in top]
    h_times=h['t'][(h['trial']==-1)&(h['k']==16)].astype('i8')
    residual=h_times-1283127
    offset=np.rint(residual/1024).astype('i8')
    adjacent=(abs(offset)<=200)&(abs(residual-offset*1024)<=12)
    out[name]=dict(raw_above_9=len(top),L1_GPS_second_counts=dict(zip(map(str,origin+seconds),map(int,counts))),
                   L1_chi2_range=[min(values),max(values)],L1_rejected=sum(x>3 for x in values),
                   H1_possible_partners_for_L1_tick_1283127=int(adjacent.sum()))
print(json.dumps(out,indent=2))
