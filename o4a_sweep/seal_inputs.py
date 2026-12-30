"""Build a portable SHA-256 manifest and check the frozen observation schedule."""
from selection import read,save,digest,W,M,DETS,joint
def main():
    files=read(M/'files.json')
    verified=read(M/'downloads.json')
    assert len(verified)==len(files)==50
    lines=[]
    for request,item in zip(files,verified):
        assert all(item[k]==v for k,v in request.items())
        path=W/'raw'/item['file']
        assert path.stat().st_size==item['bytes']>0 and path.is_file() and not path.is_symlink()
        lines.append(item['sha256']+'  '+str(path)+'\n')
    intervals=joint()
    hours=read(M/'hours.json')
    assert len(hours)==24
    assert all(any(a<=h['read_gps']<h['read_gps']+3616<=b for a,b in intervals) for h in hours)
    assert sum(h['end_gps']-h['start_gps'] for h in hours)==86400
    catalogs={}
    for name in ('catalog','GWTC-4.1','GWTC'):
        file=M/(name+'.json')
        if not file.is_file():continue
        cat=read(file)['events']
        events={k:e['GPS'] for k,e in cat.items() if any(h['start_gps']<=e['GPS']<h['end_gps'] for h in hours)}
        catalogs[name]=dict(sha256=digest(file),count=len(cat),events=events)
    save(M/'crosscheck.json',catalogs)
    text=''.join(lines)
    f=W/'inputs.sha256'
    if f.exists():assert f.read_text()==text
    else:f.write_text(text)
    print('Inputs',len(verified),sum(x['bytes'] for x in verified),'bytes',digest(f))
    print(catalogs)
if __name__=='__main__':main()
