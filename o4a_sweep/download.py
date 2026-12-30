"""Resume public HDF5 downloads. Verify the published checksum before accepting each file."""
import hashlib,json,os,shutil,subprocess,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from selection import W,M,read,save,digest
raw=W/'raw'
target=M/'downloads.json'
def hashed(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'md5').hexdigest()
def get(x):
    fn=x['file']; dest=raw/fn; partial=raw/(fn+'.part')
    assert dest.parent==raw and x['url'].startswith('https://gwosc.org/archive/data/O4a_4KHZ_R1/')
    if dest.exists():
        assert hashed(dest)==x['md5']
    else:
        for trial in range(5):
            assert shutil.disk_usage('.').free>205*2**30
            t=time.monotonic()
            cmd=['curl','-q','-4','-LfsS','--proto','=https','--connect-timeout','55','--max-time','500',
                 '-C','-','-o',str(partial),'-w','%{http_code} %{size_download} %{speed_download}',x['url']]
            r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            print(time.strftime('%FT%TZ',time.gmtime()),fn,trial,'rc',r.returncode,r.stdout.strip(),
                  'elapsed',round(time.monotonic()-t,3),flush=True)
            if partial.is_file() and not r.returncode and hashed(partial)==x['md5']:
                partial.rename(dest);break
            if partial.exists() and (r.returncode in (0,33) or r.stdout.strip().startswith('416')):
                if hashed(partial)==x['md5']:
                    partial.rename(dest);break
                bad=raw/(fn+'.bad-'+str(time.time_ns()))
                partial.rename(bad)
                print('Rejected temporary file',bad.name,digest(bad),flush=True)
            time.sleep(2*(1+trial))
        if not dest.is_file():raise RuntimeError(fn)
    return dict(**x,bytes=dest.stat().st_size,sha256=digest(dest))
def main():
    files=read(M/'files.json')
    done={r['file']:r for r in read(target)} if target.exists() else {}
    todo=[x for x in files if x['file'] not in done or not (raw/x['file']).is_file()]
    failed=[]
    print('START',time.strftime('%FT%TZ',time.gmtime()),len(todo),'pending',flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(get,x) for x in todo]
        for f in as_completed(futures):
            try:r=f.result()
            except Exception as exc:
                failed.append(str(exc));print('FAILED',exc,flush=True);continue
            if r['file'] in done:assert r==done[r['file']]
            done[r['file']]=r
            tmp=W/'tmp/downloads.json'
            save(tmp,[done[x['file']] for x in files if x['file'] in done])
            tmp.replace(target)
            print('ACCEPTED',len(done),len(files),r['file'],r['sha256'],flush=True)
    assert not failed and len(done)==len(files),failed
    print('DONE',time.strftime('%FT%TZ',time.gmtime()),sum(r['bytes'] for r in done.values()),flush=True)
if __name__=='__main__':main()
