"""Keep new workers out of a memory-pressure spike. Never pause a timed loop."""
from pathlib import Path
import sys,time,shutil
def wait_for_memory(mib):
    delayed=False
    while True:
        assert shutil.disk_usage('.').free>105*2**30
        mem=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))/1024
        full=float(Path('/proc/pressure/memory').read_text().splitlines()[1].split()[1].split('=')[1])
        if mem>=mib and full<15:
            if delayed:print(time.strftime('%FT%T'),'Resumed',round(mem),'MiB, full PSI avg10',full,file=sys.stderr,flush=True)
            return
        if not delayed:print(time.strftime('%FT%T'),'Waiting for memory',round(mem),'MiB, full PSI avg10',full,file=sys.stderr,flush=True)
        delayed=True
        time.sleep(12)
