"""Stage 3 paths; reuse Stage 2 safety policy without changing its sources."""
from ..stage2.common import *
from ..core.runtime import save_pt as _save_pt, generate, decode

RUN = os.environ.get('SPATIAL_CFG_STAGE3_RUN', 'stage3_20261213_v1')
DEST = ROOT/'outputs/spatial_cfg'/RUN
SMALL = REPO/'results/spatial_cfg'/RUN
PREVIOUS = ROOT/'outputs/spatial_cfg/stage2_20261212_v1'
PILOT = MECHANISM
STUDY = json.loads((Path(__file__).parent/'configs/study.json').read_text())

def tensor_map(x):
    t=patchify(x)
    return t.transpose(1,2).reshape(x.shape[0],16,64,64)

def latent_map(x):
    return unpatchify(x.flatten(2).transpose(1,2))

def save_pt(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    return _save_pt(path,value)


def save_image(image,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.png.tmp');image.save(tmp,format='PNG',compress_level=1);tmp.replace(path)


class Session:
    """One experiment process; a lightweight /proc-only monitor is the sole thread."""
    def __init__(self,phase): self.phase=phase; self.stop=threading.Event();self.bad=None;self.last=None
    def __enter__(self):
        DEST.mkdir(parents=True,exist_ok=True); SMALL.mkdir(parents=True,exist_ok=True)
        self.lock=(ROOT/'outputs/spatial_cfg/.stage2.lock').open('w')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: os.nice(10)
        except OSError: pass
        # Bound our own scheduling footprint, without changing another process.
        available=sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0,available[:4])
        self.start=time.monotonic();self.before=sources();self.check()
        if not (DEST/'study_config.json').exists():dump(DEST/'study_config.json',STUDY)
        if not (DEST/'config.json').exists():
            dump(DEST/'config.json',{'run':RUN,'source_run':str(OLD),'baseline':CONFIG,
                'mechanism_ids':[r['id'] for r in MECHANISM],'feature_tap':'zero-based block output',
                'threads':2,'interop_threads':1,'affinity':sorted(os.sched_getaffinity(0)),
                'sources_before':self.before,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
        self.monitor=threading.Thread(target=self.poll,daemon=True,name='resource-monitor');self.monitor.start()
        return self
    def snapshot(self):
        mem={k:int(v.split()[0]) for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
        status={k:v.strip() for k,v in (line.split(':',1) for line in Path('/proc/self/status').read_text().splitlines())}
        cpu=[int(v) for v in Path('/proc/stat').read_text().splitlines()[0].split()[1:]]
        vm=dict(line.split() for line in Path('/proc/vmstat').read_text().splitlines())
        now=(time.monotonic(),cpu,int(vm['pswpin']),int(vm['pswpout']),time.process_time())
        busy=swapin=swapout=process_cpu=0.
        if self.last:
            seconds=max(now[0]-self.last[0],.001); delta=sum(cpu)-sum(self.last[1]);idle=cpu[3]+cpu[4]-self.last[1][3]-self.last[1][4]
            busy=100*(1-idle/max(delta,1));swapin=(now[2]-self.last[2])/seconds;swapout=(now[3]-self.last[3])/seconds
            process_cpu=100*(now[4]-self.last[4])/seconds
        self.last=now
        if not hasattr(self,'gpu_sample') or now[0]-getattr(self,'gpu_time',0)>15:
            try:
                values=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=5).strip().split(',')
                self.gpu_sample={'gpu_memory_used_mib':int(values[0]),'gpu_utilization_percent':int(values[1])};self.gpu_time=now[0]
            except (OSError,subprocess.SubprocessError,ValueError):self.gpu_sample={}
        return {**self.gpu_sample,'elapsed_s':round(now[0]-self.start,2),'phase':self.phase,'pid':os.getpid(),
            'host_cpu_percent':busy,'process_cpu_percent':process_cpu,'threads':int(status['Threads']),
            'rss_kib':int(status['VmRSS'].split()[0]),'available_kib':mem['MemAvailable'],
            'total_kib':mem['MemTotal'],'swap_used_kib':mem['SwapTotal']-mem['SwapFree'],
            'swap_in_pages_s':swapin,'swap_out_pages_s':swapout}
    def poll(self):
        records=[];bad_count=0
        while not self.stop.is_set():
            row=self.snapshot();records.append(row)
            danger=row['host_cpu_percent']>92 or row['available_kib']<row['total_kib']*.20 or row['swap_in_pages_s']+row['swap_out_pages_s']>100
            bad_count=bad_count+1 if danger else 0
            if bad_count>=3: self.bad='Sustained host resource pressure'
            csvwrite(DEST/f'resources_{self.phase}.csv',records)
            self.stop.wait(5)
    def check(self):
        if self.bad: raise RuntimeError(self.bad+'; stopping at saved work unit')
        gpu_guard()
    def __exit__(self,kind,value,tb):
        self.stop.set(); self.monitor.join(timeout=6)
        after=sources();assert after==self.before,'Immutable baseline or installed sources changed'
        dump(DEST/f'{self.phase}_status.json',{'status':'complete' if kind is None else 'failed',
             'error':None if value is None else str(value),'elapsed_s':time.monotonic()-self.start,
             'sources_unchanged':True,'torch_threads':torch.get_num_threads(),
             'torch_interop_threads':torch.get_num_interop_threads(),
             'cuda_peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3 if torch.cuda.is_initialized() else 0})
        self.lock.close()
