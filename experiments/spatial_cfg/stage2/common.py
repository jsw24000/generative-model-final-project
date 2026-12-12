"""Bounded single-process execution, atomic artifacts and FP32 reductions."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import torch
import torch.nn.functional as F
from ..core.runtime import REPO, data_root, gpu_guard, load_pipeline, write_json
from ..core.spatial import grid, patchify, recover, unpatchify, field_metrics

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
ROOT = data_root(min_free_gib=15)
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  MPLCONFIGDIR=str(ROOT/'cache/matplotlib'))
OLD = ROOT/'outputs/spatial_cfg/exploratory_20261210_v1'
RUN = os.environ.get('SPATIAL_CFG_STAGE2_RUN', 'stage2_20261212_v1')
DEST = ROOT/'outputs/spatial_cfg'/RUN
SMALL = REPO/'results/spatial_cfg'/RUN
CONFIG = json.loads((OLD/'config.json').read_text())
STUDY = json.loads((Path(__file__).parent/'configs/study.json').read_text())
ROWS = CONFIG['prompts']
MECHANISM = [r for r in ROWS if r['group']=='coco'][:STUDY['mechanism_coco']]+[r for r in ROWS if r['group']=='diagnostic'][:STUDY['mechanism_diagnostic']]
LAYERS = STUDY['representative_layers']
STEPS = STUDY['representative_steps']


def dump(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def csvwrite(path, rows):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: return
    temporary=path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def trace(row):
    return torch.load(OLD/'samples'/row['id']/'trajectory.pt', weights_only=True)


def identity(row, step=None):
    out={k:row[k] for k in ['id','base_id','group']}
    if step is not None: out['step']=step
    return out


def metrics(a,b,prefix=''):
    return {prefix+k:float(v[0]) for k,v in field_metrics(a,b).items()}


def scalar(x):
    return float(x.float())


def ratio(a,b):
    return scalar(a.float().norm()/b.float().norm().clamp_min(1e-8))


def cosine(a,b):
    a,b=a.float().flatten(),b.float().flatten()
    return scalar((a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-12))


def spectrum(tokens):
    # tokens [B,4096,D]; stream only the current layer, sum channels on GPU.
    x=tokens.float().transpose(1,2).reshape(tokens.shape[0],-1,64,64)
    p=torch.fft.fft2(x,norm='ortho').abs().square().sum(1)
    f=torch.fft.fftfreq(64,device=x.device)
    r=(f[:,None].square()+f[None,:].square()).sqrt()
    total=p.sum((1,2)).clamp_min(1e-12)
    return {k:scalar((p[:,mask].sum(1)/total)[0]) for k,mask in
            [('low',r<.125),('mid',(r>=.125)&(r<.25)),('high',r>=.25)]}


def bands(tokens):
    x=tokens.float().transpose(1,2).reshape(tokens.shape[0],-1,64,64)
    f=torch.fft.fftfreq(64,device=x.device)
    mask=(f[:,None].square()+f[None,:].square()).sqrt()<.25
    low=torch.fft.ifft2(torch.fft.fft2(x)*mask).real.flatten(2).transpose(1,2)
    return low, tokens.float()-low


def band_errors(a,b):
    x=(a-b).float().transpose(1,2).reshape(a.shape[0],-1,64,64)
    power=torch.fft.fft2(x,norm='ortho').abs().square().sum(1)
    f=torch.fft.fftfreq(64,device=a.device)
    r=(f[:,None].square()+f[None,:].square()).sqrt()
    denominator=a.float().square().sum().clamp_min(1e-12)
    return {k+'_error_energy_over_g':scalar(power[:,mask].sum()/denominator)
            for k,mask in [('low',r<.125),('mid',(r>=.125)&(r<.25)),('high',r>=.25)]}


def sources():
    paths=[REPO/'scripts/infer.py',REPO/'scripts/project_paths.py',REPO/'requirements.txt']
    paths+=list((REPO/'experiments/spatial_cfg/core').glob('*.py'))
    installed=Path(torch.__file__).parent.parent/'diffusers'
    paths += [installed/'models/attention.py', installed/'models/attention_processor.py',
              installed/'models/embeddings.py', installed/'models/transformers/pixart_transformer_2d.py',
              installed/'pipelines/pixart_alpha/pipeline_pixart_sigma.py']
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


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
        if not (DEST/'config.json').exists():
            dump(DEST/'config.json',{'run':RUN,'source_run':str(OLD),'baseline':CONFIG,
                'mechanism_ids':[r['id'] for r in MECHANISM],'anchor_side':32,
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
