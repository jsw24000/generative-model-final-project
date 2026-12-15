import os,shutil
from ..stage3.common import *
from ..stage3.common import Session as Base
RUN=os.environ['S4']
DEST=ROOT/'outputs/spatial_cfg'/RUN
SMALL=REPO/'results/spatial_cfg'/RUN
SMALL.mkdir(parents=True,exist_ok=True)
os.environ.update(TMPDIR=str(DEST),MPLCONFIGDIR=str(DEST/'mpl'))
class Guard(Base):
    def __enter__(self):
        self.lock=(DEST.parent/'.stage2.lock').open('w')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.start=time.monotonic()
        self.tag=f'{self.phase}_{time.time_ns()}'
        self.before=sources()
        self.count=0
        self.sample()
        self.check()
        self.monitor=threading.Thread(target=self.poll,daemon=True)
        self.monitor.start()
        return self
    def sample(self):
        gpu_guard()
        q='memory.used,utilization.gpu,temperature.gpu,power.draw,fan.speed,clocks_event_reasons.hw_slowdown,clocks_event_reasons.sw_thermal_slowdown,ecc.errors.uncorrected.volatile.total'
        a,b,c,d,e,f,g,h=[x.strip() for x in subprocess.check_output(['nvidia-smi','--query-gpu='+q,'--format=csv,noheader,nounits'],text=True,timeout=3).split(',')]
        self.gpu_time=time.monotonic()
        self.gpu_sample=dict(gpu_mib=int(a),util=int(b),temp=int(c),watts=float(d),fan=e,hw=f,thermal=g,ecc=h,free_gib=shutil.disk_usage(ROOT).free/2**30)
        r=self.snapshot()
        with (DEST/(self.tag+'.jsonl')).open('a') as file:print(json.dumps(r),file=file)
        pressure=r['host_cpu_percent']>92 or r['available_kib']<.2*r['total_kib'] or r['swap_in_pages_s']+r['swap_out_pages_s']>100
        self.count=self.count+1 if pressure else 0
        if self.count>=3 or int(c)>=80 or f!='Not Active' or g!='Not Active' or h not in ('0','[N/A]','N/A') or r['free_gib']<16 or r['rss_kib']>=32*2**20 or r['available_kib']<.1*r['total_kib'] or int(a)>32768:
            self.bad=str(r)
    def poll(self):
        try:
            while not self.stop.wait(5):
                self.sample()
                if self.bad:return
        except Exception as exc:self.bad=repr(exc)
    def check(self):
        if self.bad or time.monotonic()-self.gpu_time>12:raise RuntimeError(self.bad or 'monitor stale')
    def cool(self):
        self.check()
        if self.gpu_sample["temp"]>=71:
            while self.gpu_sample["temp"]>64:
                time.sleep(.25)
                self.check()
    def __exit__(self,kind,value,tb):
        self.stop.set();self.monitor.join(6)
        dump(DEST/(self.tag+'.json'),dict(elapsed=time.monotonic()-self.start,error=str(value),guard=self.bad,peak=torch.cuda.max_memory_allocated()/2**30 if torch.cuda.is_initialized() else 0))
        self.lock.close()
        assert self.before==sources()
        self.check()

coco=sorted([r for r in ROWS if r['group']=='coco'],key=lambda r:r['id'])
train,dev=coco[:35],coco[35:]
diag=[r for r in ROWS if r['group']=='diagnostic']
def split(r):return 'fit' if r in train else 'dev' if r in dev else r['group']
def read(p):return json.loads(p.read_text())
def bands4(x):
    z=tensor_map(x.float())
    f=torch.fft.fftfreq(64,device=x.device)
    radius=torch.hypot(f[:,None],f[None,:])
    masks=torch.stack([radius<.125,(radius>=.125)&(radius<.25),radius>=.25])
    return latent_map(torch.fft.ifft2(torch.fft.fft2(z)[:,None]*masks[:,None]).real.flatten(0,1)).reshape(len(x),3,4,128,128)
def solver():
    from diffusers import DPMSolverMultistepScheduler
    s=DPMSolverMultistepScheduler.from_pretrained(read(ROOT/'manifests/model.json')['path'],subfolder='scheduler',local_files_only=True)
    s.set_timesteps(20,device='cuda')
    return s
def advance(s,e,x):return s.step(e,s.timesteps[s.step_index or 0],x,return_dict=False)[0]

def weights():
    return {k:torch.tensor(v,device='cuda',dtype=torch.float32) for k,v in read(DEST/'coeff.json').items()}
def predict(method,t,c,hist,W):
    if method=='P0':return torch.zeros_like(c)
    s,g,cs=hist[-1]
    if method=='P1':return g
    if method=='P4':return g if len(hist)<2 else g+(g-hist[-2][1])*(t-s)/(s-hist[-2][0])
    if method=='P8' and (len(hist)<2 or hist[-2][0]!=s-1):method='P7'
    w=W[f'{method}_{t}_{s}']
    if method=='P2':return w[0,0]*g
    if method=='P6':return w[0,0]*g+w[0,2]*(c-cs)
    factors=[g]
    if method=='P8':factors.append(g-hist[-2][1])
    if method!='P3':factors.append(c-cs)
    if method=='P3':w=w[:,:1]
    elif method=='P7':w=w[:,::2]
    return torch.einsum('bi,ibchw->chw',w,bands4(torch.cat(factors)))[None]
