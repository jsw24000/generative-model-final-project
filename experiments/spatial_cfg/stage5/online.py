from .base import *
from ..stage3.e12_closed_loop import gen

def decompose(x,m):
    if m=='P3':return tuple(bands4(x).unbind(1))
    if m.startswith(('F','Equal','Deg')) or m=='Reverse':
        z=tensor_map(x);f=torch.fft.fftfreq(64,device=x.device)
        low=latent_map(torch.fft.ifft2(torch.fft.fft2(z)*(torch.hypot(f[:,None],f[None,:])<.125)).real)
        return low,x-low
    return (x,)

def predict(m,t,h,w):
    s,b=h[-1]
    if m in ('Cutoff','AltZero'):return torch.zeros_like(b[0])
    if m=='Cache2':return b[0]
    if m in ('P2','P3'):return sum(x*a for x,a in zip(b,w[f'{m}_{t}_{s}']))
    def delta(i):
        if len(h)<2:return 0.
        r,old=h[-2]
        return ((t-s)/(s-r))*(b[i]-old[i])
    if m in ('Extrapolate2','Uhalf'):return b[0]+(1 if m=='Extrapolate2' else .5)*delta(0)
    l,u=b
    if m=='Reverse':return .5*l+u+.5*delta(1)
    key={'EqualNorm':'F1','Equal0':'F0','Equal2':'F2'}.get(m,m)
    eta,gamma={'F0':(0,.5),'F1':(.5,.5),'F2':(.5,1),'DegCache':(0,1),'DegExtra':(1,1)}[key]
    v=l+eta*delta(0)+gamma*u
    if key=='DegExtra':v=v+delta(1)
    if m.startswith('Equal'):
        x=l+u
        return x*(v.norm()/x.norm().clamp_min(1e-12))
    return v

def coeff(n):
    if n==20:return {k:[v[0][0]] for k,v in read(PRE/'coeff.json').items() if k.startswith('P2_')}
    p=SMALL/f'fit{n}.json'
    return read(p) if p.exists() else {}

class Session5:
    def __init__(self,pipe,cfg,w,guard,mode):
        self.p=pipe;self.cfg=cfg;self.w=w;self.guard=guard;self.mode=mode
        self.i=0;self.hist=[];self.calls=[];self.tape=[];self.prof=[];self.valid=[]
    def __enter__(self):
        self.orig=self.p.transformer.forward;self.step=self.p.scheduler.step
        self.p.transformer.forward=self.forward;self.p.scheduler.step=self.update
        return self
    def __exit__(self,*a):
        self.p.transformer.forward=self.orig;self.p.scheduler.step=self.step
    def forward(self,x,*a,**kw):
        self.guard.check()
        t=self.i;m=self.cfg['m'];refresh=t in self.cfg['ix']
        assert len(self.calls)==t and x.shape[0]==2
        if not t:
            self.start=events()
            if self.mode!='time':self.initial=x[:1].clone()
        if not refresh:
            x=x[1:];kw={**kw,**{k:kw[k][1:] for k in ['encoder_hidden_states','encoder_attention_mask','timestep']}}
        self.calls.append((len(x),[j for j,_ in self.hist]))
        raw=self.orig(x,*a,**kw)[0]
        assert raw.shape==(len(x),8,128,128)
        if self.mode=='profile':begin=events()
        self.override=None
        if refresh:
            if m!='Full' or self.mode=='teacher':
                g=raw[1:,:4].float()-raw[:1,:4].float()
                if self.mode=='teacher':self.tape.append((x[:1],raw[1:,:4],g))
                self.hist=(self.hist+[(t,decompose(g,m))])[-2:]
            if self.mode=='teacher':self.truth=raw[:1,:4]+4.5*(raw[1:,:4]-raw[:1,:4])
        else:
            self.override=(raw[:,:4].float()+3.5*predict(m,t,self.hist,self.w)).half()
            raw=torch.cat([raw,raw])
        if self.mode=='profile':self.prof.append((refresh,begin,events()))
        return (raw,)
    def update(self,e,t,x,*a,**kw):
        self.guard.check()
        if self.override is not None:e=self.override
        if self.mode=='teacher':
            assert torch.equal(e,self.truth)
            self.tape[-1]+= (e,)
        if self.mode not in ('time','profile'):self.valid.append(e.isfinite().all())
        y=self.step(e,t,x,*a,**kw)
        self.i+=1
        if self.i==self.cfg['n']:
            self.end=events()
            if self.valid:self.valid.append(y[0].isfinite().all())
        return y

def sample(pipe,row,cfg,w,g,mode='image'):
    g.ready()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    a=time.perf_counter()
    with Session5(pipe,cfg,w,g,mode) as state:
        img=gen(pipe,row,cfg['n'],'latent' if mode in ('teacher','latent') else 'pil')
    torch.cuda.synchronize()
    sec=time.perf_counter()-a
    assert state.i==cfg['n'] and [i for i,(b,h) in enumerate(state.calls) if b==2]==cfg['ix']
    if state.valid:assert torch.stack(state.valid).all()
    log=dict(id=row['id'],seconds=sec,denoiser=state.start.elapsed_time(state.end)/1000,peak=torch.cuda.max_memory_allocated()/2**30,**cfg,calls=state.calls)
    if mode!='time':log['initial']=hashlib.sha256(state.initial.cpu().numpy().tobytes()).hexdigest()
    if mode=='profile':
        for k in [True,False]:log['refresh_ms' if k else 'predict_ms']=sum(a.elapsed_time(b) for flag,a,b in state.prof if flag==k)
    return (img[0] if isinstance(img,list) else img),state,log
