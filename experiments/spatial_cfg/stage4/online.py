"""No trajectory input. Algorithm state lasts exactly one pipeline invocation."""
from .common import *
from ..stage3.e12_closed_loop import gen
from contextlib import nullcontext
class Online:
    def __init__(self,pipe,cfg,W,profile=False):
        self.pipe=pipe;self.cfg=cfg;self.W=W;self.profile=profile
        self.i=0;self.history=[];self.calls=[];self.events=[];self.cache=0
    def __enter__(self):
        m=self.pipe.transformer
        self.orig=m.forward;self.step=self.pipe.scheduler.step
        m.forward=self.forward;self.pipe.scheduler.step=self.update
        return self
    def __exit__(self,*args):
        self.pipe.transformer.forward=self.orig;self.pipe.scheduler.step=self.step
    def forward(self,x,*args,**kw):
        i=self.i;method=self.cfg.get('method','P0')
        active=i in self.cfg.get('refresh',range(20))
        self.override=None
        if i==0:
            self.start=torch.cuda.Event(enable_timing=True);self.start.record()
        if active:
            raw=self.orig(x,*args,**kw)[0]
            if method!='P0' or 'scale' in self.cfg:
                c=raw[1:,:4].float();g=c-raw[:1,:4].float()
                self.history=(self.history+[(i,g,c)])[-2:]
                self.cache=max(self.cache,len(self.history)*2*g.numel()*4)
                if self.cfg.get('scale')=='boost':self.override=(c+3.6*g).half()
        else:
            one={**kw,**{k:kw[k][1:] for k in ('encoder_hidden_states','encoder_attention_mask','timestep')}}
            a=self.orig(x[1:],*args,**one)[0];c=a[:,:4].float()
            if self.profile:
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
            gh=predict(method,i,c,self.history,self.W)
            if self.profile:
                end.record();self.events.append((start,end))
            scale=3.5 if self.cfg.get('scale')!='stage' else (3.6 if i<10 else 3.4)
            self.override=(c+scale*gh).half();raw=torch.cat([a,a])
        self.calls.append(int(active))
        return (raw,)
    def update(self,output,t,x,*args,**kw):
        y=self.step(output if self.override is None else self.override,t,x,*args,**kw)
        self.i+=1
        if self.i==self.cfg.get('steps',20):
            self.end=torch.cuda.Event(enable_timing=True);self.end.record()
        return y

def context(pipe,cfg,W,profile=False):
    if 'internal' in cfg:
        from .internal import Internal
        return Internal(pipe,cfg,W,profile)
    return Online(pipe,cfg,W,profile)

def sample(pipe,row,cfg,W,profile=False):
    with context(pipe,cfg,W,profile) as state:
        result=gen(pipe,row,cfg.get('steps',20),'pil')[0]
    assert len(state.calls)==cfg.get('steps',20)
    assert sum(state.calls)==len(cfg.get('refresh',range(cfg.get('steps',20))))
    return result,state

def generate_set(guard,pipe,group,rows,plans,W):
    # Deduplicate only exactly identical plans on the same image and seed.
    for i,row in enumerate(rows):
        folder=DEST/'images'/group/row['id'];folder.mkdir(parents=True,exist_ok=True)
        seen={}
        for name,cfg in plans.items():
            p=folder/(name+'.png');meta=p.with_suffix('.json')
            key=json.dumps(cfg,sort_keys=True)
            source=seen.get(key)
            seen[key]=p
            if p.exists() and meta.exists():
                assert read(meta)['config']==cfg
                continue
            guard.cool()
            if source is None and row in ROWS and name=='full20':source=OLD/'samples'/row['id']/'baseline.png'
            if source is None and group=='development':
                screen=DEST/'images/screen'/row['id']/(name+'.png')
                if screen.exists() and read(screen.with_suffix('.json'))['config']==cfg:source=screen
            if source:
                if not p.exists():p.symlink_to(source.resolve())
                info=dict(reuse=str(source))
            else:
                image,state=sample(pipe,row,cfg,W)
                save_image(image,p)
                info=dict(calls=state.calls,cache=state.cache)
            dump(meta,dict(config=cfg,**info))
        print(group,i,row['id'])

def run(guard,group):
    pipe=load_pipeline(ROOT);W=weights()
    plans=read(SMALL/(group+'_plans.json' if group=='fresh' else group+'.json'))
    if (SMALL/'feature_coeff.json').exists():W['internal']=read(SMALL/'feature_coeff.json')
    if group=='screen':
        for i,row in enumerate(dev[:6]):
            # Complete factorial on first two, common scheduling and estimator controls on four more.
            subset={k:v for k,v in plans.items() if i<2 or
                (k.endswith(('_P0','_P8')) and ('10_' in k or '12_' in k)) or
                k.startswith(('prefix','dp'))}
            generate_set(guard,pipe,group,[row],subset,W)
    else:
        rows={'development':dev,'diagnostic':diag,'fresh':read(SMALL/'fresh.json') if (SMALL/'fresh.json').exists() else []}
        generate_set(guard,pipe,group,rows[group],plans,W)
