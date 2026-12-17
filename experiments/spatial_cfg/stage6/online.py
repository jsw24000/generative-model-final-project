"""One shared 2x2 map per interval, implemented at native block boundaries."""
from .base import *
from ..stage5.online import Session5
import resource

class Map:
    def __init__(self,x,k):
        batch=x.shape[0]
        ids=groups(torch.arange(4096,device=x.device).view(1,-1,1)).view(1024,4)
        order=x.argsort(-1)
        self.merged=order[:,:k]
        self.pack=ids[order].reshape(batch,4096)
        restore=torch.cat([torch.arange(k,device=x.device).repeat_interleave(4),torch.arange(k,4096-3*k,device=x.device)])
        self.inverse=torch.empty_like(self.pack).scatter_(1,self.pack,restore.expand_as(self.pack))
        self.k=k
    def get(self,z,ix):
        if len(ix)==1:return z.index_select(1,ix[0])
        return z.gather(1,ix.unsqueeze(-1).expand(-1,-1,z.shape[-1]))
    def merge(self,h):
        z=self.get(h,self.pack);k=self.k
        pooled=z[:,:4*k].reshape(len(h),k,4,-1).mean(2)
        return torch.cat([pooled,z[:,4*k:]],1)
    def restore(self,z):return self.get(z,self.inverse)
    def recover(self,h,x,y,res):
        if res:return (h.float()+self.restore(y.float()-x.float())).to(h.dtype)
        return self.restore(y)

class Merge:
    def __init__(self,pipe,row,cfg,mode,t=0):
        self.blocks=pipe.transformer.transformer_blocks;self.row=row;self.cfg=cfg
        self.mode=mode;self.t=t;self.handles=[];self.cost=[];self.maps=[];self.shapes=[];self.checks=[]
    def mark(self,k):
        if self.mode=='profile':self.cost.append((k,events()))
    def enter(self,module,args):
        h=args[0];c=self.cfg
        self.active=self.t not in c['skip'] and c['p']>0
        if not self.active:return
        assert h.shape[1:]==(4096,1152)
        self.mark('begin')
        if c.get('independent'):x=var(h)
        elif len(h)==1:x=var(h)
        else:x=score(h,c['score'],rng6(self.row,self.t) if c['score']==0 else None)
        self.mark('score')
        self.map=Map(x,int(1024*c['p']));self.mark('sort')
        self.h=h;self.x=self.map.merge(h)
        self.mark('merge')
        if self.mode=='diag':
            self.maps.append(dict(t=self.t,merged=self.map.merged.cpu(),vc=var(h[1:]).cpu(),vd=var(h[1:].float()-h[:1]).cpu()))
        if self.mode=='check':
            self.checks.extend([v.abs().amax() for v in [h,self.x]])
        return (self.x,)+args[1:]
    def leave(self,module,args,out):
        self.t+=1
        if not self.active:return
        self.mark('blocks')
        y=self.map.recover(self.h,self.x,out,self.cfg['res'])
        self.mark('restore')
        if self.mode=='check':
            self.y=y;self.checks.extend([v.abs().amax() for v in [out,y]])
        return y
    def __enter__(self):
        if 'p' in self.cfg:
            self.handles=[self.blocks[self.cfg['a']].register_forward_pre_hook(self.enter),self.blocks[self.cfg['b']-1].register_forward_hook(self.leave)]
        if self.mode=='check':
            for block in self.blocks:
                self.handles.append(block.register_forward_pre_hook(lambda m,a:self.shapes.append(list(a[0].shape))))
        return self
    def __exit__(self,*a):
        for h in self.handles:h.remove()

def sample(pipe,row,cfg,w,g,mode='image'):
    g.ready();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with Merge(pipe,row,cfg,mode) as merge,Session5(pipe,cfg,w,g,mode) as state:
        decoded=[]
        hook=None if mode in ('time','profile') else pipe.vae.decoder.register_forward_hook(lambda m,a,o:decoded.append(o.detach().abs().amax()))
        try:image=gen(pipe,row,cfg['n'],'pil')[0]
        finally:
            if hook:hook.remove()
    torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    if state.valid:assert torch.stack(state.valid).all()
    assert [i for i,(b,h) in enumerate(state.calls) if b==2]==cfg['ix'] and state.i==cfg['n']
    tokens=0;lengths=[]
    for t,(batch,h) in enumerate(state.calls):
        k=int(cfg.get('p',0)*1024) if t not in cfg.get('skip',[]) else 0
        lengths.extend([4096-3*k if cfg.get('a',0)<=j<cfg.get('b',0) else 4096 for j in range(28)])
        tokens+=batch*sum(lengths[-28:])
    log=dict(**cfg,id=row['id'],calls=state.calls,tokens=tokens,seconds=seconds,denoiser=state.start.elapsed_time(state.end)/1000,
             peak=torch.cuda.max_memory_allocated()/2**30,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    if hook:
        peak=float(decoded[0]);log['finite_decoder']=bool(np.isfinite(peak));log['decoder_abs']=peak if np.isfinite(peak) else None
    if mode!='time':log['initial']=hashlib.sha256(state.initial.cpu().numpy().tobytes()).hexdigest()
    if mode=='check':
        assert [v[1] for v in merge.shapes]==lengths
        log['shapes']=merge.shapes
        if merge.checks:
            log['max_abs']=float(torch.stack(merge.checks).max());assert log['max_abs']<65504
    if mode=='profile':
        for (_,prev),(key,end) in zip(merge.cost,merge.cost[1:]):
            log[key+'_ms']=log.get(key+'_ms',0)+prev.elapsed_time(end)
        log['predict']=sum(a.elapsed_time(b) for flag,a,b in state.prof if not flag)
    return image,merge.maps,log
