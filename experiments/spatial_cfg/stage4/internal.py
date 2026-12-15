"""Keep every residual position. Only the U rows passed to selected FFNs are reduced."""
from .features import *
from .online import Online

def params(j,co,device):
    # Nearest calibrated representative, fixed before downstream evaluation.
    near=min(layers,key=lambda i:abs(i-j))
    return co[f'{near}_ff']

def partial(m,x,text,t,mask,cfg,cache,fresh,co,audit=None,events=None):
    h,mod,emb,tx,ma=prepare(m,x,text,t,mask)
    a,b=cfg.get('interval',[-1,-1])
    chosen=cfg.get('layers',[])
    mode=cfg.get('internal','M3')
    n=cfg.get('tokens',0)
    for j,block in enumerate(m.transformer_blocks):
        if a<=j<b:
            if j==a:begin=h
            if fresh:
                h=blockcall(block,h,mod,tx,ma)
                if j==b-1:
                    residual=h.float() if a==0 else h.float()-begin.float()
                    cache[a]=residual[:1]-residual[1:]
            else:
                h=blockcall(block,h[-1:],mod[1:],tx[1:],ma[1:])
                if j==b-1:
                    u=h.float()+cache[a]
                    if a:u=u+(begin[:1].float()-begin[1:].float())
                    h=torch.cat([u.half(),h])
            continue
        if not fresh and n==4096 and j in chosen:
            h=blockcall(block,h,mod,tx,ma)
            if audit is not None:audit.append((j,4096,h.shape[1]))
            continue
        if j not in chosen:
            h=blockcall(block,h,mod,tx,ma)
            continue
        z,y,gate,*_=pre_ff(block,h,mod,tx,ma)
        if events is not None:
            def mark():
                e=torch.cuda.Event(enable_timing=True);e.record();return e
            start=mark()
        if fresh or n==4096:
            value=gate*block.ff(y)
            u,c=value.float().chunk(2)
            if fresh:
                if mode=='M1':cache[j]=(u.clone(),)
                elif mode!='M2':cache[j]=(u-c,c.clone()) if mode=='M5' else (u-c,)
            if events is not None:events.append(('write' if fresh else 'full',start,mark()))
        else:
            c=(gate[1:]*block.ff(y[1:])).float()
            if events is not None:begin_read=mark()
            if mode=='M1':u=cache[j][0].clone()
            elif mode=='M2':u=c.clone()
            elif mode=='M3':u=c+cache[j][0]
            else:
                alpha,beta,gamma=params(j,co,x.device)
                u=c+alpha*cache[j][0] if mode=='M4' else c+beta*cache[j][0]+gamma*(c-cache[j][1])
            if events is not None:events.append(('read',begin_read,mark()))
            if n:
                if events is not None:select=mark()
                score=cache[j][0].square().sum(-1)
                if cfg.get('selector')=='conditional':score=(c-cache[j][1]).square().sum(-1)
                idx=score.topk(n,sorted=False).indices[0]
                if events is not None:events.append(('selection',select,mark()))
                tokens=y[:1].index_select(1,idx)
                assert tokens.shape==(1,n,1152)
                exact=gate[:1]*block.ff(tokens)
                u.index_copy_(1,idx,exact.float())
                if audit is not None:assert len(idx.unique())==n and int(idx.max())<4096
            value=torch.cat([u.half(),c.half()])
            if events is not None:events.append(('partial',start,mark()))
        if audit is not None:audit.append((j,4096 if fresh else n,y.shape[1]))
        h=z+value
    return unpatchify(finish(m,h,emb))

class Internal(Online):
    def __init__(self,pipe,cfg,W,profile=False):
        super().__init__(pipe,cfg,W,profile)
        self.memory={};self.cost=[]
    def forward(self,x,*args,**kw):
        if not self.i:
            self.start=torch.cuda.Event(enable_timing=True);self.start.record()
        fresh=self.i in self.cfg['refresh']
        self.calls.append(int(fresh));self.override=None
        raw=partial(self.pipe.transformer,x,kw['encoder_hidden_states'],kw['timestep'],kw['encoder_attention_mask'],
            self.cfg,self.memory,fresh,self.W['internal'],events=self.cost if self.profile else None)
        if self.i==0:
            self.cache=sum(z.numel()*z.element_size() for v in self.memory.values() for z in (v if isinstance(v,tuple) else [v]))
        return (raw,)
