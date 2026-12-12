"""Full C plus ONE sparse U: cheaper C-share/asymmetric context controls.

Unlike matched propagation, these controls do not need an extra sparse C.
This makes the context baseline cost comparison fair to the simpler method.
"""
from .model import *


class ContextUForward:
    def __init__(self,m,mode='cshare',side=32):self.m,self.mode,self.side=m,mode,side
    def __call__(self,x,text,t,mask):
        m=self.m
        hc,mc,ec,tc,ac=prepare(m,x[1:],text[1:],t[1:],mask[1:])
        hu,mu,eu,tu,au=prepare(m,x[:1],text[:1],t[:1],mask[:1])
        coords,idx=grid(self.side,device=x.device);hu=hu[:,idx]
        for b in m.transformer_blocks:
            reference=hc;hc=blockcall(b,hc,mc,tc,ac)
            if self.mode=='cshare':context=reference.clone();context[:,idx]=hu
            else:context=reference+recover((hu-reference[:,idx]).float(),coords).half()
            old=b.attn1.forward
            def attention(norm_query,*args,**kwargs):
                return old(norm_query,encoder_hidden_states=norm_sa(b,context,mu))
            b.attn1.forward=attention
            try:hu=blockcall(b,hu,mu,tu,au)
            finally:b.attn1.forward=old
        c=finish(m,hc,ec)[:,:,:16].float();u=finish(m,hu,eu)[:,:,:16].float()
        return unpatchify(c).half(),unpatchify(recover(c[:,idx]-u,coords))


def run(session):
    from .closed_loop import OnlineCFG,label
    from .e6_context_recovery import elapsed
    from ..core.runtime import generate,decode
    pipe=load_pipeline(ROOT);records=[];costs=json.loads((DEST/'e6_costs.json').read_text())
    controls=[]
    for ri,row in enumerate(MECHANISM):
        text,mask=encode(pipe,row);data=trace(row)
        for k in STEPS:
            session.check();x=data['x_t'][k:k+1].cuda().repeat(2,1,1,1);t=data['timesteps'][k:k+1].cuda().expand(2)
            reference=native(pipe,x,text,t,mask)[:,:4].float();g=patchify(reference[1:]-reference[:1])
            for mode in ['cshare','asym']:
                adapter=ContextUForward(pipe.transformer,mode);c,gh=adapter(x,text,t,mask);gh=patchify(gh)
                records.append({**identity(row,k),'method':f'{mode}_uonly',**metrics(g,gh),
                    'cfg_relative_error':3.5*ratio(gh-g,reference[:1]+4.5*(reference[1:]-reference[:1])),
                    'extra_sparse_c':False,'full_c_exact':True})
                if ri in [0,6] and k==9:
                    ms,values=elapsed(lambda:adapter(x,text,t,mask))
                    costs.append({**identity(row,k),'method':f'{mode}_uonly','median_ms':ms,'repeats_ms':values})
            if ri==0:
                adapter=ContextUForward(pipe.transformer,'cshare',side=64);c,gh=adapter(x,text,t,mask)
                c1=native(pipe,x[1:],text[1:],t[1:],mask[1:])[:,:4].float()
                u1=native(pipe,x[:1],text[:1],t[:1],mask[:1])[:,:4].float()
                controls.append({'step':k,'c_linf':scalar((c-c1).abs().max()),'g_linf':scalar((gh-(c1-u1)).abs().max()),
                                 'g_relative_l2':ratio(gh-(c1-u1),c1-u1)})
            csvwrite(DEST/'context'/row['id']/'uonly.csv',[r for r in records if r['id']==row['id']])
        path=DEST/'samples'/row['id']/'contextu_cshare_k1_all.png'
        if not path.exists():
            with OnlineCFG(pipe,'contextu_cshare'):latent=generate(pipe,row)
            decode(pipe,latent).save(path)
    dump(DEST/'e6_costs.json',costs);dump(DEST/'context_u_controls.json',controls)
    assert max(c['c_linf'] for c in controls)==0
    assert max(c['g_relative_l2'] for c in controls)<.01
    # Same warmup/repetition protocol for the supplemental online control.
    result=json.loads((DEST/'performance.json').read_text())
    for row in [MECHANISM[0],MECHANISM[6]]:
        for _ in range(2):
            with OnlineCFG(pipe,'contextu_cshare'):generate(pipe,row,'pil')
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();values=[]
        for _ in range(5):
            with OnlineCFG(pipe,'contextu_cshare'):
                start=time.perf_counter();generate(pipe,row,'pil');torch.cuda.synchronize();values.append(time.perf_counter()-start)
        with OnlineCFG(pipe,'contextu_cshare',capture=True) as timed:generate(pipe,row)
        result['records'].append({**identity(row),'method':'contextu_cshare','variant':'contextu_cshare_k1_all','interval':1,
            'pipeline_seconds':values,'median_seconds':sorted(values)[2],
            'denoiser_ms_per_step':1000*timed.denoiser_seconds/20,'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3})
    dump(DEST/'performance.json',result)
    del pipe;torch.cuda.empty_cache()


if __name__=='__main__':
    with Session('context_u') as session,torch.inference_mode():run(session)
