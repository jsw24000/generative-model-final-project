"""Online CFG controls: all temporal caches come from this actual trajectory."""
from contextlib import nullcontext
from .model import *
from ..core.forward import SparseForward
from ..core.runtime import generate, decode, save_pt


class OnlineCFG:
    def __init__(self,pipe,method,interval=2,window='all',capture=False):
        self.pipe,self.method,self.interval,self.window,self.capture=pipe,method,interval,window,capture
        self.index=0;self.history=[];self.audit=[];self.denoiser_seconds=0.
    def __enter__(self):
        pipe=self.pipe;m=pipe.transformer
        self.original,self.step= m.forward,pipe.scheduler.step
        self.sparse=SparseForward(m)
        if self.method.endswith('clean'):
            from .e7_guided_recovery import neighbors
            self.choice,self.distance=neighbors();self.coords,self.indices=grid(32,device='cuda')
        if self.method.startswith('context_'):
            self.context=ContextForward(m,self.method.split('_')[1],4 if self.method.endswith('_4') else 1)
        if self.method.startswith('contextu_'):
            from .context_u import ContextUForward
            self.context=ContextUForward(m,self.method.split('_')[1])
        if self.method.startswith('asc'):
            self.asc=ASC(m,None if self.method=='asc_all' else [0,6,13,20,27]);self.asc.__enter__()
        def forward(x,*args,**kw):
            i=self.index;method=self.method
            if self.capture:torch.cuda.synchronize();begin=time.perf_counter()
            text,t,mask=kw['encoder_hidden_states'],kw['timestep'],kw['encoder_attention_mask']
            fresh=method in ['full','algebra_full','oracle_clean'] or method.startswith('asc') or method.startswith('freq_')
            fresh=fresh or (method=='late_cutoff' and i<14)
            fresh=fresh or (method in ['cache','extrapolate','scaled_cache','residual_matched','residual_asym'] and i%self.interval==0)
            if fresh:
                raw=self.original(x,*args,**kw)[0];u,c=raw[:1,:4],raw[1:,:4];g=c.float()-u.float()
                self.c,self.g=c,g
                if method in ['cache','extrapolate','scaled_cache','residual_matched','residual_asym']:
                    self.history.append((i,g.detach()));self.history=self.history[-2:]
                if method.startswith('freq_'):
                    active=self.window=='all' or self.window=='early' and i<6 or self.window=='middle' and 7<=i<13 or self.window=='late' and 14<=i<20
                    if active:
                        low,high=bands(patchify(g))
                        variant=method[5:]
                        estimates={'low':low,'high':high,'low_half_high':low+.5*high,'high_half_low':high+.5*low}
                        self.g=unpatchify(estimates[variant])
                self.override=method=='algebra_full' or method.startswith('freq_')
            else:
                ckw={**kw,'encoder_hidden_states':text[1:],'encoder_attention_mask':mask[1:],'timestep':t[1:]}
                if method.startswith('context_') or method.startswith('contextu_'):
                    c,g=self.context(x,text,t,mask);raw=None
                else:
                    c_raw=self.original(x[1:],**ckw)[0];c=c_raw[:,:4];g=torch.zeros_like(c,dtype=torch.float32)
                    if method in ['cache','extrapolate','scaled_cache','residual_matched','residual_asym']:
                        past,history=self.history[-1];g=history
                        if method=='extrapolate' and len(self.history)==2:
                            old,older=self.history[-2];g=history+(i-past)/max(past-old,1)*(history-older)
                        if method=='scaled_cache':
                            # Train-only step RMS, available before generation.
                            if not hasattr(self,'amplitude'):self.amplitude=torch.load(DEST/'linear_probes.pt',weights_only=True)['amplitude'].cuda()
                            g=history*(self.amplitude[i]/self.amplitude[past])
                    if method in ['matched','residual_matched','residual_asym']:
                        pred,coords,idx=self.sparse.tokens(x,text,t,mask,32);u_s,c_s=pred[:1,:,:16].float(),pred[1:,:,:16].float()
                        observed=c_s-u_s if method!='residual_asym' else patchify(c.float())[:,idx]-u_s
                        if method=='matched':g=unpatchify(recover(observed,coords))
                        else:g=g+unpatchify(recover(observed-patchify(g)[:,idx],coords))
                    raw=c_raw
                self.c,self.g=c,g;self.override=True
                if raw is None:raw=torch.cat([c,c],dim=1) # unused variance, same eight-channel shape
                raw=torch.cat([raw,raw])
            if method.endswith('clean'):
                from .e7_guided_recovery import guided
                sigma=pipe.scheduler.sigmas[i].to(self.c.device);alpha=(1+sigma.square()).rsqrt()
                clean=patchify(x[1:].float()/alpha-sigma*self.c.float())
                self.g=unpatchify(guided(patchify(self.g)[:,self.indices],clean,self.indices,self.choice,self.distance))
                self.override=True
            if self.capture:
                torch.cuda.synchronize();self.denoiser_seconds+=time.perf_counter()-begin
                self.audit.append({'step':i,'full_cfg':fresh,'last_refresh':self.history[-1][0] if self.history else None})
            return (raw,)
        def step(output,timestep,sample,*args,**kwargs):
            if self.override:output=(self.c.float()+3.5*self.g).to(output.dtype)
            result=self.step(output,timestep,sample,*args,**kwargs)
            self.index+=1
            return result
        m.forward,pipe.scheduler.step=forward,step
        return self
    def __exit__(self,*exc):
        self.pipe.transformer.forward,self.pipe.scheduler.step=self.original,self.step
        if hasattr(self,'asc'):self.asc.__exit__(*exc)


def variants():
    return [('full',1,'all'),('algebra_full',1,'all'),('conditional',1,'all'),('late_cutoff',1,'all'),
        *[(method,k,'all') for method in ['cache','extrapolate'] for k in [2,3,5]],
        ('scaled_cache',2,'all'),('matched',1,'all'),('residual_matched',2,'all'),('residual_asym',2,'all'),
        ('context_cshare',1,'all'),('context_cshare_clean',1,'all'),('oracle_clean',1,'all'),
        ('context_matched_4',1,'all'),('asc_key',1,'all')]


def label(method,k,window):return f'{method}_k{k}_{window}'


def run(session):
    pipe=load_pipeline(ROOT)
    for ri,row in enumerate(MECHANISM):
        folder=DEST/'samples'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        records=[]
        for method,k,window in variants():
            name=label(method,k,window);path=folder/f'{name}.png'
            if path.exists():continue
            if method=='matched':
                # Reuse the completed E3 images, rather than rerun E1-E3.
                path.symlink_to(OLD/'samples'/row['id']/'e3_matched_32.png');continue
            session.check()
            with OnlineCFG(pipe,method,k,window,capture=True) as runtime:
                latents=generate(pipe,row)
            if method=='full':
                difference=scalar((latents-trace(row)['final_latent'].cuda()).abs().max())
                dump(folder/'native_control.json',{'native_stage1_final_latent_linf':difference})
                assert difference==0,'Full baseline changed'
            assert torch.isfinite(latents).all()
            decode(pipe,latents).save(path)
            dump(folder/f'{name}.json',{'method':method,'interval':k,'window':window,
                'actual_trajectory_cache':True,'teacher_history_loaded':False,'steps':runtime.audit,
                'denoiser_seconds_instrumented':runtime.denoiser_seconds})
        # Oracle frequency interventions isolate causal frequency sensitivity;
        # not acceleration. Equal-length early/middle/late windows = 6 each.
        for method in ['freq_low','freq_high','freq_low_half_high','freq_high_half_low']:
            for window in ['early','middle','late']:
                name=label(method,1,window);path=folder/f'{name}.png'
                if path.exists():continue
                session.check()
                with OnlineCFG(pipe,method,1,window):latents=generate(pipe,row)
                decode(pipe,latents).save(path)
        print(f'Closed loop {ri+1}/{len(MECHANISM)}',flush=True)
    # Cost-dominated / large same-state error configurations: two examples only.
    for row in [MECHANISM[0],MECHANISM[6]]:
        folder=DEST/'samples'/row['id']
        for method in ['context_matched','asc_all']:
            path=folder/f'{label(method,1,"all")}.png'
            if not path.exists():
                with OnlineCFG(pipe,method):latents=generate(pipe,row)
                decode(pipe,latents).save(path)
    del pipe;torch.cuda.empty_cache()


def benchmark(session):
    pipe=load_pipeline(ROOT);records=[]
    # Identical two prompts for timing and paired quality. Rotate method order.
    plans=variants();plans=plans[5:]+plans[:5]
    for row in [MECHANISM[0],MECHANISM[6]]:
        for method,k,window in plans:
            session.check();values=[]
            for _ in range(2):
                with nullcontext() if method=='full' else OnlineCFG(pipe,method,k,window):generate(pipe,row,'pil')
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            for _ in range(5):
                with nullcontext() if method=='full' else OnlineCFG(pipe,method,k,window):
                    start=time.perf_counter();generate(pipe,row,'pil');torch.cuda.synchronize();values.append(time.perf_counter()-start)
            # A separate instrumentation run measures total transformer time;
            # no instrumentation/activation hooks enter the pipeline timings.
            with OnlineCFG(pipe,method,k,window,capture=True) as timed:generate(pipe,row,'latent')
            records.append({**identity(row),'method':method,'variant':label(method,k,window),'interval':k,
                'pipeline_seconds':values,'median_seconds':sorted(values)[2],
                'denoiser_ms_per_step':1000*timed.denoiser_seconds/20,
                'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3})
            dump(DEST/'performance.json',{'records':records,'warmup':2,'repetitions':5,
                'pipeline_analysis_hooks':False,'backend':'AttnProcessor2_0 auto torch SDPA',
                'gpu_reserved':False,'clocks_locked':False,'precision':'FP16',
                'denoiser_protocol':'separate synchronized wrapper timing, includes all gathers/cache/recovery',
                'gpu_guard':'no competing compute processes at each variant'})
            print(f'PERF {row["id"]} {method} k{k} {sorted(values)[2]:.3f}s',flush=True)
    del pipe;torch.cuda.empty_cache()


def native_baseline(session):
    """Verify pure native Full timing, without even the online CFG wrapper.

    Existing wrapped controls are preserved, making the small wrapper overhead
    observable rather than charging it to the reference speed.
    """
    result=json.loads((DEST/'performance.json').read_text());pipe=load_pipeline(ROOT)
    for row in [MECHANISM[0],MECHANISM[6]]:
        session.check()
        for _ in range(2):generate(pipe,row,'pil')
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();values=[]
        for _ in range(5):
            start=time.perf_counter();generate(pipe,row,'pil');torch.cuda.synchronize();values.append(time.perf_counter()-start)
        for record in result['records']:
            if record['id']==row['id'] and record['method']=='full':
                record['previous_reference_seconds']=record['pipeline_seconds']
                record['pipeline_seconds']=values;record['median_seconds']=sorted(values)[2]
                record['peak_allocated_gib']=torch.cuda.max_memory_allocated()/1024**3
                record['native_pipeline_no_wrapper']=True
    result['native_full_reference_verified']=True
    dump(DEST/'performance.json',result)
    del pipe;torch.cuda.empty_cache()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['run','benchmark','native_baseline']);a=p.parse_args()
    with Session('closed_'+a.phase) as session,torch.inference_mode():globals()[a.phase](session)
