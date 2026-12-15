from .online import *
import numpy as np
def rest(guard):
    # Outside measured interval. Independent live check before every GPU trial.
    time.sleep(1.5)
    while True:
        guard.check()
        temp=int(subprocess.check_output(["nvidia-smi","--query-gpu=temperature.gpu","--format=csv,noheader,nounits"],timeout=3))
        if temp>=80:raise RuntimeError("thermal stop")
        if temp<=59:return
        time.sleep(1)

def run(guard):
    pipe=load_pipeline(ROOT);W=weights();W['internal']=read(SMALL/'feature_coeff.json')
    plans=read(SMALL/'timing.json');keys=list(plans)
    for i,row in enumerate(dev[:3]):
        for rep in range(-2,5):
            shift=(i+rep)%len(keys)
            for name in keys[shift:]+keys[:shift]:
                guard.cool();cfg=plans[name]
                p=DEST/'timing'/row['id']/f'{name}_{rep}.json'
                if rep>=0 and p.exists():continue
                rest(guard)
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                begin=time.perf_counter()
                image,state=sample(pipe,row,cfg,W)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-begin
                record=dict(id=row['id'],method=name,rep=rep,seconds=elapsed,
                    denoiser=state.start.elapsed_time(state.end)/1000,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                    cache_mib=state.cache/2**20,c=len(state.calls),u=sum(state.calls),tokens=cfg.get('tokens',0),
                    layers=len(cfg.get('layers',[])),interval=str(cfg.get('interval',[])))
                dump(p,record)
                del state,image
            print(i,rep)
    # Separate instrumented passes. Predictor includes transforms, cheap arithmetic and reads.
    for name,cfg in plans.items():
        guard.cool()
        if not ('method' in cfg or 'internal' in cfg):continue
        rest(guard)
        _,state=sample(pipe,dev[0],cfg,W,True)
        torch.cuda.synchronize()
        values=dict(predict_ms=sum(a.elapsed_time(b) for a,b in state.events))
        for key,a,b in getattr(state,'cost',[]):values[key]=values.get(key,0)+a.elapsed_time(b)
        dump(DEST/'overhead'/(name+'.json'),dict(method=name,**values))
    samples=[]
    for n in (1,2,3):
        for rep in range(22):
            x=torch.randn(n,4,128,128,device='cuda')
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record();bands4(x);b.record();b.synchronize()
            if rep>=2:samples.append(dict(fields=n,ms=a.elapsed_time(b)))
    csvwrite(SMALL/'fft.csv',samples)
    csvwrite(SMALL/'overhead.csv',[read(p) for p in (DEST/'overhead').glob('*.json')])
    csvwrite(SMALL/'timing.csv',[read(p) for p in (DEST/'timing').glob('*/*.json')])
