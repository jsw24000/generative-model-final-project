"""True multi-layer context propagation and ASC-inspired output-sharing control."""
from .model import *
from .e5_differential_features import bias_stats
from ..core.forward import SparseForward


PLANS={'matched_every7':('matched',7,None),'matched_every4':('matched',4,None),
       'matched_every1':('matched',1,None),'matched_key':('matched',1,[0,6,13,20,27]),
       'cshare_every1':('cshare',1,None),'asym_every1':('asym',1,None)}


def elapsed(fn,repeats=9):
    for _ in range(2):fn()
    torch.cuda.synchronize();values=[]
    for _ in range(repeats):
        start=time.perf_counter();fn();torch.cuda.synchronize();values.append((time.perf_counter()-start)*1000)
    return sorted(values)[len(values)//2],values


def run(session):
    pipe=load_pipeline(ROOT);m=pipe.transformer
    controls=[];costs=[]
    for ri,row in enumerate(MECHANISM):
        folder=DEST/'context'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():continue
        data=trace(row);text,mask=encode(pipe,row);records=[]
        for k in STEPS:
            session.check();x=data['x_t'][k:k+1].cuda().repeat(2,1,1,1);t=data['timesteps'][k:k+1].cuda().expand(2)
            full=patchify(native(pipe,x,text,t,mask)[:,:4].float());u,c=full[:1],full[1:];g=c-u
            if ri==0:
                h,mod,emb,tx,am=prepare(m,x,text,t,mask)
                for block in m.transformer_blocks:h=blockcall(block,h,mod,tx,am)
                adapted=finish(m,h,emb)[:,:,:16].float()
                controls.append({'step':k,'full_native_adapter_linf':scalar((adapted-full).abs().max())})
            for name,(mode,every,layers) in PLANS.items():
                adapter=ContextForward(m,mode,every,layers=layers,capture=True)
                ch,gh=adapter(x,text,t,mask);gh=patchify(gh)
                sparse=adapter.last_tokens;coords,idx=grid(32,device='cuda')
                # Bias correlation is remeasured AFTER changing contexts.
                bc=sparse[1:]-c[:,idx];bu=sparse[:1]-u[:,idx]
                records.append({**identity(row,k),'method':name,**metrics(g,gh),
                    'cfg_relative_error':3.5*ratio(gh-g,u+4.5*g),'bias_cosine':cosine(bc,bu),
                    'cancellation_vs_u':ratio(bc-bu,bu),'anchor_matched_error':ratio((bc-bu),g[:,idx]),
                    'q_tokens':1024,'kv_tokens_recovery':4096,'full_c_tokens':4096})
            for name,layers in [('asc_all',None),('asc_key',[0,6,13,20,27])]:
                with ASC(m,layers):raw=patchify(native(pipe,x,text,t,mask)[:,:4].float())
                gh=raw[1:]-raw[:1]
                records.append({**identity(row,k),'method':name,**metrics(g,gh),
                    'cfg_relative_error':3.5*ratio(gh-g,u+4.5*g)})
            if ri in [0,6] and k==9:
                fms,vals=elapsed(lambda:native(pipe,x,text,t,mask));costs.append({**identity(row,k),'method':'full','median_ms':fms,'repeats_ms':vals})
                cms,vals=elapsed(lambda:native(pipe,x[1:],text[1:],t[1:],mask[1:]));costs.append({**identity(row,k),'method':'full_c','median_ms':cms,'repeats_ms':vals})
                sparse=SparseForward(m)
                sms,vals=elapsed(lambda:sparse.tokens(x,text,t,mask,32));costs.append({**identity(row,k),'method':'sparse_uc','median_ms':sms,'repeats_ms':vals})
                for name,(mode,every,layers) in PLANS.items():
                    adapter=ContextForward(m,mode,every,layers=layers)
                    ms,vals=elapsed(lambda:adapter(x,text,t,mask));costs.append({**identity(row,k),'method':name,'median_ms':ms,'repeats_ms':vals})
                for name,layers in [('asc_all',None),('asc_key',[0,6,13,20,27])]:
                    with ASC(m,layers):ms,vals=elapsed(lambda:native(pipe,x,text,t,mask))
                    costs.append({**identity(row,k),'method':name,'median_ms':ms,'repeats_ms':vals})
                dump(DEST/'e6_costs.json',costs)
            csvwrite(folder/'propagation.csv',records)
        dump(folder/'complete.json',{'steps':STEPS,'methods':list(PLANS)+['asc_all','asc_key']})
        print(f'E6 propagation {ri+1}/{len(MECHANISM)}',flush=True)
    dump(DEST/'e6_correctness.json',{'checks':controls,'full_support_passed':all(r['full_native_adapter_linf']==0 for r in controls)})
    del pipe;torch.cuda.empty_cache()


def sensitivity(session):
    # Select on the six COCO mechanism prompts only; diagnostics are held out.
    # Largest positive depth increments in cumulative matched difference error.
    sums={};counts={}
    for row in MECHANISM[:6]:
        with (DEST/'mechanism'/row['id']/'layers.csv').open() as f:
            for r in csv.DictReader(f):
                li=int(r['layer']);sums[li]=sums.get(li,0)+float(r['matched_relative_l2']);counts[li]=counts.get(li,0)+1
    means={li:sums[li]/counts[li] for li in sums}
    scores={li:means[li]-means.get(li-1,0) for li in means}
    selected=sorted(sorted(scores,key=scores.get,reverse=True)[:5])
    dump(DEST/'e6_sensitive_layers.json',{'layers':selected,'score':'positive depth increment of COCO mean cumulative matched error/D',
        'scores':scores,'calibration_ids':[r['id'] for r in MECHANISM[:6]],
        'interpretation':'COCO in-sample mechanism screen; diagnostics held out, not a searched deployment policy'})
    pipe=load_pipeline(ROOT);records=[];costs=json.loads((DEST/'e6_costs.json').read_text())
    for ri,row in enumerate(MECHANISM):
        data=trace(row);text,mask=encode(pipe,row)
        for k in STEPS:
            session.check();x=data['x_t'][k:k+1].cuda().repeat(2,1,1,1);t=data['timesteps'][k:k+1].cuda().expand(2)
            ref=patchify(native(pipe,x,text,t,mask)[:,:4].float());g=ref[1:]-ref[:1]
            adapter=ContextForward(pipe.transformer,'matched',1,layers=selected,capture=True)
            c,gh=adapter(x,text,t,mask);gh=patchify(gh);_,idx=grid(32,device='cuda')
            sparse=adapter.last_tokens;bc=sparse[1:]-ref[1:,idx];bu=sparse[:1]-ref[:1,idx]
            records.append({**identity(row,k),'method':'matched_sensitive',**metrics(g,gh),
                'cfg_relative_error':3.5*ratio(gh-g,ref[:1]+4.5*g),'bias_cosine':cosine(bc,bu),
                'cancellation_vs_u':ratio(bc-bu,bu)})
            if ri in [0,6] and k==9:
                adapter=ContextForward(pipe.transformer,'matched',1,layers=selected)
                ms,values=elapsed(lambda:adapter(x,text,t,mask))
                costs.append({**identity(row,k),'method':'matched_sensitive','median_ms':ms,'repeats_ms':values})
        csvwrite(DEST/'context'/row['id']/'sensitive.csv',[r for r in records if r['id']==row['id']])
    dump(DEST/'e6_costs.json',costs)
    del pipe;torch.cuda.empty_cache()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('phase',nargs='?',default='run',choices=['run','sensitivity']);a=p.parse_args()
    with Session('e6_context' if a.phase=='run' else 'e6_sensitive') as session,torch.inference_mode():globals()[a.phase](session)
