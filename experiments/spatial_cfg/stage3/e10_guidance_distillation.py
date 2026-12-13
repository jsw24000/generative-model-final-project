"""Collect only three block-output taps; frozen Teacher same-state labels."""
from .common import *
from .frequency import down
from .expert.dataset import manifest
from ..stage2.model import encode,native


def collect(session,cohort='initial'):
    split=manifest();rows=split['train']+split['validation'] if cohort=='initial' else split['expansion_train']+split['expansion_validation']
    pipe=load_pipeline(ROOT);m=pipe.transformer;features={};handles=[]
    for layer in [6,13,27]:
        def hook(module,args,output,layer=layer):
            # Zero-based BLOCK OUTPUT, C is last batch element in both B2/B1.
            h=output[-1:].transpose(1,2).reshape(1,1152,64,64)
            features[f'h{layer}_32']=F.avg_pool2d(h,2).detach().cpu()
            if layer==13:features['h13_64']=h.detach().cpu()
        handles.append(m.transformer_blocks[layer].register_forward_hook(hook))
    started=time.monotonic();timings=[]
    for ri,row in enumerate(rows):
        path=DEST/'teacher'/f'{row["id"]}.pt'
        if path.exists():continue
        session.check();text,mask=encode(pipe,row);records=[];label_linf=0.;input_c_linf=0.
        if cohort=='initial':d=trace(row)
        else:
            from ..core.instrument import Capture
            with Capture(pipe,collect=True) as capture:final=generate(pipe,row)
            d=capture.tensors();d['final_latent']=final.cpu()
        begin=time.monotonic()
        for k in range(14):
            x=d['x_t'][k:k+1].cuda();t=d['timesteps'][k:k+1].cuda()
            raw=native(pipe,x.repeat(2,1,1,1),text,t.expand(2),mask)
            g=tensor_map(raw[1:,:4].float()-raw[:1,:4].float())
            if cohort=='initial':
                label_linf=max(label_linf,scalar((g-tensor_map(d['guidance'][k:k+1].cuda())).abs().max()))
                assert label_linf==0,'Teacher label changed from Stage1'
            # Collect deployment inputs with the SAME batch-one C kernel as inference.
            # Teacher labels remain original paired full-CFG outputs.
            c_single=native(pipe,x,text[1:],t,mask[1:])[:,:4]
            input_c_linf=max(input_c_linf,scalar((c_single-raw[1:,:4]).abs().max()))
            rec={'x':tensor_map(x).half().cpu(),'c':tensor_map(c_single).half().cpu(),
                 't':t.cpu(),'step':torch.tensor([k]),'sigma':d['sigmas'][k:k+1].cpu(),
                 **{f'y{q}':down(g,q).half().cpu() for q in [64,32,16,8]},**dict(features)}
            records.append(rec)
        data={key:torch.cat([r[key] for r in records]) for key in records[0]}
        data['meta']={**row,'feature_tap':'zero-based block output','model_revision':CONFIG['model_revision'],
            'frozen_teacher':True,'stage1_label_linf':label_linf,'input_c_batch1_vs_teacher_batch2_linf':input_c_linf,'input_protocol':'batch-one conditional native forward, identical to deployment; labels paired native full CFG','guidance':'FP32 c-u, FP16 stored labels','steps':list(range(14)),
            'initial_latent_seed':row['seed'],'log_snr':(-2*d['sigmas'][:14].log()).tolist()}
        save_pt(path,data);timings.append({'id':row['id'],'seconds':time.monotonic()-begin,'bytes':path.stat().st_size})
        dump(DEST/f'collection_{cohort}.json',{'records_this_process':timings,'elapsed_s':time.monotonic()-started,
            'layers':[6,13,27],'pooling':'GPU area pooling 64->32 before CPU storage; block13 also64 for S0',
            'data_loader_workers':0,'resume_unit':'atomic prompt shard'})
        print(f'Collect {cohort} {ri+1}/{len(rows)} {path.stat().st_size/1024**2:.1f}MiB',flush=True)
    for h in handles:h.remove()

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--cohort',default='initial');a=p.parse_args()
    with Session('collect_'+a.cohort) as s,torch.inference_mode():collect(s,a.cohort)
