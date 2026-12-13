"""Bounded prompt-stream training with train-only normalization and exact resume."""
from ..common import *
from .model import GuidanceExpert
from .dataset import PromptShards,manifest
import random


def statistics(dataset,model):
    target=torch.zeros(20,device='cuda');count=torch.zeros(20,device='cuda');acc=None;pixels=0
    for row in dataset.rows:
        d=dataset.load(row);idx=torch.arange(len(d['step']))
        (h,x,c,t,k),y=dataset.batch(d,idx,model)
        for j,step in enumerate(k):target[step]+=y[j].square().mean();count[step]+=1
        chunks=[]
        if model.inputs in ['all','hidden']:chunks.append(F.adaptive_avg_pool2d(h.float(),model.q))
        if model.inputs in ['xt','xc','all']:chunks.append(F.adaptive_avg_pool2d(x.float(),model.q))
        if model.inputs in ['xc','all']:chunks.append(F.adaptive_avg_pool2d(c.float(),model.q))
        z=torch.cat(chunks,1);s=z.square().sum((0,2,3));acc=s if acc is None else acc+s;pixels+=z.shape[0]*z.shape[2]*z.shape[3]
    model.target_scale.copy_((target/count.clamp_min(1)).sqrt().clamp_min(1e-4));model.input_scale.copy_((acc/pixels).sqrt().clamp_min(1e-3))


@torch.no_grad()
def evaluate(dataset,model):
    model.eval();records=[]
    for row in dataset.rows:
        d=dataset.load(row)
        for start in range(0,len(d['step']),4):
            idx=torch.arange(start,min(start+4,len(d['step'])))
            args,y=dataset.batch(d,idx,model)
            with torch.autocast('cuda',dtype=torch.float16):pred=model(*args)
            for j,k in enumerate(args[-1]):
                error=pred[j]-y[j];scale=model.target_scale[k]
                records.append({'id':row['id'],'step':int(k),**metrics(y[j:j+1],pred[j:j+1]),
                    'amplitude_ratio':ratio(pred[j],y[j]),'normalized_mse':scalar(error.square().mean()/scale.square()),
                    'zero_mse':scalar(y[j].square().mean()/scale.square())})
    return records


def fit(session,name,config,updates=1200,overfit=False,expanded=False):
    split=manifest();train_rows=split['train'][:2] if overfit else split['expansion_train'] if expanded else split['train']
    val_rows=train_rows if overfit else split['expansion_validation'] if expanded else split['validation']
    train=PromptShards(train_rows);validation=PromptShards(val_rows)
    folder=DEST/'checkpoints'/name;folder.mkdir(parents=True,exist_ok=True)
    config={**config};torch.manual_seed(20261213);torch.cuda.manual_seed_all(20261213)
    model=GuidanceExpert(**config).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda');rng=random.Random(20261213);step=0;epoch=0;best=float('inf');history=[]
    path=folder/'last.pt'
    if path.exists():
        state=torch.load(path,weights_only=False,map_location='cpu');assert state['model_config']==config
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        for s in optimizer.state.values():
            for key,v in s.items():
                if isinstance(v,torch.Tensor) and key!='step':s[key]=v.cuda()
        rng.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
        step=state['updates'];epoch=state['epoch'];best=state['best'];history=state['history']
    else:statistics(train,model)
    start=time.monotonic();parameters=sum(p.numel() for p in model.parameters())
    dump(folder/'config.json',{'model':config,'parameters':parameters,'seed':20261213,'train_ids':[r['id'] for r in train_rows],
        'validation_ids':[r['id'] for r in val_rows],'frozen_pixart':True,'optimizer':'AdamW lr1e-3 weight_decay1e-4',
        'batch':4,'loader_workers':0,'loss':'MSE / train-only per-timestep target variance',
        'input_normalization':'train-only per-channel RMS','feature_tap':'zero-based block output',
        'overfit_check':overfit,'desired_updates':updates,'resumed_from_updates':step,'resume':'epoch boundary; optimizer/scaler/python/torch/CUDA RNG states'})
    # Complete each epoch before checkpointing, so resume never silently skips samples.
    while step<updates:
        session.check();order=train_rows.copy();rng.shuffle(order);model.train();losses=[]
        for row in order:
            session.check();data=train.load(row);indices=list(range(len(data['step'])));rng.shuffle(indices)
            for offset in range(0,len(indices),4):
                args,y=train.batch(data,indices[offset:offset+4],model)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):pred=model(*args)
                scale=model.target_scale[args[-1]][:,None,None,None]
                loss=((pred-y)/scale).square().mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(optimizer);scaler.update();losses.append(float(loss.detach()));step+=1
        epoch+=1
        val=evaluate(validation,model)
        score=sum(r['normalized_mse'] for r in val)/len(val)
        rec={'epoch':epoch,'updates':step,'train_normalized_mse':sum(losses)/len(losses),'validation_normalized_mse':score,
            'validation_relative_l2':sum(r['relative_l2'] for r in val)/len(val),'validation_cosine':sum(r['cosine'] for r in val)/len(val),
            'validation_amplitude':sum(r['amplitude_ratio'] for r in val)/len(val),'elapsed_this_process_s':time.monotonic()-start}
        history.append(rec);improved=score<best;best=min(best,score)
        state={'model_config':config,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
            'updates':step,'epoch':epoch,'best':best,'history':history,'python_rng':rng.getstate(),
            'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'train_ids':[r['id'] for r in train_rows]}
        save_pt(path,state)
        if improved:save_pt(folder/'best.pt',state);csvwrite(folder/'validation.csv',val)
        csvwrite(folder/'history.csv',history);print(f'TRAIN {name} epoch{epoch} step{step} train{rec["train_normalized_mse"]:.4f} val{score:.4f} cos{rec["validation_cosine"]:.3f}',flush=True)
    dump(folder/'completed.json',{'updates':step,'best_validation_normalized_mse':best,'parameters':parameters,'seconds_this_process':time.monotonic()-start})
    del model,optimizer;torch.cuda.empty_cache()


def suite(session):
    fit(session,'overfit_lf32',dict(q=32,layer=13,inputs='all'),updates=800,overfit=True)
    configurations=[('s0_full64',dict(q=64,layer=13,inputs='all')),
        ('s1_lf32',dict(q=32,layer=13,inputs='all')),('s2_lf16',dict(q=16,layer=13,inputs='all')),
        ('linear_lf32',dict(q=32,layer=13,inputs='all',linear=True)),
        ('lf32_layer6',dict(q=32,layer=6,inputs='all')),('lf32_layer27',dict(q=32,layer=27,inputs='all')),
        ('lf32_xt',dict(q=32,layer=13,inputs='xt')),('lf32_xc',dict(q=32,layer=13,inputs='xc')),
        ('lf32_hidden',dict(q=32,layer=13,inputs='hidden'))]
    for name,cfg in configurations:fit(session,name,cfg,updates=1200)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--name');p.add_argument('--q',type=int,default=32);p.add_argument('--layer',type=int,default=13);p.add_argument('--inputs',default='all');p.add_argument('--updates',type=int,default=1200);p.add_argument('--expanded',action='store_true');a=p.parse_args()
    with Session('training_'+(a.name or 'suite')) as s:
        if a.name:fit(s,a.name,dict(q=a.q,layer=a.layer,inputs=a.inputs),a.updates,expanded=a.expanded)
        else:suite(s)
