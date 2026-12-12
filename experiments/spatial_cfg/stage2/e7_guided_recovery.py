"""Local feature guidance and prompt-disjoint streaming linear probes."""
from .model import *
from ..core.runtime import save_pt


def neighbors(device='cuda'):
    from scipy.spatial import cKDTree
    import numpy as np
    coords,idx=grid(32)
    yy,xx=np.mgrid[:64,:64];q=np.stack([yy.ravel(),xx.ravel()],axis=1)
    distance,choice=cKDTree(q[idx.numpy()]).query(q,k=8,workers=1)
    return torch.tensor(choice,device=device),torch.tensor(distance**2,device=device,dtype=torch.float32)


def guided(samples,features,idx,choice,distance,bandwidth=1.):
    # Only 8 LOCAL anchors, never all-pairs conditional feature similarity.
    anchorfeatures=features[:,idx]
    scale=features.float().std(dim=1,keepdim=True).clamp_min(1e-3)
    distf=((features[:,:,None].float()-anchorfeatures[:,choice].float())/scale[:,:,None]).square().mean(-1)
    weights=torch.exp(-distance[None]/8-distf/(2*bandwidth**2))
    weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
    out=(samples[:,choice].float()*weights[:,:,:,None]).sum(2)
    out[:,idx]=samples
    return out


def collect(session):
    (DEST/'features').mkdir(parents=True,exist_ok=True)
    pipe=load_pipeline(ROOT);m=pipe.transformer
    projection=torch.load(DEST/'feature_projection.pt',weights_only=True).cuda()
    for ri,row in enumerate(ROWS):
        path=DEST/'features'/f'{row["id"]}.pt'
        if path.exists():continue
        previous=DEST/'mechanism'/row['id']/'compact_features.pt'
        if previous.exists():
            h=torch.load(previous,weights_only=True)
            save_pt(path,{key:h[key] for key in ['0','13','27']});continue
        session.check();text,mask=encode(pipe,row);data=trace(row);values={li:[] for li in [0,13,27]}
        for k in range(20):
            x=data['x_t'][k:k+1].cuda();t=data['timesteps'][k:k+1].cuda()
            h,mod,emb,tx,am=prepare(m,x,text[1:],t,mask[1:])
            for li,block in enumerate(m.transformer_blocks):
                h=blockcall(block,h,mod,tx,am)
                if li in values:values[li].append((h.float()@projection).squeeze(0).half().cpu())
        save_pt(path,{str(li):torch.stack(v) for li,v in values.items()})
        print(f'E7 compact C {ri+1}/{len(ROWS)}',flush=True)
    del pipe;torch.cuda.empty_cache()


def parts(data,features,k):
    x=patchify(data['x_t'][k:k+1].float().cuda());c=patchify(data['epsilon_c'][k:k+1].float().cuda())
    g=patchify(data['guidance'][k:k+1].cuda());co,ix=grid(32,device='cuda');base=recover(g[:,ix],co)
    sigma=data['sigmas'][k].cuda().float();alpha=(1+sigma.square()).rsqrt()
    clean=x/alpha-sigma*c
    h=features['13'][k:k+1].float().cuda()
    t=torch.full_like(x[:,:,:1],k/19)
    return {'xt':x,'c':c,'h':h,'t':t,'base':base,'clean':clean},g


def matrix(parts,names):return torch.cat([parts[n] for n in names],-1).squeeze(0)


PROBES={'R4_xt':['xt','t'],'R4_c':['c','t'],'R4_h':['h'],
        'R4_h_t':['h','t'],'R4_all':['xt','c','h','t'],
        'R5_linear_residual':['xt','c','h','t','base']}


def fit(session):
    train=sorted(r['id'] for r in ROWS if r['group']=='coco')[:30]
    validation=sorted(r['id'] for r in ROWS if r['group']=='coco')[30:35]
    test=sorted(r['id'] for r in ROWS if r['group']=='coco')[35:]
    scales=[]
    for row in ROWS:
        if row['id'] in train:
            scales.append(trace(row)['guidance'].float().square().mean((1,2,3)).sqrt())
    amplitude=torch.stack(scales).mean(0).clamp_min(1e-6).cuda()
    moments={};start=time.monotonic()
    for ri,row in enumerate(ROWS):
        if row['id'] not in train:continue
        session.check();data=trace(row);features=torch.load(DEST/'features'/f'{row["id"]}.pt',weights_only=True)
        for k in range(20):
            p,g=parts(data,features,k)
            for name,names in PROBES.items():
                # Deterministic spatial subsample, same for all ablations;
                # train/val/test split is by prompt, never spatial token.
                x=matrix(p,names)[::4].double();y=(g-(p['base'] if name.startswith('R5') else 0)).squeeze(0)[::4].double()/amplitude[k]
                if name not in moments:
                    d=x.shape[1];moments[name]={'xx':torch.zeros(d,d,device='cuda',dtype=torch.float64),
                        'xy':torch.zeros(d,16,device='cuda',dtype=torch.float64),'sx':torch.zeros(d,device='cuda',dtype=torch.float64),
                        'sy':torch.zeros(16,device='cuda',dtype=torch.float64),'n':0}
                s=moments[name];s['xx']+=x.T@x;s['xy']+=x.T@y;s['sx']+=x.sum(0);s['sy']+=y.sum(0);s['n']+=len(x)
        print(f'E7 fit {ri+1}/{len(ROWS)}',flush=True)
    models={}
    for name,s in moments.items():
        mean=s['sx']/s['n'];ym=s['sy']/s['n']
        covariance=s['xx']/s['n']-mean[:,None]*mean[None,:]
        std=covariance.diag().clamp_min(1e-8).sqrt()
        xx=covariance/(std[:,None]*std[None,:]);xy=(s['xy']/s['n']-mean[:,None]*ym[None,:])/std[:,None]
        # Fixed ridge; validation held out and reported, no test tuning.
        coefficient=torch.linalg.solve(xx+torch.eye(len(mean),device='cuda')*.01,xy)
        models[name]={'mean':mean.float().cpu(),'std':std.float().cpu(),'coef':coefficient.float().cpu(),
                      'intercept':ym.float().cpu(),'features':PROBES[name]}
    save_pt(DEST/'linear_probes.pt',{'models':models,'amplitude':amplitude.cpu()})
    dump(DEST/'e7_training.json',{'train_ids':train,'validation_ids':validation,'test_coco_ids':test,
        'diagnostic_training':False,'split_disjoint':not(set(train)&set(test)|set(train)&set(validation)|set(test)&set(validation)),
        'samples_per_step':1024,'ridge':.01,'training_seconds':time.monotonic()-start,
        'parameters':{name:v['coef'].numel()+v['intercept'].numel() for name,v in models.items()},
        'target_scale':'train-only per-step guidance RMS','pixart_frozen':True})


def infer_probe(model,p,amplitude,residual=False):
    x=matrix(p,model['features'])
    out=(((x-model['mean'].cuda())/model['std'].cuda())@model['coef'].cuda()+model['intercept'].cuda())*amplitude
    return out[None]+(p['base'] if residual else 0)


def evaluate(session):
    saved=torch.load(DEST/'linear_probes.pt',weights_only=True);models=saved['models'];amplitude=saved['amplitude'].cuda()
    choice,distance=neighbors();coords,idx=grid(32,device='cuda');mask=torch.ones(4096,device='cuda',dtype=torch.bool);mask[idx]=False
    split=json.loads((DEST/'e7_training.json').read_text())
    for ri,row in enumerate(ROWS):
        path=DEST/'recovery'/f'{row["id"]}.csv'
        if path.exists():continue
        session.check();data=trace(row);features=torch.load(DEST/'features'/f'{row["id"]}.pt',weights_only=True);records=[]
        sparsefile=DEST/'mechanism'/row['id']/'sparse_predictions.pt'
        sparse=torch.load(sparsefile,weights_only=True).cuda().float() if sparsefile.exists() else None
        for k in range(20):
            p,g=parts(data,features,k);samples=g[:,idx]
            w=1/(distance+.01);w=w/w.sum(-1,keepdim=True)
            idw=(samples[:,choice]*w[None,:,:,None]).sum(2);idw[:,idx]=samples
            methods={'R0_bilinear':p['base'],'R1_local_idw':idw,'R3_clean_guided':guided(samples,p['clean'],idx,choice,distance)}
            for li in [0,13,27]:methods[f'R2_C_layer{li}']=guided(samples,features[str(li)][k:k+1].cuda(),idx,choice,distance)
            for name,model in models.items():methods[name]=infer_probe(model,p,amplitude[k],name.startswith('R5'))
            consistent=methods['R5_linear_residual'].clone();consistent[:,idx]=samples;methods['R5_anchor_consistent']=consistent
            if sparse is not None:
                su,sc=sparse[k,:1],sparse[k,1:]
                c=p['c']
                for source,observations in [('asym',c[:,idx]-su),('matched',sc-su)]:
                    methods[f'true_{source}_bilinear']=recover(observations,coords)
                    methods[f'true_{source}_Cguided']=guided(observations,features['13'][k:k+1].cuda(),idx,choice,distance)
                    pp={**p,'base':recover(observations,coords)}
                    methods[f'true_{source}_R5']=infer_probe(models['R5_linear_residual'],pp,amplitude[k],True)
            for name,gh in methods.items():
                records.append({**identity(row,k),'method':name,
                    'split':'train' if row['id'] in split['train_ids'] else 'validation' if row['id'] in split['validation_ids'] else 'test',
                    'anchor_source':'teacher_full' if not name.startswith('true_') else 'real_sparse_network',
                    **metrics(g,gh),**band_errors(g,gh),'anchor_relative_error':ratio((gh-g)[:,idx],g[:,idx]),
                    'nonanchor_relative_error':ratio((gh-g)[:,mask],g[:,mask]),
                    'cfg_relative_error':3.5*ratio(gh-g,data['epsilon_cfg'][k:k+1].cuda())})
        csvwrite(path,records);print(f'E7 recovery {ri+1}/{len(ROWS)}',flush=True)


def contexts(session):
    """Replace teacher anchors with actual E6 contexts on the common 3-step domain."""
    from .e6_context_recovery import elapsed
    pipe=load_pipeline(ROOT);choice,distance=neighbors();coords,idx=grid(32,device='cuda')
    saved=torch.load(DEST/'linear_probes.pt',weights_only=True)
    records=[];costs=[]
    for ri,row in enumerate(MECHANISM):
        data=trace(row);features=torch.load(DEST/'features'/f'{row["id"]}.pt',weights_only=True);text,mask=encode(pipe,row)
        for k in STEPS:
            session.check();p,g=parts(data,features,k)
            x=data['x_t'][k:k+1].cuda().repeat(2,1,1,1);t=data['timesteps'][k:k+1].cuda().expand(2)
            for mode,every in [('cshare',1),('matched',4)]:
                adapter=ContextForward(pipe.transformer,mode,every)
                c,gh=adapter(x,text,t,mask);samples=patchify(gh)[:,idx]
                base=recover(samples,coords);pp={**p,'base':base}
                methods={'bilinear':base,'clean_guided':guided(samples,p['clean'],idx,choice,distance),
                    'Cguided':guided(samples,features['13'][k:k+1].cuda(),idx,choice,distance),
                    'R5':infer_probe(saved['models']['R5_linear_residual'],pp,saved['amplitude'][k].cuda(),True)}
                for name,estimate in methods.items():
                    records.append({**identity(row,k),'source':f'{mode}_every{every}','method':name,
                        **metrics(g,estimate),**band_errors(g,estimate),
                        'cfg_relative_error':3.5*ratio(estimate-g,data['epsilon_cfg'][k:k+1].cuda())})
            if ri in [0,6] and k==9:
                ops={'bilinear':lambda:recover(g[:,idx],coords),
                    'Cguided':lambda:guided(g[:,idx],features['13'][k:k+1].cuda(),idx,choice,distance),
                    'clean_guided':lambda:guided(g[:,idx],p['clean'],idx,choice,distance),
                    'R4_all':lambda:infer_probe(saved['models']['R4_all'],p,saved['amplitude'][k].cuda()),
                    'R5':lambda:infer_probe(saved['models']['R5_linear_residual'],p,saved['amplitude'][k].cuda(),True)}
                for name,fn in ops.items():
                    ms,values=elapsed(fn,20);costs.append({**identity(row,k),'method':name,'median_ms':ms,'repeats_ms':values,
                        'feature_transfers_included':name=='Cguided','probe_parameter_transfers_included':name in ['R4_all','R5']})
        csvwrite(DEST/'e7_context_anchors.csv',records);dump(DEST/'e7_recovery_costs.json',costs)
        print(f'E7 context anchors {ri+1}/{len(MECHANISM)}',flush=True)
    del pipe;torch.cuda.empty_cache()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['collect','fit','evaluate','contexts']);args=parser.parse_args()
    with Session('e7_'+args.phase) as session,torch.inference_mode():globals()[args.phase](session)
