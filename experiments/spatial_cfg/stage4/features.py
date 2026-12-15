"""Streaming paired block taps. Diffusers 0.33.1 layout, see ../third_party/NOTICE.md."""
from .common import *
from ..stage2.model import prepare,finish,blockcall,encode,native
import numpy as np,pandas as pd
from scipy.stats import spearmanr
layers=[0,6,13,20,27]
times=[0,2,5,8,11,14,17,19]
mech=MECHANISM[:6]+diag[1:3]
def pre_ff(block,h,mod,tx,mask):
    shift,scale,gate,bias,gain,ffgate=(block.scale_shift_table[None]+mod.reshape(len(h),6,-1)).chunk(6,dim=1)
    sa=block.attn1(block.norm1(h)*(1+scale)+shift)
    residual=gate*sa
    z=h+residual
    cross=block.attn2(z,encoder_hidden_states=tx,attention_mask=mask)
    z=z+cross
    return z,block.norm2(z)*(1+gain)+bias,ffgate,sa,residual,cross

def extract(pipe,d,k,text,mask):
    x=d['x_t'][k:k+1].cuda().repeat(2,1,1,1);t=d['timesteps'][k:k+1].cuda().expand(2)
    taps={};handles=[];begin=None
    def capture(j):
        def hook(block,args,kw,out):
            nonlocal begin
            h=args[0];mod=kw['timestep']
            if begin is None:begin=h
            gates=(block.scale_shift_table[None]+mod.reshape(2,6,-1)).chunk(6,dim=1)
            taps[j,'input']=h
            taps[j,'sa']=gates[2]*taps[j,'sa_raw']
            taps[j,'ff']=gates[5]*taps[j,'ff_raw']
            taps[j,'output']=out
            taps[j,'interval']=out.float()-begin.float()
            begin=out
        return hook
    for j in layers:
        block=pipe.transformer.transformer_blocks[j]
        for name,module in [('sa_raw',block.attn1),('cross',block.attn2),('ff_raw',block.ff)]:
            handles.append(module.register_forward_hook(lambda m,a,o,key=(j,name):taps.__setitem__(key,o)))
        handles.append(block.register_forward_hook(capture(j),with_kwargs=True))
    try:raw=native(pipe,x,text,t,mask)
    finally:
        for handle in handles:handle.remove()
    assert torch.equal(raw[:,:4].cpu(),torch.cat([d['epsilon_u'][k:k+1],d['epsilon_c'][k:k+1]]))
    return taps

def rank_tokens(u,c,a,b,prev,meta):
    # Current and previous gated U/C. All tokens share the previous full update time.
    diff=a-b;err=(u-c-diff).square().sum(-1).flatten()
    size=lambda x:x.square().sum(-1).flatten()
    idx=torch.arange(4096,device='cuda')
    grid=(idx%4)*2+(idx//64)%2
    scores=dict(grid=-grid,random=torch.rand(4096,device='cuda'),magnitude=size(diff),
                variation=size(diff-prev),conditional=size(c-b),age=idx*0,oracle=err)
    scores['combined']=sum(scores[k]/scores[k].mean().clamp_min(1e-10) for k in ['magnitude','variation','conditional'])
    target=err.argsort(descending=True,stable=True);rows=[]
    if float(err.sum())<1e-10:return []
    for key,score in scores.items():
        sel=score.argsort(descending=True,stable=True)
        rho=spearmanr(score.cpu().numpy(),err.cpu().numpy()).statistic if score.min()!=score.max() else np.nan
        for n in [0,512,1024,2048,4096]:
            covered=float(err[sel[:n]].sum()/err.sum())
            recall=float(torch.isin(sel[:n],target[:n]).float().mean()) if n else np.nan
            rows.append(dict(**meta,selector=key,fraction=n/4096,coverage=covered,spearman=rho,recall=recall,
                remaining=np.sqrt(max(0,1-covered)),rel_d=np.sqrt(max(0,1-covered))*ratio(u-c-diff,u-c)))
    return rows

def stats(now,past,meta):
    u,c=now.float().chunk(2);d=u-c
    r=dict(**meta,cu=cosine(c,u),d_c=ratio(d,c),d_norm=scalar(d.norm()),**spectrum(d))
    if past is None:return r
    a,b=past.float().chunk(2);v=a-b;y=c-b
    r.update(shared=cosine(y,u-a),d_cos=cosine(v,d) if min(v.norm(),d.norm())>1e-7 else np.nan,
             change=ratio(d-v,d) if d.norm()>1e-7 else np.nan)
    arr=torch.stack([d,v,y,u]).flatten(1)
    q=(arr@arr.T).cpu().numpy().astype(float)
    return {**r,**{f'q{i}{j}':q[i,j] for i in range(4) for j in range(4)}}

def coefficients(q):
    a=q[1:3,1:3];scale=np.sqrt(a.diagonal().clip(1e-12))
    w=np.linalg.solve(a/np.outer(scale,scale)+np.eye(2)*1e-5,q[0,1:3]/scale)/scale
    return [float(q[0,1]/max(q[1,1],1e-12)),*w.tolist()]

def run(guard):
    pipe=load_pipeline(ROOT)
    for row in mech:
        d=trace(row);text,mask=encode(pipe,row)
        for k in times:
            p=DEST/'features'/row['id']/str(k)
            if (p/'stats.csv').exists():continue
            guard.cool();torch.manual_seed(42+k)
            prev={}
            if k:
                first=extract(pipe,d,k-2,text,mask)
                for j in layers:
                    a,b=first[j,'ff'].float().chunk(2);prev[j]=a-b
                del first
            past=extract(pipe,d,k-1,text,mask) if k else {}
            now=extract(pipe,d,k,text,mask)
            records=[];tokens=[]
            for (j,m),value in now.items():
                guard.check()
                meta=dict(id=row['id'],group=row['group'],fit=row in mech[:3],layer=j,t=k,module=m)
                records.append(stats(value,past.get((j,m)),meta))
                if k and m=='ff':
                    tokens+=rank_tokens(*value.float().chunk(2),*past[j,m].float().chunk(2),prev[j],meta)
            csvwrite(p/'tokens.csv',tokens);csvwrite(p/'stats.csv',records)
            del now,past,value
        print(row['id'])
    table=pd.concat([pd.read_csv(p) for p in (DEST/'features').glob('*/*/stats.csv')])
    table.to_csv(DEST/'features.csv',index=False)
    co={};data=[]
    def gram(r):return np.array([[r[f'q{i}{j}'] for j in range(4)] for i in range(4)])
    for (layer,module),df in table[table.t>0].groupby(['layer','module']):
        q=gram(df[df.fit].mean(numeric_only=True));alpha,beta,gamma=coefficients(q)
        co[f'{layer}_{module}']=[alpha,beta,gamma]
        for _,r in df.iterrows():
            q=gram(r)
            for i,(v,w) in enumerate([(0,0),(1,-1),(0,0),(1,0),(alpha,0),(beta,gamma)]):
                h=np.array([-1,v,w,0]);err=0 if i==0 else np.sqrt(max(0,h@q@h))
                data.append(dict(id=r.id,group=r.group,layer=layer,module=module,t=r.t,fit=r.fit,method=f'M{i}',
                   rel_u=err/np.sqrt(q[3,3]),rel_d=err/np.sqrt(q[0,0]) if q[0,0]>1e-10 else np.nan))
    dump(SMALL/'feature_coeff.json',co)
    scores=pd.DataFrame(data);scores.to_csv(DEST/'feature_errors.csv',index=False)
    choice=scores[(scores.fit)&(scores.module=="ff")&(scores.method=="M3")].groupby("layer").rel_d.mean().nsmallest(2).index.tolist()
    dump(SMALL/"layer_choice.json",choice)
    test=scores[(~scores.fit)&(scores.group=='coco')]
    out=test.groupby(['module','method'])[['rel_u','rel_d']].mean()
    out.to_csv(SMALL/'feature_errors.csv');print(out.unstack().rel_d)
    token=pd.concat([pd.read_csv(p) for p in (DEST/'features').glob('*/*/tokens.csv')])
    token[(~token.fit)&(token.group=='coco')].groupby(['selector','fraction'])[['coverage','spearman','recall','remaining','rel_d']].mean().to_csv(SMALL/'token.csv')
