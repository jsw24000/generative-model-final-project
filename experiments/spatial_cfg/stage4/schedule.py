"""Select refresh positions on development data, then freeze the candidate grid."""
from .common import *
import pandas as pd,numpy as np
from functools import lru_cache

def choices(b,sens,risk):
    @lru_cache(None)
    def opt(s,n):
        if n==0:return sum(risk[s+1:,s]),[s]
        return min((sum(risk[s+1:j,s])+opt(j,n-1)[0],[s]+opt(j,n-1)[1]) for j in range(s+1,21-n))
    def spread(k,stop):return list(map(int,np.linspace(0,stop,k).round()))
    return dict(prefix=list(range(b)),uniform=spread(b,19),
        early=list(range(b//2))+[b//2+i for i in spread(b-b//2,19-b//2)],
        middle=[0]+list(range(10-(b-2)//2,10+(b-2)//2))+[19],
        late=list(range(b-2))+[16,18],
        sensitivity=sorted([0]+[int(i) for i in np.argsort(-sens[1:])[:b-1]+1]),dp=opt(0,b-1)[1])

def run(guard):
    scores=pd.read_csv(DEST/'causal.csv')
    data=[]
    for r in scores.itertuples():
        if r.method=='full20':continue
        records=read(Path(r.path).with_suffix('.json'))
        m,t,*extra=r.method.split('_')
        data.append(dict(id=r.id,group=r.group,method=m,t=int(t),second=int(extra[0]) if extra else -1,
            lpips=r.lpips,ssim=r.ssim,clip=r.clip,reward=getattr(r,'reward',None),latent=records[-1]['drift'],**{k:records[0][k] for k in ['g','update','next_rel']}))
    df=pd.DataFrame(data);df.to_csv(DEST/'interventions.csv',index=False)
    table=df[df.group=='coco'].groupby(['method','t','second']).mean(numeric_only=True)
    table.to_csv(SMALL/'causal_mean.csv')
    sens=table.loc['P0'].xs(-1,level='second').lpips.to_numpy()
    assert len(sens)==20
    # First-order proxy estimated with the P7 training coefficients and dev Grams.
    W=read(DEST/'coeff.json');error=np.zeros((20,20))
    from .e13 import design
    for r in dev:
        m=torch.load(DEST/'e13_fp64'/r['id']/'gram.pt',weights_only=True).numpy()
        for t in range(1,20):
            for s in range(t):
                X=design(t,s);q=X@m@X.T
                w=np.column_stack((W[f'P7_{t}_{s}'],-np.ones(3)))
                error[t,s]+=np.sqrt(np.einsum('bi,bij,bj->',w,q,w)/q[:,3,3].sum())/len(dev)
    risk=error*sens[:,None]
    plans={};schedules=[]
    for b in (10,12,8,14):
        for key,idx in choices(b,sens,risk).items():
            assert len(set(idx))==len(idx)==b and idx[0]==0
            schedules.append(dict(budget=b,name=key,steps=' '.join(map(str,idx)),risk=sum(risk[t,max(i for i in idx if i<=t)] for t in range(20))))
            for method in ['P0','P1','P2','P3','P8','P7']:
                plans[f'{key}{b}_{method}']=dict(refresh=idx,method=method)
        for scale in ['stage','boost']:
            plans[f'dp{b}_P8_{scale}']=dict(**plans[f'dp{b}_P8'],scale=scale)
    dump(SMALL/'screen.json',plans);csvwrite(SMALL/'schedules.csv',schedules)
    print(sens);print(pd.DataFrame(schedules).to_string(index=False))
