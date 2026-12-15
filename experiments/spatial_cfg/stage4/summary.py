from .common import *
import numpy as np,pandas as pd

def stats(x):
    x=np.asarray(x,float)
    rng=np.random.default_rng(20261214)
    lo,hi=np.quantile(rng.choice(x,(4000,len(x))).mean(1),[.025,.975])
    return dict(n=len(x),mean=x.mean(),median=np.median(x),p90=np.quantile(x,.9),lo=lo,hi=hi,positive=(x>0).mean(),negative=(x<0).mean())

def quality(group):
    df=pd.read_csv(DEST/(group+'.csv'))
    rows=[];pairs=[]
    for name,g in df.groupby('method'):
        g=g.set_index('id')
        base=df[df.method=='full20'].set_index('id').loc[g.index]
        r=dict(method=name,worst=g.lpips.idxmax(),maximum=g.lpips.max())
        for metric in ['lpips','ssim','clip','reward']:
            delta=g[metric]-base[metric]
            r.update({metric+'_'+k:v for k,v in stats(g[metric]).items()})
            r.update({metric+'_delta_'+k:v for k,v in stats(delta).items()})
            r[metric+'_mad']=delta.abs().mean()
            r[metric+'_degradation']=(-delta).clip(lower=0).mean()
            r[metric+'_drop01']=(delta<-.01).mean()
        rows.append(r)
        targets=['prefix14_P0','prefix12_P0','prefix10_P0','full16','cache2']
        if '_P' in name:targets+=[name.split('_')[0]+'_'+x for x in ['P0','P1','P2','P3','P7']]
        for key in sorted(set(targets)):
            if key==name:continue
            other=df[df.method==key].set_index('id')
            for metric in ['lpips','ssim','clip','reward']:
                delta=(g[metric]-other[metric]).dropna()
                if len(delta):pairs.append(dict(method=name,base=key,metric=metric,**stats(delta)))
    csvwrite(SMALL/(group+'_quality.csv'),rows)
    csvwrite(SMALL/(group+'_paired.csv'),pairs)

def run(guard):
    for group in ['screen','development','diagnostic','internal','fresh']:
        if (DEST/(group+'.csv')).exists():quality(group)
    df=pd.concat([pd.read_csv(p) for p in (DEST/'e13_fp64').glob('*/pred.csv')])
    df=df[df.history2]
    df.groupby(['split','method','lag']).mean(numeric_only=True).to_csv(SMALL/'lag.csv')
    data=[]
    for split0,g in df.groupby('split'):
        tab=g.groupby(['id','method']).mean(numeric_only=True)
        for m,b in [('P3','P2'),('P7','P3'),('P6','P2'),('P8','P5'),('P8','P7'),('P7','wrong'),('P8','P1'),('O8','P8')]:
            a,c=[tab.xs(k,level='method') for k in [m,b]]
            for metric in ['rel','update','cos','amp','sse']:
                data.append(dict(split=split0,method=m,base=b,metric=metric,gain=1-a.sse.sum()/c.sse.sum(),**stats(a[metric]-c[metric])))
    csvwrite(SMALL/'prediction_pairs.csv',data)
    if (SMALL/'timing.csv').exists():
        timing=pd.read_csv(SMALL/'timing.csv').query('rep>=0')
        t=timing.groupby(['method','id']).median(numeric_only=True)
        data=[]
        for method,g in t.groupby(level=0):
            base=t.loc['full20'].seconds
            x=g.loc[method].seconds
            assert len(x)==3 and len(timing[timing.method==method])==15
            data.append(dict(method=method,**g.mean(numeric_only=True).to_dict(),speedup=base.mean()/x.mean(),saved=100*(1-x.mean()/base.mean()),**stats(x-base)))
        csvwrite(SMALL/'speed.csv',data)
    records=[]
    for p in sorted(DEST.glob('*.jsonl')):
        if not p.with_suffix('.json').exists():continue
        r=read(p.with_suffix('.json'));df=pd.read_json(p,lines=True)
        records.append(dict(run=p.stem,**r,**df[['temp','gpu_mib','rss_kib','host_cpu_percent','process_cpu_percent','swap_in_pages_s','swap_out_pages_s','watts']].max().to_dict(),min_available=df.available_kib.min(),disk=df.free_gib.min()))
    csvwrite(SMALL/'resources.csv',records)
