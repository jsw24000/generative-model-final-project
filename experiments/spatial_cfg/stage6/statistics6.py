from .base import *

def speeds(stage):
    sp=pd.read_csv(SMALL/f'speed_{stage}.csv',index_col='name')
    tim=pd.read_csv(SMALL/f'timing_{stage}.csv').query('repeat>=0')
    sp['rss']=tim.groupby('name').rss.max()
    sp['speedup']=sp.loc['Full20','seconds']/sp.seconds
    for key,c in plans(stage).items():
        sec=sp.at[key,'seconds'];same=f"Full{c['n']}"
        near=min((k for k in sp.index if k.startswith('Full') and k!=key),key=lambda k:abs(sp.at[k,'seconds']-sec))
        rel=sec/sp.at[near,'seconds']-1
        for k,v in dict(near=near,near_gap=rel,within5=abs(rel)<=.05,independent=sp.at[same,'seconds']/sec,
            forwards=c['n'],C=c['n'],U=c['k'],tokens=int(tim[tim.name==key].tokens.iloc[0])).items():sp.loc[key,k]=v
    return sp

def compare(df,refs):
    ids=sorted(df.id.unique());n=len(ids)
    w=np.random.default_rng(SEED).multinomial(n,np.ones(n)/n,10000)/n
    rows=[];diff=[]
    for key,a in df.groupby('name'):
        a=a.set_index('id').loc[ids];same='Full'+str(int(a.n.iloc[0]))
        for ref in sorted(set(['Full20',same]+refs.get(key,[]))):
            b=df[df.name==ref].set_index('id').loc[ids]
            cols=['clip','reward','lpips20','ssim20']
            delta=a[cols]-b[cols]
            if same==ref:
                for k in ['lpipsN','ssimN']:delta[k]=a[k]-b[k]
            diff.append(delta.assign(name=key,base=ref).reset_index())
            r=dict(name=key,base=ref,count=n,clip_mad=delta['clip'].abs().mean(),negative=(-delta['clip']).clip(lower=0).mean(),
                drop=(delta['clip']<-.01).mean(),severe=(delta.reward<-.5).mean(),worst_clip=delta['clip'].idxmin(),worst_reward=delta.reward.idxmin(),worst_lpips=a.lpips20.idxmax())
            for k in delta:
                v=delta[k];x=a[k];sgn=-1 if k.startswith('lpips') else 1
                lo,hi=np.quantile(w@v.values,[.025,.975]);l,h=np.quantile(w@x.values,[.025,.975])
                for tag,val in dict(mean=x.mean(),lower=l,upper=h,median=x.median(),p10=x.quantile(.1),p90=x.quantile(.9),delta=v.mean(),lo=lo,hi=hi,dmedian=v.median(),dp10=v.quantile(.1),dp90=v.quantile(.9),win=(sgn*v>0).mean()).items():r[k+'_'+tag]=val
            for tag,l,h in [('conservative',-.002,-.05),('aggressive',-.005,-.1)]:
                for stat in ['delta','lo']:r[tag+'_'+stat]=r['clip_'+stat]>=l and r['reward_'+stat]>=h
            rows.append(r)
    return pd.DataFrame(rows),pd.concat(diff)

def profiles():
    rows=[]
    for p in sorted((DEST/'profiles').glob('*/*.json')):
        d=read(p);d.pop('begin_ms',None)
        def cost(l):return 12*l*1152**2+2*l*l*1152
        count=2*(d['n']-len(d.get('skip',[])))*(d.get('b',0)-d.get('a',0))
        full=(d['n']+d['k'])*28
        proxy=(full-count)*cost(4096)+count*cost(4096-int(3072*d.get('p',0)))
        rows.append(dict(stage=p.parent.name,**d,proxy=proxy/(56*20*cost(4096)),overhead=sum(d.get(k+'_ms',0) for k in ['score','sort','merge','restore'])))
    pd.DataFrame(rows).to_csv(SMALL/'profiles.csv',index=False)

def run(g):
    profiles();dev=[]
    for stage,group in [('pilot','dev'),('expand','dev'),('development','dev'),('valid','valid'),('test','test'),('test','diag')]:
        g.check()
        df=pd.read_csv(SMALL/f'raw_{group}_{stage}.csv')
        if stage=='expand':df=pd.concat([df,pd.read_csv(SMALL/'raw_dev_pilot.csv')])
        if stage in ('pilot','expand'):
            if stage=='pilot':continue
            sp=pd.concat([pd.read_csv(SMALL/f'speed_{s}.csv',index_col='name') for s in ['pilot','expand']])
            refs={k:['Full8','Full10'] for k in sp.index}
        else:
            sp=speeds(stage)
            refs={k:[sp.at[k,'near'],'Full12','Full10','12_Cache2']+[j for j in sp.index if k.startswith('N') and k.split('_')[0]==j.split('_')[0]] for k in sp.index}
        pairs,diff=compare(df,refs)
        if group not in ['test','diag']:
            dev.append(pairs.join(sp,on='name').assign(stage='screen' if stage=='expand' else stage))
            continue
        sp.to_csv(SMALL/'speed.csv')
        det=pd.read_csv(SMALL/f'detail_{group}.csv')
        stats=det.query('crop==0').groupby('name')[['lpips','ssim']].mean().add_suffix('_near')
        tab=pairs.query('base=="Full20"').set_index('name').join(sp).join(stats)
        for m in ['lpipsN','ssimN']:tab[m+'_mean']=df.groupby('name')[m].mean()
        for k,cols in dict(clip=['clip_mean'],reward=['reward_mean'],fidelity=['lpips20_mean'],joint=['clip_mean','reward_mean','lpips20_mean','ssim20_mean']).items():
            x=tab[['seconds']+cols].to_numpy(copy=True)
            x*=np.array([1]+[1 if i.startswith('lpips') else -1 for i in cols])
            tab['pareto_'+k]=[not ((x<=z).all(1)&(x<z).any(1)).any() for z in x]
        tab.to_csv(SMALL/f'{group}_summary.csv')
        pairs.to_csv(SMALL/f'{group}_pairs.csv',index=False)
        diff.to_csv(SMALL/f'{group}_differences.csv',index=False)
        print(group,tab[['seconds','speedup','clip_delta','reward_delta','lpips20_mean','ssim20_mean','aggressive_lo']].round(5))
    pd.concat(dev).to_csv(SMALL/'development_quality.csv',index=False)
