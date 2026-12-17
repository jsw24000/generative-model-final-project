from .select import *
METRICS=['clip','reward','lpips20','ssim20','lpipsN','ssimN']
def compare(df,group,refs):
    raw=[];summary=[];table=[]
    ids=sorted(df.id.unique())
    indices=np.random.default_rng(SEED).integers(len(ids),size=(10000,len(ids)))
    weights=np.array([np.bincount(idx,minlength=len(ids)) for idx in indices],float)/len(ids)
    for name,a in df.groupby('name'):
        a=a.set_index('id').loc[ids]
        n=int(a.n.iloc[0])
        for b in sorted(set(refs[name]+['Full20','Full'+str(n)])):
            if b not in set(df.name):continue
            base=df[df.name==b].set_index('id').loc[ids]
            keys=METRICS if b=='Full20' else METRICS[:4]
            delta=a[keys]-base[keys]
            raw.extend(delta.assign(name=name,base=b).reset_index().to_dict('records'))
            info=dict(name=name,base=b,count=len(a),clip_mad=delta['clip'].abs().mean(),negative=(-delta['clip']).clip(lower=0).mean(),drop=(delta['clip']<-.01).mean(),drops=int((delta['clip']<-.01).sum()),reward_loss=(-delta.reward).clip(lower=0).mean(),worst=a.lpips20.idxmax())
            lo,hi=np.quantile(weights@delta.values,[.025,.975],axis=0)
            for j,k in enumerate(keys):
                v=delta[k];sign=-1 if k.startswith('lpips') else 1
                for key,z in [('mean',a[k].mean()),('median',a[k].median()),('delta',v.mean()),('dmedian',v.median()),('win',(sign*v>0).mean()),('lo',lo[j]),('hi',hi[j]),('p90',a[k].quantile(.9)),('dp10',v.quantile(.1))]:info[k+'_'+key]=z
            summary.append(info)
            if b=='Full20':
                for key,lim in [('conservative',(-.002,-.05)),('aggressive',(-.005,-.10))]:
                    for suffix in ['delta','lo']:info[key+'_'+suffix]=all(info[m+'_'+suffix]>=h for m,h in zip(keys,lim))
                table.append(info)
    csvwrite(SMALL/f'{group}_differences.csv',raw);csvwrite(SMALL/f'{group}_pairs.csv',summary)
    return pd.DataFrame(table).set_index('name')

def run(g):
    freeze=read(SMALL/'freeze.json')
    for group in ['dev','test','diag']:
        g.check()
        stages=grids()+(['extra'] if plans('extra') else []) if group=='dev' else ['test']
        df=readraw(group,stages)
        sp=speed(stages);sp['speedup']=sp.loc['Full20','seconds']/sp.seconds
        refs={}
        for name,f in df.groupby('name'):
            n=int(f.n.iloc[0]);same=list(df[(df.n==n)&(df.k==f.k.iloc[0])].name.unique())
            choices=[k for k in sp.index if k.startswith('Full') and k!=name]
            near=min(choices,key=lambda k:abs(sp.loc[k,'seconds']-sp.loc[name,'seconds']))
            refs[name]=same+[near,freeze['near']]+[f'Full{i}' for i in {10:[7,8],12:[9],14:[10,11]}.get(n,[])]
            base=sp.loc[f'Full{n}','seconds'];v=sp.loc[name,'seconds']
            sp.loc[name,'sampling']=sp.loc['Full20','seconds']/base;sp.loc[name,'cfg']=base/v
            sp.loc[name,'near']=near;sp.loc[name,'near_delta']=v-sp.loc[near,'seconds']
            sp.loc[name,'within5']=abs(v/sp.loc[near,'seconds']-1)<=.05
            if f'{n}_Cutoff' in sp.index:sp.loc[name,'cutoff_delta']=v-sp.loc[f'{n}_Cutoff','seconds']
        tab=compare(df,group,refs).join(sp)
        xyz=tab[['seconds','clip_mean','reward_mean','lpips20_mean']].values*[1,-1,-1,1]
        tab['pareto']=[not ((xyz<=x).all(1)&(xyz<x).any(1)).any() for x in xyz]
        tab.to_csv(SMALL/f'{group}_summary.csv')
        print(group,tab[['speedup','cfg','clip_delta','reward_delta','lpips20_mean','conservative_lo','aggressive_lo']].round(5).to_string())
