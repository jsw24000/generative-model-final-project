from .online import *
def run(g,stage):
    final=stage=='test'
    pipe=load_pipeline(ROOT);cfgs=plans(stage);keys=list(cfgs)
    ws={n:coeff(n) for n in {v['n'] for v in cfgs.values()}}
    root=DEST/'timing'/stage
    for i,row in enumerate(split5()['dev'][:5 if final else 3]):
        count=5 if final else 3
        missing=[k for k in keys if any(not (root/row['id']/f'{k}_{j}.json').exists() for j in range(count))]
        for j in range(-2,count):
            offset=(j+i)%len(keys)
            for name in keys[offset:]+keys[:offset]:
                p=root/row['id']/f'{name}_{j}.json'
                if name not in missing or (j>=0 and p.exists()):continue
                cfg=cfgs[name]
                _,_,log=sample(pipe,row,cfg,ws[cfg['n']],g,'time')
                dump(p,dict(**log,name=name,repeat=j,stage=stage))
            print(stage,i,j)
    for name,cfg in cfgs.items():
        path=DEST/'profiles'/stage/(name+'.json')
        if path.exists():continue
        _,_,log=sample(pipe,split5()['dev'][0],cfg,ws[cfg['n']],g,'profile')
        dump(path,dict(**log,name=name))
    records=[read(p) for p in sorted(root.glob('*/*.json'))]
    csvwrite(SMALL/f'timing_{stage}.csv',records)
    df=pd.DataFrame(records).query('repeat>=0')
    a=df.groupby(['name','id'])[['seconds','denoiser']].median().groupby('name').mean()
    a['p95']=df.groupby('name').seconds.quantile(.95);a['peak']=df.groupby('name').peak.max()
    a.to_csv(SMALL/f'speed_{stage}.csv')
