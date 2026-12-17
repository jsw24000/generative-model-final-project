"""Successive screening. No test observations enter this module."""
from .base import *
from itertools import combinations

def omit(n,t,m='Cache2'):
    ix=[j for j in range(n) if j not in t]
    return dict(n=n,k=len(ix),ix=ix,m=m)

def table(stage,group='dev'):
    df=pd.read_csv(SMALL/f'raw_{group}_{stage}.csv')
    return df.groupby('name')[['clip','reward','lpips20','lpipsN']].mean()

def pick(df,keys):
    def loss(name):
        d=df.loc['Full20']-df.loc[name]
        return max(0,d['clip']/.005,d.reward/.1),df.loc[name,'lpips20'],name
    return min(keys,key=loss)

def risk(g):
    pipe=load_pipeline(ROOT);rows=[]
    for n in [10,12]:
        for row in split5()['dev'][:4]:
            _,state,_=original(pipe,row,plan(n),{},g,'teacher')
            sch=copy.deepcopy(pipe.scheduler);sch.set_timesteps(n,device='cuda')
            for t,(x,c,truth,e) in enumerate(state.tape):
                if t:y=advance(copy.deepcopy(sch),(c.float()+3.5*last).half(),x)
                ref=advance(sch,e,x)
                if t:rows.append(dict(name=f'O{n}_{t}',id=row['id'],solver=ratio(y.float()-ref,ref.float()-x)))
                last=truth
    csvwrite(SMALL/'solver.csv',rows)

def schedule(n):
    d=pd.read_csv(SMALL/'raw_dev_risk.csv').merge(pd.read_csv(SMALL/'solver.csv'),on=['name','id'])
    q=d[d.n==n].groupby('name')[['lpipsN','solver','clip','reward']].mean()
    q.index=[int(k.split('_')[1]) for k in q.index]
    q['risk']=(q*[1,1,-1,-1]).rank().mean(axis=1)
    q.sort_index().to_csv(SMALL/f'risk{n}.csv',index_label='t')
    return q.risk

def run(g,stage):
    path=SMALL/'configs.json';configs=read(path)
    core={k:v for k,v in configs['pilot'].items() if k.startswith('Full')}
    core['Full11']=plan(11)
    def note(s):
        print(s)
        with (SMALL/'progress.md').open('a') as f:f.write('\n'+s+'\n')
    if stage=='expand':
        d=table('pilot')
        failure=pd.read_csv(SMALL/'decode.csv').groupby('name').finite.all()
        key=pick(d,[k for k in failure[failure].index if k.endswith('B')])
        speed=pd.read_csv(SMALL/'speed_pilot.csv',index_col=0).seconds
        assert speed[key]<.96*speed.Full12
        note(f'E24 初筛选出 {key}，6 图 LPIPS20 {d.loc[key,"lpips20"]:.4f}，相对 Full12 加速 {speed.Full12/speed[key]:.3f}×。仅展开该规则。')
        configs[stage]={key+'_'+s:{**configs['pilot'][key],**v} for s,v in dict(light=dict(p=.25),short=dict(a=8,b=20),early=dict(skip=[0,1]),safe=dict(p=.25,a=8,b=20,skip=[0,1,2,3]),tail=dict(p=.25,skip=list(range(6)))).items()}
        configs['risk']={**{k:v for k,v in core.items() if v['n']>=10},**{f'O{n}_{j}':omit(n,[j]) for n in [10,12] for j in range(1,n)}}
    elif stage=='development':
        d=pd.concat([table('pilot'),table('expand')])
        failed=set(pd.read_csv(SMALL/'decode.csv').query('finite==False').name)
        failed.update(k for k in configs['expand'] if any(not read(DEST/'images/dev'/row['id']/(k+'.json'))['finite_decoder'] for row in subset('dev','expand')))
        key=pick(d,[k for k in d.index if k.startswith('S') and k not in failed])
        spatial_keys=[key]
        pool={**configs['pilot'],**configs['expand']}
        cfg={**core,'20_P2':plan(20,'P2'),'12_Cache2':plan(12,'Cache2')}
        for k in spatial_keys:cfg[k]=pool.get(k,spatial(int(k[1]),k[2]=='B'))
        cfg['S1A_safe']=dict(pool['S1B_safe'],res=False)
        cfg['S1B_ten']={**pool['S1B_safe'],**plan(10)}
        note(f'E24 扩展后进入开发的空间组 {spatial_keys}。E25 以4图单步干预的四项平均秩分配预算。')
        for n,k in [(12,10),(12,8),(10,8)]:
            q=schedule(n);tag=f'N{n}K{k}_'
            for m in ['Cutoff','P2']:cfg[tag+m]=omit(n,range(k,n),m)
            cfg[tag+'Uniform']=omit(n,np.round(np.linspace(0,n-1,n-k+1))[1:].astype(int))
            best=min((t for t in combinations(range(1,n),n-k) if all(b>a+1 for a,b in zip(t,t[1:]))),key=lambda t:q.loc[list(t)].sum())
            cfg[tag+'Risk']=omit(n,best);note(f'{tag}Risk 省略 {best}')
        configs[stage]=cfg
    elif stage in ['valid','test']:
        prev='development' if stage=='valid' else 'valid'
        d=table(prev,'dev' if stage=='valid' else 'valid')
        tags=['S','N12K10','N12K8','N10K8']
        keys=list(core)+['20_P2','12_Cache2']
        for tag in tags:
            options=[k for k in d.index if k.startswith(tag)]
            keys.append(pick(d,options))
            if stage=='valid' and tag!='S':
                keys.extend(k for k in options if k.endswith('Risk') and k not in keys)
        for fixed in ['N12K8_P2','S1B_safe','N12K10_P2']:
            if fixed not in keys:keys.append(fixed)
        configs[stage]={k:configs[prev][k] for k in keys}
        note(f'E26 根据 {prev} 组均值相对 Full20 的最大归一化损失，再按 LPIPS20 排序。{stage} 选入 {keys}。')
    else:raise ValueError(stage)
    dump(path,configs)
    if stage=='test':
        dump(SMALL/'freeze.json',dict(time=time.time(),hashes=hashes(),plans=configs['test'],protocol=read(SMALL/'protocol.json'),selection='one per mild budget and spatial winner plus N12K10_P2 N12K8_P2 and S1B_safe; fixed anchors; no retuning',seed=SEED))
