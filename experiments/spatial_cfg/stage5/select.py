from .base import *
FREQ=['F0','F1','F2']
BASE=['Cutoff','AltZero','Cache2','Extrapolate2','P2','P3','Uhalf']
def readraw(group,stages):
    return pd.concat([pd.read_csv(SMALL/f'raw_{group}_{s}.csv') for s in stages],ignore_index=True)
def speed(stages):
    return pd.concat([pd.read_csv(SMALL/f'speed_{s}.csv',index_col='name') for s in stages])
def aggregate(stages):
    df=readraw('dev',stages);v=speed(stages)
    assert df.groupby('name').size().eq(30).all()
    z=df[df.name=='Full20'].set_index('id')
    for m in ['clip','reward']:df['d'+m]=df[m]-df.id.map(z[m])
    df['drop']=df.dclip<-.01;df['negative']=(-df.dclip).clip(lower=0)
    tab=df.groupby('name').mean(numeric_only=True).join(v)
    tab['speedup']=tab.loc['Full20','seconds']/tab.seconds
    tab['loss']=np.maximum.reduce([np.zeros(len(tab)),-tab.dclip/.005,-tab.dreward/.1])
    tab['m']=[allplans()[k]['m'] if k in allplans() else k.split('_')[1] for k in tab.index]
    tab['simple']=tab.m.map({m:i for i,m in enumerate(read(SMALL/'rules.json')['simplicity'].split())})
    return tab
def choose(tb,limit=1,deploy=False):
    sel=tb[tb.loss<=limit]
    if sel.empty:
        if deploy:return None
        return tb.sort_values(['loss','simple']).index[0]
    order=['drop','simple','seconds'] if deploy else ['reward','negative','simple','seconds']
    return sel[sel.seconds<=sel.seconds.min()*1.02].sort_values(order,ascending=[True]*3 if deploy else [False,True,True,True]).index[0]
def candidates(tab,methods,n=None):
    sub=tab[tab.m.isin(methods)&(tab.n!=20)]
    return sub if n is None else sub[sub.n==n]
def hashes():
    return {p.name:sha256(p) for p in [*Path(__file__).parent.glob('*.py'),*Path(__file__).parent.glob('*.sh'),SMALL/'rules.json',SMALL/'split.json',SMALL/'solver.json',PRE/'coeff.json',*SMALL.glob('fit*.json')]}
def run(g,phase):
    if phase=='gate':
        tab=aggregate(['base','12','10'])
        enabled=bool(candidates(tab,FREQ).loss.min()>1)
        dump(SMALL/'grid14.json',dict(enabled=enabled,loss=candidates(tab,FREQ).loss.to_dict()))
        print(enabled,candidates(tab,FREQ)[['dclip','dreward','loss']]);return
    tab=aggregate(grids());p=allplans()
    deploy=tab[tab.simple.notna()]
    high=deploy[(deploy.loss<=.4)&(deploy.speedup>=1.1)]
    picks=dict(conservative=choose(deploy,.4,True),aggressive=choose(deploy,1,True),fidelity=None if high.empty else high.lpips20.idxmin())
    main=choose(candidates(tab,FREQ));n=p[main]['n'];m=p[main]['m']
    simple={str(i):choose(candidates(tab,BASE,i)) for i in [12,10,14] if i in tab.n.values}
    alt=choose(candidates(tab,BASE[1:],n))
    budget={10:[7,8],12:[9],14:[10,11]}[n]
    near=min((k for k in tab.index if k.startswith('Full')),key=lambda k:abs(tab.loc[k,'seconds']-tab.loc[main,'seconds']))
    equal=f'{n}_'+{'F0':'Equal0','F1':'EqualNorm','F2':'Equal2'}[m]
    core=['Full20','Full12','20_P2',main,f'Full{n}',*[f'Full{i}' for i in budget],near,f'{n}_Cutoff',simple[str(n)],alt,*picks.values(),f'{n}_Cache2',equal]
    if m=='F1':core.append(f'{n}_F0')
    for k in list(core):
        if k in p:core.append('Full'+str(p[k]['n']))
    print(main,tab.loc[main,'loss'],simple,picks,near,equal)
    if phase=='choose':
        dump(SMALL/'extra.json',{} if equal in p else {equal:plan(n,equal.split('_')[1])})
        tab.to_csv(SMALL/'ranking.csv')
        return
    if equal not in p:
        assert len(readraw('dev',['extra']))==30
        p.update(plans('extra'))
    result=dict(plans={k:p[k] for k in core if k},main=main,diagnostic_only=bool(tab.loc[main,'loss']>1),strong=simple,alternate=alt,**picks,near=near,equal=equal,budget=budget,hashes=hashes(),rules=read(SMALL/'rules.json'),test_ids=[r['id'] for r in split5()['test']],timing=dict(rows=[r['id'] for r in split5()['dev'][:5]],warm=2,repeats=5),primary=[main,'Full20',simple[str(n)],alt,equal,near],coeff={str(i):read(SMALL/f'fit{i}.json') for i in [10,12,14] if (SMALL/f'fit{i}.json').exists()})
    path=SMALL/'freeze.json'
    if path.exists():assert read(path)==result
    else:
        assert not (DEST/'images/test').exists()
        dump(path,result)
