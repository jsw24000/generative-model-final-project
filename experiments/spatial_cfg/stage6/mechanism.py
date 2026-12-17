from .base import *
from scipy.stats import spearmanr
def run(g):
    pipe=load_pipeline(ROOT);blocks=pipe.transformer.transformer_blocks
    assert len(blocks)==28
    for row in split5()['dev'][:10]:
        path=DEST/'mechanism'/(row['id']+'.csv')
        if path.exists():continue
        records=[];handles=[];cache={};step=[0]
        def tap(j):
            def hook(block,args,out):
                t=step[0]
                if t in [0,2,4,6,8,10,11]:
                    if j in [4,8]:
                        assert out.shape==(2,4096,1152)
                        cache[j]=out
                    else:
                        for a,h in cache.items():
                            u,c=(out.float()-h.float()).chunk(2)
                            scores=[score(h,i,rng6(row,t)).flatten().cpu().numpy() for i in range(5)]
                            for name,v in [('C',c),('U',u),('D',c-u)]:
                                z=var(v).flatten().cpu().numpy()
                                risky=np.argsort(z)[-256:]
                                for label,x in zip(['S0','S1','S2','S3','S4','Oracle'],scores+[z]):
                                    ix=np.argsort(x)
                                    records.append(dict(id=row['id'],t=t,a=a,b=j,target=name,score=label,rho=spearmanr(x,z).statistic,
                                        recall=np.isin(ix[-256:],risky).mean(),energy=z.sum(),**{f'e{k}':z[ix[:1024*k//100]].sum()/z.sum() for k in (25,50,75)}))
                if j==24:cache.clear();step[0]+=1
            return hook
        for j in [4,8,20,24]:handles.append(blocks[j-1].register_forward_hook(tap(j)))
        try:
            _,state,log=original(pipe,row,plan(12),{},g,'teacher')
            assert step[0]==12 and log['initial']==read(LAST/'images/dev'/row['id']/'Full12.json')['initial']
        finally:
            for handle in handles:handle.remove()
        csvwrite(path,records);print(row['id'])
    df=pd.concat([pd.read_csv(p) for p in (DEST/'mechanism').glob('*.csv')])
    df.to_csv(SMALL/'mechanism.csv',index=False)
    print(df.query('a==4 and b==24').groupby(['target','score'])[['rho','recall','e50']].mean())
