from .base import *
def run(g):
    for group in ['test','diag']:
        df=pd.read_csv(SMALL/f'detail_{group}.csv')
        data=[]
        for (method,ref,crop),z in df.groupby(['name','base','crop']):
            g.check();n=len(z);assert n==len(split5()[group])
            ix=np.random.default_rng(SEED).integers(n,size=(10000,n))
            for k in ['lpips','ssim']:
                x=z.sort_values('id')[k].to_numpy()
                lo,hi=np.quantile(x[ix].mean(axis=1),[.025,.975])
                data.append(dict(name=method,base=ref,crop=crop,metric=k,mean=x.mean(),median=np.median(x),p10=np.quantile(x,.1),p90=np.quantile(x,.9),lo=lo,hi=hi))
        csvwrite(SMALL/f'distance_{group}.csv',data)
    df=pd.read_csv(SMALL/'raw_test_test.csv')
    sp=pd.read_csv(SMALL/'speed.csv',index_col='name')
    pairs=pd.read_csv(SMALL/'test_pairs.csv')
    for k in ['clip','reward','lpips20','ssim20']:
        z=df.pivot(index='id',columns='name',values=k)
        for r in pairs.itertuples():
            x=z[r.name]-z[r.base]
            assert abs(x.mean()-getattr(r,k+'_delta'))<1e-10
            assert abs((x*(-1 if k=='lpips20' else 1)>0).mean()-getattr(r,k+'_win'))<1e-10
    for k,r in sp.iterrows():
        assert r.near==min((j for j in sp.index if j.startswith('Full') and j!=k),key=lambda j:abs(sp.at[j,'seconds']-r.seconds))
    e=pd.read_csv(SMALL/'mechanism.csv')
    assert len(e)==10*7*4*3*6 and len(pd.read_csv(SMALL/'merge_analysis.csv'))==200
    z=e.groupby(['target','a','b','t','score'])[['rho','e50','recall']].mean()
    z.to_csv(SMALL/'depth.csv')
    for v,k in [('D','S3'),('C','S1')]:
        y=z.loc[v].e50.unstack()
        print(v,y[k].min(),y[k].max(),(y[k]<y.S2).sum(),(y[k]==y.drop(columns=['Oracle']).min(axis=1)).sum())
    print(pd.read_csv(SMALL/'smooth.csv').mean(numeric_only=True))
    print('Pair, ranking, count and near-baseline checks passed')
