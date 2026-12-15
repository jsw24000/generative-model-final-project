from .summary import *
def run(guard):
    from PIL import Image
    fresh=read(SMALL/'fresh.json')
    ids={r['image_id'] for r in fresh}
    previous=read(DEST.parent/'stage3_20261213_v1'/'split_manifest.json')
    assert len(ids)==50 and not ids.intersection({r['image_id'] for g in previous.values() if isinstance(g,list) for r in g if 'image_id' in r}|{r['image_id'] for r in coco})
    assert read(SMALL/'freeze.json')['coeff_sha256']==hashlib.sha256((DEST/'coeff.json').read_bytes()).hexdigest()
    counts={}
    for group,n in dict(fresh=400,development=645,diagnostic=260,internal=78,causal=936,screen=662,control=2).items():
        df=pd.read_csv(DEST/(group+'.csv'));counts[group]=len(df)
        assert len(df)==n,(group,len(df))
        assert not df.duplicated(['method','id']).any() and np.isfinite(df[['ssim','lpips','clip','reward']]).all().all()
        for r in df.itertuples():
            guard.check()
            with Image.open(r.path) as im:
                assert im.size==(1024,1024);im.verify()
            if group=='fresh':
                d=read(Path(r.path).with_suffix('.json'))
                assert d['config']==read(SMALL/'freeze.json')['plans'][r.method]
                assert sum(d['calls'])==len(d['config'].get('refresh',range(20)))
        if group=='fresh':assert set(df.id)=={r['id'] for r in fresh}
    t=pd.read_csv(SMALL/'timing.csv')
    assert len(t)==56*21 and t.groupby(['method','id']).rep.nunique().eq(7).all()
    assert (t.seconds>t.denoiser).all()
    ca=pd.read_csv(DEST/'interventions.csv').query("group=='coco'")
    single=ca[ca.second==-1].pivot(index='id',columns=['method','t'],values='lpips')
    pairs=[]
    for (m,t,s),g in ca[ca.second>=0].groupby(['method','t','second']):
        pairs.append(dict(method=m,t=t,second=s,**stats(g.set_index('id').lpips-single[m,t]-single[m,s])))
    csvwrite(SMALL/'nonadditive.csv',pairs)
    f=pd.read_csv(SMALL/'fresh_quality.csv')
    print(f[['method','lpips_mean','lpips_median','lpips_p90','maximum','ssim_mean','clip_drop01','reward_delta_positive','worst']].to_string(index=False))
    r=pd.read_csv(SMALL/'resources.csv')
    audit=dict(counts=counts,fresh_unique=len(ids),timings=len(pd.read_csv(SMALL/'timing.csv')),plots=len(list((DEST/'figures').glob('*.pdf'))),seconds=r.elapsed.sum(),rss_gib=r.rss_kib.max()/2**20,max_gpu=r.peak.max(),max_temp=int(r.temp.max()),min_mem_gib=r.min_available.min()/2**20)
    print(audit);dump(SMALL/'audit.json',audit)
