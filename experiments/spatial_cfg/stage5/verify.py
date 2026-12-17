from .base import *
from .select import readraw,speed
import ast
def run(g):
    out=read(SMALL/'audit.json')
    stages=grids()+(['extra'] if plans('extra') else [])
    profiles=[];counts={}
    for stage in stages+['test']:
        g.check();final=stage=='test';a,b=(5,5) if final else (3,3)
        t=pd.read_csv(SMALL/f'timing_{stage}.csv')
        assert set(t.name)==set(plans(stage))
        assert set(t.id)==set(r['id'] for r in split5()['dev'][:a])
        assert len(t)==len(plans(stage))*a*(b+2)
        for (name,idx),df in t.groupby(['name','id']):
            assert sorted(df.repeat)==list(range(-2,b))
            c=plans(stage)[name]
            for row in df.itertuples():
                assert 0<row.denoiser<row.seconds<60 and row.peak<32
                assert ast.literal_eval(row.calls)==[[1+int(j in c['ix']),[] if c['m']=='Full' else [s for s in c['ix'] if s<j][-2:]] for j in range(c['n'])]
        means=t[t.repeat>=0].groupby(['name','id']).seconds.median().groupby('name').mean()
        assert np.allclose(means,speed([stage]).seconds.loc[means.index])
        counts[stage]=len(t)
        profiles.extend(dict(stage=stage,**read(p)) for p in (DEST/'profiles'/stage).glob('*.json'))
    csvwrite(SMALL/'profiles.csv',profiles)
    for group in ['dev','test','diag']:
        raw=readraw(group,stages if group=='dev' else ['test'])
        for r in raw.itertuples():
            folder=DEST/'images'/group/r.id
            assert read(folder/(r.name+'.json'))['initial']==r.initial
            assert abs(read(folder/'clip.json')[r.name]-r.clip)<1e-10
            assert abs(read(folder/'reward.json')[r.name]-r.reward)<1e-10
            for key,v in read(folder/'distance.json')[r.name].items():assert abs(getattr(r,key)-v)<1e-10
        assert raw[raw.name.str.startswith('Full')].lpipsN.max()<1e-6
        diff=pd.read_csv(SMALL/(group+'_differences.csv'))
        for metric in ['clip','reward','lpips20','ssim20']:
            w=raw.pivot(index='id',columns='name',values=metric)
            for (m,k),q in diff.groupby(['name','base']):
                assert np.allclose(q[metric],(w[m]-w[k]).loc[q.id])
    for n in [10,12]:
        grams=list((DEST/f'gram{n}').glob('*.json'))
        assert len(grams)==65
        for p in grams:
            record=read(p);assert np.isfinite(record['gram']).all()
            assert len(record['log']['calls'])==n
        assert len(pd.read_csv(SMALL/f'updates{n}.csv'))==6*n//2*10
    assert len(pd.read_csv(SMALL/'cases.csv'))==75
    out.update(timing_verified=counts,total_trials=sum(counts.values()),freeze_sha=sha256(SMALL/'freeze.json'),scores_verified=True)
    print(out);dump(SMALL/'verification.json',out)
