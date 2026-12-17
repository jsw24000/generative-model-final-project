from .select import *
from PIL import Image
def run(g):
    f=read(SMALL/'freeze.json');s=split5()
    assert all(sha256((Path(__file__).parent/k if k.endswith(('.py','.sh')) else PRE/k if k=='coeff.json' else SMALL/k))==v for k,v in f['hashes'].items())
    sets=[set(r['image_id'] for r in s[key]) for key in ['fit','dev','test']]
    assert list(map(len,sets))==[35,30,120] and len(set.union(*sets))==185 and not set(s['prior'])&(sets[1]|sets[2])
    assert [r['id'] for r in s['test']]==f['test_ids']
    checks={}
    for group in ['test','dev','diag']:
        stages=grids()+(['extra'] if plans('extra') else []) if group=='dev' else ['test']
        cfg={k:v for stage in stages for k,v in plans(stage).items()}
        df=readraw(group,stages)
        assert not df.duplicated(['id','name']).any() and len(df)==len(cfg)*len(s[group])
        assert np.isfinite(df.select_dtypes('number')).all().all() and df.groupby('id').initial.nunique().eq(1).all()
        for row in s[group]:
            for name,c in cfg.items():
                g.check()
                folder=DEST/'images'/group/row['id']
                info=read(folder/(name+'.json'));p=folder/(name+'.png')
                assert sha256(p)==info['png'] and info['ix']==c['ix']
                with Image.open(p) as im:assert im.size==(1024,1024);im.verify()
                assert len(info['calls'])==c['n']
                for t,(batch,h) in enumerate(info['calls']):
                    assert batch==1+(t in c['ix'])
                    assert h==([] if c['m']=='Full' else [j for j in c['ix'] if j<t][-2:])
        table=pd.read_csv(SMALL/f'{group}_summary.csv')
        assert np.allclose(table.sampling*table.cfg,table.speedup)
        assert set(table.name)==set(cfg)
        checks[group]=len(df)
    for stage in stages+['test']:
        t=pd.read_csv(SMALL/f'timing_{stage}.csv')
        a,b=(5,7) if stage=='test' else (3,5)
        assert len(t)==len(plans(stage))*a*b and t.groupby(['name','id']).repeat.nunique().eq(b).all()
        assert (t.seconds>t.denoiser).all() and (t.denoiser>0).all()
        checks['timing_'+stage]=len(t)
    resources=[]
    for p in sorted(DEST.glob('*.jsonl')):
        if not p.with_suffix('.json').exists():continue
        rec=read(p.with_suffix('.json'));q=pd.read_json(p,lines=True)
        resources.append(dict(unit=p.stem,**rec,temp=q.temp.max(),power=q.watts.max(),gpu_mib=q.gpu_mib.max(),rss_gib=q.rss_kib.max()/2**20,min_available=q.available_kib.min()/2**20,min_disk=q.free_gib.min(),swap=(q.swap_in_pages_s+q.swap_out_pages_s).max(),cpu=q.host_cpu_percent.max()))
    csvwrite(SMALL/'resources.csv',resources)
    z=pd.DataFrame(resources)
    assert z.guard.isna().all() and z.temp.max()<80 and not STOP.exists()
    result=dict(counts=checks,missing=[],elapsed=z.elapsed.sum(),gpu=z.peak.max(),used_mib=int(z.gpu_mib.max()),rss=z.rss_gib.max(),temp=int(z.temp.max()),disk=z.min_disk.min(),exceptions=z[z.error!='None'].unit.tolist())
    print(result);dump(SMALL/'audit.json',result)
