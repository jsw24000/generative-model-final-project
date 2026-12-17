"""Independent reconstruction from per-image metadata and timing records."""
from .base import *
from PIL import Image
def run(g):
    f=read(SMALL/'freeze.json');s=split5();h=hashes()
    assert all(h[k]==v for k,v in f['hashes'].items())
    assert f['plans']==plans('test') and f['protocol']['split']==h['split.json']
    sets=[{r['image_id'] for r in s[key]} for key in ['fit','dev','valid','test']]
    old=read(OLD5/'split.json')
    prior=set(old['prior'])|{r['image_id'] for k in ['fit','dev','test'] for r in old[k]}
    assert prior==set(s['prior']) and not prior.intersection(sets[2]|sets[3])
    assert list(map(len,sets))==[35,30,40,120] and len(set.union(*sets))==225
    for n in [10,12]:
        gram=sum(np.array(read(LAST/f'gram{n}'/(r['id']+'.json'))['gram']).sum(0) for r in s['fit'])
        for k,v in coeff(n).items():
            _,t,j=k.split('_');j=int(j)
            assert np.isclose(v[0],gram[int(t),j]/gram[j,j])
    checks={};fail=[];files=0
    for stage,group in [('pilot','dev'),('expand','dev'),('risk','dev'),('development','dev'),('valid','valid'),('test','test'),('test','diag')]:
        cfg=plans(stage);df=pd.read_csv(SMALL/f'raw_{group}_{stage}.csv')
        assert not df.duplicated(['id','name']).any() and len(df)==len(cfg)*len(subset(group,stage))
        assert np.isfinite(df.select_dtypes('number')).all().all() and df.groupby('id').initial.nunique().eq(1).all()
        raw=df.set_index(['id','name'])
        for row in subset(group,stage):
            folder=DEST/'images'/group/row['id']
            scores=[read(folder/(k+'.json')) for k in ['clip','reward','distance']]
            for name,c in cfg.items():
                g.check();info=read(folder/(name+'.json'));p=folder/(name+'.png')
                assert sha256(p)==info['png'] and all(info[k]==v for k,v in c.items())
                with Image.open(p) as im:assert im.size==(1024,1024);im.verify()
                if stage=='test':assert p.stat().st_mtime>=f['time'] and info['finite_decoder']
                if not info.get('finite_decoder',True):fail.append([stage,row['id'],name])
                z=raw.loc[(row['id'],name)]
                assert z.seed==row['seed'] and z.initial==info['initial']
                for k,v in dict(clip=scores[0][name],reward=scores[1][name],**scores[2][name]).items():assert abs(z[k]-v)<1e-10
                assert len(info['calls'])==c['n']
                tokens=0
                for t,(batch,hist) in enumerate(info['calls']):
                    assert batch==1+(t in c['ix'])
                    assert hist==([] if c['m']=='Full' else [j for j in c['ix'] if j<t][-2:])
                    tokens+=batch*(4096*28-(0 if t in c.get('skip',[]) else int(3072*c.get('p',0))*(c.get('b',0)-c.get('a',0))))
                assert tokens==info['tokens']
                files+=1
        checks[stage+'_'+group]=len(df)
        if group in ['test','diag']:
            table=pd.read_csv(SMALL/f'{group}_summary.csv').set_index('name')
            assert set(table.index)==set(cfg)
            for k in ['clip','reward','lpips20','ssim20']:
                d=df.pivot(index='id',columns='name',values=k)
                assert np.allclose(table[k+'_delta'],(d.mean()-d.Full20.mean()).loc[table.index])
            assert len(pd.read_csv(SMALL/f'detail_{group}.csv').query('crop==0'))==len(df)
    for stage in ['pilot','expand','development','valid','test']:
        t=pd.read_csv(SMALL/f'timing_{stage}.csv')
        a,b=(5,7) if stage=='test' else (3,5)
        assert len(t)==len(plans(stage))*a*b and t.groupby(['name','id']).repeat.nunique().eq(b).all()
        assert (t.seconds>t.denoiser).all() and (t.denoiser>0).all()
        q=t[t.repeat>=0].groupby(['name','id']).seconds.median().groupby('name').mean()
        assert np.allclose(q,pd.read_csv(SMALL/f'speed_{stage}.csv',index_col=0).seconds.loc[q.index])
        checks['timing_'+stage]=len(t)
    resources=[]
    for p in sorted(DEST.glob('*.jsonl')):
        if p.stem==g.tag:continue
        q=pd.read_json(p,lines=True)
        if p.stem=='bench_test_1797517531529367621' and not p.with_suffix('.json').exists():
            rec=dict(elapsed=float(q.elapsed_s.max()),error='Session interrupted, no exit summary',guard=None,peak=None)
        else:rec=read(p.with_suffix('.json'))
        assert q.hw.eq('Not Active').all() and q.thermal.eq('Not Active').all() and set(q.ecc.astype(str))<={'0','[N/A]','N/A'}
        resources.append(dict(unit=p.stem,**rec,temp=q.temp.max(),power=q.watts.max(),gpu_mib=q.gpu_mib.max(),rss_gib=q.rss_kib.max()/2**20,min_available=q.available_kib.min()/2**20,min_disk=q.free_gib.min(),swap=(q.swap_in_pages_s+q.swap_out_pages_s).max(),cpu=q.host_cpu_percent.max()))
    csvwrite(SMALL/'resources.csv',resources)
    z=pd.DataFrame(resources)
    assert z.guard.isna().all() and z.temp.max()<80 and not STOP.exists() and z.gpu_mib.max()<32768 and z.rss_gib.max()<32 and z.min_disk.min()>16
    dec=pd.read_csv(SMALL/'decode.csv')
    assert dec.equal.all() and len(dec)==48
    result=dict(counts=checks,verified_rows=files,pilot_nonfinite=int((~dec.finite).sum()),other_nonfinite=fail,prior=len(prior),frozen_hashes=len(f['hashes']),elapsed=z.elapsed.sum(),gpu=z.peak.max(),used_mib=int(z.gpu_mib.max()),rss=z.rss_gib.max(),temp=int(z.temp.max()),disk=z.min_disk.min(),exceptions=z[z.error!='None'].unit.tolist())
    print(result);dump(SMALL/'verification.json',result)
