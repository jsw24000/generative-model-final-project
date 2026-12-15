from .common import *
import pandas as pd,random

def run(guard,phase):
    if phase=='development':
        p=read(SMALL/'screen.json')
        df=pd.read_csv(DEST/'screen.csv')
        df=df[df.method!='full20']
        df.groupby('method').agg({'lpips':['mean','count'],'ssim':'mean','clip':'mean'}).to_csv(SMALL/'screen_means.csv')
        means=df.groupby('method').lpips.agg(['mean','count'])
        eligible=means[means['count']==6].sort_values('mean')
        print(eligible.head(12))
        plans={'full20':{},'conditional':dict(refresh=[],method='P0'),
               **{f'full{n}':dict(steps=n) for n in [12,16,18]},
               **{f'prefix{n}_P0':p[f'prefix{n}_P0'] for n in [8,10,12,14]},
               'cache2':dict(refresh=list(range(0,20,2)),method='P1'),
               'extrapolate2':dict(refresh=list(range(0,20,2)),method='P4')}
        for n in (10,12):
            best=next(name for name in eligible.index if f'{n}_' in name and not name.startswith('prefix') and len(name.split('_'))==2)
            for prefix in ['prefix'+str(n),best.split('_')[0]]:
                for m in ['P0','P1','P2','P3','P7','P8']:plans[prefix+'_'+m]=p[prefix+'_'+m]
            for k in [f'dp{n}_P8',f'dp{n}_P8_boost',f'dp{n}_P8_stage']:plans[k]=p[k]
        for n in (8,14):
            for key in ['prefix','dp']:
                for m in ['P0','P8']:plans[f'{key}{n}_{m}']=p[f'{key}{n}_{m}']
        dump(SMALL/'development.json',plans)
    elif phase=='freeze':
        p=read(SMALL/'development.json')
        df=pd.read_csv(DEST/'development.csv')
        scores=df.groupby('method').lpips.mean().sort_values()
        print(scores)
        p['prefix14_P2']=read(SMALL/'screen.json')['prefix14_P2']
        chosen=['full20','prefix14_P0','prefix12_P0','prefix14_P8','prefix14_P2','prefix10_P0']
        for n in [10,12]:
            chosen.append(next(k for k in scores.index if f'{n}_' in k and not k.endswith('_P0')))
        # Sample unique unseen image groups, including exclusions from all Stage 3 expansions.
        manifest=read(DEST.parent/'stage3_20261213_v1'/'split_manifest.json')
        seen={r['image_id'] for group in manifest.values() if isinstance(group,list) for r in group if 'image_id' in r}
        seen.update(r['image_id'] for r in coco)
        source=ROOT/'datasets/coco2014/prompts/coco2014_val_30000_seed42.jsonl'
        pool=[]
        for line in source.open():
            r=json.loads(line)
            if r['image_id'] in seen:continue
            idx=f'coco_{r["image_id"]:012d}'
            seen.add(r['image_id']);pool.append(dict(**r,id=idx,base_id=idx,group='coco'))
        rows=random.Random(20261214).sample(pool,50)
        cfg={k:p[k] for k in chosen}
        dump(SMALL/'fresh_plans.json',cfg);dump(SMALL/'fresh.json',rows)
        dump(SMALL/'freeze.json',dict(coeff_sha256=hashlib.sha256((DEST/'coeff.json').read_bytes()).hexdigest(),plans=cfg,seed=20261214))
        extra=read(SMALL/'internal_plans.json')
        diagnostic=dict(**cfg,**extra)
        for key in ['conditional','full16','cache2','prefix10_P0','prefix12_P3','prefix12_P7','prefix12_P8']:diagnostic[key]=p[key]
        dump(SMALL/'diagnostic.json',diagnostic)
        dump(SMALL/'timing.json',{**p,**extra})
