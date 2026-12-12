"""Predeclared small-screen gate, then at most two temporal controls on 50 COCO."""
from .common import *
from .closed_loop import OnlineCFG
from ..core.runtime import generate, decode


def select():
    with (DEST/'paired_metrics.csv').open() as f:quality=list(csv.DictReader(f))
    performance=json.loads((DEST/'performance.json').read_text())['records']
    baseline=[float(r['clip_cosine']) for r in quality if r['group']=='coco' and r['variant']=='full_k1_all']
    baseline=sum(baseline)/len(baseline);scores=[]
    full=sum(r['median_seconds'] for r in performance if r['method']=='full')/2
    for method in ['cache','extrapolate']:
        for interval in [2,3,5]:
            variant=f'{method}_k{interval}_all'
            q=[r for r in quality if r['group']=='coco' and r['variant']==variant]
            lpips=sum(float(r['lpips_vgg_256']) for r in q)/len(q);clip=sum(float(r['clip_cosine']) for r in q)/len(q)
            seconds=sum(r['median_seconds'] for r in performance if r['variant']==variant)/2
            scores.append({'method':method,'interval':interval,'variant':variant,'screen_lpips':lpips,
                           'screen_clip':clip,'speedup':full/seconds,'eligible':lpips<=.15 and full/seconds>=1.15 and clip>=baseline-.02})
    selected=sorted([r for r in scores if r['eligible']],key=lambda r:r['screen_lpips'])[:2]
    dump(DEST/'expansion_selection.json',{'criteria':'6 COCO LPIPS<=.15, two-prompt native speedup>=1.15, mean CLIP delta>=-.02; choose at most 2 smallest LPIPS among cache/extrapolation k2/3/5',
        'criteria_interpretation':'engineering screening only, not a scientific fidelity guarantee',
        'screen_ids':[r['id'] for r in MECHANISM[:6]],'scores':scores,'selected':selected,
        'independent_holdout_ids':[r['id'] for r in ROWS if r['group']=='coco' and r['id'] not in {q['id'] for q in MECHANISM[:6]}]})
    return selected


def run(session):
    selected=select()
    if not selected:
        print('No temporal control passes predeclared expansion gate',flush=True);return
    pipe=load_pipeline(ROOT)
    for ri,row in enumerate(r for r in ROWS if r['group']=='coco'):
        session.check();folder=DEST/'expanded'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        for config in selected:
            path=folder/f'{config["variant"]}.png'
            if path.exists():continue
            existing=DEST/'samples'/row['id']/path.name
            if existing.exists():path.symlink_to(existing);continue
            with OnlineCFG(pipe,config['method'],config['interval']):latents=generate(pipe,row)
            decode(pipe,latents).save(path)
        print(f'Expanded temporal {ri+1}/50',flush=True)
    del pipe;torch.cuda.empty_cache()


if __name__=='__main__':
    with Session('expanded_generation') as session,torch.inference_mode():run(session)
