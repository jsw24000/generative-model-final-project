"""Adaptive confirmation of the fixed late cutoff on the other 44 COCO prompts.

The predeclared cache/extrapolation expansion gate remains unchanged and failed.
This is a separate post-pilot baseline confirmation, NOT a predeclared discovery.
"""
from .common import *
from .closed_loop import OnlineCFG
from ..core.runtime import generate,decode


def run(session):
    before=json.loads((DEST/'expansion_selection.json').read_text())
    assert not before['selected'],'Use the predeclared expansion when it succeeds'
    screen={r['id'] for r in MECHANISM[:6]}
    selected={'method':'late_cutoff','interval':1,'variant':'late_cutoff_k1_all','full_cfg_steps':14,'conditional_steps':6}
    dump(DEST/'expansion_confirmation.json',{'selection':'adaptive confirmation after inspecting six pilot COCO; cutoff14 was fixed before pilot, no cutoff sweep',
        'predeclared_cache_gate_passed':False,'selected':[selected],'screen_ids':sorted(screen),
        'independent_holdout_ids':[r['id'] for r in ROWS if r['group']=='coco' and r['id'] not in screen],
        'reference':'40 full-CFG branch evaluations versus 34 after cutoff; actual pipeline timing separately measured'})
    pipe=load_pipeline(ROOT)
    for ri,row in enumerate(r for r in ROWS if r['group']=='coco'):
        session.check();folder=DEST/'expanded'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        path=folder/'late_cutoff_k1_all.png'
        if path.exists():continue
        old=DEST/'samples'/row['id']/path.name
        if old.exists():path.symlink_to(old)
        else:
            with OnlineCFG(pipe,'late_cutoff'):latents=generate(pipe,row)
            decode(pipe,latents).save(path)
        print(f'Fixed-cutoff confirmation {ri+1}/50',flush=True)
    del pipe;torch.cuda.empty_cache()


if __name__=='__main__':
    with Session('cutoff_confirmation') as session,torch.inference_mode():run(session)
