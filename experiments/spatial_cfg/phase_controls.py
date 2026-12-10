"""Equal six-step windows to test the post-hoc temporal sensitivity finding."""
import argparse
import json
import torch
import pandas as pd
from .core.runtime import setup,load_pipeline,generate,decode,gpu_guard,stamp,REPO
from .core.instrument import Capture
from .analyze import paired_metrics,aggregate


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
    root=setup();dest=root/'outputs/spatial_cfg'/a.run
    if (dest/'phase_controls_complete.json').exists():return
    rows=json.loads((dest/'config.json').read_text())['prompts']
    selected=[r for r in rows if r['group']=='coco'][:6]+[r for r in rows if r['group']=='diagnostic'][:6]
    pipe=load_pipeline(root)
    for i,row in enumerate(selected):
        gpu_guard()
        for phase in ['early6','middle6']:
            path=dest/'samples'/row['id']/f'points_32_{phase}.png'
            if path.exists():continue
            with Capture(pipe,mode='points',side=32,phase=phase):latent=generate(pipe,row)
            assert torch.isfinite(latent).all()
            decode(pipe,latent).save(path)
        print(f'Equal-window control {i+1}/{len(selected)}',flush=True)
    del pipe
    torch.cuda.empty_cache()
    variants=['points_32_early6','points_32_middle6','points_32_late']
    paired_metrics(dest,selected,output_name='phase_control_metrics.csv',only_variants=variants)
    scores=pd.read_csv(dest/'phase_control_metrics.csv')
    summary=aggregate(scores,['group','variant'],['ssim_256','lpips_vgg_256'])
    summary.to_csv(REPO/'results/spatial_cfg'/a.run/'phase_control_summary.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,group in zip(axes,['coco','diagnostic']):
        s=scores[scores.group==group].groupby('variant').lpips_vgg_256.mean().reindex(variants)
        ax.bar(['early 0-5','middle 7-12','late 14-19'],s.values,color=['#A7C7E7','#F4A7AE','#A6D0C6'])
        ax.set_title(group+' (same six prompts)');ax.set_ylabel('Paired LPIPS at 256')
    fig.tight_layout()
    for suffix in ['png','pdf']:fig.savefig(dest/'figures'/f'equal_six_step_windows.{suffix}',dpi=180)
    plt.close(fig)
    stamp(dest,'phase_controls_complete',{'status':'complete','samples':[r['id'] for r in selected],
        'step_windows':{'early6':list(range(6)),'middle6':list(range(7,13)),'late':list(range(14,20))},
        'purpose':'Post-hoc equal-window control, separate from the original 50-COCO main comparison.'})


if __name__=='__main__':main()
