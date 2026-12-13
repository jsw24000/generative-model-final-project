"""Readable speed/fidelity frontier; identical checkpoint aliases stay in CSV."""
from .common import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def pareto():
    data=pd.read_csv(SMALL/'speed_quality.csv')
    data=data[~data.variant.isin(['s0_full64_long','s1_lf32_long'])].copy()
    names={'full20':'Full CFG 20','full18':'Full CFG 18','full16':'Full CFG 16','full12':'Full CFG 12',
        'conditional':'C-only','cutoff14':'Cutoff 14','cache2':'Cache 2','extrapolate2':'Extrapolate 2',
        's0_full64':'Full64 student','s1_lf32':'LF32 student','s2_lf16':'LF16 student',
        'selected_student':'Selected LF schedule','s0_selected_schedule':'Full64, same schedule'}
    positions={'conditional':(.895,.537),'s0_full64':(.945,.502),'s2_lf16':(.965,.479),'s1_lf32':(.985,.449),
        'selected_student':(1.115,.278),'s0_selected_schedule':(1.115,.325),
        'cache2':(1.22,.219),'extrapolate2':(1.22,.168)}
    front=[]
    fig,ax=plt.subplots(figsize=(9,5.7));ax.set_facecolor('#F7FAFC')
    for _,r in data.iterrows():
        dominated=((data.median_seconds<=r.median_seconds)&(data.lpips<=r.lpips)&((data.median_seconds<r.median_seconds)|(data.lpips<r.lpips))).any()
        color='#F4A7AE' if dominated else '#5878A6'
        if not dominated:front.append((r.median_seconds,r.lpips))
        ax.errorbar(r.median_seconds,r.lpips,yerr=[[r.lpips-r.lpips_ci_low],[r.lpips_ci_high-r.lpips]],fmt='o',color=color,ecolor='#DADDE3',capsize=2,markersize=6,zorder=3)
        pos=positions.get(r.variant,(r.median_seconds+.006,r.lpips+.011))
        ax.annotate(names.get(r.variant,r.variant),(r.median_seconds,r.lpips),xytext=pos,textcoords='data',
            fontsize=8,color='#263449',arrowprops={'arrowstyle':'-','color':'#A7C7E7','lw':.7},zorder=4)
    front=sorted(front);ax.plot([p[0] for p in front],[p[1] for p in front],color='#A6D0C6',lw=1.5,zorder=2)
    ax.set(xlim=(.86,1.56),ylim=(-.025,.565),xlabel='Pipeline seconds (2 timing prompts)',ylabel='Paired LPIPS (60 new COCO prompts)',title='Measured speed and fidelity')
    ax.spines[['top','right']].set_visible(False)
    fig.text(.5,.005,'95% prompt bootstrap quality intervals; identical-checkpoint aliases omitted from this plot.',ha='center',fontsize=8,color='#5878A6')
    folder=DEST/'figures';folder.mkdir(parents=True,exist_ok=True)
    for extension in ['png','pdf']:fig.savefig(folder/f'speed_quality_pareto.{extension}',dpi=220,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    with Session('figure_refinement'):pareto()
