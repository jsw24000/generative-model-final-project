"""Readable speed/fidelity overview and zoom, preserving original plots."""
import argparse,json
import pandas as pd
from matplotlib.lines import Line2D
from .core.runtime import setup


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
    root=setup();dest=root/'outputs/spatial_cfg'/a.run
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records=json.loads((dest/'performance.json').read_text())['records']
    perf=pd.DataFrame(records)
    times=perf.groupby(['method','side']).median_seconds.mean()
    scores=pd.read_csv(dest/'paired_metrics.csv')
    ids=set(perf.id)
    quality=scores[scores.id.isin(ids)].groupby('variant').lpips_vgg_256.mean()
    plt.rcParams.update({'figure.facecolor':'#F7FAFC','axes.facecolor':'#F7FAFC','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    colors={'asym1':'#5878A6','asym2':'#F4A7AE','matched':'#A6D0C6'}
    markers={16:'v',24:'s',32:'o',40:'D',48:'^'}
    table=[]
    for (method,side),seconds in times.items():
        if method=='full':
            for ax in axes:ax.scatter(seconds,0,marker='*',s=140,color='#5878A6',zorder=5)
            table.append({'method':method,'side':side,'seconds':seconds,'paired_lpips':0.})
            continue
        lpips=quality[f'e3_{method}_{side}']
        for ax in axes:ax.scatter(seconds,lpips,color=colors[method],marker=markers[side],s=80,edgecolor='#485568',linewidth=.45)
        table.append({'method':method,'side':side,'seconds':seconds,'paired_lpips':lpips})
    for ax in axes:ax.set_xlabel('Pipeline latency (s)');ax.set_ylabel('Paired LPIPS, same two prompts');ax.grid(alpha=.15)
    axes[0].set_title('Full range');axes[0].set_ylim(-.04,1.)
    axes[1].set_title('Zoom of faster configurations');axes[1].set_xlim(1.205,1.24);axes[1].set_ylim(.45,.97)
    handles=[Line2D([0],[0],marker='*',linestyle='',color='#5878A6',label='Full CFG',markersize=10)]
    handles += [Line2D([0],[0],marker='o',linestyle='',color=c,label=m) for m,c in colors.items()]
    handles += [Line2D([0],[0],marker=marker,linestyle='',color='#687689',label=f'{(side/64)**2:.2%}') for side,marker in markers.items()]
    fig.legend(handles=handles,loc='lower center',ncol=5,bbox_to_anchor=(.5,-.09),frameon=False)
    fig.tight_layout()
    for suffix in ['png','pdf']:
        path=dest/'figures'/f'e3_speed_similarity_v2.{suffix}'
        if not path.exists():fig.savefig(path,dpi=190,bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(table).to_csv(dest/'speed_fidelity_same_prompts.csv',index=False)


if __name__=='__main__':main()
