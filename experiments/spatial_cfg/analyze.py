"""Measured-data summaries, paired image metrics and publication-style figures."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from .core.runtime import setup, stamp, REPO, write_json, gpu_guard
from .core.spatial import patchify, reconstruct, field_metrics
from .e2_error_prediction import write_csv


def offline(dest, rows):
    output=dest/'e1_offline.csv';spectra=dest/'frequency.csv';relations=dest/'magnitude_reconstructability.csv'
    if output.exists() and spectra.exists() and relations.exists():return
    records=[];frequencies=[];related=[]
    for ri,row in enumerate(rows):
        data=torch.load(dest/'samples'/row['id']/'trajectory.pt',weights_only=True)
        g=data['guidance'].float();actual=data['epsilon_cfg'].float()
        for level in ['token','latent']:
            if level=='token':
                f=patchify(g).transpose(1,2).reshape(20,16,64,64);size=64
            else:f=g;size=128
            power=torch.fft.fft2(f,norm='ortho').abs().square().sum(1)
            fy,fx=torch.meshgrid(torch.fft.fftfreq(size),torch.fft.fftfreq(size),indexing='ij')
            radius=(fx.square()+fy.square()).sqrt();total=power.sum((1,2)).clamp_min(1e-12)
            for step in range(20):
                frequencies.append({'id':row['id'],'group':row['group'],'step':step,'level':level,
                    'dc_fraction':float(power[step,0,0]/total[step]),
                    'low_fraction':float(power[step][radius<.125].sum()/total[step]),
                    'mid_fraction':float(power[step][(radius>=.125)&(radius<.25)].sum()/total[step]),
                    'high_fraction':float(power[step][radius>=.25].sum()/total[step])})
            for mode in ['lowpass','points']:
                for n in [64,48,32,16]:
                    gh=reconstruct(g,n,mode,level)
                    values=field_metrics(g,gh)
                    propagated=3.5*(gh-g).flatten(1).norm(dim=1)/actual.flatten(1).norm(dim=1).clamp_min(1e-8)
                    rounding=(data['epsilon_c'].float()+3.5*gh-actual).flatten(1).norm(dim=1)/actual.flatten(1).norm(dim=1).clamp_min(1e-8)
                    for i in range(20):
                        records.append({'id':row['id'],'group':row['group'],'step':i,
                            'timestep':int(data['timesteps'][i]),'sigma':float(data['sigmas'][i]),
                            'log_snr':float(data['log_snr'][i]),'phase':['early','middle','late'][min(i//7,2)],
                            'level':level,'mode':mode,'side':n,'density':(n/64)**2,
                            **{k:float(v[i]) for k,v in values.items()},
                            'pure_cfg_relative_error':float(propagated[i]),
                            'including_algebra_rounding_relative_error':float(rounding[i])})
        magnitude=patchify(g).norm(dim=-1).numpy()
        error=patchify(g-reconstruct(g,32)).norm(dim=-1).numpy()
        from .core.spatial import grid
        _,anchors=grid(32);mask=np.ones(4096,bool);mask[anchors.numpy()]=False
        from scipy.stats import spearmanr
        for i in range(20):
            m,e=magnitude[i,mask],error[i,mask];high=m>=np.quantile(m,.75);low=e<=np.quantile(e,.25)
            related.append({'id':row['id'],'group':row['group'],'step':i,
                'absolute_magnitude_error_spearman':float(spearmanr(m,e).statistic),
                'normalized_magnitude_error_spearman':float(spearmanr(m,e/(m+1e-8)).statistic),
                'high_magnitude_low_error_fraction_of_high_magnitude':float((high&low).sum()/high.sum()),
                'normalized_error_median':float(np.median(e/(m+1e-8)))})
        print(f'Offline {ri+1}/{len(rows)}',flush=True)
    write_csv(output,records);write_csv(spectra,frequencies);write_csv(relations,related)


def paired_metrics(dest,rows,output_name='paired_metrics.csv',only_variants=None):
    output=dest/output_name
    if output.exists():return
    root=dest.parents[2]
    checkpoints=root/'cache/torch/hub/checkpoints';checkpoints.mkdir(parents=True,exist_ok=True)
    vgg=Path('/home/3dsm/.cache/torch/hub/checkpoints/vgg16-397923af.pth')
    perceptual=None;reason=None
    if vgg.exists():
        cached=checkpoints/vgg.name
        if not cached.exists():cached.symlink_to(vgg)
        gpu_guard()
        import lpips
        perceptual=lpips.LPIPS(net='vgg',verbose=False).eval().cuda()
        perceptual.requires_grad_(False)
    else:reason='No existing VGG weights; no evaluation model downloaded.'
    x=torch.arange(11,dtype=torch.float32)-5
    window=torch.exp(-x.square()/(2*1.5**2));window/=window.sum()
    kernel=(window[:,None]*window[None,:])[None,None].repeat(3,1,1,1)
    def tensor(path):
        img=Image.open(path).convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
        return torch.from_numpy(np.asarray(img).copy()).permute(2,0,1)[None].float()/255
    def ssim(a,b):
        ma=F.conv2d(a,kernel,groups=3);mb=F.conv2d(b,kernel,groups=3)
        va=F.conv2d(a*a,kernel,groups=3)-ma*ma;vb=F.conv2d(b*b,kernel,groups=3)-mb*mb
        cov=F.conv2d(a*b,kernel,groups=3)-ma*mb
        return float((((2*ma*mb+.01**2)*(2*cov+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))).mean())
    scores=[]
    for i,row in enumerate(rows):
        if perceptual is not None:gpu_guard()
        folder=dest/'samples'/row['id'];reference=tensor(folder/'baseline.png')
        for path in sorted(folder.glob('*.png')):
            if path.name=='baseline.png':continue
            if only_variants is not None and path.stem not in only_variants:continue
            candidate=tensor(path)
            mse=float((reference-candidate).square().mean())
            record={'id':row['id'],'base_id':row['base_id'],'group':row['group'],
                'variant':path.stem,'ssim_256':ssim(reference,candidate),
                'lpips_vgg_256':float('nan'),
                'pixel_std':float(candidate.std()),'degenerate_image':bool(candidate.std()<1e-3),
                'psnr_256':float(-10*np.log10(max(mse,1e-12)))}
            if perceptual is not None:
                with torch.inference_mode():record['lpips_vgg_256']=float(perceptual(reference.cuda()*2-1,candidate.cuda()*2-1))
            scores.append(record)
        print(f'Paired metrics {i+1}/{len(rows)}',flush=True)
    write_csv(output,scores)
    stamp(dest,'paired_metric_protocol',{'image_size':256,'resize':'PIL Lanczos RGB',
        'ssim':'11x11 Gaussian sigma=1.5, valid window, C1=.01^2 C2=.03^2, population moments',
        'lpips':'lpips 0.1.4 VGG pretrained, existing local backbone' if perceptual else None,
        'lpips_unavailable_reason':reason,'clip_score':None,
        'clip_reason':'No installed CLIP evaluator and no prepared CLIP model; no new expert model downloaded.',
        'interpretation':'Paired change relative to full CFG, not absolute quality or text adherence.'})


def aggregate(frame,by,metrics):
    # Steps/tokens are not treated as independent replicates: first average within prompt.
    per=frame.groupby(by+['id'],dropna=False)[metrics].mean().reset_index()
    out=per.groupby(by,dropna=False)[metrics].agg(['mean','std','count'])
    out.columns=['_'.join(c) for c in out.columns]
    return out.reset_index()


def export_comparisons(dest,target,e2):
    tests=set(json.loads((dest/'e2_predictor.json').read_text())['test_base_ids'])
    aggregate(e2[(e2.group=='coco')&e2.base_id.isin(tests)],['signal'],
        ['spearman','top10_recall','average_precision','error_energy_coverage']).to_csv(target/'e2_heldout_comparison.csv',index=False)
    selected=e2[(e2.group=='coco')&(e2.step>=5)&e2.signal.str.match('history_error_lag[1235]$')]
    aggregate(selected,['signal'],['spearman','top10_recall']).to_csv(target/'e2_history_common_steps.csv',index=False)
    records=pd.DataFrame(json.loads((dest/'performance.json').read_text())['records'])
    table=records.groupby(['method','side'])[['median_seconds','denoiser_ms','peak_allocated_gib']].mean()
    table['pipeline_speedup']=table.loc[('full',64),'median_seconds']/table.median_seconds
    table.to_csv(target/'performance_summary.csv')


def outcome_relations(dest,e1,e3,paired):
    from scipy.stats import spearmanr
    joined=[]
    for _,row in paired[paired.variant.str.startswith('points_')].iterrows():
        _,side,phase=row.variant.split('_')
        data=e1[(e1.id==row.id)&(e1.side==int(side))&(e1['mode']=='points')&(e1.level=='token')]
        if phase!='all':data=data[data.phase==phase]
        joined.append({'id':row.id,'group':row.group,'variant':row.variant,
            'offline_g_error':data.relative_l2.mean(),'offline_noise_error':data.pure_cfg_relative_error.mean(),
            'paired_lpips':row.lpips_vgg_256,'paired_ssim':row.ssim_256})
    table=pd.DataFrame(joined);table.to_csv(dest/'offline_paired_join.csv',index=False)
    records=[]
    for (group,variant),data in table.groupby(['group','variant']):
        if len(data)<4 or not data.paired_lpips.notna().all():continue
        records.append({'group':group,'variant':variant,'n':len(data),
            'guidance_vs_lpips_spearman':float(spearmanr(data.offline_g_error,data.paired_lpips).statistic),
            'noise_vs_lpips_spearman':float(spearmanr(data.offline_noise_error,data.paired_lpips).statistic)})
    write_csv(dest/'offline_paired_correlations.csv',records)
    effects=[];rng=np.random.default_rng(901)
    for side in [48,32,16]:
        data=e3[(e3.group=='coco')&(e3.side==side)].groupby(['id','method']).relative_l2.mean().unstack()
        delta=(data['matched']-data['asym2']).to_numpy()
        boot=rng.choice(delta,size=(2000,len(delta)),replace=True).mean(1)
        effects.append({'side':side,'n_prompts':len(delta),'matched_minus_asym2_mean':float(delta.mean()),
            'bootstrap_95_low':float(np.quantile(boot,.025)),'bootstrap_95_high':float(np.quantile(boot,.975)),
            'matched_better_prompt_fraction':float((delta<0).mean())})
    write_json(dest/'paired_prompt_effects.json',effects)


def plots(dest,rows,e1,e2,e3,paired,frequency):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({'figure.facecolor':'#F7FAFC','axes.facecolor':'#F7FAFC','axes.spines.top':False,
        'axes.spines.right':False,'font.size':10,'savefig.bbox':'tight','pdf.fonttype':42})
    colors=['#5878A6','#F4A7AE','#A6D0C6','#A7C7E7']
    cmap=LinearSegmentedColormap.from_list('sea',['#F7FAFC','#CFEAF6','#A7C7E7','#5878A6','#233e64'])
    figures=dest/'figures';figures.mkdir(exist_ok=True)
    def save(fig,name):
        fig.savefig(figures/f'{name}.png',dpi=180);fig.savefig(figures/f'{name}.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,group in zip(axs,['coco','diagnostic']):
        selected=e1[(e1.group==group)&(e1.level=='token')&(e1['mode']=='points')]
        heat=selected.groupby(['density','step']).relative_l2.mean().unstack().sort_index(ascending=False)
        im=ax.imshow(heat.values,aspect='auto',cmap=cmap,vmin=0,vmax=max(1,e1[e1.level=='token'].relative_l2.quantile(.98)))
        ax.set_yticks(range(len(heat)),[f'{x:.2%}'for x in heat.index]);ax.set_xlabel('Denoising step (high noise to low noise)');ax.set_title(group)
        ax.set_xticks([0,4,8,12,16,19])
    fig.colorbar(im,ax=axs,label='Guidance relative L2');save(fig,'e1_error_heatmap')
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,level in zip(axs,['token','latent']):
        for ci,n in enumerate([48,32,16]):
            for mode,style in [('points','-'),('lowpass','--')]:
                s=e1[(e1.group=='coco')&(e1.level==level)&(e1.side==n)&(e1['mode']==mode)].groupby('step').relative_l2.mean()
                ax.plot(s.index,s.values,style,color=colors[ci],label=f'{(n/64)**2:.2%} {mode}')
        ax.set_title(level+' spatial representation');ax.set_xlabel('Denoising step');ax.set_ylabel('Relative L2');ax.legend(fontsize=8)
    save(fig,'e1_compressibility_curves')
    fig,ax=plt.subplots(figsize=(8,4))
    for ci,band in enumerate(['low_fraction','mid_fraction','high_fraction','dc_fraction']):
        s=frequency[(frequency.group=='coco')&(frequency.level=='token')].groupby('step')[band].mean()
        ax.plot(s.index,s.values,color=colors[ci],label=band)
    ax.set_xlabel('Denoising step');ax.set_ylabel('Fraction of guidance FFT energy');ax.legend();save(fig,'guidance_frequency')
    fig,axs=plt.subplots(1,2,figsize=(14,5))
    heldout=set(json.loads((dest/'e2_predictor.json').read_text())['test_base_ids'])
    top=e2[(e2.group=='coco')&e2.base_id.isin(heldout)].groupby('signal').spearman.mean().sort_values().tail(15)
    barcolors=['#F4A7AE' if s.startswith('oracle') else '#A6D0C6' if s.startswith(('history','periodic')) else '#A7C7E7' for s in top.index]
    axs[0].barh(top.index,top.values,color=barcolors);axs[0].set_xlabel('Mean Spearman, same held-out COCO prompts')
    axs[0].set_title('Oracle: coral; history/refresh: green; current: blue',fontsize=9)
    for ci,lag in enumerate([1,2,3,5]):
        s=e2[(e2.group=='coco')&(e2.signal==f'history_error_lag{lag}')].groupby('step').top10_recall.mean()
        axs[1].plot(s.index,s.values,color=colors[ci],label=f'lag {lag}')
    axs[1].axhline(.1,color='#DADDE3',linestyle='--',label='Random expectation');axs[1].set_xlabel('Step');axs[1].set_ylabel('Top-10% recall');axs[1].legend()
    fig.tight_layout();save(fig,'e2_predictors_and_history')
    fig,axs=plt.subplots(1,3,figsize=(16,4))
    for ci,method in enumerate(['oracle','asym1','asym2','matched']):
        s=e3[(e3.group=='coco')&(e3.method==method)].groupby('density').relative_l2.mean()
        axs[0].plot(s.index,s.values,'o-',label=method,color=colors[ci])
        c=e3[(e3.group=='coco')&(e3.method==method)].groupby('density').cosine.mean()
        axs[2].plot(c.index,c.values,'o-',label=method,color=colors[ci])
    axs[0].set_xlabel('Retained token fraction');axs[0].set_ylabel('Guidance relative L2');axs[0].legend()
    for ci,n in enumerate([48,32,16]):
        s=e3[(e3.group=='coco')&(e3.method=='matched')&(e3.side==n)].groupby('step').bias_cosine.mean()
        axs[1].plot(s.index,s.values,label=f'{(n/64)**2:.2%}',color=colors[ci])
    axs[1].set_xlabel('Step');axs[1].set_ylabel('Cosine of conditional/unconditional bias');axs[1].legend()
    axs[2].set_xlabel('Retained token fraction');axs[2].set_ylabel('Cosine with true guidance');axs[2].legend();save(fig,'e3_errors_and_bias_correlation')
    if paired is not None:
        fig,axs=plt.subplots(1,2,figsize=(13,4))
        s=paired[(paired.group=='coco')&(~paired.variant.str.startswith('e3_'))].groupby('variant')[['ssim_256','lpips_vgg_256']].mean()
        axs[0].bar(range(len(s)),s.ssim_256,color='#A7C7E7');axs[1].bar(range(len(s)),s.lpips_vgg_256,color='#F4A7AE')
        for ax in axs:ax.set_xticks(range(len(s)),s.index,rotation=40,ha='right')
        axs[0].set_ylabel('Paired SSIM at 256');axs[1].set_ylabel('Paired LPIPS-VGG at 256');save(fig,'e1_paired_similarity')
        perf=json.loads((dest/'performance.json').read_text())['records']
        p=pd.DataFrame([{'variant':f'e3_{r["method"]}_{r["side"]}','time':r['median_seconds']} for r in perf if r['method']!='full']).groupby('variant').time.mean()
        perf_ids={r['id'] for r in perf}
        q=paired[paired.id.isin(perf_ids)&paired.variant.str.startswith('e3_')].groupby('variant').lpips_vgg_256.mean().dropna()
        fig,ax=plt.subplots(figsize=(9,5))
        native=np.mean([r['median_seconds'] for r in perf if r['method']=='full'])
        ax.scatter([native],[0],marker='*',s=100,color='#5878A6',label='Full CFG')
        for variant in p.index.intersection(q.index):
            ax.scatter(p[variant],q[variant],color=colors[['asym1','asym2','matched'].index(variant.split('_')[1])]);ax.annotate(variant.replace('e3_',''),(p[variant],q[variant]),fontsize=8)
        ax.set_xlabel('Measured pipeline latency (s), 2 prompts');ax.set_ylabel('Paired LPIPS on the same 2 prompts');ax.legend()
        if len(q):save(fig,'e3_speed_similarity')
        else:plt.close(fig)
    # Spatial diagnostics and original-versus-reconstructed vector components.
    for row in [r for r in rows if r['group']=='diagnostic'][:3]:
        folder=dest/'samples'/row['id'];d=torch.load(folder/'trajectory.pt',weights_only=True)
        g=d['guidance'].float();gh=reconstruct(g,32);mag=patchify(g).norm(dim=-1).reshape(20,64,64);err=patchify(g-gh).norm(dim=-1).reshape(20,64,64)
        fig,axs=plt.subplots(3,4,figsize=(12,9))
        for j,step in enumerate([0,6,13,19]):
            axs[0,j].imshow(Image.open(folder/'baseline.png'));axs[0,j].set_title(f'Step {step}')
            a=axs[1,j].imshow(mag[step],cmap=cmap,vmin=0,vmax=float(mag.max()))
            b=axs[2,j].imshow(err[step],cmap=cmap,vmin=0,vmax=float(err.max()))
        for ax in axs.flat:ax.set_xticks([]);ax.set_yticks([])
        axs[0,0].set_ylabel('Final baseline');axs[1,0].set_ylabel('Guidance magnitude');axs[2,0].set_ylabel('25% recovery error')
        fig.colorbar(a,ax=axs[1,:],shrink=.7);fig.colorbar(b,ax=axs[2,:],shrink=.7);save(fig,f'spatial_{row["id"]}')
        fig,axs=plt.subplots(1,3,figsize=(12,3.5))
        from .core.spatial import grid
        _,anchor_indices=grid(32)
        unknown=np.setdiff1d(np.arange(4096),anchor_indices.numpy())
        for ax,step in zip(axs,[0,9,19]):
            x=mag[step].flatten().numpy();y=err[step].flatten().numpy();chosen=unknown[::2]
            ax.scatter(x[chosen],y[chosen],s=3,alpha=.25,color='#5878A6');ax.set_title(f'Step {step}');ax.set_xlabel('Guidance magnitude');ax.set_ylabel('Reconstruction error')
        save(fig,f'magnitude_error_{row["id"]}')
        variants=['baseline','points_48_all','points_32_all','points_16_all','points_32_early','points_32_middle','points_32_late','conditional_64_all']
        fig,axs=plt.subplots(2,4,figsize=(14,7))
        for ax,v in zip(axs.flat,variants):ax.imshow(Image.open(folder/f'{v}.png'));ax.set_title(v,fontsize=9);ax.axis('off')
        fig.suptitle(row['prompt'],fontsize=10,wrap=True)
        save(fig,f'e1_generation_{row["id"]}')
        variants=['baseline','e3_asym1_32','e3_asym2_32','e3_matched_32','baseline','e3_asym1_16','e3_asym2_16','e3_matched_16']
        fig,axs=plt.subplots(2,4,figsize=(14,7))
        for ax,v in zip(axs.flat,variants):ax.imshow(Image.open(folder/f'{v}.png'));ax.set_title(v,fontsize=9);ax.axis('off')
        fig.suptitle(row['prompt'],fontsize=10,wrap=True)
        save(fig,f'e3_generation_{row["id"]}')
        fig,axs=plt.subplots(1,3,figsize=(10,3))
        maps=[g[9,0].numpy(),gh[9,0].numpy(),(g-gh)[9,0].numpy()];limit=max(np.max(np.abs(v))for v in maps[:2])
        for ax,v,title in zip(axs,maps,['Original G channel 0','25% recovered G','Difference']):
            im=ax.imshow(v,cmap='RdBu_r',vmin=-limit,vmax=limit);ax.set_title(title);ax.axis('off')
        fig.colorbar(im,ax=axs,shrink=.8);save(fig,f'guidance_components_{row["id"]}')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--metrics',action='store_true');a=p.parse_args()
    root=setup();dest=root/'outputs/spatial_cfg'/a.run;rows=json.loads((dest/'config.json').read_text())['prompts']
    offline(dest,rows)
    if a.metrics:paired_metrics(dest,rows)
    e1=pd.read_csv(dest/'e1_offline.csv');e2=pd.read_csv(dest/'e2_scores.csv');e3=pd.DataFrame(json.loads((dest/'e3_same_state.json').read_text()))
    e3['phase']=e3.step.map(lambda x:['early','middle','late'][min(x//7,2)])
    paired=pd.read_csv(dest/'paired_metrics.csv') if (dest/'paired_metrics.csv').exists() else None
    target=REPO/'results/spatial_cfg'/a.run;target.mkdir(parents=True,exist_ok=True)
    export_comparisons(dest,target,e2)
    costs=[]
    for k in [2,3,5,10]:
        refresh=len(range(0,20,k));fraction=refresh/20
        costs.append({'refresh_interval':k,'full_refresh_steps':refresh,'total_steps':20,
            'asymmetric_token_units_ratio':(1+.25+.75*fraction)/2,
            'matched_token_units_ratio':(1+.5+.5*fraction)/2,
            'note':'Exact 20-step token-unit model; not measured FLOPs or latency.'})
    pd.DataFrame(costs).to_csv(target/'refresh_cost_exact20.csv',index=False)
    aggregate(e1,['group','level','mode','side','phase'],['relative_l2','nmse','cosine','pure_cfg_relative_error']).to_csv(target/'e1_summary.csv',index=False)
    aggregate(e2,['group','signal','phase'],['spearman','pearson','top10_recall','average_precision','error_energy_coverage']).to_csv(target/'e2_summary.csv',index=False)
    aggregate(e3,['group','side','method','phase'],['relative_l2','cosine','bias_cosine','cancellation_vs_u','cfg_noise_relative_error']).to_csv(target/'e3_summary.csv',index=False)
    if paired is not None:aggregate(paired,['group','variant'],['ssim_256','lpips_vgg_256','psnr_256']).to_csv(target/'paired_summary.csv',index=False)
    if paired is not None:outcome_relations(dest,e1,e3,paired)
    if paired is not None:
        seed_ids=set(paired[paired.group=='seed_sensitivity'].base_id)
        paired[paired.base_id.isin(seed_ids)&(paired.variant=='points_32_all')].groupby('base_id').lpips_vgg_256.agg(['mean','std','min','max','count']).to_csv(target/'seed_sensitivity.csv')
    plots(dest,rows,e1,e2,e3,paired,pd.read_csv(dest/'frequency.csv'))
    stamp(dest,'analysis_complete',{'status':'complete','summary_path':str(target),'figures':str(dest/'figures')})


if __name__=='__main__':main()
