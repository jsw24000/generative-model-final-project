"""All figures derive from measured CSVs; trajectory-first aggregation."""
from .common import *
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

COLORS=['#5878A6','#A7C7E7','#A6D0C6','#F4A7AE','#FBD9C9','#CFEAF6','#DADDE3']
plt.rcParams.update({'figure.facecolor':'#F7FAFC','axes.facecolor':'#F7FAFC',
    'axes.prop_cycle':matplotlib.cycler(color=COLORS),'axes.spines.top':False,'axes.spines.right':False,
    'axes.labelsize':10,'font.size':9,'savefig.dpi':180,'pdf.fonttype':42})
FIG=DEST/'figures'


def readglob(pattern):
    files=sorted(DEST.glob(pattern))
    return pd.concat([pd.read_csv(p) for p in files],ignore_index=True) if files else pd.DataFrame()


def summarize(df,keys,metrics,name):
    metrics=[c for c in metrics if c in df]
    # Keep same-prompt different-seed trajectories separate in their own group;
    # report independent base-prompt sample count as well.
    units=keys+['id']+(['base_id'] if 'base_id' in df and 'base_id' not in keys else [])
    per=df.groupby(units,dropna=False)[metrics].mean().reset_index()
    if 'base_id' in per and 'base_id' not in keys:
        per=per.groupby(keys+['base_id'],dropna=False)[metrics].mean().reset_index()
    tab=per.groupby(keys,dropna=False)[metrics].agg(['mean','std','count'])
    tab.columns=['_'.join(c) for c in tab.columns];tab=tab.reset_index()
    tab.to_csv(SMALL/f'{name}.csv',index=False)
    return tab


def save(fig,name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG/f'{name}.png',bbox_inches='tight');fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight');plt.close(fig)


def collect_tables():
    frames={'e4':readglob('e4_input.csv'),'e5':readglob('mechanism/*/layers.csv'),
        'e5_submodules':readglob('mechanism/*/submodules.csv'),'e5_downstream':readglob('mechanism/*/downstream.csv'),
        'e6_local':readglob('mechanism/*/contexts.csv'),'e6':readglob('context/*/propagation.csv'),
        'e7':readglob('recovery/*.csv'),'e8':readglob('offline/*/temporal.csv'),
        'e8_structure':readglob('offline/*/structure.csv'),'scheduler':readglob('offline/*/scheduler.csv')}
    sensitive=readglob('context/*/sensitive.csv')
    if not sensitive.empty:frames['e6']=pd.concat([frames['e6'],sensitive],ignore_index=True)
    uonly=readglob('context/*/uonly.csv')
    if not uonly.empty:frames['e6']=pd.concat([frames['e6'],uonly],ignore_index=True)
    for name,frame in frames.items():
        if frame.empty:continue
        if 'step' in frame:frame['phase']=pd.cut(frame['step'],[-1,6,13,19],labels=['early','middle','late']).astype(str)
        if name=='e8':
            train_ids=set(json.loads((DEST/'e8_calibration.json').read_text())['train_ids'])
            frame['split']=frame['id'].map(lambda x:'train' if x in train_ids else 'test')
            # Match density too: comparing a 48x48 temporal residual against
            # current 32x32 interpolation would confound density with time.
            baseline=pd.read_csv(OLD/'e1_offline.csv')
            baseline=baseline[(baseline['mode']=='points')&(baseline.level=='token')][['id','step','side','relative_l2']].rename(columns={'relative_l2':'current_bilinear_error_same_state'})
            frame=frame.merge(baseline,on=['id','step','side'],how='left',validate='many_to_one')
            assert frame.current_bilinear_error_same_state.notna().all()
            frame['paired_delta_vs_current_bilinear']=frame.relative_l2-frame.current_bilinear_error_same_state
            frames[name]=frame
        if name=='e8_structure':
            frame['absolute_high_energy']=frame['norm']**2*frame.high
        frame.to_csv(DEST/f'{name}_all.csv',index=False)
    definitions={
        'e4':(['group','method','side'],['relative_l2','c_relative_l2','u_relative_l2','cosine','cfg_relative_error','vs_p0_relative_l2','fp32_projection_linf','position_relative_difference']),
        'e5':(['group','layer'],['d_over_c','d_reconstruction_error','delta_reconstruction_error','bias_cosine','matched_relative_l2','asym_relative_l2','local_matched_relative_l2','cancellation_vs_u','d_high_fraction']),
        'e5_submodules':(['group','layer','module'],['input_d_over_c','output_d_over_c','input_difference_rms','output_difference_rms']),
        'e5_downstream':(['group','layer','method'],['hidden_relative_l2','relative_l2','cfg_relative_error']),
        'e6_local':(['group','layer','method'],['relative_l2','rmse','cosine','vs_hidden_recovery_relative_l2']),
        'e6':(['group','method'],['relative_l2','cosine','cfg_relative_error','bias_cosine','cancellation_vs_u']),
        'e7':(['group','split','method'],['relative_l2','cosine','rmse','cfg_relative_error','anchor_relative_error','nonanchor_relative_error','high_error_energy_over_g']),
        'e8':(['group','split','scale','lag','side'],['relative_l2','cosine','cfg_relative_error','residual_norm_over_g','high_frequency_history_cosine','paired_delta_vs_current_bilinear']),
        'e8_structure':(['group','kind','lag','phase'],['low','mid','high','norm','absolute_high_energy']),
        'scheduler':(['group','method','phase'],['relative_l2','eps_relative_error','update_relative_error','error_over_full_update','next_error_norm'])}
    for name,(keys,metrics_) in definitions.items():
        if not frames[name].empty:summarize(frames[name],keys,metrics_,name+'_summary')
    return frames


def plots(frames):
    d=frames['e4'];q=d[(d.group=='coco')&(d.side==32)].groupby('method').relative_l2.mean().sort_values()
    fig,ax=plt.subplots(figsize=(8,3));ax.barh(q.index,q.values,color=COLORS[0]);ax.set_xlabel('Guidance relative L2 (2 COCO, 3 steps; unified latent scale)');save(fig,'e4_input_controls')
    d=frames['e5'];d=d[d.group=='coco']
    columns=[('d_over_c','True D / C'),('d_reconstruction_error','Oracle D spatial recovery'),
        ('delta_reconstruction_error','Oracle delta-D spatial recovery'),('bias_cosine','Sparse bias cosine'),
        ('matched_relative_l2','Cumulative matched error / D[A]'),('asym_relative_l2','Asymmetric error / D[A]'),
        ('local_matched_relative_l2','Local matched error / D[A]'),('cancellation_vs_u','Remaining bias / U bias')]
    fig,axes=plt.subplots(2,4,figsize=(16,7),constrained_layout=True)
    for ax,(column,title) in zip(axes.flat,columns):
        data=d.pivot_table(index='layer',columns='step',values=column,aggfunc='mean')
        opts={'norm':LogNorm(.03,30)} if column in ['matched_relative_l2','asym_relative_l2','local_matched_relative_l2'] else {'vmin':0,'vmax':.2 if column=='d_over_c' else 1}
        im=ax.imshow(data.values,aspect='auto',origin='lower',cmap='cividis',**opts)
        ax.set(title=title,xlabel='Denoising step',ylabel='Block index');fig.colorbar(im,ax=ax,shrink=.75)
    save(fig,'e5_layer_timestep_heatmaps')
    fig,axes=plt.subplots(1,3,figsize=(13,3.5),constrained_layout=True)
    for column in ['c_reconstruction_error','u_reconstruction_error','d_reconstruction_error','delta_reconstruction_error']:
        axes[0].plot(d.groupby('layer')[column].mean(),label=column.split('_')[0])
    axes[0].set(xlabel='Block index',ylabel='Spatial recovery relative L2');axes[0].legend()
    for column in ['matched_relative_l2','asym_relative_l2','local_matched_relative_l2']:
        axes[1].plot(d.groupby('layer')[column].mean(),label=column.replace('_relative_l2',''))
    axes[1].set(xlabel='Block index',ylabel='Difference error / true D[A]',yscale='log');axes[1].legend()
    for phase,g in d.groupby('phase'):axes[2].plot(g.groupby('layer').d_high_fraction.mean(),label=phase)
    axes[2].set(xlabel='Block index',ylabel='D high-frequency energy fraction');axes[2].legend();save(fig,'e5_depth_and_compressibility')
    local=frames['e6_local'];local=local[local.group=='coco']
    q=local.pivot_table(index='method',columns='layer',values='relative_l2')
    fig,ax=plt.subplots(figsize=(7,4));im=ax.imshow(q.values,aspect='auto',norm=LogNorm(1e-5,2),cmap='cividis')
    ax.set(xticks=range(len(q.columns)),xticklabels=q.columns,yticks=range(len(q.index)),yticklabels=q.index,xlabel='Block index',title='Single-layer U anchor attention error (log scale)');fig.colorbar(im,ax=ax);save(fig,'e6_context_attention')
    costs=pd.DataFrame(json.loads((DEST/'e6_costs.json').read_text())).groupby('method').median_ms.mean()
    q=frames['e6'].query("group=='coco'").groupby('method').relative_l2.mean()
    fig,ax=plt.subplots(figsize=(8,4))
    for i,(name,value) in enumerate(q.items()):
        if name not in costs:continue
        ax.scatter(costs[name],value,s=55,color=COLORS[i%7],marker=['o','s','^'][i//7],label=name,edgecolor='#314159',linewidth=.4)
    ax.axvline(costs['full'],color='#DADDE3');ax.set(xlabel='Measured denoiser milliseconds (2 prompts)',ylabel='Same-state guidance relative L2 (6 COCO)',title='Multi-layer recovery: complete cost versus guidance error')
    ax.legend(loc='upper left',bbox_to_anchor=(1,1),fontsize=8);save(fig,'e6_context_cost_accuracy')
    d=frames['e7']
    if not d.empty:
        d=d.query("group=='coco' and split=='test'")
        columns=['relative_l2','high_error_energy_over_g','cfg_relative_error']
        fig,axes=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
        names=['R0_bilinear','R1_local_idw','R2_C_layer0','R2_C_layer13','R2_C_layer27','R3_clean_guided','R4_xt','R4_c','R4_h','R4_h_t','R4_all','R5_linear_residual','R5_anchor_consistent']
        for ax,col in zip(axes,columns):
            q=d.groupby(['id','method'])[col].mean().groupby('method').mean().reindex(names)
            ax.barh(q.index,q.values,color=COLORS[0]);ax.set_xlabel(col)
        save(fig,'e7_prompt_heldout_recovery')
        fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
        for name in ['R0_bilinear','R2_C_layer13','R3_clean_guided','R4_all','R5_linear_residual']:
            q=d[d.method==name].groupby('step')
            axes[0].plot(q.relative_l2.mean(),label=name);axes[1].plot(q.high_error_energy_over_g.mean(),label=name)
        axes[0].set(xlabel='Denoising step',ylabel='Guidance relative L2');axes[1].set(xlabel='Denoising step',ylabel='HF error energy / total true G energy');axes[0].legend(fontsize=7);save(fig,'e7_recovery_timestep')
    d=frames['e8'].query("group=='coco' and split=='test' and side==32")
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for scale in ['none','calibrated','anchor_fit','oracle_fit']:
        q=d[d.scale==scale].groupby('lag')
        axes[0].plot(q.relative_l2.mean(),marker='o',label=scale)
        axes[1].plot(q.residual_norm_over_g.mean(),marker='o',label=scale)
    axes[0].set(xlabel='Lag in denoising steps',ylabel='Recovered current G relative L2');axes[0].legend(fontsize=8)
    axes[1].set(xlabel='Lag in denoising steps',ylabel='Residual norm / current G norm')
    for lag in [1,2,3,5]:
        q=d[(d.scale=='none')&(d.lag==lag)].groupby('step').high_frequency_history_cosine.mean();axes[2].plot(q,label=f'lag {lag}')
    axes[2].set(xlabel='Denoising step',ylabel='High-frequency history cosine');axes[2].legend();save(fig,'e8_temporal_residuals')
    d=frames['e8_structure'].query("group=='coco'")
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for name,lag in [('current_g',0),('residual_none',1),('residual_anchor_fit',1)]:
        q=d[(d.kind==name)&(d.lag==lag)].groupby('step')
        axes[0].plot(q.high.mean(),label=name);axes[1].plot(q.norm.mean(),label=name)
    axes[0].set(xlabel='Denoising step',ylabel='High-frequency energy fraction');axes[1].set(xlabel='Denoising step',ylabel='Absolute field norm',yscale='log');axes[0].legend();save(fig,'e8_frequency_and_absolute_size')
    d=frames['scheduler'].query("group=='coco'")
    fig,axes=plt.subplots(1,3,figsize=(14,3.5),constrained_layout=True)
    for name in ['current_bilinear','residual_none','stale_g','extrapolate_g','low_only','high_only']:
        q=d[d.method==name].groupby('step')
        for ax,col in zip(axes,['relative_l2','eps_relative_error','error_over_full_update']):ax.plot(q[col].mean(),label=name)
    for ax,col in zip(axes,['Guidance relative L2','Effective epsilon relative error','Next-state error / full update norm']):ax.set(xlabel='Denoising step',ylabel=col,yscale='log')
    axes[0].legend(fontsize=7);save(fig,'e8_scheduler_counterfactuals')


def quality_plots():
    path=DEST/'paired_metrics.csv'
    if not path.exists():return
    d=pd.read_csv(path);summarize(d,['group','variant'],['ssim_256','lpips_vgg_256','clip_cosine'],'quality_summary')
    sensitivity(d)
    # Reuse the original oracle-bilinear closed-loop images/metrics on exactly
    # the same prompts; no need to repeat E1. Same VGG/256 evaluation protocol.
    old=pd.read_csv(OLD/'paired_metrics.csv')
    old=old[old.variant=='points_32_all'][['id','lpips_vgg_256']].rename(columns={'lpips_vgg_256':'r0_lpips'})
    oracle=d[d.variant=='oracle_clean_k1_all'][['id','group','lpips_vgg_256']].rename(columns={'lpips_vgg_256':'r3_lpips'}).merge(old,on='id')
    oracle['r3_minus_r0']=oracle.r3_lpips-oracle.r0_lpips
    oracle.to_csv(SMALL/'oracle_recovery_closed_pairs.csv',index=False)
    oracle.groupby('group')[['r0_lpips','r3_lpips','r3_minus_r0']].agg(['mean','std','count']).to_csv(SMALL/'oracle_recovery_closed_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(8,3.5),constrained_layout=True)
    for ax,group in zip(axes,['coco','diagnostic']):
        for i,(_,r) in enumerate(oracle[oracle.group==group].iterrows()):ax.plot([0,1],[r.r0_lpips,r.r3_lpips],marker='o',color=COLORS[i%7],alpha=.8)
        ax.set(xticks=[0,1],xticklabels=['R0 bilinear','R3 clean-guided'],ylabel='Paired LPIPS',title=f'{group}: same six prompts')
    save(fig,'e7_oracle_recovery_closed_loop')
    d['phase']=d.variant.str.extract('_(early|middle|late)$')[0]
    q=d[d.variant.str.startswith('freq_')]
    if len(q):
        q=q.copy();q['method']=q.variant.str.replace(r'_k1_(early|middle|late)$','',regex=True)
        q=q[q.group=='coco'].groupby(['method','phase']).lpips_vgg_256.mean().unstack().reindex(columns=['early','middle','late'])
        fig,ax=plt.subplots(figsize=(8,4));q.plot.bar(ax=ax,color=COLORS[:3]);ax.set(ylabel='Paired LPIPS (6 COCO)',xlabel='',title='Equal six-step frequency interventions');plt.xticks(rotation=15);save(fig,'e8_frequency_closed_loop')
    perf=DEST/'performance.json'
    if not perf.exists():return
    perf=pd.DataFrame(json.loads(perf.read_text())['records'])
    perf=perf.merge(d[['id','variant','lpips_vgg_256','clip_cosine']],on=['id','variant'])
    perf.to_csv(DEST/'speed_quality_matched_prompts.csv',index=False)
    q=perf.groupby('variant')[['median_seconds','denoiser_ms_per_step','lpips_vgg_256','clip_cosine','peak_allocated_gib']].mean()
    q['speedup']=q.loc['full_k1_all','median_seconds']/q.median_seconds;q.to_csv(SMALL/'speed_quality.csv')
    fig,axes=plt.subplots(1,2,figsize=(14,5),constrained_layout=True)
    for i,(name,row) in enumerate(q.iterrows()):
        for ax,col in zip(axes,['lpips_vgg_256','clip_cosine']):
            ax.scatter(row.median_seconds,row[col],s=50,color=COLORS[i%7],marker=['o','s','^'][i//7],label=name,edgecolor='#314159',linewidth=.4)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.32),ncol=3,fontsize=7)
    axes[0].set(xlabel='Pipeline seconds (same 2 prompts)',ylabel='Paired LPIPS');axes[1].set(xlabel='Pipeline seconds (same 2 prompts)',ylabel='Recap-CLIP text-image cosine');save(fig,'speed_quality_frontier')
    expanded=DEST/'expanded_metrics.csv'
    if expanded.exists():
        x=pd.read_csv(expanded)
        summarize(x,['screen_group','variant'],['ssim_256','lpips_vgg_256','clip_cosine'],'expanded_quality_summary')
        # Prompt-paired CLIP delta, rather than comparing unpaired means.
        baseline=x[x.variant=='full_k1_all'][['id','clip_cosine']].rename(columns={'clip_cosine':'baseline_clip'})
        x=x.merge(baseline,on='id');x['clip_delta']=x.clip_cosine-x.baseline_clip
        rows=[];rng=np.random.default_rng(20261212)
        groups=pd.concat([x,x.assign(screen_group='all50')],ignore_index=True)
        for (group,variant),part in groups.groupby(['screen_group','variant']):
            a=part.lpips_vgg_256.to_numpy();b=part.clip_delta.to_numpy()
            choices=rng.integers(0,len(a),size=(2000,len(a)))
            rows.append({'screen_group':group,'variant':variant,'n':len(a),'lpips_mean':a.mean(),
                'lpips_median':np.median(a),'lpips_p90':np.quantile(a,.9),'lpips_max':a.max(),
                'lpips_fraction_over_0p1':float((a>.1).mean()),
                'lpips_ci_low':np.quantile(a[choices].mean(1),.025),'lpips_ci_high':np.quantile(a[choices].mean(1),.975),
                'clip_delta_mean':b.mean(),'clip_delta_ci_low':np.quantile(b[choices].mean(1),.025),
                'clip_delta_ci_high':np.quantile(b[choices].mean(1),.975)})
        csvwrite(SMALL/'expanded_paired_bootstrap.csv',rows)
        fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        held=[r for r in rows if r['screen_group']=='holdout' and r['variant']!='full_k1_all']
        for i,r in enumerate(held):
            axes[0].errorbar(i,r['lpips_mean'],yerr=[[r['lpips_mean']-r['lpips_ci_low']],[r['lpips_ci_high']-r['lpips_mean']]],fmt='o',color=COLORS[i])
            axes[1].errorbar(i,r['clip_delta_mean'],yerr=[[r['clip_delta_mean']-r['clip_delta_ci_low']],[r['clip_delta_ci_high']-r['clip_delta_mean']]],fmt='o',color=COLORS[i])
        for ax in axes:ax.set_xticks(range(len(held)),[r['variant'] for r in held],rotation=10)
        axes[0].set_ylabel('Paired LPIPS, 44 held-out COCO');axes[1].set_ylabel('Paired Recap-CLIP cosine delta');axes[1].axhline(0,color='#DADDE3')
        save(fig,'expanded_temporal_holdout')
        from PIL import Image
        worst=x[(x.screen_group=='holdout')&(x.variant!='full_k1_all')].nlargest(3,'lpips_vgg_256')
        fig,axes=plt.subplots(len(worst),2,figsize=(8,4*len(worst)),squeeze=False,constrained_layout=True)
        for ri,(_,record) in enumerate(worst.iterrows()):
            for ax,path,title in [(axes[ri,0],OLD/'samples'/record.id/'baseline.png','Full CFG'),
                                  (axes[ri,1],DEST/'expanded'/record.id/f'{record.variant}.png',f'{record.variant}; LPIPS={record.lpips_vgg_256:.3f}')]:
                ax.imshow(Image.open(path));ax.axis('off');ax.set_title(f'{record.id} | {title}',fontsize=9)
        save(fig,'expanded_cutoff_worst_cases')
        dump(FIG/'expanded_cutoff_worst_cases.json',{'source':'COCO2014 validation captions, same seeds',
            'cases':[{'prompt':next(r for r in ROWS if r['id']==record.id),'variant':record.variant,'lpips':record.lpips_vgg_256} for _,record in worst.iterrows()]})
    observations=DEST/'qualitative_observations.csv'
    if observations.exists():
        import shutil
        shutil.copy2(observations,SMALL/observations.name)


def sensitivity(quality):
    from scipy.stats import spearmanr
    scheduler=pd.read_csv(DEST/'scheduler_all.csv')
    mapping={'freq_low':'low_only','freq_high':'high_only','freq_low_half_high':'low_plus_half_high','freq_high_half_low':'high_plus_half_low'}
    records=[]
    for method,teacher in mapping.items():
        for phase,steps in [('early',range(6)),('middle',range(7,13)),('late',range(14,20))]:
            variant=f'{method}_k1_{phase}'
            a=scheduler[(scheduler.method==teacher)&scheduler.step.isin(steps)]
            q=a.groupby(['id','group'])[['relative_l2','eps_relative_error','error_over_full_update','next_error_norm']].mean().reset_index()
            q=q.merge(quality[quality.variant==variant][['id','lpips_vgg_256','clip_cosine']],on='id')
            q['variant']=variant;q['phase']=phase;records.append(q)
    joined=pd.concat(records,ignore_index=True);joined.to_csv(DEST/'scheduler_image_sensitivity.csv',index=False)
    summary=[]
    for (group,identifier),part in joined.groupby(['group','id']):
        for metric in ['relative_l2','eps_relative_error','error_over_full_update','next_error_norm']:
            summary.append({'group':group,'id':identifier,'metric':metric,
                'spearman_with_lpips':float(spearmanr(part[metric],part.lpips_vgg_256).statistic),'interventions':len(part)})
    summary=pd.DataFrame(summary);summary.to_csv(SMALL/'scheduler_image_correlations.csv',index=False)
    table=summary.groupby(['group','metric']).spearman_with_lpips.agg(['mean','std','count']).reset_index()
    table.to_csv(SMALL/'scheduler_image_correlation_summary.csv',index=False)


def panels():
    from PIL import Image,ImageOps,ImageDraw
    names=['full_k1_all','cache_k2_all','extrapolate_k2_all','residual_matched_k2_all','context_cshare_k1_all','context_cshare_clean_k1_all','asc_key_k1_all']
    for row in [MECHANISM[0],*MECHANISM[6:]]:
        canvas=Image.new('RGB',(len(names)*256,292),'#F7FAFC');draw=ImageDraw.Draw(canvas)
        for i,name in enumerate(names):
            p=DEST/'samples'/row['id']/f'{name}.png'
            if not p.exists():continue
            canvas.paste(Image.open(p).resize((256,256),Image.Resampling.LANCZOS),(i*256,24))
            draw.text((i*256+4,4),name,fill='#314159')
        source=f'COCO 2014 validation image_id={row["image_id"]}' if row['group']=='coco' else 'Human-authored diagnostic prompt (no source photo)'
        draw.text((4,280),f'{row["id"]} | seed {row["seed"]} | {source}',fill='#314159')
        canvas.save(FIG/f'generation_{row["id"]}.png')
        dump(FIG/f'generation_{row["id"]}.json',{'prompt':row,'source':source,'variants':names,'thumbnail_resolution':256,'original_resolution':1024})


def run():
    frames=collect_tables();plots(frames);quality_plots();panels()
    dump(SMALL/'run_index.json',{'run':RUN,'artifacts':str(DEST),'figures':str(FIG),
        'counts':{name:len(frame) for name,frame in frames.items()},
        'aggregation':'time within trajectory; repeated seeds within base_id; then across independent base prompts; groups separate','stage1_untouched':True})


if __name__=='__main__':
    with Session('analysis'):run()
