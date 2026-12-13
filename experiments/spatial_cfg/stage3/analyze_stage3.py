"""Real-data tables, prompt-group bootstrap and publication artifacts."""
from .common import *
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageOps,ImageDraw

from matplotlib.colors import LinearSegmentedColormap
SEA=LinearSegmentedColormap.from_list('sea',['#F7FAFC','#CFEAF6','#A7C7E7','#5878A6'])
COLORS=['#5878A6','#F4A7AE','#A6D0C6','#A7C7E7','#FBD9C9','#CFEAF6','#DADDE3']
plt.rcParams.update({'axes.facecolor':'#F7FAFC','figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'axes.prop_cycle':plt.cycler(color=COLORS),'font.size':10,'savefig.dpi':200})


def figure(name):
    folder=DEST/'figures';folder.mkdir(parents=True,exist_ok=True)
    plt.savefig(folder/f'{name}.png',bbox_inches='tight');plt.savefig(folder/f'{name}.pdf',bbox_inches='tight');plt.close()


def bootstrap(values):
    v=np.asarray(values,dtype=float);rng=np.random.default_rng(20261213)
    samples=v[rng.integers(0,len(v),size=(2000,len(v)))].mean(1)
    return np.quantile(samples,[.025,.975]).tolist()


def table(df,name,groups,columns=None):
    numeric=columns or [c for c in df.select_dtypes('number').columns if c not in groups+['step']]
    # First average within prompt; seed/adjacent-token pseudoreplication excluded.
    units=df.groupby(groups+['base_id'],dropna=False)[numeric].mean().reset_index()
    out=units.groupby(groups,dropna=False)[numeric].agg(['mean','count']).reset_index()
    out.columns=['_'.join(x).strip('_') if isinstance(x,tuple) else x for x in out.columns]
    out.to_csv(SMALL/f'{name}.csv',index=False);return out


def run(session):
    SMALL.mkdir(parents=True,exist_ok=True)
    offline=pd.read_csv(DEST/'e9_offline.csv');table(offline,'e9_offline_summary',['group','q','recovery','phase'])
    data=offline[(offline.group=='coco')&(offline.recovery=='fourier')]
    p=data.groupby(['q','phase']).relative_l2.mean().unstack().reindex(columns=['early','middle','late'])
    fig,ax=plt.subplots(figsize=(5.5,3.5));im=ax.imshow(p.values,vmin=0,vmax=1,cmap=SEA);ax.set_xticks(range(3),p.columns);ax.set_yticks(range(len(p)),p.index);ax.set_ylabel('Guidance grid q');fig.colorbar(im,ax=ax,label='Relative L2 vs full G')
    for i in range(len(p)):
        for j in range(3):ax.text(j,i,f'{p.values[i,j]:.3f}',ha='center',va='center',color='white' if p.values[i,j]>.6 else '#263449')
    figure('e9_frequency_resolution')
    summaries=[]
    for cohort in ['pilot','validation','test','timing','diagnostic']:
        path=DEST/f'metrics_{cohort}.csv'
        if not path.exists():continue
        df=pd.read_csv(path);reference=df[df.variant=='full20'].set_index('id').clip_cosine
        df['clip_delta']=df.clip_cosine-df.id.map(reference)
        for (group,name),sub in df.groupby(['group','variant']):
            ci=bootstrap(sub.lpips_vgg_256);clipci=bootstrap(sub.clip_delta)
            summaries.append({'cohort':cohort,'group':group,'variant':name,'n':len(sub),
                'lpips':sub.lpips_vgg_256.mean(),'lpips_ci_low':ci[0],'lpips_ci_high':ci[1],
                'lpips_max':sub.lpips_vgg_256.max(),'ssim':sub.ssim_256.mean(),
                'clip':sub.clip_cosine.mean(),'clip_delta':sub.clip_delta.mean(),'clip_delta_ci_low':clipci[0],'clip_delta_ci_high':clipci[1]})
        df.to_csv(SMALL/f'paired_{cohort}.csv',index=False)
    if summaries:
        quality=pd.DataFrame(summaries);quality.to_csv(SMALL/'quality_summary.csv',index=False)
        pilot=quality[(quality.cohort=='pilot')&(quality.group=='coco')]
        order=[f'oracle{q}_{w}' for q in [32,16,8] for w in ['early','middle','late','first14_full','first14_conly']]
        if len(pilot):
            t=pilot.set_index('variant').reindex(order)
            fig,ax=plt.subplots(figsize=(9,4));ax.bar(range(len(t)),t.lpips,color=[COLORS[i//5] for i in range(len(t))]);ax.set_xticks(range(len(t)),order,rotation=70,ha='right');ax.set_ylabel('Paired LPIPS (6 COCO pilot)');ax.set_title('Oracle only: full C/U still computed');figure('e9_closed_loop_quality')
            heat=np.array([[pilot.set_index('variant').loc[f'oracle{q}_{w}','lpips'] for w in ['early','middle','late']] for q in [32,16,8]])
            fig,ax=plt.subplots(figsize=(5,3));im=ax.imshow(heat,cmap=SEA);ax.set_xticks(range(3),['early6','middle6','late6']);ax.set_yticks(range(3),[32,16,8]);ax.set_ylabel('Guidance grid q');fig.colorbar(im,ax=ax,label='Paired LPIPS');figure('e9_window_sensitivity')
    if (DEST/'metrics_test.csv').exists():
        df=pd.read_csv(DEST/'metrics_test.csv');comparisons=[]
        pairs=[('s1_lf32','conditional'),('selected_student','conditional'),('selected_student','full12'),('s1_lf32','s0_full64'),('selected_student','s0_selected_schedule'),('oracle32_first14','cutoff14')]
        for candidate,reference in pairs:
            a=df[df.variant==candidate].set_index('id');b=df[df.variant==reference].set_index('id')
            for metric in ['lpips_vgg_256','ssim_256','clip_cosine']:
                diff=(a[metric]-b[metric]).dropna();ci=bootstrap(diff)
                comparisons.append({'candidate':candidate,'reference':reference,'metric':metric,'prompt_groups':len(diff),'candidate_minus_reference':diff.mean(),'ci_low':ci[0],'ci_high':ci[1],'candidate_win_fraction':float((diff<0).mean() if metric=='lpips_vgg_256' else (diff>0).mean())})
        pd.DataFrame(comparisons).to_csv(SMALL/'paired_method_comparisons.csv',index=False)
    training=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for folder in sorted((DEST/'checkpoints').glob('*')):
        if not (folder/'completed.json').exists():continue
        config=json.loads((folder/'config.json').read_text());complete=json.loads((folder/'completed.json').read_text());val=pd.read_csv(folder/'validation.csv');history=pd.read_csv(folder/'history.csv')
        record={'model':folder.name,**config['model'],'parameters':config['parameters'],'training_prompts':len(config['train_ids']),'validation_prompts':len(config['validation_ids']),**complete}
        record.update({k:val[k].mean() for k in ['relative_l2','cosine','amplitude_ratio','normalized_mse','zero_mse']});training.append(record)
        val['base_id']=val.id;val['phase']=np.where(val.step<6,'early','middle');table(val,'offline_'+folder.name,['phase'],['relative_l2','cosine','amplitude_ratio','normalized_mse','zero_mse'])
        if folder.name in ['s0_full64','s1_lf32','s2_lf16','overfit_lf32']:
            axes[0].plot(history.updates,history.train_normalized_mse,label=folder.name);axes[1].plot(history.updates,history.validation_normalized_mse,label=folder.name)
    for ax,title in zip(axes,['Training normalized MSE','Validation normalized MSE']):ax.set_title(title);ax.set_xlabel('Optimizer updates');ax.set_yscale('log');ax.legend(fontsize=8)
    figure('e10_learning_curves')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for folder in sorted((DEST/'checkpoints').glob('*_long')):
        history=pd.read_csv(folder/'history.csv')
        axes[0].plot(history.updates,history.train_normalized_mse,label=folder.name)
        axes[1].plot(history.updates,history.validation_normalized_mse,label=folder.name)
    for ax,title in zip(axes,['Training: extended budget','Validation: extended budget']):ax.set_title(title);ax.set_xlabel('Cumulative optimizer iterations');ax.axvline(1200,color='#DADDE3',ls='--');ax.legend(fontsize=8)
    figure('e10_budget_refinement')
    if training:
        t=pd.DataFrame(training);t['normalized_mse_improvement_over_zero']=1-t.normalized_mse/t.zero_mse;t.to_csv(SMALL/'student_summary.csv',index=False)
        intervals=[]
        for record in training:
            val=pd.read_csv(DEST/'checkpoints'/record['model']/'validation.csv').groupby('id')[['relative_l2','cosine','amplitude_ratio','normalized_mse','zero_mse']].mean()
            for metric in ['relative_l2','cosine','amplitude_ratio']:
                ci=bootstrap(val[metric]);intervals.append({'model':record['model'],'metric':metric,'prompt_groups':len(val),'mean':val[metric].mean(),'ci_low':ci[0],'ci_high':ci[1]})
        pd.DataFrame(intervals).to_csv(SMALL/'student_prompt_bootstrap.csv',index=False)
        t=t[~t.model.str.startswith('overfit')];fig,axes=plt.subplots(1,2,figsize=(11,4));axes[0].bar(t.model,t.relative_l2);axes[0].axhline(1,color='#F4A7AE',ls='--',label='Zero Guidance relative L2=1');axes[0].legend(fontsize=8);axes[0].set_ylabel('Validation target relative L2');axes[1].bar(t.model,t.cosine,color='#A6D0C6');axes[1].set_ylabel('Validation target cosine')
        for ax in axes:ax.tick_params(axis='x',rotation=70)
        figure('e10_targets_layers_inputs')
    if (DEST/'e11.csv').exists():
        df=pd.read_csv(DEST/'e11.csv');table(df,'e11_summary',['group','q','method'])
        t=df[df.group=='coco'].groupby(['method','q']).lf_relative_l2.mean().unstack();t.plot.bar(figsize=(9,4));plt.ylabel('Low-frequency relative L2');plt.xticks(rotation=20,ha='right');figure('e11_low_frequency_bias')
    if (DEST/'student_current_state_errors.csv').exists():
        long_diagnostic=(DEST/'student_current_state_errors_long.csv').exists()
        df=pd.read_csv(DEST/('student_current_state_errors_long.csv' if long_diagnostic else 'student_current_state_errors.csv'));df['base_id']=df.id;table(df,'student_closed_state_errors',['step'],['target_relative_l2','target_cosine','full_relative_l2'])
        fig,ax=plt.subplots(figsize=(6,4))
        for name,g in df.groupby('id'):ax.plot(g.step,g.target_relative_l2,label=name)
        ax.set_ylabel('Target relative L2 on student states');ax.set_xlabel('Denoising step');ax.legend(fontsize=7);figure('student_trajectory_error')
        plan=json.loads((DEST/'refinement_decision.json').read_text())['selected_long_lf'] if long_diagnostic else json.loads((DEST/'validation_plans.json').read_text())['best_lf']['expert']
        teacher=pd.read_csv(DEST/'checkpoints'/plan/'validation.csv');teacher=teacher[teacher.id.isin(df.id)]
        a=teacher.groupby('step').relative_l2.mean();b=df.groupby('step').target_relative_l2.mean()
        fig,ax=plt.subplots(figsize=(6,4));ax.plot(a.index,a.values,label='Teacher trajectory states');ax.plot(b.index,b.values,label='Student closed-loop states');ax.set_xlabel('Denoising step');ax.set_ylabel('Target relative L2');ax.set_title(plan+'; Expert first14 + C-only late');ax.legend();figure('teacher_student_state_shift')
        bands=df.groupby('step')[['low_relative_l2','mid_relative_l2','high_relative_l2']].mean();bands.plot(figsize=(6,4));plt.ylabel('Frequency-band relative L2');figure('student_band_errors')
        for path in (DEST/('diagnostics_long' if long_diagnostic else 'diagnostics')).glob('*.pt'):
            d=torch.load(path,weights_only=True);fig,axes=plt.subplots(1,2,figsize=(7,3));maps=[d[k].square().mean(1).sqrt()[0].numpy() for k in ['target','student']];vmax=max(m.max() for m in maps)
            for ax,m,title in zip(axes,maps,['Teacher LF magnitude','Student magnitude']):im=ax.imshow(m,cmap=SEA,vmin=0,vmax=vmax);ax.set_title(title);ax.axis('off')
            fig.colorbar(im,ax=axes.ravel().tolist());figure('guidance_maps_'+path.stem)
            if 'full_teacher' in d:
                f=torch.fft.fftfreq(64);r=(f[:,None].square()+f[None,:].square()).sqrt();edges=torch.linspace(0,.71,25)
                fig,ax=plt.subplots(figsize=(6,4))
                for key,label in [('full_teacher','Full Teacher'),('target','Oracle LF'),('student','Student')]:
                    power=torch.fft.fft2(d[key].float(),norm='ortho').abs().square().sum((0,1));values=[]
                    for left,right in zip(edges[:-1],edges[1:]):values.append(float(power[(r>=left)&(r<right)].sum()))
                    ax.plot(((edges[:-1]+edges[1:])/2).numpy(),values,label=label)
                ax.set_yscale('log');ax.set_xlabel('Radial cycles/token');ax.set_ylabel('Spectral energy per annulus');ax.set_title('Actual student state, step '+str(d['step']));ax.legend();figure('guidance_spectrum_'+path.stem)
    if (DEST/'performance.json').exists():
        records=json.loads((DEST/'performance.json').read_text())['records'];perf=pd.DataFrame(records);perf=perf.groupby('variant')[['median_seconds','peak_allocated_gib','denoiser_seconds_profiled','denoiser_ms_per_step_profiled']].mean().reset_index();base=float(perf.set_index('variant').loc['full20','median_seconds']);perf['speedup']=base/perf.median_seconds
        perf.to_csv(SMALL/'performance_summary.csv',index=False)
        q=pd.DataFrame(summaries);q=q[(q.cohort=='test')&(q.group=='coco')]
        joined=perf.merge(q,on='variant');joined['timing_prompts']=2;joined.to_csv(SMALL/'speed_quality.csv',index=False)
        if len(joined):
            joined['pareto']=False
            for i,r in joined.iterrows():joined.loc[i,'pareto']=not ((joined.median_seconds<=r.median_seconds)&(joined.lpips<=r.lpips)&((joined.median_seconds<r.median_seconds)|(joined.lpips<r.lpips))).any()
            joined.to_csv(SMALL/'speed_quality.csv',index=False);fig,ax=plt.subplots(figsize=(8,5))
            for _,r in joined.iterrows():ax.scatter(r.median_seconds,r.lpips,c='#5878A6' if r.pareto else '#F4A7AE');ax.annotate(r.variant,(r.median_seconds,r.lpips),fontsize=7,xytext=(3,3),textcoords='offset points')
            front=joined[joined.pareto].sort_values('median_seconds');ax.plot(front.median_seconds,front.lpips,color='#A6D0C6');ax.set_xlabel('Measured pipeline seconds (2 validation prompts)');ax.set_ylabel('Paired LPIPS (new held-out COCO)');figure('speed_quality_pareto')
            from .refine_figures import pareto
            pareto()
            # Matching the timed prompts yields a second explicitly paired table.
            df=pd.read_csv(DEST/('metrics_timing.csv' if (DEST/'metrics_timing.csv').exists() else 'metrics_validation.csv'));ids={r['id'] for r in records};df=df[df.id.isin(ids)].groupby('variant')[['lpips_vgg_256','ssim_256','clip_cosine']].mean().reset_index();perf.merge(df,on='variant').to_csv(SMALL/'speed_quality_same_prompts.csv',index=False)
    variants=['full20','oracle32_first14_conly','oracle16_first14_conly','oracle8_first14_conly','oracle16early_32middle_conly']
    panel=Image.new('RGB',(320*len(variants),345*3),'#F7FAFC');draw=ImageDraw.Draw(panel)
    for i,rid in enumerate(['diagnostic_00','diagnostic_01','diagnostic_02']):
        for j,variant in enumerate(variants):
            path=DEST/'images/pilot'/rid/f'{variant}.png'
            if path.exists():panel.paste(Image.open(path).convert('RGB').resize((320,320)),(j*320,i*345+25));draw.text((j*320+4,i*345+5),f'{rid} {variant}',fill='#263449')
    panel.save(DEST/'figures/e9_diagnostic_panel.png')
    if (DEST/'qualitative_observations.csv').exists():(SMALL/'qualitative_observations.csv').write_bytes((DEST/'qualitative_observations.csv').read_bytes())
    variants=['full20','oracle32_first14','best_middle_student','conditional','cutoff14','full16'];panel=Image.new('RGB',(256*6,282*2),'#F7FAFC');draw=ImageDraw.Draw(panel)
    for i,rid in enumerate(['coco_000000068155','coco_000000570857']):
        for j,name in enumerate(variants):
            path=DEST/'images/validation'/rid/f'{name}.png'
            if path.exists():panel.paste(Image.open(path).convert('RGB').resize((256,256)),(j*256,i*282+26));draw.text((j*256+4,i*282+6),name,fill='#263449')
    panel.save(DEST/'figures/validation_examples.png')
    variants=['full20','oracle32_first14','selected_student','cutoff14','full16','conditional']
    for number,indices in enumerate([[0,1,2],[3,4,5],[6,7,8,9]]):
        panel=Image.new('RGB',(256*6,282*len(indices)),'#F7FAFC');draw=ImageDraw.Draw(panel)
        for i,di in enumerate(indices):
            rid=f'diagnostic_{di:02d}'
            for j,name in enumerate(variants):
                path=DEST/'images/diagnostic'/rid/f'{name}.png'
                if path.exists():panel.paste(Image.open(path).convert('RGB').resize((256,256)),(j*256,i*282+26));draw.text((j*256+4,i*282+6),f'{rid} {name}',fill='#263449')
        panel.save(DEST/'figures'/f'diagnostic_properties_{number}.png')
    # Real-image panels: sorted best/worst student cases, retain original paths in CSV.
    if (DEST/'selection.json').exists() and (DEST/'metrics_test.csv').exists():
        df=pd.read_csv(DEST/'metrics_test.csv');sub=df[df.variant=='selected_student'].sort_values('lpips_vgg_256')
        panels=[]
        for row in pd.concat([sub.head(2),sub.tail(2)]).itertuples():
            variants=['full20','oracle32_first14','selected_student','cutoff14','full16'];canvas=Image.new('RGB',(256*len(variants),290),'#F7FAFC');draw=ImageDraw.Draw(canvas)
            for j,name in enumerate(variants):
                p=DEST/'images/test'/row.id/f'{name}.png'
                if p.exists():canvas.paste(Image.open(p).convert('RGB').resize((256,256)),(j*256,30));draw.text((j*256+5,7),name,fill='#263449')
            canvas.save(DEST/'figures'/f'case_{row.id}.png');panels.append({'id':row.id,'lpips':row.lpips_vgg_256,'cohort':'test','path':str(DEST/'figures'/f'case_{row.id}.png')})
        csvwrite(SMALL/'case_index.csv',panels)
    if (DEST/'selection.json').exists():
        selected=json.loads((DEST/'selection.json').read_text())['test_plans']['selected_student'];schedule=selected.get('schedule','first14')
        modes=[]
        for i in range(20):
            mode=2 if i>=14 else 1
            if i<14 and ((schedule=='early_student' and i>=6) or (schedule=='middle_student' and i<6) or (schedule=='refresh' and i in [0,6,12])):mode=0
            modes.append(mode)
        fig,ax=plt.subplots(figsize=(10,1.7));from matplotlib.colors import ListedColormap
        ax.imshow([modes],aspect='auto',vmin=0,vmax=2,cmap=ListedColormap(['#5878A6','#A6D0C6','#F4A7AE']));ax.set_yticks([]);ax.set_xticks(range(20),range(20));ax.set_xlabel('Denoising step (zero based)');ax.set_title('Full CFG / LF Expert / Conditional-only')
        figure('selected_cfg_schedule')
    dump(SMALL/'run_index.json',{'run':RUN,'large_artifacts':str(DEST),'summary_tables':str(SMALL),'sources':['e9_offline.csv','e11.csv','e11_alignment.csv','metrics_pilot.csv','metrics_validation.csv','metrics_test.csv','metrics_diagnostic.csv','metrics_timing.csv','performance.json'],
        'figures':str(DEST/'figures'),'oracle_is_not_acceleration':True,'bootstrap':'2000 resamples of prompt/image groups seed20261213','no_commit_or_push':True})

if __name__=='__main__':
    with Session('analysis') as s:run(s)
