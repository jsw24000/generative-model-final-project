"""Deployable single-C experts, validation-only selection and fair baselines."""
from contextlib import nullcontext
import argparse
from .common import *
from .frequency import restore,band_metrics,lowpass
from .expert.model import GuidanceExpert
from .expert.dataset import manifest
from ..stage2.closed_loop import OnlineCFG
from ..stage2.model import native,encode
from .e9_frequency_requirement import OracleCFG


def load_expert(name):
    state=torch.load(DEST/'checkpoints'/name/'best.pt',weights_only=False,map_location='cpu')
    model=GuidanceExpert(**state['model_config']);model.load_state_dict(state['model']);model=model.eval().requires_grad_(False).cuda().half()
    model.target_scale=state['model']['target_scale'].float().cuda();model.input_scale=state['model']['input_scale'].float().cuda()
    return model


class StudentCFG:
    def __init__(self,pipe,expert,schedule='first14',diagnostic=False,record=True):
        self.pipe,self.expert,self.schedule,self.diagnostic=pipe,expert,schedule,diagnostic
        self.index=0;self.audit=[];self.errors=[];self.h=None;self.record=record
    def mode(self,i):
        if i>=14:return 'conditional'
        if self.schedule=='early_student' and i>=6:return 'full'
        if self.schedule=='middle_student' and i<6:return 'full'
        if self.schedule=='refresh' and i in [0,6,12]:return 'full'
        return 'expert'
    def __enter__(self):
        m=self.pipe.transformer;self.original=m.forward;self.step=self.pipe.scheduler.step
        def hook(module,args,output):
            if not self.active:return
            h=output[-1:].transpose(1,2).reshape(1,1152,64,64)
            self.h=F.adaptive_avg_pool2d(h,(self.expert.q,self.expert.q))
        self.active=False;self.handle=None
        if self.expert.inputs in ['all','hidden']:self.handle=m.transformer_blocks[self.expert.layer].register_forward_hook(hook)
        def forward(x,*args,**kw):
            i=self.index;mode=self.mode(i);self.active=mode=='expert'
            if mode=='full':
                raw=self.original(x,*args,**kw)[0];self.override=False
            else:
                ckw={**kw,'encoder_hidden_states':kw['encoder_hidden_states'][1:],
                     'encoder_attention_mask':kw['encoder_attention_mask'][1:],'timestep':kw['timestep'][1:]}
                cr=self.original(x[1:],*args,**ckw)[0];self.c=cr[:,:4];self.g=torch.zeros_like(self.c,dtype=torch.float32)
                if mode=='expert':
                    pred=self.expert(self.h,tensor_map(x[1:]).half(),tensor_map(self.c).half(),ckw['timestep'],torch.tensor([i],device=x.device))
                    self.g=latent_map(restore(pred))
                    if self.diagnostic:
                        self.active=False
                        ref=self.original(x,*args,**kw)[0];g=tensor_map(ref[1:,:4].float()-ref[:1,:4].float());gh=tensor_map(self.g)
                        target=lowpass(g,self.expert.q)
                        self.errors.append({'step':i,**metrics(target,gh,'target_'),**metrics(g,gh,'full_'),**band_metrics(g,gh)})
                        self.last_visual={'target':target.cpu(),'student':gh.cpu(),'full_teacher':g.cpu(),'step':i}
                self.override=True;raw=torch.cat([cr,cr])
            if self.record:self.audit.append({'step':i,'mode':mode,'conditional_batch':2 if mode=='full' else 1,
                'unconditional_branch':mode=='full','teacher_diagnostic_extra':self.diagnostic and mode=='expert'})
            return (raw,)
        def step(output,t,x,*args,**kw):
            if self.override:output=(self.c.float()+3.5*self.g).to(output.dtype)
            result=self.step(output,t,x,*args,**kw);self.index+=1;return result
        m.forward,self.pipe.scheduler.step=forward,step;return self
    def __exit__(self,*exc):
        self.pipe.transformer.forward,self.pipe.scheduler.step=self.original,self.step
        if self.handle:self.handle.remove()


def gen(pipe,row,steps=20,output='latent'):
    return pipe(prompt=row['prompt'],generator=torch.Generator('cuda').manual_seed(row['seed']),
                num_inference_steps=steps,guidance_scale=4.5,height=1024,width=1024,negative_prompt='',
                clean_caption=True,use_resolution_binning=False,max_sequence_length=300,output_type=output).images


def initial_plans():
    return {'full20':{},'conditional':{'online':'conditional'},'cutoff14':{'online':'late_cutoff'},
        'cache2':{'online':'cache'},'extrapolate2':{'online':'extrapolate'},
        'full18':{'steps':18},'full16':{'steps':16},'full12':{'steps':12},
        's0_full64':{'expert':'s0_full64'},'s1_lf32':{'expert':'s1_lf32'},'s2_lf16':{'expert':'s2_lf16'}}


def context(pipe,cfg,models,diagnostic=False,record=True):
    if 'expert' in cfg:return StudentCFG(pipe,models[cfg['expert']],cfg.get('schedule','first14'),diagnostic,record)
    if 'online' in cfg:return OnlineCFG(pipe,cfg['online'],2)
    if 'oracle' in cfg:return OracleCFG(pipe,**cfg['oracle'])
    return nullcontext()


def run(session,cohort='validation'):
    split=manifest();pipe=load_pipeline(ROOT)
    if cohort=='validation':
        if (DEST/'validation_plans.json').exists():
            plans=json.loads((DEST/'validation_plans.json').read_text())
        else:
            plans=initial_plans()
            # Layer/inputs chosen using offline validation only, before closed-loop selection.
            stats=[]
            for folder in (DEST/'checkpoints').iterdir():
                if folder.name.startswith('overfit') or not (folder/'completed.json').exists():continue
                val=list(csv.DictReader((folder/'validation.csv').open()))
                normalized_gain=sum(float(r['normalized_mse']) for r in val)/sum(float(r['zero_mse']) for r in val)
                stats.append((normalized_gain,folder.name))
            best=min((s,n) for s,n in stats if n!='s0_full64')[1]
            dump(DEST/'offline_model_selection.json',{'metric':'validation MSE / Zero Guidance MSE; checkpoint within each model chosen by normalized MSE','scores':dict((n,s) for s,n in stats),'selected':best,'final_test_unseen':True})
            plans['best_lf']={'expert':best}
            for schedule in ['early_student','middle_student','refresh']:plans['best_'+schedule]={'expert':best,'schedule':schedule}
            plans['oracle32_first14']={'oracle':{'q':32,'window':'first14_conly'}}
            plans['oracle16early32middle']={'oracle':{'q':16,'middle_q':32,'window':'staged'}}
            dump(DEST/'validation_plans.json',plans)
        best=plans['best_lf']['expert']
    elif cohort in ['test','diagnostic']:
        selection=json.loads((DEST/'selection.json').read_text());plans=selection['test_plans']
        if cohort=='diagnostic':plans={name:plans[name] for name in ['full20','conditional','cutoff14','full16','s0_full64','s1_lf32','selected_student','oracle32_first14']}
    else:raise ValueError(cohort)
    models={cfg['expert']:load_expert(cfg['expert']) for cfg in plans.values() if 'expert' in cfg}
    for ri,row in enumerate(split[cohort]):
        folder=DEST/'images'/cohort/row['id'];folder.mkdir(parents=True,exist_ok=True)
        for name,cfg in plans.items():
            path=folder/f'{name}.png'
            if path.exists() and path.with_suffix('.json').exists():continue
            if 'expert' in cfg:
                # Exact checkpoint SHA + same schedule imply the same deterministic output.
                hashes=json.loads((DEST/'selection.json').read_text())['model_checkpoints'] if (DEST/'selection.json').exists() else {}
                for other,other_cfg in plans.items():
                    other_path=folder/f'{other}.png'
                    if other==name or not other_path.exists() or not other_path.with_suffix('.json').exists():continue
                    if 'expert' not in other_cfg or not hashes:continue
                    same=hashes[cfg['expert']]==hashes[other_cfg['expert']] and cfg.get('schedule','first14')==other_cfg.get('schedule','first14')
                    if same:
                        if not path.exists():path.symlink_to(other_path)
                        meta=json.loads(other_path.with_suffix('.json').read_text());meta['config']=cfg;meta['reused_identical_checkpoint_output']=str(other_path)
                        dump(path.with_suffix('.json'),meta);break
                if path.exists() and path.with_suffix('.json').exists():continue
            session.check()
            with context(pipe,cfg,models) as rt:latent=gen(pipe,row,cfg.get('steps',20))
            assert torch.isfinite(latent).all();save_image(decode(pipe,latent),path)
            dump(path.with_suffix('.json'),{'config':cfg,'seed':row['seed'],'steps':getattr(rt,'audit',[]),
                'native_timesteps':pipe.scheduler.timesteps.cpu().tolist(),'oracle_only':'oracle' in cfg})
        print(f'E12 {cohort} {ri+1}/{len(split[cohort])}',flush=True)
    if cohort=='validation' and not (DEST/'student_current_state_errors.csv').exists():
        records=[]
        for row in split['validation'][:3]:
            with StudentCFG(pipe,models[best],diagnostic=True) as rt:gen(pipe,row)
            records.extend({**identity(row),**r} for r in rt.errors)
            save_pt(DEST/'diagnostics'/f'{row["id"]}.pt',rt.last_visual)
        csvwrite(DEST/'student_current_state_errors.csv',records)



def refined(session):
    """Append new validation variants; preserve every original image/checkpoint."""
    plans=json.loads((DEST/'validation_plans.json').read_text())
    candidates=['s1_lf32_long','lf32_layer27_long'];scores={}
    for name in candidates:
        val=list(csv.DictReader((DEST/'checkpoints'/name/'validation.csv').open()))
        scores[name]=sum(float(r['normalized_mse']) for r in val)/sum(float(r['zero_mse']) for r in val)
    best=min(scores,key=scores.get)
    extra={'s0_full64_long':{'expert':'s0_full64_long'},'s1_lf32_long':{'expert':'s1_lf32_long'},'best_lf_long':{'expert':best}}
    for schedule in ['early_student','middle_student','refresh']:extra['best_'+schedule+'_long']={'expert':best,'schedule':schedule}
    for name,cfg in extra.items():
        if name in plans:assert plans[name]==cfg
        plans[name]=cfg
    dump(DEST/'validation_plans.json',plans);dump(DEST/'refinement_decision.json',{'reason':'Check finite initial training budget before concluding failure; preserve initial 1200-update controls',
        'new_budget':3600,'same_parameters_and_data':True,'offline_scores':scores,'selected_long_lf':best,'test_unseen':True})
    pipe=load_pipeline(ROOT);models={cfg['expert']:load_expert(cfg['expert']) for cfg in extra.values()}
    for ri,row in enumerate(manifest()['validation']):
        folder=DEST/'images/validation'/row['id']
        for name,cfg in extra.items():
            path=folder/f'{name}.png'
            if path.exists():continue
            session.check()
            with context(pipe,cfg,models) as rt:latent=gen(pipe,row)
            save_image(decode(pipe,latent),path)
            dump(path.with_suffix('.json'),{'config':cfg,'seed':row['seed'],'steps':rt.audit,'native_timesteps':pipe.scheduler.timesteps.cpu().tolist(),'oracle_only':False})
        print(f'Refined validation {ri+1}/10',flush=True)
    records=[]
    for row in manifest()['validation'][:3]:
        with StudentCFG(pipe,models[best],diagnostic=True) as rt:gen(pipe,row)
        records.extend({**identity(row),**r} for r in rt.errors);save_pt(DEST/'diagnostics_long'/f'{row["id"]}.pt',rt.last_visual)
    csvwrite(DEST/'student_current_state_errors_long.csv',records)


def select(session):
    import statistics
    rows=list(csv.DictReader((DEST/'metrics_validation.csv').open()));groups={}
    for row in rows:groups.setdefault(row['variant'],[]).append(float(row['lpips_vgg_256']))
    candidates=[k for k in groups if k.startswith(('s1','s2','best'))]
    best=min(candidates,key=lambda k:statistics.mean(groups[k]))
    plans=json.loads((DEST/'validation_plans.json').read_text())
    test={k:plans[k] for k in ['full20','conditional','cutoff14','cache2','extrapolate2','full18','full16','full12','s0_full64','s1_lf32','s2_lf16']}

    if 's0_full64_long' in plans:
        test['s0_full64_long']=plans['s0_full64_long'];test['s1_lf32_long']=plans['s1_lf32_long']
    test['selected_student']=plans[best];test['s0_selected_schedule']={'expert':'s0_full64_long' if 's0_full64_long' in plans else 's0_full64','schedule':plans[best].get('schedule','first14')};test['oracle32_first14']=plans['oracle32_first14']
    dump(DEST/'selection.json',{'selection_cohort':'validation only; final test unseen','selected_student_variant':best,
        'validation_lpips':{k:statistics.mean(v) for k,v in groups.items()},'test_plans':test,
        'test_locked_before_generation':True,'model_checkpoints':{name:hashlib.sha256((DEST/'checkpoints'/name/'best.pt').read_bytes()).hexdigest() for name in {cfg['expert'] for cfg in test.values() if 'expert' in cfg}},'expansion_requires_offline_gate_and_beating_conditional':True})


def benchmark(session):
    import statistics
    selection=json.loads((DEST/'selection.json').read_text());plans={k:v for k,v in selection['test_plans'].items() if 'oracle' not in v}
    pipe=load_pipeline(ROOT);models={v['expert']:load_expert(v['expert']) for v in plans.values() if 'expert' in v};records=[]
    selected=manifest()['validation'][:2]
    for ri,row in enumerate(selected):
        # Warm up every method, then interleave trials and rotate method order.
        names=list(plans)
        for name in names:
            for _ in range(2):
                with context(pipe,plans[name],models,record=False):gen(pipe,row,plans[name].get('steps',20),'pil')
        values={k:[] for k in names};peaks={k:[] for k in names}
        for rep in range(5):
            order=names[rep:]+names[:rep]
            if (rep+ri)%2:order=order[::-1]
            for name in order:
                session.check();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                begin=time.perf_counter()
                with context(pipe,plans[name],models,record=False):gen(pipe,row,plans[name].get('steps',20),'pil')
                torch.cuda.synchronize();elapsed=time.perf_counter()-begin
                values[name].append(elapsed);peaks[name].append(torch.cuda.max_memory_allocated()/1024**3)
        for name in names:
            # Separate profiled pass. No synchronization wrappers in timed pipeline trials.
            denoiser=[0.]
            with context(pipe,plans[name],models) as runtime:
                forward=pipe.transformer.forward
                def measured(*args,**kwargs):
                    torch.cuda.synchronize();begin=time.perf_counter();out=forward(*args,**kwargs);torch.cuda.synchronize();denoiser[0]+=time.perf_counter()-begin;return out
                pipe.transformer.forward=measured
                try:profile_latent=gen(pipe,row,plans[name].get('steps',20))
                finally:pipe.transformer.forward=forward
            image_path=DEST/'images/timing'/row['id']/f'{name}.png'
            save_image(decode(pipe,profile_latent),image_path)
            dump(image_path.with_suffix('.json'),{'config':plans[name],'steps':getattr(runtime,'audit',[]),'profile_run_not_timed_pipeline':True})
            records.append({**identity(row),'variant':name,'pipeline_seconds':values[name],'median_seconds':statistics.median(values[name]),'peak_allocated_gib':max(peaks[name]),'denoiser_seconds_profiled':denoiser[0],'denoiser_ms_per_step_profiled':1000*denoiser[0]/plans[name].get('steps',20)})
        dump(DEST/'performance.json',{'records':records,'warmup':2,'repeats':5,'interleaved':True,'analysis_hooks':False,
            'functional_feature_tap_and_pooling_included':True,'cuda_synchronized':True,'gpu_reserved':False,'clocks_locked':False,
            'timed_scope':'functional context setup/removal + prompt encoding + denoising + VAE + PIL; model loading excluded for all methods',
            'expert_models_resident_for_all_baselines':True,'precision':'FP16','gpu_competition_guard_each_trial':True})
        print(f'Benchmark {ri+1}/2',flush=True)
    # Independent synchronized component timings; cannot simply add their medians.
    row=selected[0];d=trace(row);text,mask=encode(pipe,row);x=d['x_t'][4:5].cuda();t=d['timesteps'][4:5].cuda();expert=models[selection['test_plans']['selected_student']['expert']]
    captured={}
    def tap(module,args,out):captured['h']=out.transpose(1,2).reshape(1,1152,64,64)
    hdl=pipe.transformer.transformer_blocks[expert.layer].register_forward_hook(tap)
    c=native(pipe,x,text[1:],t,mask[1:])[:,:4];hdl.remove();h=captured['h'];pooled=F.adaptive_avg_pool2d(h,(expert.q,expert.q));args=(pooled,tensor_map(x).half(),tensor_map(c).half(),t,torch.tensor([4],device='cuda'))
    y=expert(*args);operations={'conditional_native':lambda:native(pipe,x,text[1:],t,mask[1:]),
        'feature_pooling':lambda:F.adaptive_avg_pool2d(h,(expert.q,expert.q)),
        'input_packing':lambda:(tensor_map(x).half(),tensor_map(c).half()),
        'expert':lambda:expert(*args),'guidance_recovery':lambda:latent_map(restore(y))}
    components=[]
    for name,fn in operations.items():
        for _ in range(3):fn()
        times=[]
        for _ in range(30):
            torch.cuda.synchronize();start=time.perf_counter();fn();torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
        components.append({'operation':name,'median_ms':statistics.median(times),'repeats_ms':times})
    dump(DEST/'component_costs.json',{'expert':selection['test_plans']['selected_student']['expert'],'parameters':sum(p.numel() for p in expert.parameters()),'records':components,'separate_microbenchmarks_not_additive':True})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['validation','test','diagnostic','select','benchmark','refined']);a=p.parse_args()
    with Session('e12_'+a.phase) as s,torch.inference_mode():
        if a.phase in ['validation','test','diagnostic']:run(s,a.phase)
        else:globals()[a.phase](s)
