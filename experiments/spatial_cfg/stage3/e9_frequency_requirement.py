"""Offline Oracle bounds and actual-state closed-loop frequency interventions."""
from .common import *
from .frequency import lowpass,down,restore,coarse,band_metrics
import copy


def offline(session):
    records=[]
    for ri,row in enumerate(ROWS):
        session.check();d=trace(row)
        scheduler=None
        from diffusers import DPMSolverMultistepScheduler
        model=json.loads((ROOT/'manifests/model.json').read_text())['path']
        scheduler=DPMSolverMultistepScheduler.from_pretrained(model,subfolder='scheduler',local_files_only=True)
        scheduler.set_timesteps(20,device='cuda')
        for k in range(20):
            x=d['x_t'][k:k+1].cuda();g=tensor_map(d['guidance'][k:k+1].cuda());c=d['epsilon_c'][k:k+1].cuda().float()
            cfg=d['epsilon_cfg'][k:k+1].cuda()
            # Clone the full solver history before every counterfactual update.
            scheduler_ref=copy.deepcopy(scheduler)
            ref=scheduler_ref.step(cfg,scheduler.timesteps[k],x,return_dict=False)[0]
            for q in [64,32,16,8]:
                ideal=lowpass(g,q);y=down(g,q)
                for method in (['identity'] if q==64 else ['ideal','fourier','bilinear']):
                    gh=ideal if method in ['ideal','identity'] else restore(y,method=method)
                    effective=(c+3.5*latent_map(gh)).to(cfg.dtype)
                    ss=copy.deepcopy(scheduler)
                    update=ss.step(effective,scheduler.timesteps[k],x,return_dict=False)[0]
                    records.append({**identity(row,k),'phase':'early' if k<6 else 'middle' if k<14 else 'late',
                        'q':q,'recovery':method,**metrics(g,gh),**band_metrics(g,gh),
                        'absolute_rms':scalar((gh-g).square().mean().sqrt()),'retained_energy':scalar(ideal.square().sum()/g.square().sum().clamp_min(1e-12)),
                        'extra_discretization_relative_l2':ratio(gh-ideal,g),
                        'cfg_relative_error':ratio(effective.float()-cfg.float(),cfg),
                        'scheduler_update_relative_error':ratio(update.float()-ref.float(),ref.float()-x.float())})
            scheduler=scheduler_ref
        csvwrite(DEST/'e9_offline.csv',records)
        print(f'E9 offline {ri+1}/{len(ROWS)}',flush=True)


def plans():
    out={}
    for q in [32,16,8]:
        for window in ['early','middle','late','first14_full','first14_conly']:
            out[f'oracle{q}_{window}']={'q':q,'window':window,'recovery':'fourier'}
    out['oracle16early_32middle_conly']={'q':16,'middle_q':32,'window':'staged','recovery':'fourier'}
    out['oracle8early_32middle_conly']={'q':8,'middle_q':32,'window':'staged','recovery':'fourier'}
    for q in [32,16]:
        out[f'oracle{q}_bilinear_first14']={'q':q,'window':'first14_conly','recovery':'bilinear'}
        out[f'oracle{q}_ideal_first14']={'q':q,'window':'first14_conly','recovery':'ideal'}
    return out


class OracleCFG:
    def __init__(self,pipe,q,window,recovery='fourier',middle_q=None):
        self.pipe,self.q,self.window,self.recovery,self.middle_q=pipe,q,window,recovery,middle_q;self.index=0;self.audit=[]
    def __enter__(self):
        m=self.pipe.transformer;self.orig=m.forward;self.step=self.pipe.scheduler.step
        def forward(x,*args,**kw):
            raw=self.orig(x,*args,**kw)[0];self.u,self.c=raw[:1,:4],raw[1:,:4];return (raw,)
        def step(output,t,sample,*args,**kw):
            i=self.index;w=self.window;q=self.middle_q if w=='staged' and i>=6 else self.q
            active=(w=='early' and i<6) or (w=='middle' and 7<=i<13) or (w=='late' and i>=14) or (w.startswith('first14') and i<14) or (w=='staged' and i<14)
            if active:
                g=tensor_map(self.c.float()-self.u.float())
                gh=lowpass(g,q) if self.recovery=='ideal' else coarse(g,q,self.recovery)
                output=(self.c.float()+3.5*latent_map(gh)).to(output.dtype)
            if (w=='first14_conly' or w=='staged') and i>=14:output=self.c
            self.audit.append({'step':i,'full_CU_executed':True,'oracle_intervention':active,'q':q if active else None})
            result=self.step(output,t,sample,*args,**kw);self.index+=1;return result
        m.forward,self.pipe.scheduler.step=forward,step;return self
    def __exit__(self,*exc):self.pipe.transformer.forward,self.pipe.scheduler.step=self.orig,self.step


def closed(session):
    pipe=load_pipeline(ROOT)
    for ri,row in enumerate(PILOT):
        folder=DEST/'images/pilot'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'full20.png').exists():(folder/'full20.png').symlink_to(OLD/'samples'/row['id']/'baseline.png')
        for name,cfg in plans().items():
            path=folder/f'{name}.png'
            if path.exists():continue
            session.check()
            with OracleCFG(pipe,**cfg) as rt:latent=generate(pipe,row)
            assert torch.isfinite(latent).all()
            save_image(decode(pipe,latent),path)
            dump(path.with_suffix('.json'),{'oracle_only':True,'current_state_recomputed':True,'config':cfg,'steps':rt.audit})
        print(f'E9 closed {ri+1}/{len(PILOT)}',flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['offline','closed']);a=p.parse_args()
    with Session('e9_'+a.phase) as s,torch.inference_mode():globals()[a.phase](s)
