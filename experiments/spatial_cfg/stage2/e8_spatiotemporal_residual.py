"""Teacher-only spatial/temporal tests, explicitly separated from real acceleration."""
import copy
from .common import *


def run(session):
    from diffusers import DPMSolverMultistepScheduler
    model=ROOT/'models/PixArt-Sigma-XL-2-1024-MS'
    train_ids=sorted(r['id'] for r in ROWS if r['group']=='coco')[:35]
    calibration={}
    # Only prompt-disjoint training trajectories determine step-wise scale.
    for row in ROWS:
        if row['id'] not in train_ids: continue
        g=trace(row)['guidance'].cuda()
        for lag in [1,2,3,5]:
            for k in range(lag,20):
                a=scalar((g[k]*g[k-lag]).sum()/g[k-lag].square().sum().clamp_min(1e-12))
                calibration.setdefault((lag,k),[]).append(a)
    calibration={key:sum(values)/len(values) for key,values in calibration.items()}
    dump(DEST/'e8_calibration.json',{'train_ids':train_ids,'test_coco_ids':sorted(r['id'] for r in ROWS if r['group']=='coco' and r['id'] not in train_ids),
        'step_scales':{f'{lag}_{k}':v for (lag,k),v in calibration.items()}})
    with torch.inference_mode():
        for ri,row in enumerate(ROWS):
            out=DEST/'offline'/row['id'];out.mkdir(parents=True,exist_ok=True)
            if (out/'temporal.csv').exists():continue
            session.check();data=trace(row)
            gs=patchify(data['guidance'].cuda());eps=data['epsilon_cfg'].float().cuda()
            coords,idx=grid(32,device='cuda');records=[];structures=[];updates=[]
            scheduler=DPMSolverMultistepScheduler.from_pretrained(model,subfolder='scheduler',local_files_only=True)
            scheduler.set_timesteps(20,device='cuda')
            for k in range(20):
                g=gs[k:k+1];base=recover(g[:,idx],coords)
                candidates={'current_bilinear':base}
                low,high=bands(g)
                structures.append({**identity(row,k),'kind':'current_g','lag':0,'norm':scalar(g.norm()),**spectrum(g),
                    'locality_neighbor_rms':scalar((g.reshape(1,64,64,16)[:,1:]-g.reshape(1,64,64,16)[:,:-1]).square().mean().sqrt())})
                if k>=1:
                    history=gs[k-1:k];candidates['stale_g']=history
                    if k>=2:candidates['extrapolate_g']=2*history-gs[k-2:k-1]
                for lag in [1,2,3,5]:
                    if k<lag:continue
                    history=gs[k-lag:k-lag+1]
                    a_oracle=scalar((g*history).sum()/history.square().sum().clamp_min(1e-12))
                    a_anchor=scalar((g[:,idx]*history[:,idx]).sum()/history[:,idx].square().sum().clamp_min(1e-12))
                    for scale,a in [('none',1.),('calibrated',calibration[lag,k]),('anchor_fit',a_anchor),('oracle_fit',a_oracle)]:
                        res=g-a*history;estimate=a*history+recover(res[:,idx],coords)
                        rec={**identity(row,k),'lag':lag,'side':32,'scale':scale,'coefficient':a,'split':'train' if row['id'] in train_ids else 'test',
                            'availability':'oracle_current_full_g' if scale=='oracle_fit' else 'teacher_current_anchors',
                            **metrics(g,estimate),'cfg_relative_error':3.5*ratio(estimate-g,eps[k:k+1]),
                            'residual_norm_over_g':ratio(res,g),'residual_norm':scalar(res.norm()),
                            'high_frequency_history_cosine':cosine(high,bands(history)[1])}
                        records.append(rec)
                        if lag==1:candidates['residual_'+scale]=estimate
                        if scale in ['none','anchor_fit']:
                            structures.append({**identity(row,k),'kind':'residual_'+scale,'lag':lag,'norm':scalar(res.norm()),**spectrum(res)})
                            for side in [16,48]:
                                cr,ix=grid(side,device='cuda');estimate_side=a*history+recover(res[:,ix],cr)
                                records.append({**rec,**metrics(g,estimate_side),'side':side,
                                    'cfg_relative_error':3.5*ratio(estimate_side-g,eps[k:k+1])})
                    candidates[f'stale_scaled_lag{lag}']=a_anchor*history
                records.append({**identity(row,k),'lag':0,'scale':'current_bilinear','side':32,**metrics(g,base),
                                'cfg_relative_error':3.5*ratio(base-g,eps[k:k+1])})
                # Replay native multistep history. EVERY counterfactual starts from
                # a deepcopy made before the full step mutates its history/index.
                xt=data['x_t'][k:k+1].cuda();tt=data['timesteps'][k].cuda()
                original=eps[k:k+1].half()
                state=copy.deepcopy(scheduler)
                full_next=copy.deepcopy(state).step(original,tt,xt,return_dict=False)[0].float()
                c=data['epsilon_c'][k:k+1].float().cuda()
                candidates.update({'low_only':low,'high_only':high,'low_plus_half_high':low+.5*high,
                                   'high_plus_half_low':high+.5*low,'algebra_full':g})
                for method,estimate in candidates.items():
                    approximate=(c+3.5*unpatchify(estimate)).half()
                    other=copy.deepcopy(state).step(approximate,tt,xt,return_dict=False)[0].float()
                    updates.append({**identity(row,k),'method':method,**metrics(g,estimate),
                        'eps_relative_error':ratio(approximate-original,original),
                        'update_relative_error':ratio(other-full_next,full_next),
                        'error_over_full_update':ratio(other-full_next,full_next-xt.float()),
                        'full_update_norm':scalar((full_next-xt.float()).norm()),
                        'next_error_norm':scalar((other-full_next).norm())})
                scheduler.step(original,tt,xt,return_dict=False)
            csvwrite(out/'temporal.csv',records);csvwrite(out/'structure.csv',structures);csvwrite(out/'scheduler.csv',updates)
            print(f'E8 offline {ri+1}/{len(ROWS)} {row["id"]}',flush=True)


if __name__=='__main__':
    with Session('e8_offline') as session:run(session)
