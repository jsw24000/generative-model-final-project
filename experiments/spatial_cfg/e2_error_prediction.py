"""Prompt-held-out causal/oracle error ranking and historical validity analysis."""
import argparse
import json
import csv
from pathlib import Path
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .core.runtime import setup, stamp, write_json
from .core.spatial import patchify, grid, reconstruct, structure


def score(target, proxy, mask):
    y,p=np.asarray(target)[mask],np.asarray(proxy)[mask]
    if not np.isfinite(p).all() or p.std()<1e-12 or y.std()<1e-12:return None
    k=max(1,int(np.ceil(len(y)*.1)))
    truth=np.argpartition(y,-k)[-k:];choice=np.argpartition(p,-k)[-k:]
    labels=np.zeros(len(y));labels[truth]=1
    return {'pearson':float(pearsonr(y,p).statistic),'spearman':float(spearmanr(y,p).statistic),
            'top10_recall':float(len(np.intersect1d(truth,choice))/k),
            'average_precision':float(average_precision_score(labels,p)),
            'error_energy_coverage':float(np.square(y[choice]).sum()/(np.square(y).sum()+1e-12))}


def features(trace):
    c=trace['epsilon_c'].float();g=trace['guidance'].float();xt=trace['x_t'].float()
    gt=patchify(g);gh=patchify(reconstruct(g,32))
    err=(gt-gh).norm(dim=-1).numpy()
    cv,cg=structure(patchify(c))
    sigma=trace['sigmas'].float()[:,None,None,None]
    alpha=(1+sigma.square()).rsqrt()
    clean=(xt-sigma*alpha*c)/alpha
    xv,xg=structure(patchify(clean))
    _,indices=grid(32)
    coords,_=grid(32)
    from .core.spatial import recover
    near=recover(gt[:,indices],coords,nearest=True)
    disagreement=(gh-near).norm(dim=-1).numpy()
    fs={'conditional_variance':cv.numpy(),'conditional_gradient':cg.numpy(),
        'clean_variance':xv.numpy(),'clean_gradient':xg.numpy(),
        'sparse_interpolation_disagreement':disagreement}
    fs.update({k:v.float().numpy() for k,v in trace['features'].items()})
    fs['oracle_current_magnitude']=gt.norm(dim=-1).numpy()
    # Validation observations are causal under an explicit +205-anchor budget.
    rng=np.random.default_rng(trace['prompt']['seed']+731)
    unknown=np.setdiff1d(np.arange(4096),indices.numpy())
    validations=[];proxies=[]
    for i in range(20):
        chosen=rng.choice(unknown,205,replace=False)
        observed=np.zeros(4096);observed[chosen]=err[i,chosen]
        known=np.zeros(4096);known[chosen]=1
        proxy=gaussian_filter(observed.reshape(64,64),4)/np.maximum(gaussian_filter(known.reshape(64,64),4),1e-8)
        proxies.append(proxy.ravel());validations.append(chosen)
    fs['sparse_validation_error']=np.stack(proxies)
    return err,fs,validations,indices.numpy()


def write_csv(path,rows):
    path=Path(path)
    if not rows:return
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def run(name):
    root=setup();dest=root/'outputs/spatial_cfg'/name
    config=json.loads((dest/'config.json').read_text());rows=config['prompts']
    if (dest/'e2_complete.json').exists():
        print('E2 already complete; preserving existing results',flush=True)
        return
    records=[];train_x=[];train_y=[];cache=[]
    train_ids={r['base_id'] for r in rows if r['group']=='coco'}
    train_ids=set(sorted(train_ids)[:max(1,int(len(train_ids)*.7))])
    feature_names=None
    for ri,row in enumerate(rows):
        trace=torch.load(dest/'samples'/row['id']/'trajectory.pt',weights_only=True)
        target,fs,validations,anchors=features(trace)
        gmag=fs['oracle_current_magnitude']
        # Anchors and current validation observations are excluded for ALL proxies.
        masks=[]
        for i in range(20):
            mask=np.ones(4096,dtype=bool);mask[anchors]=False;mask[validations[i]]=False;masks.append(mask)
            base={'id':row['id'],'base_id':row['base_id'],'group':row['group'],'step':i,
                  'phase':['early','middle','late'][min(i//7,2)]}
            for signal,values in fs.items():
                result=score(target[i],values[i],mask)
                if result:records.append({**base,'signal':signal,'availability':'oracle' if signal.startswith('oracle') else 'causal',**result})
            for lag in [1,2,3,5]:
                if i<lag:continue
                for kind,values in [('error',target),('magnitude',gmag)]:
                    result=score(target[i],values[i-lag],mask)
                    if result:records.append({**base,'signal':f'history_{kind}_lag{lag}','availability':'causal_full_refresh',**result})
                if i>=lag+1:
                    historical=(trace['guidance'][i-lag].float()-trace['guidance'][i-lag-1].float()).unsqueeze(0)
                    result=score(target[i],patchify(historical).norm(dim=-1)[0].numpy(),mask)
                    if result:records.append({**base,'signal':f'history_temporal_lag{lag}','availability':'causal_full_refresh',**result})
            for interval in [2,3,5,10]:
                refresh=(i//interval)*interval
                if refresh==i:continue
                result=score(target[i],target[refresh],mask)
                if result:records.append({**base,'signal':f'periodic_error_k{interval}',
                                         'availability':'causal_full_refresh','age':i-refresh,**result})
        names=[n for n in fs if not n.startswith('oracle')]
        if feature_names is None:feature_names=names
        assert names==feature_names
        matrix=np.stack([np.log1p(np.maximum(fs[n],0)) for n in names],axis=-1).astype('float32')
        if row['base_id'] in train_ids:
            for i,mask in enumerate(masks):
                selected=np.flatnonzero(mask)[::6]
                train_x.append(matrix[i,selected]);train_y.append(np.log1p(target[i,selected]))
        else:cache.append((row,matrix,target,masks))
        if row['group'] in ['diagnostic','coco'] and (row['group']=='diagnostic' or ri<2):
            # Supplementary equal-budget oracle sampling study, always true-coordinate IDW.
            records.extend(adaptive_study(row,trace,target,fs,validations,anchors))
        print(f'E2 {ri+1}/{len(rows)} {row["id"]}',flush=True)
    # Lightweight optional probe; split by base prompt, never by neighboring tokens.
    if train_x and cache:
        x=np.concatenate(train_x);y=np.concatenate(train_y)
        scale=StandardScaler().fit(x);reg=Ridge(alpha=10).fit(scale.transform(x),y)
        for row,matrix,target,masks in cache:
            prediction=reg.predict(scale.transform(matrix.reshape(-1,len(feature_names)))).reshape(20,4096)
            for i in range(20):
                result=score(target[i],prediction[i],masks[i])
                if result:records.append({'id':row['id'],'base_id':row['base_id'],'group':row['group'],
                    'step':i,'phase':['early','middle','late'][min(i//7,2)],'signal':'ridge_heldout',
                    'availability':'causal_prompt_heldout',**result})
        write_json(dest/'e2_predictor.json',{'features':feature_names,'train_base_ids':sorted(train_ids),
            'test_base_ids':sorted({r[0]['base_id'] for r in cache}),'alpha':10,
            'training_tokens':len(y),'target':'log1p absolute token reconstruction error',
            'coef':reg.coef_.tolist(),'intercept':float(reg.intercept_),
            'feature_mean':scale.mean_.tolist(),'feature_scale':scale.scale_.tolist()})
    write_csv(dest/'e2_scores.csv',[r for r in records if 'signal'in r])
    write_csv(dest/'e2_adaptive.csv',[r for r in records if 'policy'in r])
    stamp(dest,'e2_complete',{'status':'complete','samples':len(rows),'ranking_domain':'Non-anchor, non-validation positions',
        'ranking_k':'Top 10% of ranking domain','validation_budget':205,'base_anchor_count':1024,
        'refresh_costs':{str(k):{'asymmetric_token_units_ratio':(1+.25+.75/k)/2,
                              'matched_token_units_ratio':(1+.5+.5/k)/2} for k in [2,3,5,10]},
        'refresh_note':'Theoretical token units, not measured FLOPs or speedup; refresh steps excluded from prediction scores.'})


def adaptive_study(row,trace,target,fs,validations,anchors):
    gt=patchify(trace['guidance'].float()).numpy();out=[]
    points=np.stack(np.unravel_index(np.arange(4096),(64,64)),axis=1)
    rng=np.random.default_rng(row['seed']+98)
    for i in [0,6,13,19]:
        v=validations[i];remaining=np.setdiff1d(np.arange(4096),np.r_[anchors,v])
        pred=fs['sparse_validation_error'][i]
        adaptive=remaining[np.argsort(pred[remaining])[-205:]]
        oracle=remaining[np.argsort(target[i,remaining])[-205:]]
        base=np.r_[anchors,v]
        # 38x38 endpoint grid, prune exactly 10 points to match the 1434 budget.
        _,uniform=grid(38);uniform=uniform.numpy();uniform=np.delete(uniform,rng.choice(len(uniform),10,replace=False))
        sets={'uniform_exact_budget':uniform,'random_supplement':np.r_[base,rng.choice(remaining,205,replace=False)],
              'validation_adaptive':np.r_[base,adaptive],'oracle_supplement':np.r_[base,oracle]}
        for policy,idx in sets.items():
            assert len(idx)==1434 and len(np.unique(idx))==1434
            distances,nearest=cKDTree(points[idx]).query(points,k=8)
            weights=1/np.maximum(distances,1e-6)**2;weights/=weights.sum(axis=1,keepdims=True)
            restored=(gt[i,idx[nearest]]*weights[...,None]).sum(1)
            restored[idx]=gt[i,idx]
            err=np.linalg.norm(gt[i]-restored)/max(np.linalg.norm(gt[i]),1e-8)
            out.append({'id':row['id'],'group':row['group'],'step':i,'policy':policy,
                        'budget':1434,'relative_l2':float(err),'recovery':'true-coordinate IDW k=8 power=2',
                        'teacher_simulated':True})
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run(a.run)
