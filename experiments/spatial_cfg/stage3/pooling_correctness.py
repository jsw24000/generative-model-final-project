"""Measure FP16 floors from pooled feature storage versus deployment pooling."""
from .common import *
from .expert.dataset import manifest
from .e12_closed_loop import load_expert


def run(session):
    models={32:load_expert('s1_lf32'),16:load_expert('s2_lf16')};records=[]
    for row in manifest()['train'][:2]:
        data=torch.load(DEST/'teacher'/f'{row["id"]}.pt',weights_only=True,mmap=True)
        for k in [0,4,9,13]:
            h64=data['h13_64'][k:k+1].cuda();stored=data['h13_32'][k:k+1].cuda()
            assert torch.equal(F.avg_pool2d(h64,2),stored),'Saved tap/pooling changed'
            for q,model in models.items():
                training=F.adaptive_avg_pool2d(stored,(q,q));deployment=F.adaptive_avg_pool2d(h64,(q,q))
                args=[data['x'][k:k+1].cuda(),data['c'][k:k+1].cuda(),data['t'][k:k+1].cuda(),data['step'][k:k+1].cuda()]
                pred_training=model(training,*args);pred_deployment=model(deployment,*args)
                feature_error=ratio(deployment-training,training);prediction_error=ratio(pred_deployment-pred_training,pred_training)
                records.append({**identity(row,k),'q':q,'feature_relative_l2':feature_error,
                    'prediction_relative_l2':prediction_error,'feature_linf':scalar((deployment-training).abs().max())})
                assert feature_error<1e-3 and prediction_error<.02,'Pooling floor is material; investigate before interpreting results'
    csvwrite(DEST/'pooling_numerical_controls.csv',records)
    dump(DEST/'pooling_numerical_controls.json',{'status':'passed','saved_q32_exact_area_identity':True,
        'maximum_feature_relative_l2':max(r['feature_relative_l2'] for r in records),
        'maximum_prediction_relative_l2':max(r['prediction_relative_l2'] for r in records),
        'protocol':'same mathematical area pooling; FP16 kernel/reduction order and staged q16 pooling may round differently',
        'not_a_bitwise_feature_equivalence_claim':True})

if __name__=='__main__':
    with Session('pooling_correctness') as s,torch.inference_mode():run(s)
