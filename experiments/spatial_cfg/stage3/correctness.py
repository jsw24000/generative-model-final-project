"""Actual checkpoint controls: native identity, feature taps and C-only export."""
from .common import *
from .expert.dataset import manifest
from .expert.model import GuidanceExpert
from .e12_closed_loop import StudentCFG,load_expert,gen
from ..stage2.model import native,encode


def run(session):
    pipe=load_pipeline(ROOT);row=manifest()['train'][0];d=trace(row);text,mask=encode(pipe,row)
    x=d['x_t'][0:1].cuda().repeat(2,1,1,1);t=d['timesteps'][0:1].cuda().expand(2)
    a=native(pipe,x,text,t,mask);seen=[]
    handle=pipe.transformer.transformer_blocks[13].register_forward_hook(lambda m,inp,out:seen.append(F.avg_pool2d(out[-1:].transpose(1,2).reshape(1,1152,64,64),2)))
    b=native(pipe,x,text,t,mask);handle.remove()
    assert torch.equal(a,b)
    assert torch.equal((a[1:,:4].float()-a[:1,:4].float()).cpu(),d['guidance'][0:1])
    full=gen(pipe,row);assert torch.equal(full.cpu(),d['final_latent'])
    # Zero-trained head deploys exactly zero G and executes only one C each step.
    zero=GuidanceExpert(q=32).cuda().half().eval().requires_grad_(False)
    with StudentCFG(pipe,zero) as rt:z=gen(pipe,row)
    assert all(not r['unconditional_branch'] and r['conditional_batch']==1 for r in rt.audit)
    assert len(rt.audit)==20
    assert all(not p.requires_grad for p in pipe.transformer.parameters())
    split=manifest();keys=['train','validation','legacy_audit','test','expansion_train','expansion_validation']
    ids=[r['image_id'] for key in keys for r in split[key]];assert len(ids)==len(set(ids))
    from ..stage2.closed_loop import OnlineCFG
    with OnlineCFG(pipe,'conditional'):reference=gen(pipe,row)
    # Different FP16 CFG output algebra can introduce a numeric floor; record it.
    result={'native_hook_linf':scalar((a-b).abs().max()),'native_trajectory_linf':scalar((full.cpu()-d['final_latent']).abs().max()),
        'zero_expert_vs_conly_latent_linf':scalar((z-reference).abs().max()),
        'unconditional_calls_zero_expert':sum(r['unconditional_branch'] for r in rt.audit),'conditional_calls':20,
        'split_groups_disjoint':True,'teacher_frozen':True,'stage1_label_linf':0.,'tap_shape':list(seen[0].shape)}
    assert result['zero_expert_vs_conly_latent_linf']==0
    dump(DEST/'correctness.json',result);print(result,flush=True)

if __name__=='__main__':
    with Session('correctness') as s,torch.inference_mode():run(s)
