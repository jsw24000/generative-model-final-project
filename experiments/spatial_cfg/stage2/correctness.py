"""Numerical controls on the actual checkpoint, independent of mechanism logging."""
from .model import *


def run(session):
    pipe=load_pipeline(ROOT);m=pipe.transformer;records=[]
    for row in [MECHANISM[0],MECHANISM[6],MECHANISM[11]]:
        text,mask=encode(pipe,row);data=trace(row)
        for k in STEPS:
            session.check();x=data['x_t'][k:k+1].cuda().repeat(2,1,1,1);tt=data['timesteps'][k:k+1].cuda().expand(2)
            h,mod,emb,tx,am=prepare(m,x,text,tt,mask);co,idx=grid(32,device='cuda')
            for li,b in enumerate(m.transformer_blocks):
                if li in LAYERS:
                    nu=norm_sa(b,h[:1],mod[:1])
                    q=b.attn1(nu[:,idx],encoder_hidden_states=nu)
                    ref=b.attn1(nu)[:,idx]
                    records.append({**identity(row,k),'layer':li,'kind':'oracle_full_KV',
                        'max_abs':scalar((q-ref).abs().max()),**metrics(ref,q),
                        'reference_rms':scalar(ref.float().square().mean().sqrt())})
                    # Verify commuting linear K/V interpolation in NORMALIZED
                    # space, rather than assuming raw-hidden LN commutes.
                    nc=norm_sa(b,h[1:],mod[1:])
                    norm_recovered=nc+recover((nu-nc)[:,idx].float(),co).half()
                    refkv=b.attn1(nu[:,idx],encoder_hidden_states=norm_recovered)
                    kv=kv_recovered_attention(b,h[:1],h[1:],mod[:1],co,idx)
                    records.append({**identity(row,k),'layer':li,'kind':'normalized_KV_equivalence',
                        'max_abs':scalar((kv-refkv).abs().max()),**metrics(refkv,kv),
                        'reference_rms':scalar(refkv.float().square().mean().sqrt())})
                h=blockcall(b,h,mod,tx,am)
    csvwrite(DEST/'numerical_controls.csv',records)
    checks={kind:max(r['relative_l2'] for r in records if r['kind']==kind) for kind in ['oracle_full_KV','normalized_KV_equivalence']}
    # Different Q shapes / projection order use different FP16 kernels; compare
    # relative error and absolute error, never demand exact bit equality.
    assert checks['oracle_full_KV']<.005,checks
    assert checks['normalized_KV_equivalence']<.01,checks
    dump(DEST/'numerical_controls.json',{'passed':True,'max_relative_l2':checks,
        'tolerance_full_KV':.005,'tolerance_KV_projection_order':.01,
        'reason':'FP16 SDPA/query shape and projection order rounding; inspect per-layer RMS/absolute max'})


if __name__=='__main__':
    with Session('correctness') as session,torch.inference_mode():run(session)
