"""Synchronized microbenchmarks; actual projection/index/recovery costs."""
from .model import *
from .e6_context_recovery import elapsed


def run(session):
    pipe=load_pipeline(ROOT);m=pipe.transformer;records=[]
    for row in [MECHANISM[0],MECHANISM[6]]:
        data=trace(row);text,mask=encode(pipe,row);k=9
        x=data['x_t'][k:k+1].cuda().repeat(2,1,1,1);t=data['timesteps'][k:k+1].cuda().expand(2)
        h,mod,emb,tx,am=prepare(m,x,text,t,mask);coords,idx=grid(32,device='cuda')
        for li,block in enumerate(m.transformer_blocks):
            if li==13:break
            h=blockcall(block,h,mod,tx,am)
        hu,hc=h[:1],h[1:];d=(hu-hc)[:,idx].float();q=hu[:,idx]
        restored=hc+recover(d,coords).half();nu,nc=norm_sa(block,hu,mod[:1]),norm_sa(block,hc,mod[1:])
        attn=block.attn1
        def scatter():
            out=hc.clone();out[:,idx]=q;return out
        ops={'gather_U_anchors':lambda:hu[:,idx],
            'scatter_U_into_C':scatter,'recover_D_1152':lambda:recover(d,coords),
            'raw_recovered_LN_AdaLN':lambda:norm_sa(block,restored,mod[:1]),
            'full_C_KV_projection':lambda:(attn.to_k(nc),attn.to_v(nc)),
            'anchor_U_QKV_projection':lambda:(attn.to_q(nu[:,idx]),attn.to_k(nu[:,idx]),attn.to_v(nu[:,idx])),
            'raw_hidden_recovery_plus_attention':lambda:sa_with_context(block,q,hc+recover(d,coords).half(),mod[:1]),
            'normalized_KV_recovery_plus_attention':lambda:kv_recovered_attention(block,hu,hc,mod[:1],coords,idx),
            'oracle_anchorQ_fullKV_attention':lambda:sa_with_context(block,q,hu,mod[:1]),
            'sparse_anchorQ_anchorKV_attention':lambda:sa_with_context(block,q,q,mod[:1])}
        for name,fn in ops.items():
            session.check();median,values=elapsed(fn,20)
            records.append({**identity(row,k),'layer':13,'operation':name,'median_ms':median,'repeats_ms':values,
                            'q_tokens':1024,'dense_kv_tokens':4096,'dtype':'FP16 (recovery FP32)'})
        dump(DEST/'component_costs.json',{'warmup':2,'repeats':20,'records':records,
            'scope':'microbenchmarks, not additive pipeline predictions; no assumed cached C-KV free projection'})
    del pipe;torch.cuda.empty_cache()


if __name__=='__main__':
    with Session('components') as session,torch.inference_mode():run(session)
