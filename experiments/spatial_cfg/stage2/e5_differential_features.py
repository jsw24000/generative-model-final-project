"""Streaming 28-layer dense/sparse difference and local intervention study."""
from .model import *
from ..core.runtime import save_pt


def bias_stats(h,hs,idx,prefix=''):
    u,c=h[:1].float(),h[1:].float();su,sc=hs[:1].float(),hs[1:].float()
    d=(u-c)[:,idx];bc=sc-c[:,idx];bu=su-u[:,idx];matched=su-sc
    values={'bias_cosine':cosine(bc,bu),'bc_norm':scalar(bc.norm()),'bu_norm':scalar(bu.norm()),
        'difference_bias_norm':scalar((bu-bc).norm()),'cancellation_vs_u':ratio(bu-bc,bu),
        'matched_relative_l2':ratio(bu-bc,d),'asym_relative_l2':ratio(bu,d),
        'matched_cosine':cosine(matched,d),'d_anchor_norm':scalar(d.norm()),
        'decomposition_linf':scalar((matched-d-(bu-bc)).abs().max()),
        'c_hidden_relative_l2':ratio(bc,c[:,idx]),'u_hidden_relative_l2':ratio(bu,u[:,idx])}
    return {prefix+k:v for k,v in values.items()}


def local_context(block,h,hs,mod,idx,coords,row,k,li,hout):
    """Only true U anchor Q; perturb K/V source to isolate context error."""
    hu,hc=h[:1],h[1:];su,sc=hs[:1],hs[1:]
    query=hu[:,idx];mu=mod[:1]
    truth=sa_with_context(block,query,hu,mu)
    mixed=hc.clone();mixed[:,idx]=query
    contexts={'sparse':query,'cshare':mixed,
        'asym':hc+recover((su.float()-hc[:,idx].float()),coords).half(),
        'matched':hc+recover((su.float()-sc.float()),coords).half(),
        'oracle_difference':hc+recover((hu.float()-hc.float())[:,idx],coords).half(),
        'oracle_full':hu}
    records=[]
    for name,context in contexts.items():
        estimated=sa_with_context(block,query,context,mu)
        record={**identity(row,k),'layer':li,'method':name,'space':'raw_hidden_then_LN',
            'q_tokens':1024,'kv_tokens':context.shape[1],**metrics(truth,estimated)}
        # Oracle full query-subset vs full native attention correctness control.
        if name=='oracle_full':
            full_sa=block.attn1(norm_sa(block,hu,mu))[:,idx]
            record['full_query_control_linf']=scalar((estimated-full_sa).abs().max())
        records.append(record)
    kv=kv_recovered_attention(block,hu,hc,mu,coords,idx)
    records.append({**identity(row,k),'layer':li,'method':'oracle_difference_KV',
        'space':'projected_normalized_KV','q_tokens':1024,'kv_tokens':4096,**metrics(truth,kv),
        'vs_hidden_recovery_relative_l2':ratio(kv-sa_with_context(block,query,contexts['oracle_difference'],mu),truth)})
    return records


def downstream(m,h,hs,idx,coords,mod,emb,tx,mask,li):
    """Mechanism oracle: approximate U then dense remaining blocks."""
    u,c=h[:1].float(),h[1:].float();su,sc=hs[:1].float(),hs[1:].float()
    for name,diff in [('oracle',(u-c)[:,idx]),('matched',su-sc),('asym',su-c[:,idx])]:
        approx=(c+recover(diff,coords)).half()
        pair=torch.cat([approx,h[1:]])
        for block in m.transformer_blocks[li+1:]:pair=blockcall(block,pair,mod,tx,mask)
        output=finish(m,pair,emb)[:,:,:16].float()
        yield name,ratio(approx-u,u),output[1:]-output[:1]


def run(session):
    pipe=load_pipeline(ROOT);m=pipe.transformer
    generator=torch.Generator('cuda').manual_seed(20261212)
    projection=torch.randn(1152,16,device='cuda',generator=generator,dtype=torch.float32)/(1152**.5)
    save_pt(DEST/'feature_projection.pt',projection.cpu())
    for ri,row in enumerate(MECHANISM):
        folder=DEST/'mechanism'/row['id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():continue
        text,mask=encode(pipe,row);data=trace(row);records=[];ctxrecords=[];subrecords=[];downrecords=[]
        compact={li:[] for li in LAYERS};anchors=[]
        for k in range(20):
            session.check();x=data['x_t'][k:k+1].cuda().repeat(2,1,1,1);tt=data['timesteps'][k:k+1].cuda().expand(2)
            h,mod,emb,tx,am=prepare(m,x,text,tt,mask)
            coords,idx=grid(32,device='cuda');hs=h[:,idx];previous_d=(h[:1].float()-h[1:].float())
            interventions=[]
            for li,block in enumerate(m.transformer_blocks):
                hin,hsin=h,hs
                # At selected layers/steps reduce submodule features immediately.
                handles=[]
                if li in LAYERS and k in STEPS:
                    for name in ['attn1','attn2','ff']:
                        def hook(module,args,output,name=name):
                            inp=args[0].float();out=output.float()
                            subrecords.append({**identity(row,k),'layer':li,'module':name,
                                'input_d_over_c':ratio(inp[:1]-inp[1:],inp[1:]),
                                'output_d_over_c':ratio(out[:1]-out[1:],out[1:]),
                                'input_cu_cosine':cosine(inp[:1],inp[1:]),
                                'output_cu_cosine':cosine(out[:1],out[1:]),
                                'input_difference_rms':scalar((inp[:1]-inp[1:]).square().mean().sqrt()),
                                'output_difference_rms':scalar((out[:1]-out[1:]).square().mean().sqrt())})
                        handles.append(getattr(block,name).register_forward_hook(hook))
                try:h=blockcall(block,hin,mod,tx,am)
                finally:
                    for handle in handles:handle.remove()
                hs=blockcall(block,hsin,mod,tx,am)
                local=blockcall(block,hin[:,idx],mod,tx,am)
                d=h[:1].float()-h[1:].float();delta=d-previous_d
                rec={**identity(row,k),'layer':li,'d_over_c':ratio(d,h[1:]),'cu_cosine':cosine(h[:1],h[1:]),
                    'd_norm':scalar(d.norm()),'d_rms':scalar(d.square().mean().sqrt()),
                    'd_near_zero':scalar(d.norm())<1e-8,'delta_norm':scalar(delta.norm()),
                    'delta_near_zero':scalar(delta.norm())<1e-8,**bias_stats(h,hs,idx),**bias_stats(h,local,idx,'local_')}
                for name,field in [('c',h[1:].float()),('u',h[:1].float()),('d',d),('delta',delta)]:
                    restored=recover(field[:,idx],coords)
                    rec[name+'_reconstruction_error']=ratio(restored-field,field)
                    rec[name+'_reconstruction_rms']=scalar((restored-field).square().mean().sqrt())
                rec.update({'d_'+key+'_fraction':value for key,value in spectrum(d).items()})
                records.append(rec);previous_d=d
                if li in LAYERS:
                    compact[li].append((h[1:].float()@projection).squeeze(0).half().cpu())
                if li in LAYERS and k in STEPS:
                    ctxrecords.extend(local_context(block,hin,hsin,mod,idx,coords,row,k,li,h))
                    # Only 2 prompts / 3 steps / 3 layers for costly suffix tests.
                    if ri in [0,6] and li in [6,13,20]:
                        for name,herr,ghat in downstream(m,h,hs,idx,coords,mod,emb,tx,am,li):
                            interventions.append((li,name,herr,ghat))
            out=finish(m,hs,emb)[:,:,:16].float();anchors.append(out.cpu().half())
            dense=finish(m,h,emb)[:,:,:16].float();g=dense[1:]-dense[:1]
            for li,name,herr,ghat in interventions:
                downrecords.append({**identity(row,k),'layer':li,'method':name,'hidden_relative_l2':herr,
                    **metrics(g,ghat),'cfg_relative_error':3.5*ratio(ghat-g,dense[:1]+4.5*g)})
            csvwrite(folder/'layers.csv',records);csvwrite(folder/'contexts.csv',ctxrecords)
            csvwrite(folder/'submodules.csv',subrecords);csvwrite(folder/'downstream.csv',downrecords)
            print(f'E5 {ri+1}/{len(MECHANISM)} {row["id"]} step {k+1}/20',flush=True)
        save_pt(folder/'compact_features.pt',{str(li):torch.stack(v) for li,v in compact.items()})
        save_pt(folder/'sparse_predictions.pt',torch.stack(anchors))
        dump(folder/'complete.json',{'steps':20,'layers':28,'high_dimensional_activations_saved':False})
    del pipe;torch.cuda.empty_cache()


if __name__=='__main__':
    with Session('e5_mechanism') as session,torch.inference_mode():run(session)
