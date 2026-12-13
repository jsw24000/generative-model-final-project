"""Small training-free test; stop after B2 unless low-frequency bias is small."""
from .common import *
from .frequency import down,restore,lowpass,band_metrics
from ..stage2.model import encode,native,prepare,blockcall,finish
from ..core.forward import SparseForward


def run(session):
    from diffusers.models.embeddings import get_2d_sincos_pos_embed
    pipe=load_pipeline(ROOT);m=pipe.transformer;records=[]
    # E4 saved scalar errors only: no recoverable predictions for new LF metrics.
    dump(DEST/'e11_provenance.json',{'existing_e4':str(PREVIOUS/'e4_input.csv'),
        'reason_for_rerun':'E4 stores scalar full-band errors, not C/U tensors; LF errors cannot be inferred',
        'layers_aggregated':'patch projection before block0','B3_gate':'B2 LF relative error < 0.5 and cosine > 0.8 at either density'})
    for ri,row in enumerate(PILOT[:6]+PILOT[6:8]):
        data=trace(row);text,mask=encode(pipe,row)
        for k in [0,4,9,13]:
            session.check();x=data['x_t'][k:k+1].cuda().repeat(2,1,1,1);t=data['timesteps'][k:k+1].cuda().expand(2)
            raw=native(pipe,x,text,t,mask);ut,ct=tensor_map(raw[:1,:4]),tensor_map(raw[1:,:4]);gt=ct.float()-ut.float()
            h,mod,emb,tx,am=prepare(m,x,text,t,mask)
            proj=m.pos_embed.proj(x).flatten(2).transpose(1,2)
            for q in [32,16]:
                factor=64//q
                def pool(v):return F.avg_pool2d(v.transpose(1,2).reshape(2,1152,64,64),factor).flatten(2).transpose(1,2)
                pos=get_2d_sincos_pos_embed(1152,(q,q),base_size=m.pos_embed.base_size,interpolation_scale=m.pos_embed.interpolation_scale,device='cuda',output_type='pt')[None]
                variants={'B1_low_latent':m.pos_embed(F.avg_pool2d(x,factor)),
                    'B2_aggregate_original_pos':pool(h),
                    'B2_aggregate_compact_pos':(pool(proj)+pos).half()}
                pred,coords,idx=SparseForward(m).tokens(x,text,t,mask,q)
                base=recover(pred[:,:,:16].float(),coords)
                predictions={'B0_pruning':base.transpose(1,2).reshape(2,16,64,64)}
                for name,hidden in variants.items():
                    for block in m.transformer_blocks:hidden=blockcall(block,hidden,mod,tx,am)
                    p=finish(m,hidden,emb)[:,:,:16].float().transpose(1,2).reshape(2,16,q,q)
                    # All B1/B2 use exactly the deployed E9 Fourier recovery protocol.
                    predictions[name]=restore(p,method='fourier')
                for name,p in predictions.items():
                    uh,ch=p[:1],p[1:];gh=ch-uh
                    ref=lowpass(gt,q);hat=lowpass(gh,q);ec,eu=ch-ct,uh-ut
                    records.append({**identity(row,k),'q':q,'method':name,**metrics(gt,gh),
                        **metrics(ref,hat,'lf_'),**metrics(gt-ref,gh-hat,'hf_'),
                        'lf_amplitude_ratio':ratio(hat,ref),'branch_bias_cosine':cosine(ec,eu),
                        'effective_cfg_relative_error':3.5*ratio(gh-gt,ct+3.5*gt),**band_metrics(gt,gh)})
        csvwrite(DEST/'e11.csv',records);print(f'E11 {ri+1}/8',flush=True)

if __name__=='__main__':
    with Session('e11') as s,torch.inference_mode():run(s)
