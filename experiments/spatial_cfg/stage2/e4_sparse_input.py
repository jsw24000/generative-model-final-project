"""Patch extraction, original/compact positions, and low-resolution controls."""
from .model import *


def run(session):
    from diffusers.models.embeddings import get_2d_sincos_pos_embed
    pipe=load_pipeline(ROOT);m=pipe.transformer;results=[]
    pe=m.pos_embed
    for row in MECHANISM[:2]+MECHANISM[6:7]:
        data=trace(row);text,mask=encode(pipe,row)
        for k in STEPS:
            session.check();x=data['x_t'][k:k+1].cuda().repeat(2,1,1,1);tt=data['timesteps'][k:k+1].cuda().expand(2)
            h,mod,emb,tx,am=prepare(m,x,text,tt,mask)
            native_out=patchify(native(pipe,x,text,tt,mask)[:,:4].float())
            for side in [32,16]:
                coords,idx=grid(side,device='cuda')
                pos0=pe.pos_embed[:,idx]
                pos2=get_2d_sincos_pos_embed(h.shape[-1],(side,side),base_size=pe.base_size,
                      interpolation_scale=pe.interpolation_scale,device='cuda',output_type='pt')[None]
                # Extract complete non-overlapping 2x2 patches before projection.
                patches=patchify(x)[:,idx].reshape(2,side*side,4,2,2).reshape(-1,4,2,2)
                projection=pe.proj(patches).reshape(2,side*side,-1)
                # A separate FP32 algebra check isolates kernel rounding from
                # patch identity. Packed FP16 conv can choose a different kernel.
                reference32=F.conv2d(x.float(),pe.proj.weight.float(),pe.proj.bias.float(),stride=2).flatten(2).transpose(1,2)[:,idx]
                extracted32=F.conv2d(patches.float(),pe.proj.weight.float(),pe.proj.bias.float(),stride=2).reshape(2,side*side,-1)
                p1=(projection+pos0).to(h.dtype)
                p2=(projection+pos2).to(h.dtype)
                down=F.avg_pool2d(x,2 if side==32 else 4)
                factor=64//side
                # Residual-rescaling diagnostic. A reverse-trajectory residual
                # need not be iid; a separate controlled iid arm below checks
                # the actual noise-variance correction under known Gaussian noise.
                sigma=data['sigmas'][k].cuda();alpha=(1+sigma.square()).rsqrt();std=sigma*alpha
                clean=data['final_latent'].cuda().expand(2,-1,-1,-1)
                known=(x-alpha*clean)/std.clamp_min(1e-6)
                corrected=alpha*F.avg_pool2d(clean,factor)+std*factor*F.avg_pool2d(known,factor)
                variants={'P0_gather':h[:,idx],'P1_patch_first':p1,'P2_compact_pos':p2,
                          'P3_raw_area':pe(down),'P3_oracle_residual_rescaled':pe(corrected.half())}
                p0out=None
                for name,hidden in variants.items():
                    torch.cuda.synchronize();start=time.perf_counter()
                    for block in m.transformer_blocks:hidden=blockcall(block,hidden,mod,tx,am)
                    prediction=finish(m,hidden,emb)[:,:,:16].float()
                    torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
                    if name=='P0_gather':p0out=prediction
                    if name.startswith('P3'):
                        # True low-res prediction is compared only after latent
                        # upsampling; it is NOT a target at the original anchors.
                        low=unpatchify(prediction,side,side)
                        estimate=patchify(F.interpolate(low,size=(128,128),mode='bilinear',align_corners=False))
                    else:estimate=recover(prediction,coords)
                    u,c=native_out[:1],native_out[1:];uh,ch=estimate[:1],estimate[1:]
                    g,gh=c-u,ch-uh
                    results.append({**identity(row,k),'method':name,'side':side,
                        'comparison':'unified_128_latent' if name.startswith('P3') else 'original_anchor_recovered',
                        'oracle':'oracle' in name,'base_size':pe.base_size,'interpolation_scale':pe.interpolation_scale,
                        'position_relative_difference':ratio(pos2-pos0,pos0),'position_linf':scalar((pos2-pos0).abs().max()),
                        'patch_embedding_linf':scalar((p1-h[:,idx]).abs().max()),
                        'fp32_projection_linf':scalar((reference32-extracted32).abs().max()),
                        'fp32_projection_relative_l2':ratio(reference32-extracted32,reference32),
                        'prediction_vs_p0_linf':scalar((prediction-p0out).abs().max()),
                        **metrics(p0out,prediction,'vs_p0_'),
                        'blocks_and_output_ms_diagnostic':elapsed,
                        **metrics(g,gh),**metrics(c,ch,'c_'),**metrics(u,uh,'u_'),
                        'cfg_relative_error':3.5*ratio(gh-g,u+4.5*g)})
                rng=torch.Generator('cuda').manual_seed(row['seed']+k)
                noise=torch.randn(clean[:1].shape,device='cuda',generator=rng).expand(2,-1,-1,-1)
                controlled=(alpha*clean+std*noise).half()
                corrected_noise=factor*F.avg_pool2d(noise,factor)
                controlled_low=(alpha*F.avg_pool2d(clean,factor)+std*corrected_noise).half()
                reference=patchify(native(pipe,controlled,text,tt,mask)[:,:4].float())
                hidden=pe(controlled_low)
                for block in m.transformer_blocks:hidden=blockcall(block,hidden,mod,tx,am)
                prediction=finish(m,hidden,emb)[:,:,:16].float()
                estimate=patchify(F.interpolate(unpatchify(prediction,side,side),size=(128,128),mode='bilinear',align_corners=False))
                g=reference[1:]-reference[:1];gh=estimate[1:]-estimate[:1]
                results.append({**identity(row,k),'method':'P3_oracle_iid_noise_corrected','side':side,
                    'comparison':'controlled_iid_full_vs_low_upsampled','oracle':True,
                    'full_noise_variance':scalar(noise[:1].var()),'raw_area_noise_variance':scalar(F.avg_pool2d(noise[:1],factor).var()),
                    'corrected_noise_variance':scalar(corrected_noise[:1].var()),**metrics(g,gh),
                    **metrics(reference[1:],estimate[1:],'c_'),**metrics(reference[:1],estimate[:1],'u_'),
                    'cfg_relative_error':3.5*ratio(gh-g,reference[:1]+4.5*g)})
        csvwrite(DEST/'e4_input.csv',results)
        print('E4',row['id'],flush=True)
    del pipe;torch.cuda.empty_cache()


if __name__=='__main__':
    with Session('e4_input') as session,torch.inference_mode():run(session)
