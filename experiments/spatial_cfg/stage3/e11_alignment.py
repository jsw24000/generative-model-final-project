"""Small cell-center alignment control for the selected B2 aggregation arm."""
from .common import *
from .frequency import restore,lowpass
from ..stage2.model import encode,native,prepare,blockcall,finish


def translate(field,delta):
    """Periodic f(i+delta,j+delta), only on spatial dimensions."""
    n=field.shape[-1];f=torch.fft.fftfreq(n,device=field.device)
    phase=torch.exp((2j*torch.pi*delta)*(f[:,None]+f[None,:]))
    return torch.fft.ifft2(torch.fft.fft2(field.float())*phase).real


def run(session):
    pipe=load_pipeline(ROOT);m=pipe.transformer;records=[]
    for row in PILOT[:2]+PILOT[6:7]:
        d=trace(row);text,mask=encode(pipe,row)
        for k in [0,4,9]:
            session.check();x=d['x_t'][k:k+1].cuda().repeat(2,1,1,1);t=d['timesteps'][k:k+1].cuda().expand(2)
            raw=native(pipe,x,text,t,mask);g=tensor_map(raw[1:,:4].float()-raw[:1,:4].float())
            h,mod,emb,tx,am=prepare(m,x,text,t,mask)
            for q in [32,16]:
                factor=64//q;hidden=F.avg_pool2d(h.transpose(1,2).reshape(2,1152,64,64),factor).flatten(2).transpose(1,2)
                for block in m.transformer_blocks:hidden=blockcall(block,hidden,mod,tx,am)
                p=finish(m,hidden,emb)[:,:,:16].float().transpose(1,2).reshape(2,16,q,q)
                origin=restore(p[1:]-p[:1]);offset=(factor-1)/2;target=lowpass(g,q)
                for name,delta in [('origin0',0.),('cell_center',-offset),('opposite_shift',offset)]:
                    gh=translate(origin,delta);hat=lowpass(gh,q)
                    records.append({**identity(row,k),'q':q,'coordinates':name,'original_token_shift':delta,
                        **metrics(target,hat,'lf_'),**metrics(g.mean((-2,-1),keepdim=True),gh.mean((-2,-1),keepdim=True),'dc_')})
        csvwrite(DEST/'e11_alignment.csv',records)
        print('E11 cell-center control',row['id'],flush=True)
    from collections import defaultdict
    units=defaultdict(list)
    for r in records:units[(r['group'],r['q'],r['coordinates'],r['id'])].append(r)
    grouped=defaultdict(list)
    for (group,q,coordinates,rid),rows in units.items():
        grouped[(group,q,coordinates)].append({k:sum(float(r[k]) for r in rows)/len(rows) for k in ['lf_relative_l2','lf_cosine','dc_relative_l2','dc_cosine']})
    summary=[]
    for (group,q,coordinates),rows in grouped.items():
        summary.append({'group':group,'q':q,'coordinates':coordinates,'prompt_groups':len(rows),**{k+'_mean':sum(r[k] for r in rows)/len(rows) for k in rows[0]}})
    csvwrite(SMALL/'e11_alignment_summary.csv',summary)
    dump(DEST/'e11_alignment_protocol.json',{'arm':'B2 aggregate original positional embeddings','prompts':3,'coco_prompts':2,'steps':[0,4,9],
        'q':[32,16],'center_offset_original_tokens':'(64/q - 1)/2','oracle_sampling':'origin0 in E9',
        'interpretation':'Aggregation naturally represents a cell center; shifts isolate coordinate convention from network prediction bias. DC is invariant to translation.'})

if __name__=='__main__':
    with Session('e11_alignment') as s,torch.inference_mode():run(s)
