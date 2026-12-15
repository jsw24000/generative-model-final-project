from .common import *
from ..stage2.model import encode,native,prepare,blockcall,finish
from ..core.instrument import Capture
import copy
def run(guard):
    row=dev[0];d=trace(row)
    g=d['guidance'].cuda()
    assert torch.equal(d['guidance'],d['epsilon_c'].float()-d['epsilon_u'].float())
    b=bands4(g)
    torch.testing.assert_close(b.sum(1),g,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(b.square().sum(),g.square().sum())
    s=solver()
    assert torch.equal(s.timesteps.cpu(),d['timesteps'])
    for k in range(20):
        x=d['x_t'][k:k+1].cuda();e=d['epsilon_cfg'][k:k+1].cuda()
        y=advance(copy.deepcopy(s),e,x)
        assert torch.equal(y,advance(s,e,x))
        assert torch.equal(y.cpu(),d['x_t'][k+1:k+2] if k<19 else d['final_latent'])
    print('solver and FFT passed')
    pipe=load_pipeline(ROOT);guard.check()
    with Capture(pipe,collect=True) as capture:
        result=generate(pipe,row)
    rec=capture.tensors()
    print('full',ratio(result.cpu()-d['final_latent'],d['final_latent']))
    assert torch.equal(result.cpu(),d['final_latent'])
    for key in ['epsilon_u','epsilon_c','epsilon_cfg']:assert torch.equal(d[key],rec[key])
    text,mask=encode(pipe,row)
    x=d['x_t'][5:6].cuda().repeat(2,1,1,1);t=s.timesteps[5].expand(2)
    m=pipe.transformer
    a=native(pipe,x,text,t,mask)
    c=native(pipe,x[1:],text[1:],t[1:],mask[1:])
    h,mod,emb,tx,ma=prepare(m,x,text,t,mask)
    for block in m.transformer_blocks:
        h=blockcall(block,h,mod,tx,ma)
    raw=unpatchify(finish(m,h,emb))
    assert torch.equal(a,raw) and torch.equal(a[1:,:4].cpu(),d['epsilon_c'][5:6])
    diff=a[:1].float()-a[1:].float()
    assert torch.equal(a[1:].float()+diff,a[:1].float())
    guard.check()
    with Capture(pipe,mode='algebra'):alt=generate(pipe,row)
    save_image(decode(pipe,alt),DEST/'images/control'/row['id']/'algebra.png')
    dump(SMALL/'controls.json',dict(full_exact=True,custom_exact=True,solver_exact=True,fft_max=float((b.sum(1)-g).abs().max()),parseval=ratio(b.square().sum()-g.square().sum(),g.square().sum()),c_batch=ratio(c-a[1:],a[1:]),quant=ratio(diff.half().float()-diff,diff),algebra=ratio(alt-result,result)))
