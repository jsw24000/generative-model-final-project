from .online import *
from .internal import partial
from ..stage2.model import encode,native
from ..stage2.closed_loop import OnlineCFG

def run(guard):
    pipe=load_pipeline(ROOT);row=dev[0];d=trace(row)
    W=weights()
    g=d['guidance'][1:2].cuda();c=d['epsilon_c'][1:2].float().cuda()
    one=torch.tensor([[1.,0.,0.]]*3,device='cuda')
    for name in ['P2','P3','P6','P7','P8']:
        h=[(0,g*2,c*2),(1,g,c)]
        gh=predict(name,2,c*3,h,{name+'_2_1':one})
        torch.testing.assert_close(gh,g,atol=1e-6,rtol=1e-5)
    with Online(pipe,dict(refresh=list(range(20)),method='P8'),{}) as st:
        assert torch.equal(gen(pipe,row).cpu(),d['final_latent'])
        assert sum(st.calls)==20
    guard.cool()
    with OnlineCFG(pipe,'conditional'):target=gen(pipe,row)
    with Online(pipe,dict(refresh=[],method='P0'),{}) as st:
        assert torch.equal(gen(pipe,row),target) and sum(st.calls)==0
    guard.cool()
    text,mask=encode(pipe,row)
    x=d['x_t'][8:9].cuda().repeat(2,1,1,1)
    t=d['timesteps'][8:9].cuda().expand(2);m=pipe.transformer
    ref=native(pipe,x,text,t,mask)
    calls=[];block=m.transformer_blocks[13]
    handle=block.ff.register_forward_pre_hook(lambda m,a:calls.append(list(a[0].shape)))
    try:
        cache={};cfg=dict(internal='M3',layers=[13])
        assert torch.equal(partial(m,x,text,t,mask,cfg,cache,True,{}),ref)
        for n in [0,512,1024,2048,4096]:
            audit=[];raw=partial(m,x,text,t,mask,dict(**cfg,tokens=n),cache,False,{},audit)
            assert raw.shape==ref.shape and audit==[(13,n,4096)]
            if n==4096:assert torch.equal(raw,ref)
        assert calls==[[2,4096,1152],[1,4096,1152]]+sum(([[1,4096,1152],[1,n,1152]] for n in [512,1024,2048]),[])+[[2,4096,1152]]
    finally:handle.remove()
    # Predictor receives only current C, observed refresh history, and fit-only weights.
    import inspect
    assert list(inspect.signature(predict).parameters)==['method','t','c','hist','W']
    assert not set(predict.__code__.co_names).intersection({'trace','OLD','load','read'})
    dump(SMALL/'online_tests.json',dict(zero=True,all_refresh=True,identity=True,ff_calls=calls,oracle_inputs=False))
