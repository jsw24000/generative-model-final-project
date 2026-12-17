from .online import *
def run(g):
    p=load_pipeline(ROOT);logs=[]
    for row,n in zip(split5()['dev'][:2],[12,10]):
        g.ready();ref=gen(p,row,n)
        x,state,log=sample(p,row,plan(n),{},g,'teacher')
        assert torch.equal(x,ref)
        assert p.scheduler.timesteps.tolist()==read(SMALL/'solver.json')['grids'][str(n)]['t']
        logs.append(log)
        h=[(j,(state.tape[j][2],)) for j in [0,2]]
        bands=[(j,decompose(z[0],'F1')) for j,z in h]
        for m,d in [('Cache2','DegCache'),('Extrapolate2','DegExtra')]:
            a=predict(m,3,h,{});b=predict(d,3,bands,{})
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
            log[m]=[float((a-b).abs().max()),ratio(a-b.half(),a)]
        for m in ['Cache2','F1','EqualNorm']:
            im,_,rec=sample(p,row,plan(n,m),{},g)
            assert rec['initial']==log['initial']
            save_image(im,DEST/'smoke'/f'{n}_{m}.png');logs.append(rec)
        dump(SMALL/'smoke.json',logs);print(n,rec)
