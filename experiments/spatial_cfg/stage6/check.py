from .online import *
def run(g):
    x=torch.arange(4096,device='cuda').view(1,4096,1).float()
    h=torch.cat([x,x+1])
    v=groups(h).double();a,b,c,d=v.unbind(2)
    energy=sum(z.square().sum(-1) for z in [(a-b+c-d)/2,(a+b-c-d)/2,(a-b-c+d)/2])
    torch.testing.assert_close(energy,4*var(h.double()).double())
    assert v[0,0,:,0].tolist()==[0,1,64,65]
    for k in [256,512,768]:
        m=Map(torch.arange(1024,device='cuda')[None],k);z=m.merge(h)
        assert z.shape[1]==4096-3*k and torch.equal(z[1]-z[0],torch.ones_like(z[0]))
        assert torch.equal(m.recover(h,z,z,True),h)
        assert torch.equal(m.restore(m.merge(h*0+7)),h*0+7)
        ref=v.clone();ref[:,:k]=v[:,:k].mean(2,keepdim=True)
        assert torch.equal(groups(m.restore(z)).double(),ref)
    pipe=load_pipeline(ROOT);records=[]
    assert len(pipe.transformer.transformer_blocks)==28
    for row in split5()['dev'][:2]:
        g.ready();im=gen(pipe,row,12,'pil')[0]
        for name,cfg in [('zero',spatial(p=0)),('A',spatial()),('B',spatial(res=True))]:
            image,_,r=sample(pipe,row,cfg,{},g,'check')
            if name=='zero':assert image.tobytes()==im.tobytes()
            save_image(image,DEST/'check'/row['id']/(name+'.png'))
            print(name,r['seconds'],r['tokens'])
            records.append(dict(**r,method=name))
        dump(SMALL/'checks.json',records)
