from .online import *
def run(g):
    pipe=load_pipeline(ROOT);blocks=pipe.transformer.transformer_blocks
    cfgs=plans('pilot');cfgs.update(S1B=spatial(1,True),S3B=spatial(3,True))
    configs=read(SMALL/'configs.json');configs['pilot']=cfgs;dump(SMALL/'configs.json',configs)
    for row in split5()['dev'][:4]:
        p=DEST/'local'/(row['id']+'.csv')
        if p.exists():continue
        _,state,_=original(pipe,row,plan(12),{},g,'teacher')
        sch=copy.deepcopy(pipe.scheduler);sch.set_timesteps(12,device='cuda')
        tx,ma=encode(pipe,row);data=[]
        for t,(x,c,truth,e) in enumerate(state.tape):
            old=copy.deepcopy(sch);ref=advance(sch,e,x)
            if t not in [0,2,6,10,11]:continue
            g.ready()
            args=[x.repeat(2,1,1,1),tx,sch.timesteps[t].expand(2),ma]
            h={}
            handles=[blocks[j-1].register_forward_hook(lambda m,a,o,j=j:h.__setitem__(j,o)) for j in [4,24]]
            full=native(pipe,*args)
            for handle in handles:handle.remove()
            assert torch.equal(full[1:,:4],c) and torch.equal(c.float()-full[:1,:4].float(),truth)
            for name,cfg in {**cfgs,'independent':dict(spatial(1),independent=True),'Uonly':spatial(1)}.items():
                if 'p' not in cfg:continue
                g.check()
                with Merge(pipe,row,cfg,'check',t) as merger:
                    start=events()
                    if name=='Uonly':raw=torch.cat([native(pipe,*(v[:1] for v in args)),full[1:]])
                    else:raw=native(pipe,*args)
                    end=events();end.synchronize()
                u1,c1=raw[:1,:4],raw[1:,:4];u=full[:1,:4]
                ec=c1.float()-c;eu=u1.float()-u;eg=ec-eu
                y=advance(copy.deepcopy(old),u1+4.5*(c1-u1),x)
                h0=h[4][:len(merger.h)];h1=h[24][:len(merger.h)]
                data.append(dict(id=row['id'],t=t,name=name,ms=start.elapsed_time(end),
                  entry=ratio(merger.map.restore(merger.x).float()-h0,h0),exit=ratio(merger.y.float()-h1,h1),
                  c=ratio(ec,c),u=ratio(eu,u),cos=cosine(ec,eu) if name!='Uonly' else None,
                  amplification=ratio(eg,eu),guidance=ratio(eg,truth),cfg=ratio(ec+3.5*eg,e),solver=ratio(y.float()-ref,ref.float()-x)))
        csvwrite(p,data);print(row['id'])
    tab=pd.concat([pd.read_csv(p) for p in (DEST/'local').glob('*.csv')])
    tab.to_csv(SMALL/'merge_analysis.csv',index=False)
    print(tab.groupby('name')[['entry','exit','cos','guidance','solver','ms']].mean())
