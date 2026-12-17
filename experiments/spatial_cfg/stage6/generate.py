from .online import *
def run(g,stage,group):
    if stage=='test':
        frozen=read(SMALL/'freeze.json');current=hashes()
        assert all(current[k]==v for k,v in frozen['hashes'].items())
    cfgs=plans(stage);pipe=load_pipeline(ROOT)
    ws={n:coeff(n) for n in {c['n'] for c in cfgs.values()}}
    for i,row in enumerate(subset(group,stage)):
        folder=DEST/'images'/group/row['id'];folder.mkdir(parents=True,exist_ok=True)
        initial=set()
        for name,cfg in cfgs.items():
            p=folder/(name+'.png');q=p.with_suffix('.json')
            if not (p.exists() and q.exists()):
                im,maps,info=sample(pipe,row,cfg,ws[cfg['n']],g,'diag' if group=='diag' else 'image')
                save_image(im,p)
                if maps:save_pt(folder/(name+'.pt'),maps)
                info['png']=sha256(p);dump(q,info)
            info=read(q)
            assert all(info[k]==v for k,v in cfg.items())
            initial.add(info['initial'])
        assert len(initial)==1
        print(stage,i+1,row['id'])
