from .online import *
def run(g,stage,group='dev'):
    cfgs=plans(stage)
    if stage=="test":
        from .select import hashes
        frozen=read(SMALL/"freeze.json")
        current=hashes()
        assert all(current[k]==v for k,v in frozen["hashes"].items())
    if stage=='equal':raise ValueError
    if group!='dev':assert stage=='test'
    pipe=load_pipeline(ROOT)
    rows=split5()[group]
    ws={n:coeff(n) for n in {v['n'] for v in cfgs.values()}}
    for i,row in enumerate(rows):
        folder=DEST/'images'/group/row['id']
        h=None
        for name,cfg in cfgs.items():
            p=folder/(name+'.png');q=p.with_suffix('.json')
            if p.exists() and q.exists():
                info=read(q);assert info['ix']==cfg['ix'] and info['m']==cfg['m']
            else:
                im,_,info=sample(pipe,row,cfg,ws[cfg['n']],g)
                assert im.size==(1024,1024)
                save_image(im,p);info['png']=sha256(p);dump(q,info)
            if h is None:h=info['initial']
            assert h==info['initial']
        print(stage,i+1,row['id'])
        if i==5:
            logs=[read(DEST/'images'/group/r['id']/(k+'.json')) for r in rows[:6] for k in cfgs]
            assert all(0<z['seconds']<60 and z['peak']<32 and len(z['calls'])==z['n'] for z in logs)
            dump(SMALL/f'pilot_{stage}_{group}.json',dict(count=len(logs),peak=max(z['peak'] for z in logs),methods=list(cfgs)))
