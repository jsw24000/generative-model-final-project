from .internal import *
import copy
from ..stage2.model import native

def run(guard,token='no'):
    pipe=load_pipeline(ROOT);m=pipe.transformer;co=read(SMALL/'feature_coeff.json')
    dest=DEST/('partial' if token=='yes' else 'downstream')
    for row in mech[3:]:
        text,mask=encode(pipe,row);d=trace(row);s=solver()
        for k in range(20):
            guard.cool()
            x=d['x_t'][k:k+1].cuda();e=d['epsilon_cfg'][k:k+1].cuda()
            old=copy.deepcopy(s);ref=advance(s,e,x)
            out=dest/row['id']/f'{k}.csv'
            if k not in [2,8,14,19] or out.exists():continue
            def args(t):return (m,d['x_t'][t:t+1].cuda().repeat(2,1,1,1),text,d['timesteps'][t:t+1].cuda().expand(2),mask)
            full=native(pipe,*args(k)[1:])
            records=[]
            def measure(name,cfg):
                guard.cool();cache={};audit=[]
                partial(*args(k-1),cfg,cache,True,co)
                raw=partial(*args(k),cfg,cache,False,co,audit)
                if cfg.get('tokens')==4096:assert torch.equal(raw,full)
                assert len(audit)==len(cfg.get('layers',[]))
                u,c=raw[:1,:4],raw[1:,:4];g=c.float()-u.float()
                truth=d['guidance'][k:k+1].cuda()
                y=advance(copy.deepcopy(old),u+4.5*(c-u),x)
                records.append(dict(id=row['id'],group=row['group'],t=k,plan=name,method=cfg['internal'],
                    g=ratio(g-truth,truth),c=ratio(c-full[1:,:4],full[1:,:4]),update=ratio(y.float()-ref,ref.float()-x),
                    layers=len(audit),tokens=cfg.get('tokens',0),calls=str(audit)))
                return records[-1]['g']
            if token=='yes':
                for n in [0,512,1024,2048,4096]:
                    measure('magnitude',dict(internal='M3',tokens=n,layers=[10,11,12,13]))
            else:
                for j in layers:measure('layer'+str(j),dict(internal='M3',layers=[j]))
                for name,idx in [('one',[13]),('four',list(range(10,14))),('eight',list(range(6,14))),('sensitive',read(SMALL/'layer_choice.json'))]:
                    for i in range(1,6):measure(name,dict(internal=f'M{i}',layers=idx))
                for a,b in [(0,4),(0,8),(0,12),(0,16),(0,20),(0,24),(6,14),(10,18)]:
                    measure(f'block{a}_{b}',dict(internal='M3',interval=[a,b]))
            csvwrite(out,records)
        print(row['id'])
    df=pd.concat([pd.read_csv(p) for p in dest.glob('*/*.csv')])
    table=df[df.group=='coco'].groupby(['plan','method','tokens'])[['g','c','update']].mean()
    print(table);table.to_csv(SMALL/(dest.name+'.csv'))
