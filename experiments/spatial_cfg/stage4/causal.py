from .common import *
from ..stage2.model import native,encode
import copy
def run(guard):
    pipe=load_pipeline(ROOT);W=weights()
    for row in dev[:6]+diag[1:3]:
        path=DEST/'images/causal'/row['id']
        text,mask=encode(pipe,row)
        d=trace(row);s=solver();hist=[];states=[]
        for t in range(20):
            states.append(copy.deepcopy(s))
            advance(s,d['epsilon_cfg'][t:t+1].cuda(),d['x_t'][t:t+1].cuda())
            hist.append((t,d['guidance'][t:t+1].cuda(),d['epsilon_c'][t:t+1].float().cuda()))
        def case(method,ts):
            out=path/(method+'_'+'_'.join(map(str,ts))+'.png')
            if out.with_suffix('.json').exists():return
            guard.cool()
            start=ts[0];s=copy.deepcopy(states[start]);x=d['x_t'][start:start+1].cuda()
            h=hist[:start];report=[]
            for t in range(start,20):
                guard.check()
                if t==start:
                    _,g,c=hist[t];e=d['epsilon_cfg'][t:t+1].cuda()
                else:
                    a=native(pipe,x.expand(2,-1,-1,-1),text,s.timesteps[t].expand(2),mask)
                    u,c=a[:1,:4],a[1:,:4];e=u+4.5*(c-u);c=c.float();g=c-u.float()
                rec=dict(t=t)
                if t in ts:
                    if method.startswith('P'):gh=predict(method,t,c,h,W)
                    else:
                        b=bands4(g)[0];old=bands4(h[-1][1])[0]
                        if method.startswith('drop'):b[int(method[-1])]=0
                        elif method.startswith('old'):b[int(method[-1])]=old[int(method[-1])]
                        elif method=='LH':b[1]=0;b[2]=old[2]
                        elif method=='HL':b[1]=0;b[0]=old[0]
                        gh=b.sum(0,keepdim=True)
                    ref=advance(copy.deepcopy(s),e,x)
                    y=advance(s,(c+3.5*gh).half(),x)
                    rec.update(g=ratio(gh-g,g),update=ratio(y.float()-ref,ref.float()-x),next_rel=ratio(y.float()-ref,ref))
                else:
                    h.append((t,g,c));y=advance(s,e,x)
                x=y
                target=(d['x_t'][t+1:t+2] if t<19 else d['final_latent']).cuda()
                rec['drift']=ratio(x.float()-target,target);report.append(rec)
            save_image(decode(pipe,x),out);dump(out.with_suffix('.json'),report)
        for t in range(20):
            for method in (['P0','P1','P3','P8','P7'] if t else ['P0']):case(method,[t])
        for ts in [[2,3],[2,9],[9,10],[9,16]]:
            case('P0',ts);case('P1',ts)
        if row in dev[:2]+diag[1:3]:
            for t in [2,9,17]:
                for m in ['drop0','drop1','drop2','old0','old1','old2','LH','HL']:case(m,[t])
        print(row['id'])
