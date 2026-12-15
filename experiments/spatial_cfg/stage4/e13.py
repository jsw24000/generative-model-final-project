"""Per-prompt spectral Gram matrices and same-state solver counterfactuals."""
from .common import *
import numpy as np,copy,pandas as pd
from functools import lru_cache
I=np.eye(60)
C,U,G=np.split(I,3)
lags=[1,2,3,5]
def gram(d):
    c,u=[d['epsilon_'+k].float().cuda() for k in 'cu']
    assert torch.equal(c-u,d['guidance'].cuda())
    b=bands4(torch.cat([c,u,c-u])).transpose(0,1).flatten(2).double()
    return (b@b.mT).cpu().double().numpy()
def design(t,s):
    r=max(0,s-1)
    return np.stack([G[s],G[s]-G[r],C[t]-C[s],G[t]])
def fit(q,idx,band):
    if not band:q=q.sum(0,keepdims=True)
    out=np.zeros((len(q),3));cond=0
    for w,h in zip(out,q):
        a=h[np.ix_(idx,idx)]
        scale=np.sqrt(np.maximum(a.diagonal(),1e-14))
        a=a/np.outer(scale,scale)+np.eye(len(idx))*1e-6
        cond=max(cond,np.linalg.cond(a))
        w[idx]=np.linalg.solve(a,h[idx,3]/scale)/scale
    return np.broadcast_to(out,(3,3)),cond
def dynamics(m,row):
    data=[]
    for k,H in enumerate([*m,m.sum(0)]):
        def dot(a,b):return a@H@b
        def norm(a):return np.sqrt(max(0,dot(a,a)))
        def div(a,b):return a/b if b>1e-7 else np.nan
        def cos(a,b):return div(dot(a,b),norm(a)*norm(b))
        for t in range(20):
            for lag in lags:
                s=t-lag
                if s<0 and lag!=1:continue
                for name,X in zip('CUG',[C,U,G]):
                    a=X[t];n=norm(a)
                    z=dict(id=row['id'],split=split(row),band=k,t=t,lag=lag,field=name,norm=n,energy=n*n,share=n*n/(a@m.sum(0)@a),near_zero=n<=1e-7)
                    if s>=0:
                        b=X[s];v=a-b;dc=C[t]-C[s];du=U[t]-U[s]
                        z.update(cos=cos(a,b),rel=div(norm(v),n),amp=div(n,norm(b)),first=norm(v),shared=cos(dc,du),u_c=div(norm(du),norm(dc)),gap_u=div(norm(du-dc),norm(du)),gap_g=div(norm(du-dc),norm(G[t])))
                        if s>=lag:
                            prev=b-X[s-lag];z.update(second=norm(v-prev),direction=cos(v,prev))
                            if s>=2*lag:z['second_direction']=cos(v-prev,prev-X[s-lag]+X[s-2*lag])
                    data.append(z)
    return data
def run(guard):
    dump(SMALL/'split.json',[dict(**r,split=split(r)) for r in ROWS])
    A=np.zeros((3,60,60))
    for row in ROWS:
        guard.check();p=DEST/'e13_fp64'/row['id']
        if not (p/'gram.pt').exists():
            m=gram(trace(row));csvwrite(p/'dynamics.csv',dynamics(m,row));save_pt(p/'gram.pt',torch.from_numpy(m))
        if row in train:A+=torch.load(p/'gram.pt',weights_only=True).numpy()
    Q={(t,s):design(t,s)@A@design(t,s).T for t in range(1,20) for s in range(t)}
    coeff={};records=[]
    for (t,s),q in Q.items():
        for name,ix in [('P2',[0]),('P3',[0]),('P5',[0,1]),('P6',[0,2]),('P7',[0,2]),('P8',[0,1,2])]:
            for kind in ['pair','global','phase','step'] if name=='P7' else ['pair']:
                key=name if kind=='pair' else name+kind
                mat=q if kind=='pair' else sum(y for (i,j),y in Q.items() if i-j in lags and (kind=='global' or (i==t if kind=='step' else i//7==t//7)))
                w,cond=fit(mat,ix,name in ['P3','P7','P8'])
                coeff[f'{key}_{t}_{s}']=w.tolist()
                for b,v in enumerate(w):records.append(dict(method=key,t=t,s=s,band=b,alpha=v[0],history=v[1],increment=v[2],condition=cond))
    csvwrite(SMALL/'coefficients.csv',records);dump(DEST/'coeff.json',coeff)
    for row in ROWS:
        if row in train:continue
        p=DEST/'e13_fp64'/row['id']
        if (p/'pred.csv').exists():continue
        d=trace(row);m=torch.load(p/'gram.pt',weights_only=True).numpy()
        z=d['log_snr'].numpy();assert np.isfinite(z).all() and (np.diff(z)>0).all()
        c=d['epsilon_c'].float().cuda();g=d['guidance'].cuda()
        gb,cb=bands4(g),bands4(c);solver1=solver();records=[]
        for t in range(20):
            guard.check()
            x=d['x_t'][t:t+1].cuda();e=d['epsilon_cfg'][t:t+1].cuda()
            state=copy.deepcopy(solver1);ref=advance(solver1,e,x)
            if not t:continue
            out=[];pred=[]
            for lag in lags:
                s=t-lag
                if s<0:continue
                r=max(0,s-1);X=design(t,s);q=X@m@X.T
                W={'P0':[0,0,0],'P1':[1,0,0],'P9':[[1.1 if t<10 else 1,0,0],[1,0,0],[1 if t<10 else 1.1,0,0]]}
                if s:W.update(P4=[1,lag,0],P4snr=[1,(z[t]-z[s])/(z[s]-z[r]),0])
                for key in ['P2','P3','P5','P6','P7','P8','P7step','P7phase','P7global']:
                    W[key]=coeff[f'{key}_{t}_{s}']
                for key,idx in [('O2',[0]),('O3',[0]),('O8',[0,1,2])]:W[key]=fit(q,idx,key!='O2')[0]
                W['wrong']=W['P7']
                features=torch.stack([gb[s],gb[s]-gb[r],cb[t]-cb[s]])
                w=np.array([np.broadcast_to(v,(3,3)) for v in W.values()])
                wh=torch.tensor(w,device='cuda',dtype=torch.float)
                estimates=torch.einsum('mbi,ibchw->mchw',wh,features)
                # Wrong time: previous interval, unavailable at s=0.
                estimates[-1]+=((cb[s]-cb[r]-features[2])*wh[-1,:,2,None,None,None]).sum(0)
                pred.append(estimates)
                for key,v in zip(W,w):
                    if key=='wrong':
                        X[2]=C[s]-C[r];q=X@m@X.T
                    h=np.concatenate([v,np.zeros((3,1))],1)
                    power=(h[:,None]@q@h[:,:,None]).ravel()
                    cross=(h*q[:,:,3]).sum(1);truth=q[:,3,3]
                    err=np.maximum(0,power+truth-2*cross)
                    a,b,l=power.sum(),truth.sum(),err.sum()
                    out.append(dict(id=row['id'],split=split(row),method=key,t=t,lag=lag,history2=s>0,rel=np.sqrt(l/b),cos=cross.sum()/np.sqrt(a*b) if a>1e-14 else np.nan,amp=np.sqrt(a/b),nmse=l/b,sse=l,energy=b,rmse=np.sqrt(l/65536),**dict(zip(['low','mid','high'],np.sqrt(err/truth)))))
            approx=(c[t]+3.5*torch.cat(pred)).half()
            # The saved previous model output and x_t broadcast identically over alternative predictions.
            y=advance(state,approx,x.expand_as(approx))
            errs=torch.stack([(approx.float()-e).flatten(1).norm(dim=1)/e.float().norm(),(y.float()-ref).flatten(1).norm(dim=1)/ref.float().norm(),(y.float()-ref).flatten(1).norm(dim=1)/(ref.float()-x).norm()],1).cpu().tolist()
            for rec,(a,b,l) in zip(out,errs):rec.update(cfg=a,next_rel=b,update=l)
            records+=out
        csvwrite(p/'pred.csv',records);print(row['id'])
    for kind in ['pred','dynamics']:
        df=pd.concat([pd.read_csv(p) for p in (DEST/'e13_fp64').glob('*/'+kind+'.csv')])
        df=df[df.split=='dev']
        if kind=='pred':
            df=df[df.history2]
            tab=df.groupby('method').mean(numeric_only=True)
            tab['r2_zero']=1-tab.sse/tab.energy
            tab['gain_reuse']=1-tab.sse/tab.loc['P1','sse']
            print(tab[['rel','low','mid','high','r2_zero','update']])
            tab.to_csv(SMALL/'predictors.csv')
        df.groupby(['t','lag']+(['method'] if kind=='pred' else ['field','band'])).mean(numeric_only=True).to_csv(SMALL/(kind+'.csv'))
