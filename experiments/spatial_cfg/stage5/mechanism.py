from .online import *
def run(g,*ns):
    pipe=load_pipeline(ROOT)
    for n in map(int,ns):
        stats=[];updates=[];root=DEST/f'gram{n}'
        for group in ['fit','dev']:
            for i,row in enumerate(split5()[group]):
                path=root/(row['id']+'.json')
                if not path.exists():
                    _,state,log=sample(pipe,row,plan(n),{},g,'teacher')
                    gs=torch.cat([a[2] for a in state.tape])
                    b=bands4(gs).transpose(0,1).flatten(2).double()
                    gram=(b@b.mT).cpu().numpy()
                    rec=[]
                    if group=='dev' and i<6:
                        sch=copy.deepcopy(pipe.scheduler);sch.set_timesteps(n,device='cuda')
                        for t,(x,c,actual,e) in enumerate(state.tape):
                            g.check();old=copy.deepcopy(sch);ref=advance(sch,e,x)
                            if not t%2:continue
                            for m in ['Cache2','Extrapolate2','P2','P3','F0','F1','F2','Uhalf','Reverse','EqualNorm']:
                                h=[(j,decompose(gs[j:j+1],m)) for j in range(max(0,t-3),t,2)]
                                gh=predict(m,t,h,w)
                                pred=advance(copy.deepcopy(old),(c.float()+3.5*gh).half(),x)
                                rec.append(dict(id=row['id'],n=n,t=t,m=m,g=ratio(gh-actual,actual),update=ratio(pred.float()-ref,ref.float()-x)))
                    dump(path,dict(gram=gram.tolist(),log=log,updates=rec))
                data=read(path);updates+=data['updates']
                q=np.array(data['gram'])
                if group=='fit':
                    if not i:total=np.zeros_like(q)
                    total+=q
                for band,a in zip(['L','M','High','H','All'],[*q,q[1:].sum(0),q.sum(0)]):
                    for t in range(1,n,2):
                        s=t-1;r=s-2
                        y,z=np.eye(n)[[t,s]];d=z-np.eye(n)[r] if r>=0 else z*0
                        norm=lambda v:np.sqrt(max(0,v@a@v))
                        def cos(u,v):
                            k=norm(u)*norm(v)
                            return u@a@v/k if k>1e-12 else np.nan
                        stats.append(dict(group=group,id=row['id'],band=band,n=n,t=t,s=s,r=r,share=a[t,t]/q[:,t,t].sum(),energy=a[t,t],similarity=cos(z,y),trend=cos(d,y-z),reuse=norm(y-z)/max(norm(y),1e-10),extra=norm(y-z-.5*d)/max(norm(y),1e-10)))
            if group=='fit':
                w={}
                for t in range(1,n,2):
                    s=t-1
                    for m,mat in [('P2',[total.sum(0)]),('P3',total)]:
                        w[f'{m}_{t}_{s}']=[a[t,s]/max(a[s,s],1e-12) for a in mat]
                dump(SMALL/f'fit{n}.json',w)
            print(n,group,len(stats))
        df=pd.DataFrame(stats)
        csvwrite(DEST/f'mechanism{n}.csv',stats);csvwrite(SMALL/f'updates{n}.csv',updates)
        tab=df.groupby(['group','band','t'])
        mean=tab.mean(numeric_only=True);mean['invalid_trend']=tab.size()-tab.trend.count()
        mean['invalid_similarity']=tab.size()-tab.similarity.count()
        mean.to_csv(SMALL/f'mechanism{n}.csv')
