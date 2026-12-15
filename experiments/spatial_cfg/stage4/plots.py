from .common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
from PIL import Image,ImageDraw,ImageFont
from matplotlib.colors import LinearSegmentedColormap
colors=['#5878A6','#A6D0C6','#F4A7AE','#A7C7E7','#FBD9C9','#CFEAF6','#DADDE3']
cmap=LinearSegmentedColormap.from_list('salt',['#F7FAFC','#CFEAF6','#A7C7E7','#5878A6'])
plt.rcParams.update({'axes.prop_cycle':matplotlib.cycler(color=colors),'axes.facecolor':'#F7FAFC','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#DADDE3','font.size':10,'pdf.fonttype':42})
def fig(name,title,x='Step (0 to 19)',y=''):
    global tag,ax
    tag=name
    _,ax=plt.subplots(figsize=(7.5,4.2),layout='constrained')
    ax.set(title=title,xlabel=x,ylabel=y)
def save():
    if ax.get_legend_handles_labels()[0]:ax.legend(frameon=False,fontsize=8,ncol=2)
    for ext in ['pdf','png']:plt.savefig(DEST/'figures'/(tag+'.'+ext),dpi=320)
    plt.close()
def line(d,key,label,i):
    z=d.pivot(index='id',columns='t',values=key)
    v=z.values;x=z.columns
    sims=v[np.random.default_rng(42).integers(len(v),size=(2000,len(v)))].mean(1)
    ax.plot(x,v.mean(0),label=label,color=colors[i])
    ax.fill_between(x,*np.quantile(sims,[.025,.975],axis=0),alpha=.22,color=colors[i])
def heat(name,title,tab):
    fig(name,title)
    im=ax.imshow(tab.values,aspect='auto',cmap=cmap)
    ax.set_xticks(range(len(tab.columns)),tab.columns)
    ax.set_yticks(range(len(tab)),tab.index)
    plt.colorbar(im,ax=ax);save()
def run(guard):
    (DEST/'figures').mkdir(exist_ok=True)
    def cat(key):return pd.concat([pd.read_csv(DEST/'e13_fp64'/r['id']/(key+'.csv')) for r in dev])
    d=cat('dynamics').query("field=='G'")
    p=cat('pred')
    for key,name in [('share','Frequency energy share'),('cos','Temporal cosine'),('shared','Cosine of C and U increments'),('direction','Consecutive increment cosine')]:
        fig(key,name+'  |  lag 1, n=15',y=name)
        for i,b in enumerate(['Low','Mid','High']):line(d[(d.band==i)&(d.lag==1)&(d[key].notna())],key,b,i)
        save()
    heat('lag','Guidance cosine by lag  |  n=15',d[d.band==3].pivot_table(index='lag',columns='t',values='cos'))
    heat('energy','Guidance energy share  |  n=15',d[(d.band<3)&(d.lag==1)].pivot_table(index='band',columns='t',values='share').rename(index={0:'Low',1:'Mid',2:'High'}))
    for key in ['alpha','increment']:
        fig(key,'P7 regression  |  lag 1, n=35',y=key)
        coef=pd.read_csv(SMALL/'coefficients.csv').query("method=='P7' and t==s+1")
        for i,b in enumerate(['Low','Mid','High']):
            a=coef[coef.band==i];ax.plot(a.t,a[key],label=b)
        save()
    fig('gain','Contribution of current C  |  lag 1, n=15',y='Relative L2 reduction')
    tab=p[p.lag==1].pivot(index=['id','t'],columns='method',values='rel')
    for i,(m,n) in enumerate([('P2','P6'),('P3','P7'),('P5','P8')]):line((tab[m]-tab[n]).rename('value').reset_index(),'value',m+' minus '+n,i)
    save()
    q=pd.read_csv(DEST/'interventions.csv').query("group=='coco' and second==-1")
    fig('sensitivity','Single intervention on actual trajectory  |  n=6',y='LPIPS vs Full20')
    for i,k in enumerate(['P0','P1','P3','P7','P8']):line(q[q.method==k],'lpips',k,i)
    save()
    fig('risk','Energy, prediction error and deletion effect',x='Band energy share (n=15)',y='Band deletion LPIPS (n=2)')
    for i,b in enumerate(['low','mid','high']):
        for t in [2,9,17]:
            x=d.query('lag==1 and band==@i and t==@t').share.mean()
            y=q[(q.method=='drop'+str(i))&(q.t==t)].lpips.mean()
            size=p.query("method=='P7' and lag==1 and t==@t")[b].mean()
            ax.scatter(x,y,s=160*size,color=colors[i],label=b if t==2 else None)
            ax.annotate(str(t),(x,y),xytext=(4,5),textcoords='offset points')
    ax.set_title('Area = P7 relative error (n=15)   |   Labels = step');save()
    guard.check()
    f=pd.read_csv(DEST/'feature_errors.csv').query("group=='coco' and fit==False")
    heat('layer','FFN M3 relative D error  |  n=3',f.query("module=='ff' and method=='M3'").pivot_table(index='layer',columns='t',values='rel_d'))
    fig('modules','Differential cache by module  |  n=3',y='Relative D error')
    for i,k in enumerate(['sa','cross','ff','output','interval']):line(f[(f.module==k)&(f.method=='M3')].groupby(['id','t']).rel_d.mean().reset_index(),'rel_d',k,i)
    save()
    a=pd.read_csv(SMALL/'downstream.csv')
    fig('cumulative','Local FFN vs propagated guidance error  |  n=3',x='Local relative D error (representative layers)',y='Final relative G error')
    for i,k in enumerate(['one','four','eight']):
        z=a[a.plan==k].sort_values('method')
        xx=f.query("module=='ff' and method!='M0'").groupby('method').rel_d.mean()
        ax.scatter(xx,z.g,label=k+' layers',color=colors[i])
        for x,y,m in zip(xx,z.g,z.method):ax.annotate(m,(x,y),fontsize=7)
    save()
    schedules=pd.read_csv(SMALL/'schedules.csv')
    mat=pd.DataFrame([[int(i in map(int,r.steps.split())) for i in range(20)] for r in schedules.itertuples()],index=[str(r.budget)+' '+r.name for r in schedules.itertuples()])
    for n in [8,10,12,14]:heat('schedule'+str(n),'Full U refresh  |  B='+str(n),mat.loc[mat.index.str.startswith(str(n)+' ')])
    timing=pd.read_csv(SMALL/'speed.csv')
    for group in ['fresh','development','internal']:
        df=pd.read_csv(SMALL/(group+'_quality.csv')).merge(timing,on='method')
        for metric in ['lpips','clip','reward']:
            fig(group+metric,group+'  |  quality n='+str(int(df.lpips_n.iloc[0]))+', timing n=3',x='Measured pipeline speedup',y=metric+' mean')
            for r in df.itertuples():
                y=getattr(r,metric+'_mean')
                ax.scatter(r.speedup,y,color=colors[2 if 'P8' in r.method else 0])
                if group=='fresh':
                    offset={'prefix14_P8':(6,-15),'prefix14_P2':(-72,-6),'prefix14_P0':(-64,10),'prefix12_P0':(-60,7),'dp12_P8':(5,-12),'prefix10_P0':(-58,6),'dp10_P1':(4,-12)}.get(r.method,(4,6))
                    ax.annotate(r.method,(r.speedup,y),fontsize=8,xytext=offset,textcoords='offset points',arrowprops=dict(arrowstyle='-',color=colors[0],lw=.5))
                elif r.method in ['full20','full16','prefix14_P0','cache2','full12','skip4','ff1','ff2','ff3','token1024']:
                    ax.annotate(r.method,(r.speedup,y),fontsize=7,xytext=(3,5),textcoords='offset points')
            ax.margins(.18);save()
    panels(guard)
def panels(guard):
    scores=pd.read_csv(DEST/'fresh.csv').query("method=='prefix14_P8'").sort_values('lpips')
    cases=[]
    for group,ids,names in [('fresh',[scores.iloc[0].id,scores.iloc[-1].id],['full20','prefix14_P0','prefix14_P2','prefix14_P8']),('diagnostic',[r['id'] for r in diag],['full20','prefix14_P0','prefix14_P8','skip4'])]:
        for idx in ids:
            guard.check()
            folder=DEST/'images'/group/idx
            out=DEST/'figures'/idx
            canvas=Image.new('RGB',(4096,1060),'#F7FAFC')
            for j,name in enumerate(names):
                path=folder/(name+'.png')
                canvas.paste(Image.open(path).convert('RGB'),(1024*j,36))
                ImageDraw.Draw(canvas).text((1024*j+10,3),name,fill='#5878A6',font=ImageFont.truetype('DejaVuSans.ttf',24))
                cases.append(dict(group=group,id=idx,method=name,path=str(path),panel=str(out)+'.png'))
            save_image(canvas,str(out)+'.png')
            save_image(canvas.resize((1024,265)),str(out)+'_preview.png')
            crop=Image.new('RGB',(1536,384))
            for j in range(4):crop.paste(canvas.crop((j*1024+320,356,j*1024+704,740)),(384*j,0))
            save_image(crop,str(out)+'_crop.png')
    csvwrite(SMALL/'cases.csv',cases)
