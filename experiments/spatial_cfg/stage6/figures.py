from .base import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.stats import spearmanr
OUT=DEST/'figures'
bg,sky,ice,pink,peach,blue,mint,grey='#F7FAFC #A7C7E7 #CFEAF6 #F4A7AE #FBD9C9 #5878A6 #A6D0C6 #DADDE3'.split()
cm=LinearSegmentedColormap.from_list('salt',[blue,ice,bg,peach,pink])
plt.rcParams.update({'figure.facecolor':bg,'axes.facecolor':bg,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':grey,'axes.titleweight':'bold','text.color':'#233957','font.size':12,'pdf.fonttype':42})
def save(f,key,title):
    f.suptitle(title,fontsize=18,weight='bold')
    for ext in ['png','pdf']:f.savefig(OUT/(key+'.'+ext),dpi=165,bbox_inches='tight')
    plt.close(f)
def fig(r=1,c=1,w=13,h=5):return plt.subplots(r,c,figsize=(w,h),layout='constrained')
def readcsv(k):return pd.read_csv(SMALL/(k+'.csv'))
def show(ax,z,t):
    ax.imshow(z,cmap=cm,interpolation='nearest');ax.set_title(t,fontsize=11);ax.axis('off')
def im(group,i,k):return np.asarray(Image.open(DEST/'images'/group/i/(k+'.png')).convert('RGB'))
def history(tab):
    root=SMALL.parent
    def old(i,k):return pd.read_csv(next(root.glob(('stage'+str(i) if i>1 else 'exploratory')+'_*/'+k+'.csv')))
    q=old(1,'performance_summary').query("method=='asym1' and side==32").iloc[0]
    data=[('1   Asym1 / 32',q.pipeline_speedup,old(1,'paired_summary').query("group=='coco' and variant=='e3_asym1_32'").lpips_vgg_256_mean.iloc[0])]
    for i,k,m in [(2,'late_cutoff_k1_all','lpips_vgg_256'),(3,'selected_student','lpips')]:
        a=old(i,'speed_quality').set_index('variant').loc[k];data.append((str(i)+'   '+['Cutoff','Student'][i-2],a.speedup,a[m]))
    data.append(('4   Prefix14 P2',old(4,'speed').set_index('method').at['prefix14_P2','speedup'],old(4,'fresh_quality').set_index('method').at['prefix14_P2','lpips_mean']))
    for i,t,names in [(5,old(5,'test_summary').set_index('name'),['Full12','10_Cache2']),(6,tab,['Full10','S1B_safe','N12K8_P2','N10K8_P2'])]:
        for k in names:data.append((str(i)+'   '+k,t.at[k,'speedup'],t.at[k,'lpips20_mean']))
    d=pd.DataFrame(data,columns=['stage','speedup','lpips']);d.to_csv(SMALL/'history.csv',index=False)
    f,axes=fig(1,2,13,6)
    for ax,k,col in zip(axes,['speedup','lpips'],[blue,pink]):
        bars=ax.barh(d.stage,d[k],color=col);ax.invert_yaxis();ax.bar_label(bars,fmt='%.3f',padding=4);ax.margins(x=.16);ax.set_title(k)
    save(f,'09_history','Stage 1–6   |   Historical cohorts differ   ·   LPIPS vs full reference')
def run(g):
    OUT.mkdir(exist_ok=True)
    e=readcsv('mechanism')
    d=e.query('a==4 and b==24').groupby(['score','target'])[['rho','e50','recall']].mean()
    f,aa=fig(1,3,15,5)
    for ax,k,t in zip(aa,['rho','recall','e50'],['Spearman','Top quartile recall','Energy in merged half']):
        d[k].unstack().loc[['S0','S1','S2','S3','S4','Oracle'],['C','U','D']].plot.bar(ax=ax,color=[blue,mint,pink],rot=0,width=.82);ax.set_title(t);ax.set_xlabel('')
    save(f,'01_scores','Predicting local update variation   |   Full12, blocks [4, 24)')
    f,aa=fig(2,2,14,6)
    for ax,(s,v) in zip(aa.flat,[('S1','C'),('S3','C'),('S1','D'),('S3','D')]):
        w=e[(e.score==s)&(e.target==v)].pivot_table(index=['a','b'],columns='t',values='e50')
        ax.imshow(w,cmap=cm,aspect='auto',vmin=.2,vmax=.55);ax.set_title(s+'   /   '+v)
        ax.set_xticks(range(7),w.columns);ax.set_yticks(range(4),[f'[{a},{b})' for a,b in w.index])
        for (i,j),x in np.ndenumerate(w.values):ax.text(j,i,f'{x:.2f}',ha='center',va='center')
    save(f,'02_depth','Merged energy fraction   |   block interval × denoising index')
    rows=[]
    for r in split5()['diag']:
        g.check();i=r['id'];a=im('diag',i,'Full12');b=im('diag',i,'S1B_safe')
        y=a.mean(2);grad=np.hypot(*np.gradient(y)).reshape(32,32,32,32).mean((1,3))
        maps=torch.load(DEST/'images/diag'/i/'S1B_safe.pt',map_location='cpu',weights_only=True)
        masks=[]
        for m in maps:
            mask=np.zeros(1024);mask[m['merged'].flatten().numpy()]=1;mask=mask.reshape(32,32);masks.append(mask)
            rows.append(dict(id=i,t=m['t'],rho=spearmanr(grad.ravel(),mask.ravel()).statistic,selected=grad[mask==1].mean(),kept=grad[mask==0].mean()))
        m=maps[len(maps)//2]
        f,aa=fig(2,4,15,8)
        for ax,z,t in zip(aa.flat,[a,b,a[384:640,384:640],b[384:640,384:640],np.abs(a.astype(int)-b),np.log1p(m['vc'].reshape(32,32).numpy()),np.log1p(m['vd'].reshape(32,32).numpy()),masks[len(maps)//2]],['Full12','S1B_safe','Full12 native crop','S1B native crop','Absolute RGB difference','log(1 + C variance)','log(1 + D variance)','Merged groups in coral']):show(ax,z,t)
        save(f,'03_'+i,f"Diagnostic   /   {i}   ·   seed {r['seed']}   ·   maps at index {m['t']}")
    pd.DataFrame(rows).to_csv(SMALL/'smooth.csv',index=False)
    d=readcsv('raw_dev_pilot');v=readcsv('raw_dev_development')
    q=pd.concat([d[d.name.isin(['S1A','S1B','S3A','S3B','S4A','S4B'])],v[v.name.isin(['S1A_safe','S1B_safe'])]]).groupby('name').mean(numeric_only=True)
    f,aa=fig(1,3,14,5)
    for ax,k in zip(aa,['lpipsN','clip','reward']):
        for j,tag in enumerate('AB'):
            ax.bar(np.arange(4)+.36*j,[q.at[x.replace('*',tag),k] for x in ['S1*','S3*','S4*','S1*_safe']],width=.35,color=[sky,pink][j],label=['Direct','Residual'][j])
        ax.set_xticks(np.arange(4)+.18,['S1','S3','S4','S1 safe']);ax.set_title(k)
    aa[0].legend(loc='lower left');save(f,'04_recovery','Recovery   |   default n=6 incl. failures   ·   safe n=30')
    z=readcsv('merge_analysis').groupby('name').mean(numeric_only=True).loc[['Uonly','independent','S1A','S1B','S3B','S4B']]
    f,aa=fig(1,3,15,5)
    for ax,cols in zip(aa,[['c','u'],['amplification','guidance'],['cfg','solver']]):
        z[cols].plot.bar(ax=ax,color=[blue,pink],logy=True,rot=35);ax.set_xlabel('');ax.set_ylabel('Relative error (log scale)')
    save(f,'05_branch','Matched-input interventions   |   mean of 20 observations')
    tab=readcsv('test_summary').set_index('name').sort_values('speedup')
    p=readcsv('profiles').query("stage=='test'").set_index('name').loc[tab.index]
    f,ax=fig(w=13,h=7)
    pd.DataFrame(dict(tokens=p.tokens/p.loc['Full20','tokens'],compute=p.proxy,latency=1/tab.speedup)).plot.barh(ax=ax,color=[blue,mint,pink],width=.82);ax.set_xlabel('Fraction of Full20');ax.legend(loc='lower right')
    save(f,'06_compute','Measured wall time and token counts   /   estimated self-attention + MLP cost')
    f,aa=fig(1,3,17,6)
    for ax,k,m in zip(aa,['clip','reward','lpips20'],['clip','reward','fidelity']):
        front=tab[tab['pareto_'+m]];ax.plot(front.speedup,front[k+'_mean'],color=mint,lw=2)
        used=set()
        for j,(key,row) in enumerate(tab.iterrows()):
            col=pink if key.startswith('S') else sky if key.startswith('Full') else peach
            x,y=row.speedup,row[k+'_mean']
            ax.scatter(x,y,s=34,color=blue,zorder=3)
            u,v=(x-1)*300,(y-tab[k+'_mean'].min())/np.ptp(tab[k+'_mean'])*250
            dx,dy=next((i,h) for d in [13,26,39,52,65] for i,h in [(0,d),(0,-d),(d,0),(-d,0),(d,d),(-d,-d)] if -4<u+i<312 and -6<v+h<257 and all(abs(u+i-a)>19 or abs(v+h-b)>18 for a,b in used))
            used.add((u+dx,v+dy))
            ax.annotate(str(j+1),(x,y),xytext=(dx,dy),textcoords='offset points',ha='center',va='center',fontsize=9,bbox=dict(boxstyle='circle,pad=.18',fc=col,ec='none'),arrowprops=dict(arrowstyle='-',color=blue,lw=.7))
        ax.set_xlabel('Speedup vs Full20');ax.set_title(k);ax.grid(color=grey,alpha=.4);ax.set_axisbelow(True)
    f.supxlabel('\n'.join('     '.join(f'{j+1}  {key}' for j,key in enumerate(tab.index) if j//5==i) for i in range(3)),fontsize=11)
    save(f,'07_pareto','Independent test   |   mean scores, non-dominated points linked')
    d=readcsv('test_differences').query("name=='S1B_safe' and base=='Full12'").sort_values('reward')
    f,aa=fig(2,5,16,7)
    for axes,(_,r) in zip(aa,d.iloc[[-1,0]].iterrows()):
        for ax,k in zip(axes,['Full20','Full12','Full11','S1B_safe','N12K10_P2']):show(ax,im('test',r.id,k),k)
        axes[0].set_title(r.id+' / Full20',fontsize=10);axes[3].set_title(f'S1B_safe  ΔIR {r.reward:+.2f}',fontsize=11)
    save(f,'08_cases','COCO test   |   highest and lowest spatial reward change vs Full12')
    f,aa=fig(2,4,14,8)
    for axes,k in zip(aa,['N12K8_P2','N10K8_P2']):
        i=tab.at[k,'worst_reward']
        for ax,name in zip(axes,['Full20',f'Full{int(tab.at[k,"C"])}',tab.at[k,'near'],k]):
            show(ax,im('test',i,name),name if name!='Full20' else i+'  Full20')
    save(f,'08_temporal','Largest ImageReward declines vs Full20   |   COCO test')
    history(tab)
