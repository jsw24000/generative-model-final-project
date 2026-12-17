from .base import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
OUT=DEST/'figures'
palette=['#5878A6','#F4A7AE','#A6D0C6','#A7C7E7','#FBD9C9','#CFEAF6','#DADDE3']
plt.rcParams.update({'axes.facecolor':'#F7FAFC','axes.edgecolor':'#DADDE3','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'font.size':10})
def save(fig,tag):
    for ext in ['pdf','png']:fig.savefig(OUT/(tag+'.'+ext),dpi=320,bbox_inches='tight')
    plt.close(fig)
    im=Image.open(OUT/(tag+'.png'));im.thumbnail((1100,560));save_image(im,OUT/(tag+'_preview.png'))
def scatter(group):
    table=pd.read_csv(SMALL/(group+'_summary.csv')).sort_values('speedup')
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for ax,y,title in zip(axes,['clip_mean','reward_mean','lpips20_mean'],['CLIP ↑','ImageReward ↑','LPIPS vs Full20 ↓']):
        labels=set()
        for j,r in enumerate(table.itertuples()):
            kind=0 if r.name.startswith('Full') else 1 if '_F' in r.name else 2
            label=['Full','Frequency','Controls'][kind]
            x=r.speedup;v=getattr(r,y)
            ax.scatter(x,v,color=palette[kind],marker=['o','D','s'][kind],s=55,label=label if label not in labels else None)
            labels.add(label)
            if r.pareto:
                ax.scatter(x,v,facecolors='none',edgecolors='#5878A6',s=135,label='Pareto' if 'ring' not in labels else None);labels.add('ring')
            if group=='test' or r.name in ['Full20','Full9','Full7','Full10','20_P2','10_F0','12_F0']:
                offset={6:(-18,-9),7:(-22,9),8:(-20,26),9:(6,16),10:(5,-8)}.get(j+1,(5,4)) if group=='test' else (5,4)
                ax.annotate(str(j+1),(x,v),xytext=offset,textcoords='offset points',fontsize=8,arrowprops=dict(arrowstyle='-',lw=.5,color=palette[0]))
        ax.set(title=title,xlabel='Measured speedup vs Full20');ax.margins(.18)
    axes[0].legend(loc='best',frameon=False,fontsize=8)
    fig.suptitle(f'{group}  |  paired prompts n={int(table.iloc[0]["count"])}   •   rings mark four-objective non-dominance')
    fig.text(.5,-.065,'    '.join(f'{j+1} {k}' for j,k in enumerate(table.name) if group=='test' or k in ['Full20','Full9','Full7','Full10','20_P2','10_F0','12_F0']),ha='center',fontsize=9)
    save(fig,group+'_speed')
def mechanism(n):
    d=pd.read_csv(DEST/f'mechanism{n}.csv').query("group=='dev'")
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    for i,(ax,key) in enumerate(zip(axes,['trend','reuse','extra'])):
        for j,b in enumerate(['L','H']):
            x=d[d.band==b].pivot(index='id',columns='t',values=key).dropna(axis=1)
            sims=x.values[np.random.default_rng(SEED).integers(0,len(x),(2000,len(x)))].mean(1)
            ax.plot(x.columns,x.mean(),['o-','s--'][j],color=palette[j],label=['Low','Mid + high'][j])
            ax.fill_between(x.columns,*np.quantile(sims,[.025,.975],axis=0),color=palette[j],alpha=.2)
            ax.set_xticks(x.columns)
        ax.set(title=['Trend cosine','Reuse relative L2','Extrapolation relative L2'][i],xlabel='Omitted step')
        if not i:ax.axhline(0,color='#DADDE3');ax.legend(frameon=False)
    fig.suptitle(f'Full{n} teacher   •   even refresh   •   n=30, 95% prompt bootstrap')
    save(fig,f'trend{n}')
def panels(g):
    cfg=read(SMALL/'freeze.json');m=cfg['main'];base=cfg['alternate']
    df=pd.read_csv(SMALL/'raw_test_test.csv')
    a,b=[df[df.name==k].set_index('id') for k in [m,base]]
    gain=b.lpips20-a.lpips20
    dc=a['clip']-b['clip'];dr=a.reward-b.reward
    cases={'fixed':cfg['test_ids'][0],'typical':(gain[gain>0]-gain[gain>0].median()).abs().idxmin() if max(gain)>0 else gain.idxmax(),'best':gain.idxmax(),'worst':gain.idxmin(),'disagree':(dc.rank(pct=True)-dr.rank(pct=True)).abs().idxmax()}
    for r in split5()['diag']:cases[r['id']]=r['id']
    rows=[];rng=random.Random(SEED)
    for tag,idx in cases.items():
        g.check();group='diag' if tag.startswith('diagnostic') else 'test'
        prompt=next(r['prompt'] for r in split5()[group] if r['id']==idx)
        names=['Full20',base,m,cfg['equal'],cfg['near']];rng.shuffle(names)
        image=Image.new('RGB',(5120,1080),'#F7FAFC');crop=Image.new('RGB',(1920,430),'#F7FAFC')
        font=ImageFont.truetype('DejaVuSans.ttf',27)
        for i,k in enumerate(names):
            path=DEST/'images'/group/idx/(k+'.png');im=Image.open(path).convert('RGB')
            image.paste(im,(1024*i,56));crop.paste(im.crop((320,320,704,704)),(384*i,46))
            for canvas,width in [(image,1024),(crop,384)]:ImageDraw.Draw(canvas).text((width*i+10,4),chr(65+i),fill='#5878A6',font=font)
            rows.append(dict(case=tag,id=idx,prompt=prompt,letter=chr(65+i),name=k,path=str(path),gain=gain.get(idx),clip_delta=dc.get(idx),reward_delta=dr.get(idx)))
        save_image(image,OUT/(tag+'.png'));save_image(crop,OUT/(tag+'_crop.png'))
        save_image(image.resize((1280,270)),OUT/(tag+'_preview.png'))
    csvwrite(SMALL/'cases.csv',rows)
def run(g):
    OUT.mkdir(exist_ok=True)
    for n in [12,10]:mechanism(n)
    for group in ['dev','test']:scatter(group)
    panels(g)
