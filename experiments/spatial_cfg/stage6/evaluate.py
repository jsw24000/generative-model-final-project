from .base import *
from ..stage4.evaluate import reward,clip_load,ssim,image_tensor,Image
from ..stage2.evaluate_images import CLIPDIR,BERTDIR
import gc,importlib.metadata as md

def run(g,group,stage):
    import lpips
    cfgs=plans(stage)
    root=DEST/'images'/group
    jobs=[(r,root/r['id']) for r in subset(group,stage)]
    if not (SMALL/'eval.json').exists():
        paths=[CLIPDIR/'open_clip_pytorch_model.bin',BERTDIR/'vocab.txt',ROOT/'cache/torch/hub/checkpoints/vgg16-397923af.pth',Path(lpips.__file__).parent/'weights/v0.1/vgg.pth',DEST/'ImageReward.pt',DEST/'reward.whl']
        dump(SMALL/'eval.json',dict(hashes={str(p):sha256(p) for p in paths},versions={k:md.version(k) for k in ['lpips','torch','torchvision','diffusers','open_clip_torch','transformers','pillow']},reward='1.5'))
    for kind in ['clip','reward','distance']:
        if kind=='clip':model,transform,tok=clip_load()
        elif kind=='reward':model=reward(g)
        else:model=lpips.LPIPS(net='vgg',verbose=False).eval().cuda().requires_grad_(False)
        for row,folder in jobs:
            g.cool();g.check()
            out=folder/(kind+'.json')
            values=read(out) if out.exists() else {}
            if kind=='clip':text=model.encode_text(tok([row['prompt']]).cuda(),normalize=True)
            for name,cfg in cfgs.items():
                if name in values:continue
                g.cool()
                p=folder/(name+'.png')
                if kind=='clip':
                    image=transform(Image.open(p).convert('RGB'))[None].cuda()
                    values[name]=scalar((model.encode_image(image,normalize=True)*text).sum())
                elif kind=='reward':values[name]=float(model.score(row['prompt'],str(p)))
                else:
                    a=image_tensor(p);scores={}
                    for tag,n in [('20',20),('N',cfg['n'])]:
                        b=image_tensor(folder/f'Full{n}.png')
                        scores['lpips'+tag]=scalar(model(a.cuda()*2-1,b.cuda()*2-1))
                        scores['ssim'+tag]=ssim(a,b)
                    values[name]=scores
            dump(out,values)
        print(group,stage,kind)
        del model
        gc.collect();torch.cuda.empty_cache()
    rows=[]
    for row,folder in jobs:
        c,r,d=[read(folder/(z+'.json')) for z in ['clip','reward','distance']]
        for name,cfg in cfgs.items():
            meta=read(folder/(name+'.json'))
            rows.append(dict(id=row['id'],seed=row['seed'],name=name,n=cfg['n'],k=cfg['k'],initial=meta['initial'],clip=c[name],reward=r[name],**d[name]))
    csvwrite(SMALL/f'raw_{group}_{stage}.csv',rows)
