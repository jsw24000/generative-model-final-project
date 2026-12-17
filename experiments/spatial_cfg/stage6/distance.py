from .evaluate import *
from .statistics6 import speeds
def run(g):
    import lpips
    model=lpips.LPIPS(net='vgg',verbose=False).eval().cuda().requires_grad_(False)
    sp=speeds('test')
    for group in ['test','diag']:
        rows=[]
        for row in split5()[group]:
            folder=DEST/'images'/group/row['id']
            out=folder/'detail.json'
            if not out.exists():
                data=[]
                def get(k,crop):
                    p=folder/(k+'.png')
                    if not crop:return image_tensor(p)
                    a=np.asarray(Image.open(p).convert('RGB'))[384:640,384:640].copy()
                    return torch.from_numpy(a).permute(2,0,1)[None].float()/255
                for name,c in plans('test').items():
                    for crop in range(1+(group=='diag')):
                        a=get(name,crop)
                        for ref in ([sp.at[name,'near']] if not crop else set([sp.at[name,'near'],f"Full{c['n']}",'Full20'])):
                            g.cool();b=get(ref,crop)
                            data.append(dict(id=row['id'],name=name,base=ref,crop=crop,lpips=scalar(model(a.cuda()*2-1,b.cuda()*2-1)),ssim=ssim(a,b)))
                dump(out,data)
            rows.extend(read(out))
        pd.DataFrame(rows).to_csv(SMALL/f'detail_{group}.csv',index=False)
