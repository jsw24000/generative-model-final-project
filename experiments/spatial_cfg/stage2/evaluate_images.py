"""Separate image-evaluation process; never runs alongside the generator."""
from .common import *
import importlib.metadata
import numpy as np
from PIL import Image

CLIPDIR=Path('/home/3dsm/.cache/huggingface/hub/models--UCSC-VLAA--ViT-L-16-HTxt-Recap-CLIP/snapshots/445500e40a7d73d3f9fde2538c18f7799cc54802')
BERTDIR=Path('/home/3dsm/.cache/huggingface/hub/models--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594')


def clip_load():
    import open_clip
    from open_clip.tokenizer import HFTokenizer
    config=json.loads((CLIPDIR/'open_clip_config.json').read_text())
    open_clip.factory._MODEL_CONFIGS['stage2_recap']=config['model_cfg']
    prep=config['preprocess_cfg']
    model,_,transform=open_clip.create_model_and_transforms('stage2_recap',
        pretrained=str(CLIPDIR/'open_clip_pytorch_model.bin'),precision='fp32',device='cuda',
        image_mean=prep['mean'],image_std=prep['std'],image_interpolation=prep['interpolation'],
        image_resize_mode=prep['resize_mode'])
    tokenizer=HFTokenizer(str(BERTDIR),context_length=128,strip_sep_token=True,local_files_only=True)
    return model.eval().requires_grad_(False),transform,tokenizer


def image_tensor(path):
    img=Image.open(path).convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(img).copy()).permute(2,0,1)[None].float()/255


def ssim(a,b):
    x=torch.arange(11,dtype=torch.float32)-5;window=torch.exp(-x.square()/(2*1.5**2));window/=window.sum()
    kernel=(window[:,None]*window[None,:])[None,None].repeat(3,1,1,1)
    ma=F.conv2d(a,kernel,groups=3);mb=F.conv2d(b,kernel,groups=3)
    va=F.conv2d(a*a,kernel,groups=3)-ma*ma;vb=F.conv2d(b*b,kernel,groups=3)-mb*mb
    cov=F.conv2d(a*b,kernel,groups=3)-ma*mb
    return scalar((((2*ma*mb+.01**2)*(2*cov+.03**2))/((ma*ma+mb*mb+.01**2)*(va+vb+.03**2))).mean())


def run(session,smoke=False,expanded=False):
    import lpips
    checkpoint=ROOT/'cache/torch/hub/checkpoints/vgg16-397923af.pth'
    assert checkpoint.exists(),'Existing local VGG checkpoint required'
    perceptual=lpips.LPIPS(net='vgg',verbose=False).eval().cuda().requires_grad_(False)
    clip,transform,tokenizer=clip_load();records=[]
    selected_rows=[r for r in ROWS if r['group']=='coco'] if expanded else MECHANISM[:1] if smoke else MECHANISM
    for ri,row in enumerate(selected_rows):
        session.check();refpath=OLD/'samples'/row['id']/'baseline.png';reference=image_tensor(refpath)
        text_features=clip.encode_text(tokenizer([row['prompt']]).cuda(),normalize=True)
        paths=[refpath] if smoke else [refpath]+sorted((DEST/'expanded'/row['id']).glob('*.png')) if expanded else sorted((DEST/'samples'/row['id']).glob('*.png'))
        for path in paths:
            candidate=image_tensor(path)
            image_features=clip.encode_image(transform(Image.open(path).convert('RGB'))[None].cuda(),normalize=True)
            score=scalar((image_features*text_features).sum())
            records.append({**identity(row),'variant':'full_k1_all' if expanded and path==refpath else path.stem,
                'screen_group':'screen' if row['id'] in {r['id'] for r in MECHANISM[:6]} else 'holdout',
                'ssim_256':ssim(reference,candidate),
                'lpips_vgg_256':scalar(perceptual(reference.cuda()*2-1,candidate.cuda()*2-1)),
                'clip_cosine':score,'pixel_std':scalar(candidate.std()),'path':str(path)})
        csvwrite(DEST/('expanded_metrics.csv' if expanded else 'evaluation_smoke.csv' if smoke else 'paired_metrics.csv'),records)
        print(f'Image evaluation {ri+1}/{len(selected_rows)}',flush=True)
    dump(DEST/'evaluation_protocol.json',{'lpips':'VGG, lpips 0.1.4, RGB Lanczos 256',
        'ssim':'Gaussian 11x11 sigma1.5 valid population variance C1=.01^2 C2=.03^2 at256',
        'clip_model':'UCSC-VLAA/ViT-L-16-HTxt-Recap-CLIP','clip_revision':'445500e40a7d73d3f9fde2538c18f7799cc54802',
        'clip_local_weights':str(CLIPDIR/'open_clip_pytorch_model.bin'),
        'clip_preprocess':json.loads((CLIPDIR/'open_clip_config.json').read_text())['preprocess_cfg'],
        'clip_resolution':224,'clip_text_context':128,'clip_precision':'FP32','clip_score':'raw L2-normalized cosine, NOT scaled paper CLIPScore',
        'evaluator_env':os.sys.executable,'dependencies':{k:importlib.metadata.version(k) for k in ['open_clip_torch','timm','torch','torchvision','transformers','lpips']},
        'models_downloaded':False,'baseline_environment_modified':False,
        'interpretation':'LPIPS/SSIM are paired similarity; CLIP indicates broad text alignment, not reliable counts/OCR.'})


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--expanded',action='store_true');a=p.parse_args()
    with Session('expanded_evaluation' if a.expanded else 'evaluation_smoke' if a.smoke else 'evaluation') as session,torch.inference_mode():run(session,a.smoke,a.expanded)
