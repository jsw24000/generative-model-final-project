"""Serial local-weight evaluator, same image protocol as Stage 2."""
from .common import *
from ..stage2.evaluate_images import clip_load,image_tensor,ssim,Image


def run(session,cohort):
    import lpips
    os.environ['TORCH_HOME']=str(ROOT/'cache/torch')
    perceptual=lpips.LPIPS(net='vgg',verbose=False).eval().cuda().requires_grad_(False)
    clip,transform,tokenizer=clip_load()
    split=json.loads((DEST/'split_manifest.json').read_text())
    rows=PILOT if cohort=='pilot' else split['validation'][:2] if cohort=='timing' else split[cohort]
    path=DEST/f'metrics_{cohort}.csv'
    records=list(csv.DictReader(path.open())) if path.exists() else []
    done={(r['id'],r['variant']) for r in records}
    for ri,row in enumerate(rows):
        session.check();folder=DEST/'images'/cohort/row['id'];refpath=folder/'full20.png'
        if not refpath.exists():continue
        reference=image_tensor(refpath)
        text=clip.encode_text(tokenizer([row['prompt']]).cuda(),normalize=True)
        for image_path in sorted(folder.glob('*.png')):
            if (row['id'],image_path.stem) in done:continue
            candidate=image_tensor(image_path)
            feat=clip.encode_image(transform(Image.open(image_path).convert('RGB'))[None].cuda(),normalize=True)
            records.append({**identity(row),'variant':image_path.stem,'cohort':cohort,
                'ssim_256':ssim(reference,candidate),
                'lpips_vgg_256':scalar(perceptual(reference.cuda()*2-1,candidate.cuda()*2-1)),
                'clip_cosine':scalar((feat*text).sum()),'path':str(image_path)})
        csvwrite(path,records)
        print(f'Evaluate {cohort} {ri+1}/{len(rows)}',flush=True)
    dump(DEST/'evaluation_protocol.json',{'reused_stage2_evaluator':True,'lpips':'VGG 0.1.4 RGB Lanczos 256',
        'ssim':'Gaussian11 sigma1.5 valid at256','clip':'UCSC-VLAA/ViT-L-16-HTxt-Recap-CLIP FP32 raw cosine',
        'clip_revision':'445500e40a7d73d3f9fde2538c18f7799cc54802','models_downloaded':False,
        'clip_limitations':'not a count, spatial relation or OCR evaluator','lpips_limitations':'paired fidelity, not absolute quality'})

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('cohort');a=p.parse_args()
    with Session('evaluate_'+a.cohort) as s,torch.inference_mode():run(s,a.cohort)
