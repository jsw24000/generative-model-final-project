"""Stage 2 paired evaluation plus isolated ImageReward inference."""
from .common import *
from ..stage2.evaluate_images import clip_load,image_tensor,ssim,Image,BERTDIR
import sys,zipfile,urllib.request,gc

WHEEL='https://files.pythonhosted.org/packages/ea/df/b2e66a6f93494ac43d2cfb77475e0321e062b765ec35a368a07decf22a1d/image_reward-1.5-py3-none-any.whl'
HF='https://huggingface.co/THUDM/ImageReward/resolve/5736be03b2652728fb87788c9797b0570450ab72/'
def get(guard,name,url,size,digest):
    p=DEST/name
    tmp=p.with_suffix('.part')
    if not p.exists():
        n=tmp.stat().st_size if tmp.exists() else 0
        req=urllib.request.Request(url,headers={'Range':f'bytes={n}-'} if n else {})
        with urllib.request.urlopen(req,timeout=45) as src,tmp.open('ab') as dst:
            assert not n or src.status==206
            while chunk:=src.read(2**20):
                guard.check();dst.write(chunk)
                assert dst.tell()<=size
        tmp.replace(p)
    h=hashlib.sha256() if len(digest)==64 else hashlib.sha1(b'blob 485\0')
    with p.open('rb') as f:
        while chunk:=f.read(2**20):h.update(chunk)
    assert h.hexdigest()==digest,name
    return p

def reward(guard):
    wheel=get(guard,'reward.whl',WHEEL,2**22,'b4917a680c3caa68a1ce3847cebab3ae6d5b4c409d7f8804f537b9d42662cf12')
    with zipfile.ZipFile(wheel) as z:
        for module in ['ImageReward','models/BLIP/med','models/BLIP/vit','models/BLIP/blip','models/BLIP/blip_pretrain']:
            p=DEST/'ImageReward'/(module+'.py');p.parent.mkdir(parents=True,exist_ok=True)
            src=z.read('ImageReward/'+module+'.py').decode()
            src=src.replace("from_pretrained('bert-base-uncased')",f"from_pretrained('{BERTDIR}',local_files_only=True)")
            src=src.replace('from fairscale.nn.checkpoint.checkpoint_activations import checkpoint_wrapper','def checkpoint_wrapper(*args): raise RuntimeError("training disabled")')
            src=src.replace('PreTrainedModel,\n    apply_chunking_to_forward,','PreTrainedModel,\n)\nfrom transformers.pytorch_utils import (\n    apply_chunking_to_forward,')
            p.write_text(src)
    sys.path.insert(0,str(DEST))
    from ImageReward.ImageReward import ImageReward
    config=get(guard,'med_config.json',HF+'med_config.json',485,'0ffad0a6f3c2f9f11b8faa84529d9860bb70327a')
    model=ImageReward(str(config),device='cuda')
    path=get(guard,'ImageReward.pt',HF+'ImageReward.pt',1786880927,'d71dc8d4912bc633c06ab8ef1ef6a81e8199d4369f14b47b29baf1d19de561f6')
    keys=model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=False)
    dump(SMALL/'reward_load.json',dict(missing=keys.missing_keys,extra=keys.unexpected_keys,source=HF))
    assert not set(keys.missing_keys).intersection(dict(model.named_parameters()))
    return model.eval().requires_grad_(False).cuda()

def run(guard,*groups):
    import lpips
    rows={r['id']:r for r in ROWS}
    if (SMALL/'fresh.json').exists():rows.update({r['id']:r for r in read(SMALL/'fresh.json')})
    jobs=[]
    for group in groups:
        for folder in sorted((DEST/'images'/group).iterdir()):
            row=rows[folder.name]
            ref=folder/'full20.png'
            if not ref.exists():ref=OLD/'samples'/row['id']/'baseline.png'
            assert ref.exists()
            jobs.append((row,folder,ref))
    perceptual=lpips.LPIPS(net='vgg',verbose=False).eval().cuda().requires_grad_(False)
    clip,transform,tokenizer=clip_load()
    for row,folder,ref in jobs:
        reference=image_tensor(ref)
        text=clip.encode_text(tokenizer([row['prompt']]).cuda(),normalize=True)
        for p in [ref]+sorted(folder.glob('*.png')):
            guard.cool()
            name='full20' if p==ref else p.stem
            out=folder/'scores'/(name+'.json')
            if out.exists():continue
            candidate=image_tensor(p)
            feat=clip.encode_image(transform(Image.open(p).convert('RGB'))[None].cuda(),normalize=True)
            dump(out,dict(id=row['id'],group=row['group'],method=name,ssim=ssim(reference,candidate),
                lpips=scalar(perceptual(reference.cuda()*2-1,candidate.cuda()*2-1)),clip=scalar((feat*text).sum()),path=str(p)))
        print('clip',folder)
    del clip,perceptual
    gc.collect();torch.cuda.empty_cache();guard.check()
    if not (DEST/'reward_unavailable.json').exists():
        try:
            model=reward(guard)
            for row,folder,ref in jobs:
                for p in sorted((folder/'scores').glob('*.json')):
                    guard.cool();r=read(p)
                    if 'reward' not in r:
                        r['reward']=float(model.score(row['prompt'],r['path']));dump(p,r)
                print('reward',folder)
        except Exception as e:
            import traceback
            traceback.print_exc();guard.check()
            dump(DEST/'reward_unavailable.json',dict(error=repr(e)))
            if isinstance(e,torch.cuda.OutOfMemoryError):raise
    for group in groups:
        csvwrite(DEST/(group+'.csv'),[read(p) for p in sorted((DEST/'images'/group).glob('*/scores/*.json'))])
