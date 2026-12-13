"""Prompt-sharded dataset; one CPU shard loaded at a time, no worker processes."""
from ..common import *
import random


def manifest():
    path=DEST/'split_manifest.json'
    if path.exists():return json.loads(path.read_text())
    coco=[r for r in ROWS if r['group']=='coco']
    rng=random.Random(20261213);rng.shuffle(coco)
    source=ROOT/'datasets/coco2014/prompts/coco2014_val_30000_seed42.jsonl'
    seen={r['image_id'] for r in coco};new=[]
    for line in source.read_text().splitlines():
        r=json.loads(line)
        if r['image_id'] in seen:continue
        seen.add(r['image_id']);new.append({**r,'id':f'coco_{r["image_id"]:012d}','base_id':f'coco_{r["image_id"]:012d}','group':'coco'})
    rng.shuffle(new)
    out={'seed':20261213,'group_key':'COCO image_id; one caption/seed per group',
        'train':coco[:30],'validation':coco[30:40],'legacy_audit':coco[40:],
        'test':new[:60],'expansion_train':new[60:460],'expansion_validation':new[460:505],
        'diagnostic':[r for r in ROWS if r['group']=='diagnostic'],
        'warning':'All 50 old COCO prompts were observed in Stages1/2; only test is new final holdout'}
    groups=[{r['image_id'] for r in out[k]} for k in ['train','validation','legacy_audit','test','expansion_train','expansion_validation']]
    assert sum(map(len,groups))==len(set.union(*groups))
    dump(path,out);return out


class PromptShards:
    def __init__(self,rows):self.rows=rows
    def load(self,row):return torch.load(DEST/'teacher'/f'{row["id"]}.pt',weights_only=True,map_location='cpu',mmap=True)
    def batch(self,data,indices,model):
        q=model.q;layer=model.layer
        key=f'h{layer}_64' if q==64 else f'h{layer}_32'
        h=data[key][indices].cuda() if model.inputs in ['hidden','all'] else None
        return (h,data['x'][indices].cuda(),data['c'][indices].cuda(),data['t'][indices].cuda(),data['step'][indices].cuda()),data[f'y{q}'][indices].cuda().float()
