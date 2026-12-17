from ..stage5.base import *
from ..stage5.online import sample as original,gen,coeff
from ..stage2.model import native,encode
LAST=DEST.parent/'stage5_20261217_v1'
OLD5=SMALL.parent/LAST.name
SEED=61017
def split5():return read(SMALL/'split.json')
def plans(stage):return read(SMALL/'configs.json')[stage]
def spatial(score=4,res=False,p=.5,a=4,b=24,n=12,skip=()):
    return dict(**plan(n),score=score,res=res,p=p,a=a,b=b,skip=list(skip))
def groups(x):
    return x.reshape(-1,32,2,32,2,x.shape[-1]).permute(0,1,3,2,4,5).reshape(len(x),1024,4,-1)
def var(x):
    v=groups(x.float())
    return (v-v.mean(2,keepdim=True)).square().sum(-1).mean(2)
def rank(x):return x.argsort(-1).argsort(-1).float()/1023
def score(h,i,rng):
    u,c=h[:1],h[1:]
    if i==0:return torch.rand((1,1024),generator=rng,device=h.device)
    if i==1:return var(c)
    if i==5:return var(u)
    d=c.float()-u.float()
    if i==2:return groups(d).square().sum(-1).mean(2)
    if i==3:return var(d)
    return rank(var(c))+rank(var(d))
def rng6(row,t):return torch.Generator('cuda').manual_seed(SEED+row['seed']*31+t)
def subset(group,stage):return split5()[group][:{'pilot':6,'risk':4,'expand':6}.get(stage)]
def hashes():
    files=[*Path(__file__).parent.glob('*.py'),*Path(__file__).parent.glob('*.sh'),*[SMALL/k for k in ['split.json','protocol.json','configs.json','fit10.json','fit12.json','eval.json']]]
    return {**sources(),**{p.name:sha256(p) for p in files},'stage4_coeff':sha256(PRE/'coeff.json'),**{str(p.relative_to(REPO)):sha256(p) for p in Path(__file__).parents[1].glob('stage[1-5]/*.py')}}
