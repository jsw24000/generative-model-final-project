from .base import *
def run(g):
    old=read(OLD5/'split.json')
    seen=set(old['prior'])|{r['image_id'] for k in ['fit','dev','test'] for r in old[k]}
    rows={}
    for line in (ROOT/'datasets/coco2014/prompts/coco2014_val_30000_seed42.jsonl').open():
        r=json.loads(line);i=r['image_id']
        if i not in seen:rows.setdefault(i,dict(r,id=f'coco_{i:012d}',group='coco'))
    chosen=random.Random(SEED).sample(list(rows.values()),160)
    extra=['A sharp portrait of an elderly violinist, face and both hands in focus against a blurred garden.','A Gothic cathedral with intricate stone windows behind a busy town square.','A tiny brass key on a plain blue book in front of a distant mountain lake.']
    diagnostics=old['diag']+[dict(id=f'extra{i}',seed=66100+i,prompt=p,group='diagnostic') for i,p in enumerate(extra)]
    dump(SMALL/'split.json',dict(seed=SEED,prior=sorted(seen),fit=old['fit'],dev=old['dev'],valid=chosen[:40],test=chosen[40:],diag=diagnostics))
    for k in ['ImageReward.pt','reward.whl','med_config.json']:
        if not (DEST/k).exists():(DEST/k).symlink_to((LAST/k).resolve())
    core={**{f'Full{n}':plan(n) for n in [20,12,10,9,8]},**{f'S{i}A':spatial(i) for i in range(5)},'S4B':spatial(res=True)}
    dump(SMALL/'configs.json',dict(pilot=core))
    dump(SMALL/'protocol.json',dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),split=sha256(SMALL/'split.json'),solver=read(OLD5/'solver.json'),conservative=[-.002,-.05],aggressive=[-.005,-.10],bootstrap=10000,seed=SEED,selection='Rank by maximum normalized mean loss vs Full20, then LPIPS, prefer simpler ties. Validate on 40 then freeze.'))
    for n,k in [(12,10),(12,8),(10,8)]:
        q=sum(np.array(read(LAST/f'gram{n}'/(r['id']+'.json'))['gram']).sum(0) for r in old['fit'])
        path=SMALL/f'fit{n}.json'
        w=read(path) if path.exists() else {}
        for t in range(k,n):w[f'P2_{t}_{k-1}']=[q[t,k-1]/q[k-1,k-1]]
        dump(path,w)
    print(len(seen))
