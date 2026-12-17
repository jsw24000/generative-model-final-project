from .base import *
def run(g):
    manifests=[OLD/'config.json',DEST.parent/'smoke_20261210_v1/config.json',DEST.parent/'stage2_20261212_v1/config.json',DEST.parent/'stage3_20261213_v1/split_manifest.json',ST4/'split.json',ST4/'fresh.json',ROOT/'outputs/coco_smoke/run.json']
    import re
    seen={42,73,74};sources={}
    for p in manifests:
        ids={int(i) for i in re.findall(r'(?:image_id"\s*:\s*|coco_)(\d+)',p.read_text())}
        sources[str(p)]=[sha256(p),len(ids)];seen.update(ids)
    for folder in DEST.parent.glob('*_v1'):
        if folder!=DEST:seen.update(int(p.name[5:]) for p in folder.rglob('coco_*') if p.name[5:].isdigit())
    data=ROOT/'datasets/coco2014/prompts/coco2014_val_30000_seed42.jsonl'
    pool={}
    for line in data.open():
        r=json.loads(line);i=r['image_id']
        if i not in seen:pool.setdefault(i,dict(r,id=f'coco_{i:012d}',group='coco'))
    rows=random.Random(SEED).sample(list(pool.values()),150)
    assert [r['id'] for r in train]==sorted(r['id'] for r in read(ST4/'split.json') if r['split']=='fit')
    dump(SMALL/'split.json',dict(seed=SEED,fit=train,dev=rows[:30],test=rows[30:],diag=diag,prior=sorted(seen),sources=sources,pool_hash=sha256(data)))
    dump(SMALL/'rules.json',dict(conservative=[-.002,-.05],aggressive=[-.005,-.10],tie=.02,bootstrap=10000,seed=SEED,high_fidelity=1.1,diagnostic='min max normalized loss',order='fast within 2%, then reward, negative CLIP loss, simplicity; deployment uses CLIP drop rate then simplicity',simplicity='Full Cutoff AltZero Cache2 Extrapolate2 Uhalf P2 F0 F2 F1 P3',task=sha256(REPO/'PixArt_Stage5_Codex.md'),split=sha256(SMALL/'split.json'),sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),initial='main; only untracked PixArt_Stage5_Codex.md'))
    from diffusers import DPMSolverMultistepScheduler
    man=read(ROOT/'manifests/model.json')
    sch=DPMSolverMultistepScheduler.from_pretrained(man['path'],subfolder='scheduler',local_files_only=True)
    assert sch.config.solver_order==2 and sch.config.solver_type=='midpoint' and not sch.config.use_karras_sigmas and sch.config.algorithm_type=='dpmsolver++'
    sched={}
    for n in [7,8,9,10,11,12,14,20]:
        sch.set_timesteps(n)
        assert sch.sigmas[-1]==0
        sched[n]=dict(t=sch.timesteps.tolist(),sigmas=sch.sigmas.tolist(),order=[1]+[2]*(n-2)+[1])
    dump(SMALL/'solver.json',dict(grids=sched,config=json.loads(sch.to_json_string().replace('-Infinity','"-Infinity"')),model=man['revision'],weights={f['path']:f['sha256'] for f in man['files']}))
    assert sha256(PRE/'coeff.json')==read(ST4/'freeze.json')['coeff_sha256']
    for name in ['ImageReward.pt','med_config.json','reward.whl']:
        if not (DEST/name).exists():(DEST/name).symlink_to(PRE/name)
    print(len(seen),len(pool))
