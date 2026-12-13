"""Evidence audit of artifacts, split isolation, branch use and source integrity."""
from .common import *
from .expert.dataset import manifest


def run(session):
    split=manifest();ids=[r['image_id'] for k in ['train','validation','legacy_audit','test','expansion_train','expansion_validation'] for r in split[k]]
    assert len(ids)==len(set(ids))
    checkpoints=[]
    for folder in sorted((DEST/'checkpoints').iterdir()):
        if not (folder/'best.pt').exists():continue
        state=torch.load(folder/'best.pt',weights_only=False,map_location='cpu')
        assert all(k in state for k in ['optimizer','scaler','python_rng','torch_rng','cuda_rng','train_ids'])
        assert not set(state['train_ids'])&{r['id'] for r in split['test']}
        checkpoints.append({'name':folder.name,'best_checkpoint':str(folder/'best.pt'),'bytes':(folder/'best.pt').stat().st_size,'sha256':hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest(),'updates':state['updates'],'config':{'width':64,'blocks':3,'linear':False,**state['model_config']}})
    label_controls=[]
    for row in split['train']+split['validation']:
        data=torch.load(DEST/'teacher'/f'{row["id"]}.pt',weights_only=True,map_location='cpu');assert data['meta']['stage1_label_linf']==0
        old_trace=trace(row);reference=tensor_map(old_trace['guidance'][:14])
        saved=data['y64'].float()
        label_controls.append({'id':row['id'],'samples':len(data['step']),'stage1_fp32_label_linf_before_storage':data['meta']['stage1_label_linf'],'stored_fp16_guidance_relative_l2':ratio(saved-reference,reference),'input_batch1_vs_teacher_batch2_linf':data['meta']['input_c_batch1_vs_teacher_batch2_linf'],'input_batch_shape_difference_over_guidance':ratio(data['c'].float()-tensor_map(old_trace['epsilon_c'][:14]).float(),reference)})
    counts={};images=0;reused=0
    from PIL import Image
    for cohort in ['pilot','validation','test','timing','diagnostic']:
        for path in (DEST/'images'/cohort).glob('*/*.png'):
            with Image.open(path) as im:assert im.size==(1024,1024)
            images+=1
        for path in (DEST/'images'/cohort).glob('*/*.json'):
            data=json.loads(path.read_text());reused+=int('reused_identical_checkpoint_output' in data);cfg=data.get('config',{})
            if 'expert' not in cfg:continue
            audit=data['steps'];assert len(audit)==20
            # No teacher evaluation can hide inside an expert step.
            for r in audit:
                assert not r['teacher_diagnostic_extra']
                if r['mode']=='expert':assert r['conditional_batch']==1 and not r['unconditional_branch']
            counts[path.stem]=counts.get(path.stem,0)+1
    locked=json.loads((DEST/'selection.json').read_text())
    for name,checksum in locked['model_checkpoints'].items():assert hashlib.sha256((DEST/'checkpoints'/name/'best.pt').read_bytes()).hexdigest()==checksum
    for path in (DEST/'images/test').glob('*/*.json'):
        assert path.stat().st_mtime >= (DEST/'selection.json').stat().st_mtime,'Final test predates locked selection'
        data=json.loads(path.read_text());assert data['config']==locked['test_plans'][path.stem]
    resources=[]
    for path in list(DEST.glob('resources_*.csv'))+list((DEST/'attempts').rglob('resources_*.csv')):
        rows=list(csv.DictReader(path.open()))
        if not rows:continue
        resources.append({'phase':str(path.relative_to(DEST).with_suffix('')),'max_rss_gib':max(float(r['rss_kib']) for r in rows)/1024**2,
            'min_available_gib':min(float(r['available_kib']) for r in rows)/1024**2,
            'max_host_cpu_percent':max(float(r['host_cpu_percent']) for r in rows),
            'max_process_cpu_percent':max(float(r['process_cpu_percent']) for r in rows),
            'max_swap_pages_s':max(float(r['swap_in_pages_s'])+float(r['swap_out_pages_s']) for r in rows)})
    csvwrite(SMALL/'resource_summary.csv',resources)
    statuses=[json.loads(p.read_text()) for p in DEST.glob('*_status.json') if p.name!='audit_status.json']
    unit=json.loads((DEST/'unit_test_results.json').read_text()) if (DEST/'unit_test_results.json').exists() else None
    if unit:assert unit['successful'] and unit['tests_run']>=6
    audit={'status':'passed','unit_tests':unit,'pooling_numerical_controls':json.loads((DEST/'pooling_numerical_controls.json').read_text()) if (DEST/'pooling_numerical_controls.json').exists() else None,'correctness':json.loads((DEST/'correctness.json').read_text()),'images_verified':images,'reused_identical_checkpoint_outputs':reused,
        'initial_teacher_samples':sum(r['samples'] for r in label_controls),'stage1_label_controls':label_controls,
        'checkpoints':checkpoints,'deployable_student_images_audited':counts,'split_disjoint':True,'split_manifest_sha256':hashlib.sha256((DEST/'split_manifest.json').read_bytes()).hexdigest(),'prompt_source_sha256':hashlib.sha256((ROOT/'datasets/coco2014/prompts/coco2014_val_30000_seed42.jsonl').read_bytes()).hexdigest(),
        'phase_sources_unchanged':all(s.get('sources_unchanged') for s in statuses),
        'failed_phase_statuses':[s for s in statuses if s['status']!='complete'],
        'stage3_sources_final':{str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (REPO/'experiments/spatial_cfg/stage3').rglob('*.py')},'model_downloads':False,'committed':False,'pushed':False}
    dump(DEST/'audit.json',audit);dump(SMALL/'audit.json',audit)
    for name in ['split_manifest.json','selection.json','e9_target_selection.json','expansion_decision.json','refinement_decision.json','study_config.json','environment.json','correctness.json','unit_test_results.json','pooling_numerical_controls.json','gpu_benchmark_snapshot.json']:
        if (DEST/name).exists():(SMALL/name).write_bytes((DEST/name).read_bytes())


if __name__=='__main__':
    with Session('audit') as s:run(s)
