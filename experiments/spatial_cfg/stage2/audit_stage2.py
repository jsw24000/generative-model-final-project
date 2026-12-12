"""Artifact audit independent of the experiment loops."""
from .common import *
import pandas as pd
from PIL import Image
import io
import unittest
import importlib.metadata
from datetime import datetime


def run(session):
    expected={'e8_offline','e4_input','e5_mechanism','e6_context','e6_sensitive','components','context_u','correctness','e7_collect','e7_fit','e7_evaluate','e7_contexts','closed_run','closed_benchmark','closed_native_baseline','evaluation','analysis'}
    for name in expected:
        status=json.loads((DEST/f'{name}_status.json').read_text())
        assert status['status']=='complete',(name,status)
        assert status['sources_unchanged']
        assert status['torch_threads']==2 and status['torch_interop_threads']==1
    original=json.loads((DEST/'config.json').read_text())['sources_before']
    assert original==sources(),'Immutable sources differ from initial snapshot'
    old_audit=json.loads((OLD/'independent_audit.json').read_text())
    versions={name:importlib.metadata.version(name) for name in old_audit['versions']}
    assert versions==old_audit['versions'],'Baseline dependency versions changed'
    stage2_start=datetime.fromisoformat(json.loads((DEST/'config.json').read_text())['created_utc'].replace('Z','+00:00')).timestamp()
    old_latest_mtime=max(p.stat().st_mtime for p in OLD.rglob('*') if p.is_file())
    assert old_latest_mtime<stage2_start,'Stage1 artifact was written during Stage2'
    layers=pd.concat([pd.read_csv(p) for p in (DEST/'mechanism').glob('*/layers.csv')])
    assert len(layers)==12*20*28
    assert layers.groupby('id').size().eq(560).all()
    assert layers.layer.nunique()==28 and layers.step.nunique()==20
    assert layers.decomposition_linf.max()<1e-3,layers.decomposition_linf.max()
    for c in layers.select_dtypes('number'):
        assert torch.isfinite(torch.tensor(layers[c].values)).all(),c
    splits=json.loads((DEST/'e7_training.json').read_text())
    sets=[set(splits[k]) for k in ['train_ids','validation_ids','test_coco_ids']]
    assert [len(x) for x in sets]==[30,5,15]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    assert len(list((DEST/'features').glob('*.pt')))==66
    for p in (DEST/'features').glob('*.pt'):
        for x in torch.load(p,weights_only=True).values():assert tuple(x.shape)==(20,4096,16)
    assert len(list((DEST/'offline').glob('*/temporal.csv')))==66
    checks=json.loads((DEST/'e6_correctness.json').read_text());assert checks['full_support_passed']
    assert json.loads((DEST/'numerical_controls.json').read_text())['passed']
    p4=pd.read_csv(DEST/'e4_input.csv')
    assert p4.fp32_projection_linf.dropna().max()<1e-4
    controlled=p4[p4.method=='P3_oracle_iid_noise_corrected']
    assert len(controlled)==18
    assert controlled.corrected_noise_variance.between(.85,1.15).all()
    native=[];cache_records=0;images=0
    for row in MECHANISM:
        folder=DEST/'samples'/row['id']
        assert len(list(folder.glob('*.png'))) in [32,34]
        control=json.loads((folder/'native_control.json').read_text());assert control['native_stage1_final_latent_linf']==0
        native.append(row['id'])
        for p in folder.glob('*.png'):
            with Image.open(p) as img:assert img.size==(1024,1024);img.verify()
            images+=1
        for p in folder.glob('*.json'):
            d=json.loads(p.read_text())
            if 'method' not in d:continue
            assert not d['teacher_history_loaded']
            if d['method'] in ['cache','extrapolate','scaled_cache','residual_matched','residual_asym']:
                for r in d['steps']:
                    if r['full_cfg']:assert r['last_refresh']==r['step']
                    else:assert r['last_refresh']<r['step']
                cache_records+=1
    quality=pd.read_csv(DEST/'paired_metrics.csv');assert len(quality)==images
    assert quality[['ssim_256','lpips_vgg_256','clip_cosine']].notna().all().all()
    assert quality.clip_cosine.between(-1,1).all()
    recovery=pd.read_csv(DEST/'e7_all.csv')
    band_sum=recovery[['low_error_energy_over_g','mid_error_energy_over_g','high_error_energy_over_g']].sum(axis=1)
    assert ((band_sum-recovery.relative_l2**2).abs()/(1+recovery.relative_l2**2)).max()<1e-5
    perf=json.loads((DEST/'performance.json').read_text())
    assert len(perf['records'])==40
    assert perf['native_full_reference_verified']
    expansion=DEST/'expansion_confirmation.json' if (DEST/'expansion_confirmation.json').exists() else DEST/'expansion_selection.json'
    expanded_images=0
    if expansion.exists():
        chosen=json.loads(expansion.read_text())
        if chosen['selected']:
            assert len(chosen['independent_holdout_ids'])==44
            eq=pd.read_csv(DEST/'expanded_metrics.csv')
            assert len(eq)==50*(1+len(chosen['selected']))
            assert eq.groupby('variant').size().eq(50).all()
            for path in (DEST/'expanded').glob('*/*.png'):
                with Image.open(path) as im:assert im.size==(1024,1024);im.verify()
                expanded_images+=1
            assert expanded_images==50*len(chosen['selected'])
    assert all(len(r['pipeline_seconds'])==5 and min(r['pipeline_seconds'])>0 for r in perf['records'])
    resources=pd.concat([pd.read_csv(p) for p in DEST.glob('resources_*.csv')])
    assert resources.available_kib.min()>.2*resources.total_kib.max()
    # Match the PREDECLARED sustained-pressure rule. One isolated whole-host
    # swap-in burst is different from three consecutive five-second intervals.
    maximum_pressure_run=0
    for path in DEST.glob('resources_*.csv'):
        run=0
        for _,r in pd.read_csv(path).iterrows():
            danger=r.host_cpu_percent>92 or r.available_kib<r.total_kib*.2 or r.swap_in_pages_s+r.swap_out_pages_s>100
            run=run+1 if danger else 0;maximum_pressure_run=max(maximum_pressure_run,run)
    assert maximum_pressure_run<3,'Sustained host pressure exceeded stopping threshold'
    output=io.StringIO()
    suite=unittest.defaultTestLoader.discover(str(REPO/'experiments/spatial_cfg/stage2/tests'))
    tests=unittest.TextTestRunner(stream=output,verbosity=2).run(suite)
    (DEST/'unit_tests.txt').write_text(output.getvalue())
    assert tests.wasSuccessful()
    report={'status':'passed','mechanism_rows':len(layers),'features':66,'feature_dimension':16,
        'unit_tests':tests.testsRun,'unit_test_failures':len(tests.failures),'unit_test_errors':len(tests.errors),
        'images':images,'native_exact_trajectories':native,'actual_cache_audits':cache_records,
        'expanded_images_including_reused':expanded_images,
        'performance_config_prompt_pairs':len(perf['records']),'split_sizes':[30,5,15],
        'immutable_sources_unchanged':True,'baseline_site_packages_changed':False,
        'baseline_versions':versions,'stage1_artifacts_not_written':True,
        'stage1_latest_file_mtime':old_latest_mtime,
        'separate_evaluation_packages_installed':['open_clip_torch==2.32.0','timm==1.0.15'],
        'max_decomposition_linf':float(layers.decomposition_linf.max()),
        'max_host_cpu_percent':float(resources.host_cpu_percent.max()),
        'max_process_cpu_percent':float(resources.process_cpu_percent.max()),
        'max_threads':int(resources.threads.max()),'peak_rss_gib':float(resources.rss_kib.max()/1024**2),
        'minimum_available_ram_gib':float(resources.available_kib.min()/1024**2),
        'max_swap_in_pages_s':float(resources.swap_in_pages_s.max()),'max_swap_out_pages_s':float(resources.swap_out_pages_s.max()),
        'maximum_consecutive_pressure_intervals':maximum_pressure_run,'pressure_stop_intervals':3,
        'resource_poll_seconds':5,'rss_peak_is_sampled':True,
        'source_hashes_stage2':{str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (REPO/'experiments/spatial_cfg/stage2').rglob('*.py')}}
    dump(DEST/'independent_audit.json',report);dump(SMALL/'independent_audit.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    with Session('audit') as session:run(session)
