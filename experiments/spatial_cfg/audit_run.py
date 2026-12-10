"""Independent completion/integrity audit, separate from progress counters."""
import argparse
import importlib.metadata as metadata
import inspect
import math
import json
import subprocess
import sys
from pathlib import Path
import torch
from PIL import Image
from .core.runtime import setup, write_json, REPO, sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
    root=setup();dest=root/'outputs/spatial_cfg'/a.run;config=json.loads((dest/'config.json').read_text())
    required=['collection_complete','e1_complete','e2_complete','e3_same_state_complete','e3_closed_complete','performance','analysis_complete','suite_complete']
    for name in required:assert json.loads((dest/f'{name}.json').read_text())['status']=='complete',name
    if (dest/'phase_controls_complete.json').exists():
        assert json.loads((dest/'phase_controls_complete.json').read_text())['status']=='complete'
        required.append('phase_controls_complete')
    pixels=0;trajectories=0;max_cfg_error=0.;max_definition_error=0.
    for row in config['prompts']:
        folder=dest/'samples'/row['id'];data=torch.load(folder/'trajectory.pt',weights_only=True)
        assert data['prompt']==row and data['x_t'].shape==(20,4,128,128)
        for key in ['x_t','epsilon_c','epsilon_u','guidance','epsilon_cfg']:
            assert torch.isfinite(data[key]).all(),(row['id'],key)
        max_definition_error=max(max_definition_error,float((data['guidance']-(data['epsilon_c'].float()-data['epsilon_u'].float())).abs().max()))
        expected=data['epsilon_u']+4.5*(data['epsilon_c']-data['epsilon_u'])
        max_cfg_error=max(max_cfg_error,float((data['epsilon_cfg']-expected).abs().max()))
        assert (folder/'e1_complete.json').exists()
        assert len(json.loads((folder/'e3_same_state.json').read_text()))==20*3*4
        for record in json.loads((folder/'e3_same_state.json').read_text()):
            for key in ['relative_l2','cosine','bias_c_norm','bias_u_norm','bias_cosine','difference_bias_norm','decomposition_residual_linf']:
                assert isinstance(record[key],(int,float)) and math.isfinite(record[key]),(row['id'],key)
        for path in folder.glob('*.png'):
            with Image.open(path) as im:assert im.size==(1024,1024);im.verify()
            pixels+=1
        trajectories+=1
    predictor=json.loads((dest/'e2_predictor.json').read_text())
    assert not set(predictor['train_base_ids'])&set(predictor['test_base_ids'])
    from diffusers import PixArtSigmaPipeline
    from diffusers.models.transformers.pixart_transformer_2d import PixArtTransformer2DModel
    from diffusers.models.embeddings import PatchEmbed
    native={}
    for name,obj in [('pipeline_call',PixArtSigmaPipeline.__call__),('transformer_forward',PixArtTransformer2DModel.forward),('patch_embed',PatchEmbed.forward)]:
        native[name]=inspect.getsource(obj)==(dest/'audit'/f'{name}.py.txt').read_text()
    assert all(native.values()) and max_definition_error==0 and max_cfg_error==0
    baseline={n:sha256(REPO/n) for n in ['scripts/infer.py','scripts/project_paths.py','requirements.txt']}
    assert baseline=={'scripts/infer.py':'4ff5f59d8579fc52b9d0995271707a5243c0bad7d532ea1b01022db5ef5a9aeb',
        'scripts/project_paths.py':'e8205e9afc3e7522d58099861d375668395530bbf99e3be390aaf4352f75b68d',
        'requirements.txt':'f205958ab0d470530763dc14999757816fdba4b5473cfa45c6594c66ce09041d'}
    packages=['torch','diffusers','transformers','numpy','scipy','matplotlib','pandas','scikit-learn','lpips']
    result={'status':'passed','trajectories':trajectories,'verified_pngs':pixels,
        'effective_guidance_definition_linf':max_definition_error,'native_scheduler_cfg_linf':max_cfg_error,
        'baseline_unchanged':baseline,'native_sources_unchanged':native,'predictor_split_disjoint':True,
        'required_stamps':required,'python':sys.version,'versions':{p:metadata.version(p) for p in packages},
        'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()}
    write_json(dest/'independent_audit.json',result)
    write_json(REPO/'results/spatial_cfg'/a.run/'independent_audit.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
