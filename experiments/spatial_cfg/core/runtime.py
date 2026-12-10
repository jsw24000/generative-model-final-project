"""Existing model/environment access and immutable experiment manifests."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO/'scripts'))
from project_paths import data_root, sha256, write_json


def setup():
    root = data_root(min_free_gib=15)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      MPLCONFIGDIR=str(root/'cache/matplotlib'))
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return root


def gpu_guard():
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], text=True)
    others = [line for line in output.splitlines() if line.strip() and int(line.split(',')[0]) != os.getpid()]
    if others:
        raise RuntimeError('Resource conflict: other GPU compute processes: '+repr(others))
    return output.strip()


def load_pipeline(root):
    import torch
    from diffusers import PixArtSigmaPipeline
    gpu_guard()
    manifest = json.loads((root/'manifests/model.json').read_text())
    assert manifest['status'] == 'verified'
    pipe = PixArtSigmaPipeline.from_pretrained(manifest['path'], torch_dtype=torch.float16,
                                              local_files_only=True, use_safetensors=True).to('cuda')
    for component in [pipe.transformer, pipe.text_encoder, pipe.vae]:
        component.eval().requires_grad_(False)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def generate(pipe, row, output_type='latent'):
    import torch
    with torch.inference_mode():
        return pipe(prompt=row['prompt'], generator=torch.Generator('cuda').manual_seed(row['seed']),
                    num_inference_steps=20, guidance_scale=4.5, height=1024, width=1024,
                    negative_prompt='', clean_caption=True, use_resolution_binning=False,
                    max_sequence_length=300, output_type=output_type).images


def decode(pipe, latents):
    import torch
    with torch.inference_mode():
        image = pipe.vae.decode(latents.to(pipe.vae.dtype)/pipe.vae.config.scaling_factor, return_dict=False)[0]
        return pipe.image_processor.postprocess(image, output_type='pil')[0]


DIAGNOSTICS = [
    'A small white sailboat on a calm turquoise sea under a completely orange sky.',
    'Exactly three red apples and two green pears on a plain blue table.',
    'A blue cube to the left of a red sphere on a white background.',
    'A tiny yellow bird perched on a distant dark green tree in a snowy landscape.',
    'A close-up of woven fabric with intricate red and blue geometric patterns.',
    'A street sign clearly reading OPEN in large white letters on a black background.',
    'Two dogs, one black and one white, sitting side by side in front of a yellow wall.',
    'An empty minimalist room with pink walls and a shiny green floor.',
    'A glass of water behind a small wooden box, a silver spoon in front of the box.',
    'A crowded outdoor market with colorful umbrellas, fruit stalls and many pedestrians.',
]


def make_prompts(root, smoke=False):
    import random
    source = root/'datasets/coco2014/prompts/coco2014_val_30000_seed42.jsonl'
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    selected = rows[:2] if smoke else random.Random(20261210).sample(rows, 50)
    records = [{**row, 'id': f'coco_{row["image_id"]:012d}', 'group': 'coco',
                'base_id': f'coco_{row["image_id"]:012d}'} for row in selected]
    for i, text in enumerate(DIAGNOSTICS[:1] if smoke else DIAGNOSTICS):
        records.append({'id': f'diagnostic_{i:02d}', 'base_id': f'diagnostic_{i:02d}',
                        'group': 'diagnostic', 'prompt': text, 'seed': 100000+i})
    if not smoke:
        for i in [0, 1, 5]:
            for offset in [100, 200]:
                records.append({'id': f'diagnostic_{i:02d}_seed{offset}', 'base_id': f'diagnostic_{i:02d}',
                                'group': 'seed_sensitivity', 'prompt': DIAGNOSTICS[i], 'seed': 100000+i+offset})
    return records, sha256(source)


def open_run(root, name, smoke=False):
    destination = root/'outputs/spatial_cfg'/name
    destination.mkdir(parents=True, exist_ok=True)
    prompts, prompt_hash = make_prompts(root, smoke)
    config = {'name': name, 'stage': 'smoke' if smoke else 'formal', 'prompts': prompts,
              'prompt_source_sha256': prompt_hash, 'model_revision': 'e102b3591cc82e97071b8b4cb90d834d0c487207',
              'dtype': 'float16', 'height': 1024, 'width': 1024, 'steps': 20,
              'guidance_scale': 4.5, 'negative_prompt': '', 'use_resolution_binning': False,
              'anchor_sides': [64, 48, 32, 16], 'hidden_layers': [0, 13, 27]}
    path = destination/'config.json'
    if path.exists():
        assert json.loads(path.read_text()) == config, 'Resume config differs'
    else:
        write_json(path, config)
    return destination, prompts


def save_pt(path, value):
    import torch
    path = Path(path)
    temporary = path.with_suffix('.pt.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def stamp(destination, name, value):
    value = {**value, 'completed_at': datetime.now(timezone.utc).isoformat()}
    write_json(destination/f'{name}.json', value)


def sources():
    return {str(p.relative_to(REPO)): sha256(p) for p in (REPO/'experiments/spatial_cfg').rglob('*.py')}
