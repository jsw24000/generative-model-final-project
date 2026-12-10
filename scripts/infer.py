"""Unmodified Diffusers PixArt-Sigma inference, with local weights and run metadata."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
import warnings
from project_paths import data_root, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--prompt', default=None)
    group.add_argument('--prompts-file', type=Path)
    parser.add_argument('--limit', type=int, default=3)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--guidance-scale', type=float, default=4.5)
    parser.add_argument('--height', type=int, default=1024)
    parser.add_argument('--width', type=int, default=1024)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--dtype', choices=['float16', 'bfloat16', 'float32'], default='float16')
    parser.add_argument('--output-name')
    args = parser.parse_args()
    if min(args.limit, args.steps, args.height, args.width) < 1 or min(args.offset, args.warmup) < 0:
        parser.error('Invalid size, step count, offset, limit, or warmup')
    if args.height % 16 or args.width % 16:
        parser.error('Image dimensions must be multiples of 16')
    root = data_root(args.data_root)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    source_root = Path(__file__).resolve().parent.parent
    source_hashes = {name: sha256(source_root / name) for name in
                     ['scripts/infer.py', 'scripts/project_paths.py', 'requirements.txt']}
    import numpy as np
    import torch
    from diffusers import PixArtSigmaPipeline
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this baseline')
    model_manifest = json.loads((root / 'manifests/model.json').read_text())
    if model_manifest['status'] != 'verified':
        raise RuntimeError('Run download_model.py to verify the model first')
    model_path = Path(model_manifest['path'])
    records = []
    if args.prompts_file:
        with args.prompts_file.open() as handle:
            for index, line in enumerate(handle):
                if index < args.offset:
                    continue
                row = json.loads(line)
                if not isinstance(row.get('prompt'), str) or not row['prompt'].strip():
                    raise ValueError(f'Invalid prompt at line {index + 1}')
                records.append(row)
                if len(records) == args.limit:
                    break
        if len(records) != args.limit:
            raise ValueError('Not enough prompts for requested offset and limit')
    else:
        records = [{'prompt': args.prompt or 'A small cactus with a happy face in the Sahara desert.',
                    'seed': args.seed}]
    name = args.output_name or datetime.now(timezone.utc).strftime('baseline_%Y%m%dT%H%M%SZ')
    if Path(name).name != name or name in ('.', '..'):
        parser.error('--output-name must be a simple directory name')
    output = root / 'outputs' / name
    output.mkdir(exist_ok=False)
    device = torch.device('cuda:0')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.perf_counter()
    pipe = PixArtSigmaPipeline.from_pretrained(
        str(model_path), torch_dtype=getattr(torch, args.dtype),
        use_safetensors=True, local_files_only=True).to(device)
    pipe.transformer.eval()
    pipe.text_encoder.eval()
    pipe.vae.eval()
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - start
    kwargs = dict(num_inference_steps=args.steps, guidance_scale=args.guidance_scale,
                  height=args.height, width=args.width, negative_prompt='',
                  clean_caption=True, use_resolution_binning=False, max_sequence_length=300)

    def generate(row):
        generator = torch.Generator(device=device).manual_seed(row.get('seed', args.seed))
        with torch.inference_mode(), warnings.catch_warnings():
            warnings.filterwarnings('error', category=RuntimeWarning)
            return pipe(prompt=row['prompt'], generator=generator, **kwargs).images[0]

    for _ in range(args.warmup):
        generate(records[0])
    results = []
    for index, row in enumerate(records):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        image = generate(row)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        pixels = np.asarray(image)
        if image.size != (args.width, args.height) or pixels.std() < 1 or not np.isfinite(pixels).all():
            raise RuntimeError('Invalid dimensions, constant image, or non-finite output')
        filename = f'{index:05d}' + (f'_coco_{row["image_id"]:012d}' if 'image_id' in row else '') + '.png'
        image.save(output / filename)
        result = {**row, 'seed': row.get('seed', args.seed), 'output': filename,
                  'sha256': sha256(output / filename), 'pipeline_seconds': elapsed,
                  'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 1024**3,
                  'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / 1024**3,
                  'pixel_std': float(pixels.std()), 'pixel_min': int(pixels.min()),
                  'pixel_max': int(pixels.max())}
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    packages = ['torch', 'torchvision', 'diffusers', 'transformers', 'huggingface-hub',
                'accelerate', 'safetensors', 'sentencepiece', 'numpy', 'Pillow']
    manifest = {
        'status': 'success', 'created_at': datetime.now(timezone.utc).isoformat(),
        'model': {'id': model_manifest['model_id'], 'revision': model_manifest['revision']},
        'pipeline': type(pipe).__name__, 'scheduler': type(pipe.scheduler).__name__,
        'scheduler_config': dict(pipe.scheduler.config), 'dtype': args.dtype,
        'generation': kwargs, 'batch_size': 1, 'warmup_runs': args.warmup,
        'model_load_seconds': load_seconds, 'images': results,
        'mean_pipeline_seconds': statistics.mean(row['pipeline_seconds'] for row in results),
        'versions': {package: importlib.metadata.version(package) for package in packages},
        'source_sha256': source_hashes,
        'gpu': torch.cuda.get_device_name(device), 'cuda': torch.version.cuda,
        'attention_processors': sorted({type(p).__name__ for p in pipe.transformer.attn_processors.values()}),
        'tf32': False, 'acceleration_method': None,
        'offline': True,
        'timing_scope': 'Synchronized pipeline call: text encoding, denoising, VAE decode; excludes model loading and PNG saving.',
        'timing_note': 'Smoke-test timing only; shared GPU, no exclusive benchmark reservation.',
        'nvidia_smi': subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.used,memory.total',
                                             '--format=csv,noheader'], text=True).strip(),
        'prompt_file': str(args.prompts_file.resolve()) if args.prompts_file else None,
        'prompt_file_sha256': sha256(args.prompts_file) if args.prompts_file else None,
    }
    write_json(output / 'run.json', manifest)
    print(f'SUCCESS: {output}; mean pipeline time {manifest["mean_pipeline_seconds"]:.3f} s', flush=True)


if __name__ == '__main__':
    main()
