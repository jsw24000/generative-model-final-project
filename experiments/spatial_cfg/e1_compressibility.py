"""Collect exact baseline trajectories and run oracle guidance interventions."""
import argparse
import inspect
import json
import time
from pathlib import Path
import torch
from .core.runtime import setup, open_run, load_pipeline, generate, decode, save_pt, stamp, sources, gpu_guard, sha256, write_json
from .core.instrument import Capture

VARIANTS = [('points', n, 'all') for n in [48, 32, 16]] + [('points', 32, p) for p in ['early', 'middle', 'late']] + [('conditional', 64, 'all')]


def audit(pipe, destination):
    from diffusers import PixArtSigmaPipeline
    from diffusers.models.transformers.pixart_transformer_2d import PixArtTransformer2DModel
    from diffusers.models.embeddings import PatchEmbed
    target = destination/'audit'
    target.mkdir(exist_ok=True)
    for name, obj in [('pipeline_call', PixArtSigmaPipeline.__call__), ('transformer_forward', PixArtTransformer2DModel.forward), ('patch_embed', PatchEmbed.forward)]:
        (target/f'{name}.py.txt').write_text(inspect.getsource(obj))
    stamp(destination, 'source_audit', {'branch_order': ['unconditional', 'conditional'],
        'raw_channels': 8, 'effective_channels': [0, 1, 2, 3], 'discarded_channels': [4, 5, 6, 7],
        'patch_projection_order': ['patch_row', 'patch_col', 'output_channel'],
        'latent_shape': [1, 4, 128, 128], 'token_grid': [64, 64], 'token_vector_dimension': 16,
        'scheduler': type(pipe.scheduler).__name__, 'scheduler_config': dict(pipe.scheduler.config),
        'transformer_config': dict(pipe.transformer.config), 'source_hashes': sources(),
        'baseline_source_sha256': sha256(Path('scripts/infer.py'))})


def run(name, smoke=False, collect_only=False):
    root = setup()
    destination, rows = open_run(root, name, smoke)
    pipe = load_pipeline(root)
    audit(pipe, destination)
    start = time.monotonic()
    for k, row in enumerate(rows):
        gpu_guard()
        sample = destination/'samples'/row['id']
        sample.mkdir(parents=True, exist_ok=True)
        tracepath = sample/'trajectory.pt'
        if not tracepath.exists():
            native = generate(pipe, row) if smoke else None
            with Capture(pipe, collect=True) as capture:
                latent = generate(pipe, row)
            assert capture.index == 20
            data = capture.tensors()
            data.update(prompt=row, final_latent=latent.detach().cpu())
            assert data['x_t'].shape == (20, 4, 128, 128)
            assert all(torch.isfinite(data[key]).all() for key in ['guidance', 'epsilon_c', 'epsilon_u', 'x_t'])
            save_pt(tracepath, data)
            decode(pipe, latent).save(sample/'baseline.png')
            if smoke:
                with Capture(pipe, mode='points', side=64):
                    identity = generate(pipe, row)
                error = float((native-latent).abs().max())
                identity_error = float((native-identity).abs().max())
                assert error == 0 and identity_error == 0, (error, identity_error)
                write_json(sample/'equivalence.json', {'native_vs_capture_linf': error,
                    'native_vs_identity_linf': identity_error, 'steps': capture.index})
        if not collect_only:
            for mode, side, phase in VARIANTS:
                variant = f'{mode}_{side}_{phase}'
                image_path = sample/f'{variant}.png'
                if image_path.exists():
                    continue
                with Capture(pipe, mode=mode, side=side, phase=phase):
                    latent = generate(pipe, row)
                assert torch.isfinite(latent).all()
                decode(pipe, latent).save(image_path)
            write_json(sample/'e1_complete.json', {'status': 'complete', 'variants': [f'{m}_{s}_{p}' for m, s, p in VARIANTS]})
        print(f'E1 {k+1}/{len(rows)} {row["id"]} elapsed={time.monotonic()-start:.1f}s', flush=True)
    stamp(destination, 'e1_complete' if not collect_only else 'collection_complete', {'status': 'complete',
          'sample_count': len(rows), 'elapsed_seconds': time.monotonic()-start, 'source_hashes': sources()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--collect-only', action='store_true')
    args = parser.parse_args()
    run(args.run, args.smoke, args.collect_only)
