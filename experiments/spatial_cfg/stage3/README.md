# Stage 3: Frequency-aware spatial guidance distillation

Read the Chinese design, report and method decision in `docs/spatial_cfg/`.
One major process at a time; do not launch these commands concurrently.
All numeric thread limits are set before imports. The shared Stage2 process lock,
GPU guard, 4-CPU affinity and resource monitor stop work at saved units.

Use `/data/generative-model-final-project/envs/pixart/bin/python` for `PYTHON` below.
The default run is `stage3_20261213_v1`; set `SPATIAL_CFG_STAGE3_RUN` for a fresh run.
All large artifacts are written under `/data/generative-model-final-project/outputs/spatial_cfg/<run>/`.
No installed package, original baseline or Stage1/2 source changes are required.

```bash
PYTHON=/data/generative-model-final-project/envs/pixart/bin/python
$PYTHON -m experiments.spatial_cfg.stage3.tests.run
$PYTHON -m experiments.spatial_cfg.stage3.e9_frequency_requirement offline
$PYTHON -m experiments.spatial_cfg.stage3.e9_frequency_requirement closed
/data/generative-model-final-project/envs/stage2-eval/bin/python -m experiments.spatial_cfg.stage3.evaluate_images pilot
$PYTHON -m experiments.spatial_cfg.stage3.e11_token_aggregation
$PYTHON -m experiments.spatial_cfg.stage3.correctness
$PYTHON -m experiments.spatial_cfg.stage3.e10_guidance_distillation
$PYTHON -m experiments.spatial_cfg.stage3.expert.train
$PYTHON -m experiments.spatial_cfg.stage3.e12_closed_loop validation
/data/generative-model-final-project/envs/stage2-eval/bin/python -m experiments.spatial_cfg.stage3.evaluate_images validation
$PYTHON -m experiments.spatial_cfg.stage3.refine_training
$PYTHON -m experiments.spatial_cfg.stage3.e12_closed_loop refined
/data/generative-model-final-project/envs/stage2-eval/bin/python -m experiments.spatial_cfg.stage3.evaluate_images validation
$PYTHON -m experiments.spatial_cfg.stage3.e12_closed_loop select
$PYTHON -m experiments.spatial_cfg.stage3.e12_closed_loop test
/data/generative-model-final-project/envs/stage2-eval/bin/python -m experiments.spatial_cfg.stage3.evaluate_images test
$PYTHON -m experiments.spatial_cfg.stage3.e12_closed_loop diagnostic
/data/generative-model-final-project/envs/stage2-eval/bin/python -m experiments.spatial_cfg.stage3.evaluate_images diagnostic
$PYTHON -m experiments.spatial_cfg.stage3.e12_closed_loop benchmark
/data/generative-model-final-project/envs/stage2-eval/bin/python -m experiments.spatial_cfg.stage3.evaluate_images timing
$PYTHON -m experiments.spatial_cfg.stage3.pooling_correctness
$PYTHON -m experiments.spatial_cfg.stage3.e11_alignment
$PYTHON -m experiments.spatial_cfg.stage3.analyze_stage3
$PYTHON -m experiments.spatial_cfg.stage3.audit_stage3
$PYTHON -m experiments.spatial_cfg.stage3.write_decision
$PYTHON -m experiments.spatial_cfg.stage3.report_stage3
```

The expansion and on-policy stages are conditional, not automatic. Inspect the
validation gate before `e10_guidance_distillation --cohort expanded` or training
with `expert.train --expanded --name ...`. Final test is never used for selection.

E9 always runs full C/U: its image interventions are Oracle bounds, not acceleration.
E11 B1/B2 predictions do not equal lowpass Teacher labels by construction; test bias.
Expert inference uses one full C, one functional block-output tap, GPU area pooling,
Expert and Fourier recovery. No U or sparse C is run. Diagnostic teacher calls are
separate and excluded from generation/timing results. S0 retains the complete 64 grid.
Taps are zero-based block OUTPUTS; stored and deployed taps and mathematical area pooling use batch-one C.
FP16 pooling kernels/staged LF16 pooling have a measured rounding floor;
`pooling_correctness` reports feature and prediction differences.
Labels come from paired native Teacher C/U; batch-one vs batch-two FP16 rounding
is measured separately in every shard.
Target RMS and input-channel RMS are estimated on training prompts only.

Checkpoints contain model, optimizer, GradScaler, Python/Torch/CUDA RNG, split IDs,
config and epoch number. Restart the same command to resume at an epoch boundary.
Teacher shards and generated images resume atomically per prompt or image.
`linear_lf32` is spatially affine after a timestep-dependent offset; it retains the
same time embedding, with no nonlinear spatial residual blocks.

Local forward outlines reused from Stage2 are Apache-2.0 Diffusers adapters; see
`../third_party/NOTICE.md`. This project does not claim to reproduce a complete
published CFG distillation, FasterCache, Adaptive Guidance or FDG implementation.


## Use the selected deployable path

```python
from experiments.spatial_cfg.stage3.common import ROOT, Session, load_pipeline, torch
from experiments.spatial_cfg.stage3.e12_closed_loop import load_expert, StudentCFG, gen

with Session('demo'), torch.inference_mode():
    pipe = load_pipeline(ROOT)
    expert = load_expert('lf32_layer27')
    row = {'prompt': 'A small white sailboat on a turquoise sea.', 'seed': 42}
    with StudentCFG(pipe, expert, schedule='middle_student', record=False):
        image = gen(pipe, row, output='pil')[0]
```

This is the measured mixed schedule, with six early U calls. It is an experimental
baseline with substantial fidelity loss, not the recommended quality-preserving
replacement for full CFG. `schedule='first14'` removes U entirely, but is less faithful.
Full Guidance Student means full **spatial** target; all static students use the
same first14 Expert / last6 conditional-only time policy.
