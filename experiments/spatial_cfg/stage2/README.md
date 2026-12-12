# Stage 2: PixArt-Sigma CFG representation and context recovery

Read `docs/spatial_cfg/stage2_experiment_design.md` and the final report before interpreting results.
This is a new study, reusing the immutable Stage 1 trajectories. Oracle mechanisms are not acceleration.

## Resource policy

Run **one command at a time**. The package initializer sets numeric-library thread limits
before imports; `common.py` sets PyTorch intra/inter-op threads to 2/1, an exclusive
process lock, nice=10, a four-CPU scheduling affinity and a five-second resource monitor.
No multiprocessing, DataLoader workers, global settings, baseline or installed-source edits.
Progress is saved by prompt or timestep. Stop on sustained CPU/RAM/Swap pressure or GPU competition.

## Reproduction

From the independent repository root, use `/data/generative-model-final-project/envs/pixart/bin/python`
as `PYTHON` below (a shell variable is optional). All modules use the original model environment.
Default run is `stage2_20261212_v1`; to create a fresh run set `SPATIAL_CFG_STAGE2_RUN`.

```bash
PYTHON=/data/generative-model-final-project/envs/pixart/bin/python
$PYTHON -m unittest discover -s experiments/spatial_cfg/stage2/tests -v
$PYTHON -m experiments.spatial_cfg.stage2.e8_spatiotemporal_residual
$PYTHON -m experiments.spatial_cfg.stage2.e4_sparse_input
$PYTHON -m experiments.spatial_cfg.stage2.e5_differential_features
$PYTHON -m experiments.spatial_cfg.stage2.e6_context_recovery
$PYTHON -m experiments.spatial_cfg.stage2.e6_context_recovery sensitivity
$PYTHON -m experiments.spatial_cfg.stage2.correctness
$PYTHON -m experiments.spatial_cfg.stage2.e7_guided_recovery collect
$PYTHON -m experiments.spatial_cfg.stage2.e7_guided_recovery fit
$PYTHON -m experiments.spatial_cfg.stage2.e7_guided_recovery evaluate
$PYTHON -m experiments.spatial_cfg.stage2.e7_guided_recovery contexts
$PYTHON -m experiments.spatial_cfg.stage2.closed_loop run
$PYTHON -m experiments.spatial_cfg.stage2.closed_loop benchmark
$PYTHON -m experiments.spatial_cfg.stage2.components
$PYTHON -m experiments.spatial_cfg.stage2.context_u
$PYTHON -m experiments.spatial_cfg.stage2.closed_loop native_baseline
```

Inspect the first three phases before deciding to expand a new run. The recorded run uses
the fixed plans in source and reports failed/dominated directions, rather than a large parameter sweep.
E7 training uses 30/5/15 prompt-disjoint COCO IDs; all synthetic diagnostics are held out.
Only 16-dimensional frozen random projections of C are saved; no full hidden-state dump.

Image evaluation is a separate process after generation has exited. It reuses local VGG
and Recap-CLIP weights in an isolated evaluation environment (see the evaluation protocol).
Then run `analyze_stage2` and `audit_stage2` using the original PixArt interpreter.
Generate the numerical Chinese report with `report_stage2` after the audit.

The original interpreter's packages are exposed read-only in the isolated evaluator:

```bash
$PYTHON -m venv /data/generative-model-final-project/envs/stage2-eval
```

Add `/data/generative-model-final-project/envs/pixart/lib/python3.10/site-packages`
as one line in the new environment's `site-packages/pixart_readonly.pth`, then install
`requirements-eval.txt` with that environment's pip and `--no-deps` (existing base dependencies
include ftfy). This adds only OpenCLIP and timm in the new environment. It never upgrades PixArt.
Run `stage2-eval/bin/python -m experiments.spatial_cfg.stage2.evaluate_images` for metrics.

For this recorded study the predeclared cache/extrapolation expansion gate failed:

```bash
$PYTHON -m experiments.spatial_cfg.stage2.expand_temporal
```

After observing the pilot, the fixed late-cutoff baseline was confirmed on 50 COCO
(6 pilot + 44 unseen by strategy selection). This is explicitly an adaptive follow-up,
with no cutoff search, and is kept separate from the failed predeclared cache gate:

```bash
$PYTHON -m experiments.spatial_cfg.stage2.confirm_cutoff
/data/generative-model-final-project/envs/stage2-eval/bin/python -m experiments.spatial_cfg.stage2.evaluate_images --expanded
$PYTHON -m experiments.spatial_cfg.stage2.analyze_stage2
$PYTHON -m experiments.spatial_cfg.stage2.audit_stage2
$PYTHON -m experiments.spatial_cfg.stage2.report_stage2
```

The `/data/.../outputs/spatial_cfg/<run>/` tree contains raw CSV/PT/PNG, resource logs and plots.
Only compact summaries, source and documentation live in Git. No automatic commit or push.

## Adapter provenance and limitations

`model.py` uses unmodified Diffusers blocks and locally adapts the PixArt forward outline.
Diffusers-derived code is Apache-2.0; see `../third_party/NOTICE.md` and `DIFFUSERS_LICENSE`.
ASC is a fixed-plan ASC-inspired baseline, not the complete DiTFastAttn method.
Temporal caches always originate from the actual running trajectory. Teacher-only anchors,
full contexts and scheduler counterfactuals are explicitly labeled Oracle/mechanism analyses.

FP16 patch-projection and SDPA kernels can change rounding across shapes. The FP32 patch
identity, native 100% forward and subset-query/full-KV controls quantify this separately.
