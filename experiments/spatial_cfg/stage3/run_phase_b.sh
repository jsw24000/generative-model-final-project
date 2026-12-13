#!/usr/bin/env bash
# Serial execution only. Run after E9 generation process has exited.
set -euo pipefail
cd /home/3dsm/Desktop/JSWprobe/generative-model-final-project
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 BLIS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false MALLOC_ARENA_MAX=2
stage3_python=/data/generative-model-final-project/envs/pixart/bin/python
stage3_eval=/data/generative-model-final-project/envs/stage2-eval/bin/python
"$stage3_python" -m experiments.spatial_cfg.stage3.tests.run
"$stage3_eval" -m experiments.spatial_cfg.stage3.evaluate_images pilot
"$stage3_python" -m experiments.spatial_cfg.stage3.e11_token_aggregation
"$stage3_python" -m experiments.spatial_cfg.stage3.correctness
"$stage3_python" -m experiments.spatial_cfg.stage3.e10_guidance_distillation
"$stage3_python" -m experiments.spatial_cfg.stage3.expert.train
"$stage3_python" -m experiments.spatial_cfg.stage3.e12_closed_loop validation
"$stage3_eval" -m experiments.spatial_cfg.stage3.evaluate_images validation
