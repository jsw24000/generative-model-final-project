#!/usr/bin/env bash
# Run only after generation, metric evaluation and benchmark processes have exited.
set -euo pipefail
cd /home/3dsm/Desktop/JSWprobe/generative-model-final-project
stage3_python=/data/generative-model-final-project/envs/pixart/bin/python
"$stage3_python" -m experiments.spatial_cfg.stage3.tests.run
"$stage3_python" -m experiments.spatial_cfg.stage3.pooling_correctness
"$stage3_python" -m experiments.spatial_cfg.stage3.e11_alignment
"$stage3_python" -m experiments.spatial_cfg.stage3.write_decision
"$stage3_python" -m experiments.spatial_cfg.stage3.audit_stage3
"$stage3_python" -m experiments.spatial_cfg.stage3.report_stage3
