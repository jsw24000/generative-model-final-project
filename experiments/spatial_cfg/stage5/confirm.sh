#!/bin/bash
set -eu
S=experiments/spatial_cfg/stage5
O=/data/generative-model-final-project/outputs/spatial_cfg/${S5:-stage5_20261217_v1}
bash "$S/run.sh" select freeze
bash "$S/stages.sh" test
for task in 'generate test diag' 'evaluate diag test' analyze audit; do
  bash "$S/run.sh" $task >"$O/${task// /_}_$(date +%s).log" 2>&1
done
