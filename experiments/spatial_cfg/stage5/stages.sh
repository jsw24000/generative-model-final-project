#!/bin/bash
set -eu
S=experiments/spatial_cfg/stage5
O=/data/generative-model-final-project/outputs/spatial_cfg/${S5:-stage5_20261217_v1}
for stage in "$@"; do
  group=dev
  if [[ "$stage" == test ]]; then group=test; fi
  for task in "generate $stage $group" "evaluate $group $stage" "bench $stage"; do
    bash "$S/run.sh" $task >"$O/${task// /_}_$(date +%s).log" 2>&1
  done
done
