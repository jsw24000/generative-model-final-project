#!/bin/bash
set -eu
S=experiments/spatial_cfg/stage6
O=/data/generative-model-final-project/outputs/spatial_cfg/${S6:-stage6_20261217_v1}
stage=$1
group=${2:-dev}
tasks=("generate $stage $group" "evaluate $group $stage")
if [[ $stage != risk && $group != diag ]]; then tasks+=("bench $stage"); fi
for task in "${tasks[@]}"; do
    bash "$S/run.sh" $task >"$O/${task// /_}_$(date +%s).log" 2>&1
done
