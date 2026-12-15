#!/bin/bash
set -eu
S=experiments/spatial_cfg/stage4
O=/data/generative-model-final-project/outputs/spatial_cfg/${S4:-stage4_20261214_v1}
for phase in 'pilot' 'evaluate internal' 'selection freeze' 'online diagnostic' 'evaluate diagnostic' 'online fresh' 'evaluate fresh' 'benchmark' 'summary'; do
  bash "$S/run.sh" $phase >"$O/${phase// /_}.log" 2>&1
done
