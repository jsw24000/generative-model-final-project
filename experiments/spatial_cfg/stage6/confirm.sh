#!/bin/bash
set -eu
S=experiments/spatial_cfg/stage6
R=results/spatial_cfg/${S6:-stage6_20261217_v1}
test -s "$R/speed_valid.csv"
if [[ ! -f $R/freeze.json ]]; then bash "$S/run.sh" decision test; fi
bash "$S/phase.sh" test test
bash "$S/phase.sh" test diag
bash "$S/run.sh" distance
bash "$S/run.sh" statistics6
