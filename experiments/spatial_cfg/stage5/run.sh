#!/bin/bash
set -eu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
D=/data/generative-model-final-project
export S4=${S5:-stage5_20261217_v1}
[[ "$S4" =~ ^stage5_[A-Za-z0-9_]+$ ]]
test "$(findmnt -n -o TARGET -T "$D")" = /data
test "$(df -B1 --output=avail "$D"|tail -1)" -gt 16106127360
export TMPDIR=$D/outputs/spatial_cfg/$S4
mkdir -p "$TMPDIR"
env=pixart
if [[ $1 = evaluate ]]; then env=stage2-eval; fi
exec nice -n 10 "$D/envs/$env/bin/python" -Bu -m experiments.spatial_cfg.stage5.main "$@"
