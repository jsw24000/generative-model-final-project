#!/bin/bash
set -eu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
D=/data/generative-model-final-project
export S4=${S6:-stage6_20261217_v1}
[[ "$S4" =~ ^stage6_[A-Za-z0-9_]+$ ]]
test "$(findmnt -n -o TARGET -T "$D")" = /data
test "$(df -B1 --output=avail "$D"|tail -1)" -gt 17179869184
export TMPDIR=$D/outputs/spatial_cfg/$S4
mkdir -p "$TMPDIR"
env=pixart
if [[ $1 = evaluate || $1 = distance ]]; then env=stage2-eval; fi
exec nice -n 10 "$D/envs/$env/bin/python" -Bu -m experiments.spatial_cfg.stage6.main "$@"
