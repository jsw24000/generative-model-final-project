#!/bin/bash
set -eu
S=experiments/spatial_cfg/stage6
bash "$S/run.sh" decode
bash "$S/run.sh" decision expand
bash "$S/phase.sh" expand
bash "$S/phase.sh" risk
bash "$S/run.sh" solver
bash "$S/run.sh" decision development
bash "$S/phase.sh" development
bash "$S/run.sh" decision valid
bash "$S/phase.sh" valid valid
