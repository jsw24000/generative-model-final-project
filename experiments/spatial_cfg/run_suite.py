"""Run the audited suite with CPU E2 analysis overlapping GPU interventions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .core.runtime import setup, write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--smoke-run',required=True);a=p.parse_args()
    root=setup();smoke=root/'outputs/spatial_cfg'/a.smoke_run
    while not (smoke/'e3_closed_complete.json').exists():time.sleep(2)
    correctness=json.loads((smoke/'e3_correctness.json').read_text())
    assert correctness['status']=='passed' and len(correctness['checks'])==9
    for result in correctness['checks']:assert result['full_token_linf']==0
    time.sleep(4)
    logs=root/'outputs/spatial_cfg'/a.run/'logs';logs.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4'}
    def execute(module,extra=(),label=None):
        label=label or module.rsplit('.',1)[-1]
        with (logs/f'{label}.log').open('a') as log:
            command=[sys.executable,'-u','-m',module,'--run',a.run,*extra]
            print('START',label,flush=True)
            subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT,env=env)
        print('DONE',label,flush=True)
    execute('experiments.spatial_cfg.e1_compressibility',['--collect-only'],'collection')
    with (logs/'e2.log').open('a') as log:
        cpu=subprocess.Popen([sys.executable,'-u','-m','experiments.spatial_cfg.e2_error_prediction','--run',a.run],
                             stdout=log,stderr=subprocess.STDOUT,env=env)
        execute('experiments.spatial_cfg.e1_compressibility',label='e1')
        execute('experiments.spatial_cfg.e3_matched_support',label='e3_same_state')
        execute('experiments.spatial_cfg.e3_matched_support',['--closed'],'e3_closed')
        execute('experiments.spatial_cfg.e3_matched_support',['--benchmark'],'performance')
        assert cpu.wait()==0,'E2 failed; inspect e2.log'
    execute('experiments.spatial_cfg.analyze',['--metrics'],'analysis')
    write_json(logs.parent/'suite_complete.json',{'status':'complete','run':a.run})
    print('SUITE COMPLETE',a.run,flush=True)


if __name__=='__main__':main()
