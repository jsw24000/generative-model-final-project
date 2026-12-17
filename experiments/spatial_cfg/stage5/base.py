from ..stage4.common import *
from ..stage4.benchmark import rest
from project_paths import sha256
import random,copy
import numpy as np
import pandas as pd
PRE=DEST.parent/'stage4_20261214_v1'
ST4=SMALL.parent/PRE.name
SEED=20261217
STOP=DEST/'HALT.json'
class Safety(Guard):
    def check(self):
        if STOP.exists():raise RuntimeError(str(STOP))
        try:super().check()
        except Exception as e:
            dump(STOP,dict(reason=str(e),phase=self.phase));raise
    def sample(self):
        super().sample()
        if self.gpu_sample['gpu_mib']>=32768:self.bad='GPU memory'
    def ready(self):
        self.cool()
        try:rest(self)
        except Exception as e:
            if not STOP.exists():dump(STOP,dict(reason=str(e),phase=self.phase))
            raise
    def __exit__(self,k,v,t):
        if k and ('CUDA' in str(v) or self.bad) and not STOP.exists():dump(STOP,dict(reason=str(v),phase=self.phase))
        super().__exit__(k,v,t)

def split5():return read(SMALL/'split.json')
def plan(n,m='Full'):
    ix=list(range(n)) if m=='Full' else list(range(14 if n==20 else n//2)) if m=='Cutoff' or n==20 else list(range(0,n,2))
    return dict(n=n,k=len(ix),ix=ix,m=m)
def plans(stage):
    if stage=="extra":return read(SMALL/"extra.json")
    if stage=='base':return {**{f'Full{i}':plan(i) for i in [20,12,10,9,8,7]},'20_P2':plan(20,'P2')}
    if stage=='test':return read(SMALL/'freeze.json')['plans']
    n=int(stage)
    methods='Cutoff AltZero Cache2 Extrapolate2 P2 P3 F0 F1 F2 Uhalf Reverse EqualNorm'.split()
    if n==14:methods.remove('AltZero');methods.remove('Reverse')
    return {**({'Full14':plan(14),'Full11':plan(11)} if n==14 else {}),**{f'{n}_{k}':plan(n,k) for k in methods}}
def grids():
    p=SMALL/'grid14.json'
    return ['base','12','10']+(['14'] if p.exists() and read(p)['enabled'] else [])
def allplans():return {k:v for s in grids() for k,v in plans(s).items()}
def events():
    a=torch.cuda.Event(enable_timing=True);a.record();return a
