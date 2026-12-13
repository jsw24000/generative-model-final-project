"""Continue equal-budget controls without replacing original experiment assets."""
from .common import *
from .expert.train import fit
import shutil


def run(session):
    for source in ['s0_full64','s1_lf32','lf32_layer27']:
        original=DEST/'checkpoints'/source;name=source+'_long';target=DEST/'checkpoints'/name
        if not target.exists():shutil.copytree(original,target)
        cfg=json.loads((original/'config.json').read_text())['model']
        fit(session,name,cfg,updates=3600)

if __name__=='__main__':
    with Session('refined_training') as session:run(session)
