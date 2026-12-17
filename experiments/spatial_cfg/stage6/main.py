import os,sys,importlib
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
from .base import *
with Safety('_'.join(sys.argv[1:])) as guard, torch.inference_mode():
    importlib.import_module('.'+sys.argv[1],__package__).run(guard,*sys.argv[2:])
