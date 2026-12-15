import os,sys
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
from .common import *
with Guard('_'.join(sys.argv[1:])) as guard,torch.inference_mode():
    if sys.argv[1]=='probe':
        d=trace(ROWS[0])
        print(ROWS[0],{k:(v.shape,v.dtype) for k,v in d.items() if torch.is_tensor(v)},d['timesteps'])
        print(torch.cuda.is_available(),torch.cuda.get_device_name())
    else:
        import importlib
        importlib.import_module('.'+sys.argv[1],__package__).run(guard,*sys.argv[2:])
