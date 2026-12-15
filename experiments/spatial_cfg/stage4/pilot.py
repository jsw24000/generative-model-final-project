from .online import *
def run(guard):
    common=dict(refresh=list(range(0,20,2)))
    plans={f'ff{i}':dict(**common,internal=f'M{i}',layers=[10,11,12,13]) for i in range(1,6)}
    plans.update({f'token{n}':dict(**plans['ff3'],tokens=n) for n in [512,1024,2048,4096]})
    plans['skip4']=dict(**common,internal='M3',interval=[0,4])
    plans['middle8']=dict(**common,internal='M3',interval=[6,14])
    plans['selected']=dict(**common,internal='M4',layers=read(SMALL/'layer_choice.json'))
    dump(SMALL/'internal_plans.json',plans)
    pipe=load_pipeline(ROOT);W={'internal':read(SMALL/'feature_coeff.json')}
    generate_set(guard,pipe,'internal',dev[:6],plans,W)
