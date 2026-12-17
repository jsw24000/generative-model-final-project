from .online import *
from PIL import Image
def run(g):
    pipe=load_pipeline(ROOT);rows=[]
    for row in subset('dev','pilot'):
        root=DEST/'images/dev'/row['id']
        for name,cfg in plans('pilot').items():
            if 'p' not in cfg:continue
            orig=np.asarray(Image.open(root/(name+'.png')))
            image,_,log=sample(pipe,row,cfg,{},g)
            rows.append(dict(id=row['id'],name=name,finite=log['finite_decoder'],maximum=log['decoder_abs'],equal=np.array_equal(np.asarray(image),orig),black=(orig==0).all(-1).mean()))
            csvwrite(SMALL/'decode.csv',rows)
    print(pd.DataFrame(rows).groupby('name').mean(numeric_only=True))
