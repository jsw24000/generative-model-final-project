from .common import *
from PIL import Image
def run(guard):
    for name in ['freshlpips','sensitivity','layer']:
        a=Image.open(DEST/'figures'/(name+'.png'));a.thumbnail((650,400));save_image(a,DEST/(name+'.png'))
    for i in [1,2]:
        r=diag[i];p=DEST/'images/causal'/r['id']
        a=Image.new('RGB',(1024,256))
        for j,f in enumerate([OLD/'samples'/r['id']/'baseline.png',p/'drop2_2.png',p/'drop2_9.png',p/'drop2_17.png']):
            a.paste(Image.open(f).resize((256,256)),(256*j,0))
        save_image(a,DEST/f'band{i}.png')
