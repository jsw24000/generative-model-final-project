from .base import *
def run(g):
    for n in [10,12]:
        df=pd.read_csv(DEST/f'mechanism{n}.csv')
        assert len(df)==65*n//2*5
        df.to_csv(SMALL/f'steps{n}.csv',index=False)
        t=df.groupby(['group','band','t'])
        summary=t.mean(numeric_only=True)
        for k in ['trend','similarity']:summary['invalid_'+k]=t.size()-t[k].count()
        summary.to_csv(SMALL/f'mechanism{n}.csv')
