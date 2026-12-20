"""Summarize available offsets near each side of the image. Descriptive only."""
from stats import *
def run():
    rows=[]
    for name in names:
        groups=load(R/'dense'/name/'selected.json')['groups']
        ids={(int(i),h) for key,g in groups.items() if len(key)==4 for i,hs in g.items() for h in hs}
        assert len(ids)==6
        for win in wins:
            src=load(R/'geometry'/name/(win+'_profiles.json'))
            for key,obj in src.items():
                i,h=map(lambda s:int(s[1:]),key.split('_'))
                for metric in ['C','Z','mass','pred']:
                    z=np.asarray(obj[metric]).reshape(14,14)
                    out=dict(model=name,window=win,block=i,head=h,selected=(i,h) in ids,metric=metric,pred_Z_corr=obj['corr'],
                             top=z[:2].mean(),bottom=z[-2:].mean(),left=z[:,:2].mean(),right=z[:,-2:].mean(),center=z[5:9,5:9].mean())
                    for r in range(7):
                        y,x=np.mgrid[0:14,0:14]
                        mask=np.minimum.reduce([y,x,13-y,13-x])==r
                        out['distance_'+str(r)]=z[mask].mean()
                    rows.append(out)
    save('profiles',rows)
if __name__=='__main__':run()
