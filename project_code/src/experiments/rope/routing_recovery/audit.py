"""Re-fit both readouts from scratch and check the two primary held-out arms."""
from dense import *
@torch.no_grad()
def audit(name):
    m,_=model(name)
    src=ROOT/'dense'/name
    dest=ROOT/'audit'/name
    if (dest/'head.npz').exists():raise RuntimeError('Use a fresh audit output directory')
    w,b=fit(m,dest)
    old=np.load(src/'head.npz')
    err={k:float(abs(old[k]-x.cpu().numpy()).max()) for k,x in [('w',w),('b',b)]}
    compare={}
    for key in ['m','cz']:
        cms=[]
        for x,y in dataset(m,'test',224):
            z,r=embed(m,x)
            z=early(m,z,r,True)
            with edit(m,TOP[name],'keep_'+key):
                cms.append(counts(late(m,z,r,True),w,b,y))
        trial=torch.cat(cms).cpu().numpy()
        ref=np.load(src/'test_224_recover'/(key+'.npz'))['cm']
        compare[key]=int(np.any(trial!=ref,axis=(1,2)).sum())
    save(dest/'check.json',dict(max_abs=err,counts_differ=compare,n=len(trial)))
    print(name,err,compare,flush=True)
    assert max(err.values())==0 and max(compare.values())==0
if __name__=='__main__':
    setup()
    for name in ['small','base']:audit(name)
