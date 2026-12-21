from dense import *
from matched_data import out2,manifest2
def local(a,q0,k0,v,r,axis,delta,mode,permutation):
    if mode!='local':return route(a,q0,k0,v,r,axis,delta,mode,permutation)
    def get(k):return components(a,q0,k0,v,r,axis,delta,k,permutation)[0]
    y=get('keep_czm')
    sl=slice(14*delta,14*(delta+2))
    y[:,:,sl]=get('keep_cz')[:,:,sl]
    return y,None
intervene.components=local

@torch.no_grad()
def run(name):
    m,_=model(name)
    folder=ROOT/'matched'/name
    hpath=ROOT/'dense'/name/'head.npz'
    h=np.load(hpath)
    w,b=[torch.tensor(h[k],device='cuda') for k in ['w','b']]
    src=provenance(['matched.py','matched_data.py','dense.py','intervene.py','routes.py','ADAPTIVE.md','recovery_common.py',str(hpath),str(manifest2),f'results/geometry/{name}/recover_profiles.json'])
    path=folder/'sources.json'
    if path.exists():assert json.loads(path.read_text())==src
    save(path,src)
    pets.manifest,pets.out=manifest2,out2
    data=list(dataset(m,'extra',224))
    g=TOP[name]
    prof=readprofile(name,'recover')
    def eval_batch(cache,mode,delta=0):
        with edit(m,g if mode!='clean' else {},make_mode(m,g,mode,prof),'row',delta):
            return torch.cat([counts(late(m,z,r,True),w,b,y) for z,r,y in cache]).sum(1).cpu().numpy().astype('int32')
    for win in ['recover','intact']:
        f=folder/(win+'.npz')
        if f.exists():continue
        cache=[]
        for x,y in data:
            z,r=embed(m,x)
            cache.append((early(m,z,r,win=='recover'),r,y))
        ct={'clean':eval_batch(cache,'clean')}
        for kind in ['shift','shuffle','reverse']:
            for d in [-2,2]:
                ct[kind+str(d)]=eval_batch(cache,kind,d)
        npwrite(f,**ct)
        print(name,win,'CLS done',time.ctime())
        del cache
    for fill in ['constant','reflect']:
        check()
        f=folder/(fill+'.npz')
        if f.exists():continue
        ct={}
        for top in [0,64]:
            cache=[]
            for x,y in data:
                x=F.pad(x[:,:,32:192,:],(0,0,top,64-top),mode=fill)
                z,r=embed(m,x)
                cache.append((early(m,z,r,True),r,y))
            for off in [0,128]:
                start=top+off
                area='edge' if start in [0,192] else 'inside'
                restricted=[]
                for z,r,y in cache:
                    mask=torch.full_like(y,3)
                    mask[:,start:start+32]=y[:,32+off:64+off]
                    restricted.append((z,r,mask))
                for kind in ['clean','local','grid','grid_perm']:
                    key=area+'_'+kind
                    ct[key]=ct.get(key,0)+eval_batch(restricted,kind,start//16 if kind=='local' else 0)
            del cache,restricted
        def gt(t):return t.reshape(-1,2,2).sum(2)
        for arr in ct.values():assert np.array_equal(gt(arr),gt(ct['edge_clean']))
        npwrite(f,**ct)
        print(name,fill,'complete',time.ctime())
if __name__=='__main__':
    setup()
    assert sha(out2.read_bytes())==json.loads(manifest2.read_text())['sha256']
    for name in ['small','base']:run(name)
