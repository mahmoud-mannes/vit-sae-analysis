from intervene import *
from geometry import run
@torch.no_grad()
def dose(name):
    src=provenance(['dose.py','geometry.py','intervene.py','recovery_common.py','fetch.py','env.sh'])
    m,tf=model(name)
    chunks=images(tf,3000,512,64)
    for win in ('recover','intact'):
        cache=[]
        for x,y in chunks:
            z,r=embed(m,x)
            cache.append((early(m,z,r,win=='recover'),r,y.cuda()))
        for ax in ('row','col'):
            check()
            path=ROOT/'dose'/name/(win+'_'+ax+'.json')
            if path.exists():
                assert json.loads(path.read_text())['source']==src
                continue
            out=dict(source=src,results={})
            for d in [0,-4,-2,-1,1,2,4]:
                for mode in (['clean'] if d==0 else ['shift','shuffle','reverse','random']):
                    group=random_group(name,980) if mode=='random' else TOP[name]
                    with edit(m,group if d else {},'shift' if mode=='random' else mode,ax,d):
                        p=torch.cat([late(m,z,r) for z,r,y in cache])
                    y=torch.cat([y for z,r,y in cache])
                    out['results'][mode+str(d)]=dict(nll=F.cross_entropy(p,y,reduction='none').tolist(),correct=(p.argmax(1)==y).int().tolist())
            save(path,out)
            print(name,win,ax,'finished',time.ctime())
if __name__=='__main__':
    setup()
    for name in ['small','base']:
        run(name)
        torch.cuda.empty_cache()
        dose(name)
