"""Post-protocol spatial diagnostic on 512 fresh independent patch permutations."""
from routes import *
from geometry import prepare
from scipy.stats import spearmanr

@torch.no_grad()
def run(name):
    m,tf=model(name)
    chunks=images(tf,4536,512,64)
    folder=ROOT/'spatial'/name
    win='recover'
    profile=readprofile(name,win)
    source=provenance(['spatial.py','recovery_common.py','geometry.py','intervene.py','routes.py','env.sh',f'results/geometry/{name}/recover_profiles.json'])
    u=np.arange(196)
    row=np.abs(np.subtract.outer(u//14,u//14))
    col=np.abs(np.subtract.outer(u%14,u%14))
    def stats(mat):
        def corr(d,mask):
            a=np.triu(mask,1)
            return float(spearmanr(-d[a],mat.numpy()[a])[0])
        return [ssdc(mat),corr(row,col==0),corr(col,row==0)]
    for win in ['intact','recover']:
        cache=prepare(m,chunks,win=='recover')
        jobs=list(arms(name,win)) if win=='recover' else [('clean',{},'same','row')]
        if win=='recover':jobs.append(('floor',{},'same','row'))
        for key,g,kind,axis in jobs:
            check()
            p=folder/(win+'_'+key+'.json')
            if p.exists():
                assert json.loads(p.read_text())['source']==source
                continue
            with edit(m,g,make_mode(m,g,kind,profile),axis):
                mats=[]
                for z,r,start in cache:
                    if key=='floor':
                        for block in m.blocks[6:11]:z=block(z,rope=None)
                        feat=m.blocks[11].norm1(z)[:,1:]
                    else:feat=late(m,z,r,True)
                    mats.append(sim(feat))
            s=stats(sum(mats)/512)
            save(p,dict(source=source,full=s,half1=stats(sum(mats[:4])/256),half2=stats(sum(mats[4:])/256)))
            print(name,win,key,s,flush=True)
        del cache
if __name__=='__main__':
    setup()
    for name in ['small','base']:run(name)
