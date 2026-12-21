from routes import *
@torch.no_grad()
def test(name):
    m,tf=model(name)
    chunks=images(tf,3512,1024,64)
    for win in ['recover','intact']:
        folder=ROOT/'transfer'/name/win
        src=provenance(['routes.py','transfer.py','recovery_common.py','intervene.py','env.sh','PROTOCOL.md',f'results/geometry/{name}/{win}_profiles.json'])
        prof=readprofile(name,win)
        cache=[]
        for x,y in chunks:
            z,r=embed(m,x)
            cache.append((early(m,z,r,win=='recover'),y.cuda()))
        save(folder/'checks.json',validate_routes(m,name,cache[0][0][:4],r))
        y=torch.cat([y for z,y in cache])
        for key,g,kind,axis in arms(name,win):
            check()
            path=folder/(key+'.json')
            if path.exists():
                assert json.loads(path.read_text())['source']==src
                continue
            mode=make_mode(m,g,kind,prof)
            with edit(m,g,mode,axis):
                p=torch.cat([late(m,z,r) for z,_ in cache])
            obj=dict(source=src,nll=F.cross_entropy(p,y,reduction='none').tolist(),correct=(p.argmax(1)==y).int().tolist(),target=y.tolist(),pred=p.argmax(1).tolist())
            save(path,obj)
            print(name,win,key,np.mean(obj['correct']),np.mean(obj['nll']),time.ctime())
        del cache
if __name__=='__main__':
    setup()
    for name in ['small','base']:test(name)
