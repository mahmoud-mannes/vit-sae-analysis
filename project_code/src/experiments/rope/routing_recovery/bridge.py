"""Post-hoc comparison on the exact inputs used by each task, plus fresh RPI."""
from dense import *
from geometry import prepare
@torch.no_grad()
def run(name):
    m,tf=model(name)
    folder=ROOT/'bridge'/name
    src=provenance(['bridge.py','dense.py','routes.py','intervene.py','recovery_common.py','geometry.py','env.sh','BRIDGE.md'])
    h=np.load(ROOT/'dense'/name/'head.npz')
    w,b=[torch.tensor(h[k],device='cuda') for k in ('w','b')]
    for source in ['pets','imagenet','rpi']:
        path=folder/(source+'.json')
        if path.exists():
            assert json.loads(path.read_text())['source']==src
            continue
        check()
        if source=='pets':
            data=list(dataset(m,'test',224))
        else:
            data=images(tf,3512 if source=='imagenet' else 5048,1024,64)
        if source=='rpi':
            # New independent patch permutations rather than reusing the earlier seed.
            gen=torch.Generator().manual_seed(4312188)
            cache=[]
            for x,y in data:
                perm=torch.stack([torch.randperm(196,generator=gen) for _ in x]).cuda()
                f=m.patch_embed(x.cuda())
                f=f.flatten(1,2).gather(1,perm[...,None].expand(-1,-1,f.shape[-1])).reshape_as(f)
                z,r=m._pos_embed(f)
                cache.append((early(m,m.norm_pre(z),r,True),r,y.cuda()))
        else:
            cache=[]
            for x,y in data:
                z,r=embed(m,x)
                cache.append((early(m,z,r,True),r,y.cuda()))
        num=sum(len(z) for z,_,_ in cache)
        output={}
        for key in ['clean','m','cz','grid','grid_perm']:
            mode=make_mode(m,TOP[name],{'clean':'same','m':'keep_m','cz':'keep_cz'}.get(key,key),readprofile(name,'recover'))
            mats=[]
            preds=[]
            with edit(m,{} if key=='clean' else TOP[name],mode):
                for z,r,y in cache:
                    for block in m.blocks[6:11]:z=block(z,rope=r)
                    feat=m.blocks[11].norm1(z)[:,1:]
                    mats.append(sim(feat))
                    if source=='pets':preds.append(counts(feat,w,b,y))
                    if source=='imagenet':preds.append(m.forward_head(m.norm(m.blocks[11](z,rope=r))).argmax(-1))
            if source=='pets':
                ref=np.load(ROOT/'dense'/name/'test_224_recover'/(key+'.npz'))['cm']
                assert np.array_equal(torch.cat(preds).cpu().numpy(),ref)
            if source=='imagenet':
                ref=json.loads((ROOT/'transfer'/name/'recover'/(key+'.json')).read_text())['pred']
                assert torch.cat(preds).tolist()==ref
            output[key]=dict(full=ssdc(sum(mats)/num),quarters=[ssdc(sum(part)/(num//4)) for part in [mats[i:i+len(mats)//4] for i in range(0,len(mats),len(mats)//4)]])
            print(name,source,key,output[key],flush=True)
        save(path,dict(source=src,n=num,ssdc=output,task_outputs_verified=source!='rpi'))
        del cache,data
if __name__=='__main__':
    setup()
    for name in ['small','base']:run(name)
