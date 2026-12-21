from routes import *
import zipfile,itertools
from concurrent.futures import ThreadPoolExecutor
import pets

def dataset(m,split,size):
    info=json.loads(pets.manifest.read_text())
    ids=info['parts'][split]
    if split=='scale':raise ValueError
    cfg=timm.data.resolve_model_data_config(m)
    mean=torch.tensor(cfg['mean'])[None,:,None,None]
    std=torch.tensor(cfg['std'])[None,:,None,None]
    with zipfile.ZipFile(pets.out) as z:
        def decode(i):
            im=Image.open(io.BytesIO(z.read(i+'.jpg'))).convert('RGB')
            mask=Image.open(io.BytesIO(z.read(i+'.png')))
            assert mask.size==im.size
            x=np.asarray(im.resize((size,size),Image.Resampling.BICUBIC))
            y=np.asarray(mask.resize((224,224),Image.Resampling.NEAREST))
            return x,y
        batch={224:64,320:32,448:16}[size]
        with ThreadPoolExecutor(4) as pool:
            for start in range(0,len(ids),batch):
                xy=list(pool.map(decode,ids[start:start+batch]))
                x,y=[torch.from_numpy(np.stack(a)) for a in zip(*xy)]
                assert int(y.min())>=1 and int(y.max())<=3
                yield (x.permute(0,3,1,2).float()/255-mean)/std,y.cuda()

def npwrite(path,**kw):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**kw)
    path.with_suffix('.tmp').replace(path)

def fit(m,folder):
    path=folder/'head.npz'
    if path.exists():
        h=np.load(path)
        return torch.tensor(h['w'],device='cuda'),torch.tensor(h['b'],device='cuda')
    # Weighted least squares using float64 sufficient statistics, intercept unpenalized.
    n=sx=sy=sxx=sxy=0
    for x,y in dataset(m,'train',224):
        z,r=embed(m,x)
        f=late(m,early(m,z,r,False),r,True).flatten(0,1).double()
        def frac(k):return F.avg_pool2d((y==k).float(),16,16).reshape(-1,1).double()
        pos,neg=frac(1),frac(2)
        w=pos+neg
        tar=pos-neg
        n+=w.sum()
        sx+=(w*f).sum(0)
        sy+=tar.sum()
        sxx+=f.T@(w*f)
        sxy+=f.T@tar
    mu=sx/n
    cov=sxx/n-torch.outer(mu,mu)
    scale=cov.diag().clamp_min(1e-10).sqrt()
    rho=(sxy[:,0]/n-mu*(sy/n))/scale
    w=torch.linalg.solve(cov/scale[:,None]/scale[None,:]+.01*torch.eye(len(scale),device='cuda'),rho)/scale
    b=sy/n-mu@w
    npwrite(path,w=w.float().cpu().numpy(),b=b.float().cpu().numpy())
    return w.float(),b.float()

def counts(feat,w,b,truth):
    side=int(feat.shape[1]**.5)
    logits=(feat@w+b).view(-1,1,side,side)
    p=F.interpolate(logits,size=224,mode='bilinear',align_corners=False)[:,0]>0
    # 0 true negative, 1 false positive, 2 false negative, 3 true positive
    category=2*(truth==1).long()+p.long()
    near=F.max_pool2d((truth==3).float(),17,1,8)>0
    u=torch.arange(224,device='cuda')
    edge=(u<32)|(u>=192)
    edge=edge[:,None]|edge
    region=2*edge.long()+near.long()
    labels=4*region+category
    labels[truth==3]=16
    hist=torch.zeros(len(p),17,dtype=torch.long,device='cuda')
    flat=labels.flatten(1)
    hist.scatter_add_(1,flat,torch.ones_like(flat))
    assert (hist.sum(1)==224**2).all()
    return hist[:,:16].reshape(-1,4,4)

def score(t):
    tn,fp,fn,tp=t.sum((0,1)).astype(float)
    return 50*(tp/(tp+fp+fn)+tn/(tn+fp+fn))

def search(name):
    heads=[(i,h) for i,hs in TOP[name].items() for h in hs]
    def pack(items):
        return {i:[h for j,h in items if i==j] for i in sorted(set(i for i,h in items))}
    for n in [1,2,5]:
        for ids in itertools.combinations(range(6),n):
            yield 'off'+''.join(map(str,ids)),pack([heads[i] for i in ids]),'keep_cz','row'

def select(folder,name):
    files=folder/'dev_224_recover'
    scores={p.stem:score(np.load(p)['cm']) for p in files.glob('*.npz')}
    ranking=sorted((scores[key],key) for key,*_ in search(name) if len(key)==5)
    pair=ranking[0][1]
    choice=[pair,'off'+pair[3],'off'+pair[4]]
    save(folder/'selected.json',dict(ids=choice,dev=scores,groups={k:g for k,g,*_ in search(name)},ranking=ranking))
    print(name,'dev',choice,{k:round(scores[k],3) for k in ['clean','cz','m','range','within',*choice]},time.ctime())
    return [arm for arm in search(name) if arm[0] in choice]

def freeze(folder,name):
    src=provenance(['dense.py','pets.py','routes.py','recovery_common.py','intervene.py','PROTOCOL.md','env.sh','results/pets.json']+
                   [f'results/geometry/{name}/{w}_profiles.json' for w in ('recover','intact')])
    path=folder/'sources.json'
    if path.exists():assert json.loads(path.read_text())==src
    save(path,src)

@torch.no_grad()
def run(name,test=False):
    m,_=model(name)
    folder=ROOT/'dense'/name
    freeze(folder,name)
    w,b=fit(m,folder)
    chosen=select(folder,name) if test else list(search(name))
    for size in ([224,320,448] if test else [224]):
        split='test' if test else 'dev'
        # Evaluation uses the first 256 test records at higher resolutions.
        data=[]
        for x,y in dataset(m,split,size):
            if size>224 and sum(len(xx) for xx,_ in data)>=256:break
            data.append((x,y))
        for win in (['recover','intact'] if test else ['recover']):
            check()
            out=folder/f'{split}_{size}_{win}'
            profile=readprofile(name,win)
            jobs=list(arms(name,win,size==224))
            if win=='recover' and size==224:jobs+=chosen
            jobs=[a for a in jobs if not (out/(a[0]+'.npz')).exists()]
            if not jobs:continue
            cache=[]
            for x,y in data:
                z,r=embed(m,x)
                assert len(r)==(size//16)**2
                cache.append((early(m,z,r,win=='recover'),y))
            z=cache[0][0][:4]
            if size==224:checks=validate_routes(m,name,z,r)
            else:checks={}
            ref=late(m,z,r,True)
            with edit(m,TOP[name],'keep_czm'):trial=late(m,z,r,True)
            err=float((trial-ref).norm()/ref.norm())
            assert err<1e-4
            save(out/'checks.json',dict(tokens=len(r),error=err,checks=checks))
            for key,g,kind,axis in jobs:
                mode=make_mode(m,g,kind,profile)
                with edit(m,g,mode,axis):
                    cm=torch.cat([counts(late(m,z,r,True),w,b,y) for z,y in cache]).cpu().numpy().astype('int32')
                npwrite(out/(key+'.npz'),cm=cm)
                print(name,split,size,win,key,len(cm),round(score(cm),4),time.ctime(),flush=True)
            del cache
        del data
    if not test:select(folder,name)

if __name__=='__main__':
    setup()
    pets_check=sha(pets.out.read_bytes())
    assert pets_check==json.loads(pets.manifest.read_text())['sha256']
    for name in ['small','base']:run(name)
