"""Independent RPI per image. Fit axes on clean arms; score paired shifts without refitting."""
from intervene import *
from scipy.stats import pearsonr

@torch.no_grad()
def profiles(m,caches,folder,tag):
    # Evaluate one patch at a time along all four boundaries. Store grid averages,
    # never raw image or hidden state dumps. Kernel fit and test images are disjoint.
    data={}
    for z0,r,start in caches:
        z=z0
        for i in range(6,11):
            block=m.blocks[i]
            a=block.attn
            x=block.norm1(z)
            b,n,d=x.shape
            q,k,v=a.qkv(x).reshape(b,n,3,a.num_heads,-1).permute(2,0,3,1,4).unbind(0)
            Q=rotate(a.q_norm(q)[:,:,1:],r)*a.scale
            k=a.k_norm(k)
            C=(Q@k[:,:,:1].transpose(-1,-2)).squeeze(-1)
            P=Q@rotate(k[:,:,1:],r).transpose(-1,-2)
            Z=P.logsumexp(-1)
            w=(C-Z).sigmoid()
            # Fit mean logits by relative offset on 600 images. Also report observed
            # log normalizers (mean of logsumexp, distinct from this predictor).
            tr=max(0,min(b,600-start))
            if tr:data[i,'logits']=data.get((i,'logits'),0)+P[:tr].sum(0).cpu().double()/600
            if start+b>800:
                test=slice(max(0,800-start),b)
                for key,stat in [('C',C),('Z',Z),('mass',w)]:
                    data[i,key]=data.get((i,key),0)+stat[test].sum(0).cpu().double()/200
            z=block(z,rope=r)
    u=np.arange(196)
    offsets=(np.subtract.outer(u//14,u//14)+13)*27+np.subtract.outer(u%14,u%14)+13
    offsets=offsets.flatten()
    counts=np.bincount(offsets)
    out={}
    for i in range(6,11):
        for h in range(m.blocks[i].attn.num_heads):
            raw=data[i,'logits'][h].numpy()
            pooled=np.bincount(offsets,weights=raw.flatten())/counts
            pred=torch.tensor(pooled[offsets].reshape(196,196)).logsumexp(-1).numpy()
            entry={key:data[i,key][h].tolist() for key in ['C','Z','mass']}
            entry.update(pred=pred.tolist(),corr=float(pearsonr(pred,entry['Z'])[0]))
            out[f'b{i}_h{h}']=entry
    save(folder/(tag+'_profiles.json'),out)

@torch.no_grad()
def features(m,caches):
    return torch.cat([late(m,z,r,probe=True) for z,r,_ in caches])

def train(X,axis):
    torch.manual_seed(0)
    u=torch.arange(196,device='cuda')
    y=(u//14 if axis=='row' else u%14)
    ytr=y.repeat(600)
    yva=y.repeat(200)
    Xtr=X[:600].flatten(0,1)
    mu=Xtr.mean(0)
    sd=Xtr.std(0).clamp_min(1e-6)
    tr=(Xtr-mu)/sd
    va=(X[600:800].flatten(0,1)-mu)/sd
    probe=torch.nn.Linear(X.shape[-1],14).cuda()
    opt=torch.optim.AdamW(probe.parameters(),lr=.005)
    best=-1
    for ep in range(20):
        for ids in torch.randperm(len(tr),device='cuda').split(512):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(probe(tr[ids]),ytr[ids]).backward()
            opt.step()
        with torch.no_grad():
            acc=(probe(va).argmax(1)==yva).float().mean().item()
            if acc>best:
                best=acc
                state={k:v.detach().clone() for k,v in probe.state_dict().items()}
                epoch=ep
    probe.load_state_dict(state)
    probe.eval()
    @torch.no_grad()
    def evaluate(feats):
        logits=probe((feats-mu)/sd)
        coord=logits.softmax(-1)@torch.arange(14,device='cuda',dtype=torch.float)
        idx=(y>=2)&(y<=11)
        return dict(accuracy=(logits.argmax(-1)==y).float().mean(-1).tolist(),interior_mean=coord[:,idx].mean(-1).tolist(),
                    grid_acc=(logits.argmax(-1)==y).float().mean(0).tolist())
    return evaluate,dict(val=best,epoch=epoch+1)

@torch.no_grad()
def prepare(m,chunks,window):
    g=torch.Generator().manual_seed(20260908)
    caches=[]
    start=0
    for x,_ in chunks:
        # Independent RPI per image prevents a shared permutation across splits.
        perm=torch.stack([torch.randperm(196,generator=g) for _ in x]).cuda()
        f=m.patch_embed(x.cuda())
        f=f.flatten(1,2).gather(1,perm[...,None].expand(-1,-1,f.shape[-1])).reshape_as(f)
        z,r=m._pos_embed(f)
        caches.append((early(m,m.norm_pre(z),r,window),r,start))
        start+=len(x)
    return caches

def run(name):
    src=provenance(['geometry.py','intervene.py','recovery_common.py','fetch.py','PLAN.md','env.sh','extras.txt'])
    folder=ROOT/'geometry'/name

    m,tf=model(name)
    chunks=images(tf,0,1000,100)
    with torch.no_grad():save(folder/'validation.json',validate(name,m,chunks[0][0]))
    for tag in ['recover','intact']:
        check()
        path=folder/(tag+'.json')
        if path.exists():
            assert json.loads(path.read_text())['source']==src
            continue
        caches=prepare(m,chunks,tag=='recover')
        profiles(m,caches,folder,tag)
        axes=['row','col']
        with edit(m,TOP[name],'same'): x=features(m,caches)
        fit={}
        out={'source':src,'training':{},'test':{}}
        for a in axes:
            fit[a],out['training'][a]=train(x,a)
        out['test']['normal']={a:fit[a](x[800:]) for a in axes}
        del x
        for ax in axes:
            for delta in (-4,-2,-1,1,2,4):
                for mode in ['shift','shuffle','reverse']:
                    with edit(m,TOP[name],mode,ax,delta): test=features(m,caches[8:])
                    out['test'][f'{mode}_{ax}{delta}']={a:fit[a](test) for a in axes}
        save(path,out)
        print(name,tag,{a:np.mean(out['test']['normal'][a]['accuracy']) for a in axes},flush=True)
        del caches
if __name__=='__main__':
    setup()
    for name in ['small','base']:run(name)
