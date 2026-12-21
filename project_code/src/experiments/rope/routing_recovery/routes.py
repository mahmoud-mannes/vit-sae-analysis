"""Additional local attention counterfactuals on the original 14 by 14 lattice."""
import intervene
from intervene import *
from functools import lru_cache

@lru_cache(None)
def rings():
    i=torch.arange(196)
    d=(i[:,None]//14-i//14)**2+(i[:,None]%14-i%14)**2
    _,index=d.unique(return_inverse=True)
    return index.cuda(),F.one_hot(index).float().cuda()

def cross(radial,conditional):
    # Compute totals without atomic scatter, then replace each ring's mass.
    ids,basis=rings()
    def sums(t):
        totals=torch.einsum('bhij,ijd->bhid',t,basis)
        return totals.gather(-1,ids.expand_as(t))
    return conditional/sums(conditional).clamp_min(1e-35)*sums(radial)

def route(a,q0,k0,v,r,axis,delta,mode,permutation):
    if isinstance(mode,str):return components(a,q0,k0,v,r,axis,delta,mode,permutation)
    what,profile=mode[id(a)]
    assert len(r)==196 and axis=='row'
    q=rotate(q0[:,:,1:],r)*a.scale
    k=rotate(k0[:,:,1:],r)
    c=q@k0[:,:,:1].transpose(-1,-2)
    p=q@k.transpose(-1,-2)
    z=p.logsumexp(-1,keepdim=True)
    clean=p.softmax(-1)
    if what.startswith('grid'):
        z=z+profile
        mix=clean
    else:
        _,mask=parameters(r,'row',1)
        off=(torch.where(mask,q0[:,:,1:]*a.scale,q)@torch.where(mask,k0[:,:,1:],k).transpose(-1,-2)).softmax(-1)
        if what in ['range','within','identity']:
            mix=cross(clean,off) if what=='range' else cross(off,clean) if what=='within' else cross(clean,clean)
        else:
            assert what in ['edge','center']
            row=torch.arange(196,device=q.device)//14
            idx=((row<2)|(row>=12)) if what=='edge' else ((row>=5)&(row<9))
            mix=torch.where(idx[:,None],off,clean)
    y=mix@v[:,:,1:]
    return y+(c-z).sigmoid()*(v[:,:,:1]-y),None
intervene.components=route

def make_mode(m,g,mode,profile):
    if mode not in ['range','within','identity','edge','center','grid','grid_perm','grid_plus']:return mode
    table={}
    for i,hs in g.items():
        field=None
        if mode.startswith('grid'):
            pred=torch.tensor([profile[f'b{i}_h{h}']['pred'] for h in hs],device='cuda')
            pred=pred-pred.mean(-1,keepdim=True)
            if mode=='grid_perm':pred=pred[:,torch.randperm(196,generator=torch.Generator().manual_seed(116+i))]
            field=pred[None,:,:,None]*(1 if mode=='grid_plus' else -1)
        table[id(m.blocks[i].attn)]=(mode,field)
    return table

def readprofile(name,win):
    return json.loads((ROOT/'geometry'/name/(win+'_profiles.json')).read_text())

def arms(name,win,full=True):
    g=TOP[name]
    yield 'clean',{},'same','row'
    for mode in ['none','m','cz']:
        yield mode,g,'keep_'+mode,'row'
    if not full:return
    for mode in ['range','within','edge','center','grid','grid_perm','grid_plus']:
        yield mode,g,mode,'row'
    for mode in ['none','m','cz']:
        yield 'col_'+mode,g,'keep_'+mode,'col'
    if win=='recover':
        for mode in ['c','z','cm','zm']:
            yield mode,g,'keep_'+mode,'row'
        for seed in range(980,983):
            for mode in ['m','cz','grid','grid_perm']:
                yield f'r{seed}_{mode}',random_group(name,seed),('keep_'+mode if mode in ['m','cz'] else mode),'row'

@torch.no_grad()
def validate_routes(m,name,z,r):
    saved={}
    for kind in ['identity','keep_czm']:
        with edit(m,TOP[name],make_mode(m,TOP[name],kind,{})):v=late(m,z,r)
        baseline=late(m,z,r)
        err=float((v-baseline).norm()/baseline.norm())
        assert err<1e-4
        saved[kind]=err
    x,y=torch.randn(2,2,1,196,196,device='cuda').softmax(-1)
    out=cross(x,y)
    _,basis=rings()
    err=float((torch.einsum('bhij,ijd->bhid',out-x,basis)).abs().max())
    assert err<1e-5
    saved['ring_abs']=err
    return saved
