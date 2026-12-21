"""Patch queries only, except explicit reverse control. No spatial wrap."""
from recovery_common import *
from timm.layers import apply_rot_embed_cat as rotate
from functools import partial
from contextlib import contextmanager
import torch.nn.functional as F

def parameters(r,axis,delta):
    # Derive the selected dimension from the runtime phase table.
    i=int(r.shape[0]**.5) if axis=='row' else 1
    s,c=r[i].chunk(2)
    theta=torch.atan2(s,c)
    active=theta.abs()>1e-6
    angle=theta*delta
    return torch.cat([angle.sin(),angle.cos()]),active

def components(a,q0,k0,v,r,axis,delta,mode,permutation):
    phase,active=parameters(r,axis,delta)
    q=rotate(q0[:,:,1:],r)*a.scale
    k=rotate(k0[:,:,1:],r)
    ck=k0[:,:,:1]
    if mode=='reverse':
        cq=rotate(q0[:,:,:1],phase)*a.scale
        full=torch.cat((ck,k),2)
        logits=cq@full.transpose(-1,-2)
        logits[:,:,:,:1]=(q0[:,:,:1]*a.scale)@ck.transpose(-1,-2)
        return logits.softmax(-1)@v,None
    C=q@ck.transpose(-1,-2)
    P=q@k.transpose(-1,-2)
    if mode=='observe':
        Z=P.logsumexp(-1,keepdim=True)
        return None,(C,Z,(C-Z).sigmoid())
    if mode in ('shift','shuffle','block','same','common'):
        if mode=='block':
            C=C.fill_(-torch.inf)
        if mode in ('shift','shuffle'):
            altered=q@rotate(ck,phase).transpose(-1,-2)
            C=altered if mode=='shift' else C+(altered-C)[:,:,permutation,:]
        if mode=='common':
            C=rotate(q,phase)@rotate(ck,phase).transpose(-1,-2)
            P=rotate(q,phase)@rotate(k,phase).transpose(-1,-2)
        return torch.cat((C,P),-1).softmax(-1)@v,None
    # letter(s) after "keep_" specify clean terms. Off-axis values, CLS query,
    # and value vectors are unchanged at this intervention site.
    if not mode.startswith('keep_'):raise ValueError(mode)
    keep=mode[5:]
    qn=torch.where(active,q0[:,:,1:]*a.scale,q)
    kn=torch.where(active,k0[:,:,1:],k)
    Pn=qn@kn.transpose(-1,-2)
    c=C if 'c' in keep else qn@ck.transpose(-1,-2)
    z=(P if 'z' in keep else Pn).logsumexp(-1,keepdim=True)
    mix=(P if 'm' in keep else Pn).softmax(-1)@v[:,:,1:]
    return mix+(c-z).sigmoid()*(v[:,:,:1]-mix),None

def forward(a,x,rope=None,attn_mask=None,is_causal=False,*,hs,axis,delta,mode,perm,**kw):
    assert a.num_prefix_tokens==1 and not a.rotate_half and not a.training and a.gate is None
    assert attn_mask is None and not is_causal and not kw and rope.shape==(x.shape[1]-1,128)
    b,n,d=x.shape
    q,k,v=a.qkv(x).reshape(b,n,3,a.num_heads,a.head_dim).permute(2,0,3,1,4).unbind(0)
    q,k=a.q_norm(q),a.k_norm(k)
    Q=torch.cat((q[:,:,:1],rotate(q[:,:,1:],rope)),2)
    K=torch.cat((k[:,:,:1],rotate(k[:,:,1:],rope)),2)
    y=F.scaled_dot_product_attention(Q,K,v)
    edited,_=components(a,q[:,hs],k[:,hs],v[:,hs],rope,axis,delta,mode,perm)
    if mode=='reverse': y[:,hs,:1]=edited
    else: y[:,hs,1:]=edited
    return a.proj_drop(a.proj(a.norm(y.transpose(1,2).reshape(b,n,d))))

@contextmanager
def edit(m,group,mode,axis='row',delta=0):
    changed=[]
    try:
        for i,hs in group.items():
            if not hs: continue
            a=m.blocks[i].attn
            assert 'forward' not in vars(a)
            perm=torch.randperm(196,generator=torch.Generator().manual_seed(273+i)).cuda()
            a.forward=partial(forward,a,hs=hs,axis=axis,delta=delta,mode=mode,perm=perm)
            changed.append(a)
        yield
    finally:
        for a in changed:del a.forward

def early(m,z,r,window):
    for b in m.blocks[:6]:
        z=b(z,rope=None if window else r)
    return z

def late(m,z,r,probe=False):
    for b in m.blocks[6:11]:z=b(z,rope=r)
    if probe:return m.blocks[11].norm1(z)[:,1:]
    return m.forward_head(m.norm(m.blocks[11](z,rope=r)))

def random_group(name,seed):
    rng=np.random.default_rng(seed)
    n=6 if name=='small' else 12
    return {i:sorted(int(h) for h in rng.choice([h for h in range(n) if h not in hs],len(hs),replace=False)) for i,hs in TOP[name].items()}

def validate(name,m,x):
    z,r=embed(m,x[:8])
    for ax,ix in [('row',14),('col',1)]:
        phase,mask=parameters(r,ax,2)
        assert int(mask.sum())==32
        torch.testing.assert_close(phase,r[ix*2],rtol=1e-5,atol=1e-6)
    assert not (parameters(r,'row',1)[1]&parameters(r,'col',1)[1]).any()
    z=early(m,z,r,True)
    native=late(m,z,r)
    errors={}
    for mode,delta in [('same',0),('shift',0),('common',2),('keep_czm',0),('reverse',0)]:
        with edit(m,TOP[name],mode,'row',delta):trial=late(m,z,r)
        err=(trial-native).norm()/native.norm()
        errors[mode]=err.item()
        assert err<1e-4,(mode,err)
    # Exact targeted-logit test against an independent attention implementation.
    a=m.blocks[6].attn
    x=m.blocks[6].norm1(z)
    b,n,d=x.shape
    q,k,v=a.qkv(x).reshape(b,n,3,a.num_heads,-1).permute(2,0,3,1,4).unbind(0)
    q,k=a.q_norm(q),a.k_norm(k)
    Q=torch.cat((q[:,:,:1],rotate(q[:,:,1:],r)),2)
    K=torch.cat((k[:,:,:1],rotate(k[:,:,1:],r)),2)
    logits=(Q*a.scale)@K.transpose(-1,-2)
    for ax,ix in [('row',14),('col',1)]:
        for sign in [-1,1]:
            ang=r[ix*2].clone()
            ang[:64]*=sign
            ref=logits.clone()
            ref[:,0:1,1:,:1]=(Q[:,0:1,1:]*a.scale)@rotate(k[:,0:1,:1],ang).transpose(-1,-2)
            assert not torch.equal(ref,logits)
            y=a.proj(a.norm((ref.softmax(-1)@v).transpose(1,2).reshape(b,n,d)))
            with edit(m,{6:[0]},'shift',ax,sign*2):
                trial=a(x,rope=r)
            er=((y-trial).norm()/y.norm()).item()
            assert er<1e-5
            errors[ax+str(sign)]=er
    print('invariance',name,errors)
    return errors
