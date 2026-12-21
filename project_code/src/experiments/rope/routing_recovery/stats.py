"""Summarize atomic outputs locally, requiring NumPy only."""
import numpy as np, csv,json,hashlib
from pathlib import Path
from functools import lru_cache
R=Path('results')
names=('small','base')
wins=('recover','intact')
def load(p):return json.loads(p.read_text())
def verify(obj):
    for k,h in obj.items():assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==h,k
def save(name,rows):
    with open(name+'.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
@lru_cache(3)
def weights(n):
    # First row = observed statistic. Remaining rows = image bootstrap.
    rng=np.random.default_rng(4132)
    return np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=4000)])
def band(v):
    a,b=np.percentile(v[1:],[2.5,97.5])
    return dict(estimate=round(v[0],7),low=round(a,7),high=round(b,7))
def avg(t):
    t=np.array(t,float)
    return weights(len(t))@t/len(t)
def iou(c):
    tn,fp,fn,tp=c.T
    return 50*(tp/(tp+fp+fn)+tn/(tn+fp+fn))
def dose():
    out=[]
    probe=[]
    for name in names:
        for ax in ('row','col'):
            bywin={}
            for win in wins:
                obj=load(R/'dose'/name/f'{win}_{ax}.json')
                verify(obj['source'])
                j=obj['results']
                assert len(j)==25
                bywin[win]={k:np.column_stack([v['nll'],100.*(1-np.array(v['correct']))]) for k,v in j.items()}
                p=load(R/'geometry'/name/(win+'.json'))
                verify(p['source'])
                p=p['test']
                for d in [1,2,4]:
                    for mode in ['shift','reverse','shuffle']:
                        for read in ['row','col']:
                            def field(sign):return np.array(p[f'{mode}_{ax}{sign*d}'][read]['interior_mean'])
                            v=avg((field(-1)-field(1))/2)
                            probe.append(dict(model=name,axis=ax,window=win,offset=d,edit=mode,readout=read,**band(v)))
            for d in [1,2,4]:
                for mode in ['shift','reverse','shuffle','random','shift_minus_shuffle']:
                    def cost(j,mode):
                        if mode=='shift_minus_shuffle':return cost(j,'shift')-cost(j,'shuffle')
                        return (j[mode+str(d)]+j[mode+str(-d)])/2-j['clean0']
                    a,b=[avg(cost(bywin[w],mode)) for w in wins]
                    for w,t in zip((*wins,'difference'),[a,b,a-b]):
                        for i,metric in enumerate(('nll','error_pp')):
                            out.append(dict(model=name,axis=ax,window=w,offset=d,edit=mode,metric=metric,**band(t[:,i])))
    save('dose',out)
    save('probes',probe)

def pairs(s):
    tests={'M-CZ':s['m']-s['cz'],'M-clean':s['m']-s['clean'],'M-none':s['m']-s['none'],'CZ-none':s['cz']-s['none']}
    if 'range' in s:
        tests.update({'column_M-CZ':s['col_m']-s['col_cz'],'range-within':s['range']-s['within'],
        'range-CZ':s['range']-s['cz'],'within-CZ':s['within']-s['cz'],'edge-center':s['edge']-s['center'],
        'edge-clean':s['edge']-s['clean'],'center-clean':s['center']-s['clean'],
        'grid-clean':s['grid']-s['clean'],'grid-permuted':s['grid']-s['grid_perm'],'grid-plus':s['grid']-s['grid_plus']})
    if 'c' in s:
        tests['control_M-CZ']=np.mean([s[f'r{i}_m']-s[f'r{i}_cz'] for i in range(980,983)],axis=0)
        tests['net_M-CZ']=tests['M-CZ']-tests['control_M-CZ']
        tests['control_grid-permuted']=np.mean([s[f'r{i}_grid']-s[f'r{i}_grid_perm'] for i in range(980,983)],axis=0)
    return tests
def classification():
    rows=[]
    tests=[]
    for name in names:
        windows={}
        for win in wins:
            path=R/'transfer'/name/win
            s={}
            for f in sorted(path.glob('*.json')):
                if f.stem=='checks':continue
                j=load(f)
                verify(j['source'])
                assert len(j['nll'])==1024
                t=avg(np.column_stack([100*np.asarray(j['correct']),-np.asarray(j['nll'])]))
                s[f.stem]=t
                rows.append(dict(model=name,window=win,arm=f.stem,accuracy=t[0,0],nll=-t[0,1]))
            assert len(s)==(30 if win=='recover' else 14)
            windows[win]=pairs(s)
        windows['difference']={k:windows['recover'][k]-v for k,v in windows['intact'].items()}
        for win,results in windows.items():
            for k,t in results.items():
                for i,metric in enumerate(['acc_pp','negative_nll']):
                    tests.append(dict(model=name,window=win,contrast=k,metric=metric,**band(t[:,i])))
    save('classification',rows)
    save('classification_effects',tests)

def dev():
    rows=[]
    for name in names:
        folder=R/'dense'/name
        j=load(folder/'selected.json')
        s=j['dev']
        for key in sorted(j['groups']):
            g=j['groups'][key]
            heads=' '.join(f'b{i}h{h}' for i,hs in g.items() for h in hs)
            alone=sum(s['clean']-s['off'+i] for i in key[3:])
            drop=s['clean']-s[key]
            rows.append(dict(model=name,key=key,heads=heads,miou=s[key],loss=drop,excess=drop-alone,selected=key in j['ids']))
    save('head_search',rows)

def dense():
    rows=[]
    effects=[]
    regions={'all':[0,1,2,3],'border':[2,3],'interior':[0,1],'near_unlabelled':[1,3],'far_unlabelled':[0,2],
             'border_near':[3],'border_far':[2],'interior_near':[1],'interior_far':[0]}
    for name in names:
        folder=R/'dense'/name
        verify(load(folder/'sources.json'))
        pair,h1,h2=load(folder/'selected.json')['ids']
        sweep={}
        for size,n in [(224,768),(224,256),(320,256),(448,256)]:
            windows={}
            for win in wins:
                files=folder/f'test_{size}_{win}'
                cms={p.stem:np.load(p)['cm'][:n] for p in sorted(files.glob('*.npz'))}
                assert len(cms)==((33 if win=='recover' else 14) if size==224 else 4)
                assert all(t.shape==(n,4,4) for t in cms.values())
                assert all(np.array_equal(cms['clean'].sum(-1),c.sum(-1)) for c in cms.values())
                windows[win]={}
                for region,ids in regions.items():
                    if n==256 and region!='all':continue
                    keys=list(cms) if n==768 else ['clean','m','cz','none']
                    x=np.stack([cms[k][:,ids].sum(1) for k in keys],axis=1)
                    sums=(weights(n)@x.reshape(n,-1)).reshape(-1,len(keys),4)
                    s={k:iou(sums[:,i]) for i,k in enumerate(keys)}
                    for k,v in s.items():
                        rows.append(dict(model=name,size=size,n=n,window=win,region=region,arm=k,**band(v)))
                    t=pairs(s)
                    if pair in s:
                        for key in (pair,h1,h2):t['loss_'+key]=s['clean']-s[key]
                        t['pair_excess']=t['loss_'+pair]-t['loss_'+h1]-t['loss_'+h2]
                    windows[win][region]=t
                    if n==256:
                        sweep[size,win]=t['M-CZ']
                        if size!=224:t['rescue_change_vs_224']=t['M-CZ']-sweep[224,win]
                if n==768:
                    for a,b in [('border','interior'),('near_unlabelled','far_unlabelled')]:
                        windows[win][a+'_minus_'+b]={k:val-windows[win][b][k] for k,val in windows[win][a].items()}
            windows['difference']={r:{k:windows['recover'][r][k]-v for k,v in d.items()} for r,d in windows['intact'].items()}
            for win,d in windows.items():
                for region,t in d.items():
                    for k,v in t.items():
                        effects.append(dict(model=name,size=size,n=n,window=win,region=region,contrast=k,**band(v)))
    save('segmentation',rows)
    save('dense_effects',effects)
if __name__=='__main__':
    for stage in ['dose','dense','transfer','confirm']:assert (R/(stage+'.exit')).read_text().strip()=='0'
    dose()
    dev()
    classification()
    dense()
