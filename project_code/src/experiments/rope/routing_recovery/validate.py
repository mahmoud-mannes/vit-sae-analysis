"""Read-only artifact checks. Also run stats.py and extra_stats.py to rebuild tables."""
from stats import *
def run():
    for line in Path('CODE.sha256').read_text().splitlines():
        h,k=line.split('  ')
        verify({k:h})
    for stage in ['dose','dense','transfer','confirm','matched','audit','spatial','bridge']:
        assert (R/f'{stage}.exit').read_text().strip()=='0'
    ids={**load(R/'pets.json')['parts'],**load(R/'extra.json')['parts']}
    assert list(map(len,[ids[k] for k in ['train','dev','test','extra']]))==[1536,192,768,384]
    assert len(set(sum(ids.values(),[])))==2880
    for n in names:
        paths=R/'dense'/n
        verify(load(paths/'sources.json'))
        checks=load(R/'audit'/n/'check.json')
        assert checks['n']==768 and max(checks['max_abs'].values())==0 and max(checks['counts_differ'].values())==0
        sel=load(paths/'selected.json')
        assert len(sel['dev'])==57 and len(sel['ranking'])==15
        assert min((v,k) for k,v in sel['dev'].items() if k.startswith('off') and len(k)==5)[1]==sel['ids'][0]
        for folder in [d for d in paths.iterdir() if d.is_dir()]:
            config=load(folder/'checks.json')
            assert config['tokens']==(int(folder.name.split('_')[1])//16)**2
            assert max([config['error'],*config['checks'].values()])<1e-4
            clean=np.load(folder/'clean.npz')['cm']
            if 'test' in folder.name:
                ref=np.load(paths/'test_224_intact'/'clean.npz')['cm'][:len(clean)]
                assert np.array_equal(clean.reshape(len(clean),4,2,2).sum(-1),ref.reshape(len(clean),4,2,2).sum(-1))
            for p in folder.glob('*.npz'):
                t=np.load(p)['cm']
                assert (t>=0).all() and len(t)==len(clean)
                assert np.array_equal(t.reshape(-1,4,2,2).sum(-1),clean.reshape(-1,4,2,2).sum(-1))
        for win in wins:
            tr=R/'transfer'/n/win
            gt=load(tr/'clean.json')['target']
            for p in tr.glob('*.json'):
                if p.stem=='checks':continue
                x=load(p)
                assert x['target']==gt and np.array_equal(np.asarray(gt)==x['pred'],x['correct'])
        main=paths/'test_224_recover'
        def independent(key):
            arr=np.load(main/(key+'.npz'))['cm'].sum((0,1)).reshape(2,2)
            return 50*sum(arr[i,i]/(arr[i,:].sum()+arr[:,i].sum()-arr[i,i]) for i in (0,1))
        lookup=[r for r in csv.DictReader(open('dense_effects.csv')) if (r['model'],r['window'],r['region'],r['n'],r['contrast'])==(n,'recover','all','768','M-CZ')]
        assert len(lookup)==1 and abs(independent('m')-independent('cz')-float(lookup[0]['estimate']))<1e-6
        print(n,'verified',lookup[0])
if __name__=='__main__':run()
