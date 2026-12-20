from stats import *
def matched():
    rows=[]
    for name in names:
        folder=R/'matched'/name
        verify(load(folder/'sources.json'))
        w=weights(384)
        def read(key):
            with np.load(folder/(key+'.npz')) as d:
                return {k:iou(w@v) for k,v in d.items()}
        def emit(key,d):
            for k,v in d.items():rows.append(dict(model=name,setting=key,comparison=k,**band(v)))
        for fill in ['constant','reflect']:
            s=read(fill)
            for a in ['inside','edge']:
                s[a+'_local_change']=s[a+'_local']-s[a+'_clean']
                s[a+'_grid_change']=s[a+'_grid']-s[a+'_grid_perm']
            for k in ['local_change','grid_change']:
                s[k+'_edge_minus_inside']=s['edge_'+k]-s['inside_'+k]
            emit(fill,s)
        effects=[]
        for win in wins:
            s=read(win)
            for mode in ['shift','shuffle','reverse']:
                s[mode+'_change']=(s[mode+'2']+s[mode+'-2'])/2-s['clean']
            s['shift_minus_shuffle']=s['shift_change']-s['shuffle_change']
            emit(win,s)
            effects.append(s)
        emit('difference',{k:v-effects[1][k] for k,v in effects[0].items()})
    save('matched',rows)
def spatial():
    rows=[]
    for name in names:
        files=sorted((R/'spatial'/name).glob('*.json'))
        assert len(files)==32
        for f in files:
            j=load(f)
            verify(j['source'])
            for split in ['full','half1','half2']:
                total,vertical,horizontal=j[split]
                rows.append(dict(model=name,arm=f.stem,split=split,ssdc=total,same_column=vertical,same_row=horizontal))
    save('spatial',rows)
def bridge():
    rows=[]
    for name in names:
        for data in ['rpi','pets','imagenet']:
            j=load(R/'bridge'/name/(data+'.json'))
            verify(j['source'])
            assert j['task_outputs_verified']==(data!='rpi')
            for key,v in j['ssdc'].items():
                rows.append(dict(model=name,data=data,n=j['n'],arm=key,ssdc=v['full'],**{f'quarter_{i+1}':a for i,a in enumerate(v['quarters'])}))
    save('same_inputs',rows)
if __name__=='__main__':
    for stage in ['matched','audit','spatial','bridge']:assert (R/(stage+'.exit')).read_text().strip()=='0'
    matched()
    spatial()
    bridge()
