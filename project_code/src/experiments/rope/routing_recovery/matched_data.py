"""Fresh Oxford test images for a post-development matched-content study."""
from pets import *
out2=Path('inputs/extra.zip')
manifest2=Path('results/extra.json')
def fetch():
    rng=np.random.default_rng(11297)
    with archive('annotations',19173078,'95a8c909bbe2e81eed6a22bccdf3f68f') as tf:
        def split(name):
            lines=tf.extractfile('annotations/'+name+'.txt').read().decode().splitlines()
            return rng.permutation(sorted(l.split()[0] for l in lines if l.strip())).tolist()
        split('trainval')
        test=split('test')
        assert test[:768]==json.loads(manifest.read_text())['parts']['test']
        ids=test[768:1152]
        wanted=set(ids)
        masks={Path(e.name).stem:tf.extractfile(e).read() for e in tf.getmembers() if e.name.startswith('annotations/trimaps/') and Path(e.name).stem in wanted}
    with archive('images',791918971,'5c4f3ee8e5d25df40f4fd59a7f44e54c') as tf:
        imgs={Path(e.name).stem:tf.extractfile(e).read() for e in tf if e.isfile() and Path(e.name).stem in masks and e.name.endswith('.jpg')}
    assert set(imgs)==set(ids) and len(ids)==384
    with zipfile.ZipFile(out2,'w') as z:
        for i in ids:
            assert shutil.disk_usage('.').free>2700000000
            for suffix,raw in [('.jpg',imgs[i]),('.png',masks[i])]:z.writestr(zipfile.ZipInfo(i+suffix),raw)
    obj=dict(parts={'extra':ids},sha256=hashlib.sha256(out2.read_bytes()).hexdigest())
    print(out2.stat().st_size,obj['sha256'])
    manifest2.write_text(json.dumps(obj,indent=1))
if __name__=='__main__':
    if not out2.exists() or not manifest2.exists():fetch()
    assert hashlib.sha256(out2.read_bytes()).hexdigest()==json.loads(manifest2.read_text())['sha256']
