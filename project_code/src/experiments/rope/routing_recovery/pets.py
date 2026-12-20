"""Prepare a seeded subset. Both source archives stay in process memory."""
import io, tarfile, zipfile, hashlib, time, requests, json, shutil
from pathlib import Path
import numpy as np
out=Path('inputs/pets.zip')
manifest=Path('results/pets.json')
def archive(filename,size,digest):
    url='https://www.robots.ox.ac.uk/~vgg/data/pets/data/'+filename+'.tar.gz'
    for attempt in range(4):
        try:
            with requests.get(url,stream=True,timeout=90) as response:
                response.raise_for_status()
                buf=io.BytesIO()
                for block in response.iter_content(2**20):
                    buf.write(block)
                    assert buf.tell()<=size
                assert buf.tell()==size and hashlib.md5(buf.getbuffer()).hexdigest()==digest
                buf.seek(0)
                print(filename,size,digest,flush=True)
                return tarfile.open(fileobj=buf,mode='r:gz')
        except Exception:
            if attempt==3:raise
            time.sleep(3)
def prepare():
    rng=np.random.default_rng(11297)
    with archive('annotations',19173078,'95a8c909bbe2e81eed6a22bccdf3f68f') as tf:
        def split(name):
            lines=tf.extractfile('annotations/'+name+'.txt').read().decode().splitlines()
            return rng.permutation(sorted(l.split()[0] for l in lines if l.strip())).tolist()
        tr=split('trainval')
        parts=dict(train=tr[:1536],dev=tr[1536:1728],test=split('test')[:768])
        ids=sum(parts.values(),[])
        assert len(set(ids))==2496
        wanted=set(ids)
        masks={Path(e.name).stem:tf.extractfile(e).read() for e in tf.getmembers() if e.name.startswith('annotations/trimaps/') and Path(e.name).stem in wanted}
    with archive('images',791918971,'5c4f3ee8e5d25df40f4fd59a7f44e54c') as tf:
        imgs={Path(e.name).stem:tf.extractfile(e).read() for e in tf if e.isfile() and Path(e.name).stem in masks and e.name.endswith('.jpg')}
    assert set(imgs)==set(ids)
    temp=out.with_suffix('.part')
    with zipfile.ZipFile(temp,'w') as z:
        for i in ids:
            assert shutil.disk_usage('.').free>2700000000
            for suffix,raw in [('.jpg',imgs[i]),('.png',masks[i])]:z.writestr(zipfile.ZipInfo(i+suffix),raw)
    temp.replace(out)
    obj=dict(parts=parts,sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    print(out.stat().st_size,obj['sha256'])
    manifest.write_text(json.dumps(obj,indent=1))
if __name__=='__main__':
    if not out.exists() or not manifest.exists():prepare()
    assert hashlib.sha256(out.read_bytes()).hexdigest()==json.loads(manifest.read_text())['sha256']
