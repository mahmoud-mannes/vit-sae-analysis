"""Shared, frozen FP32 and ImageNet protocol. No downloads from model code."""
import os, sys, json, hashlib, io, shutil, subprocess, platform, time
from pathlib import Path
import numpy as np
import torch
import timm
from PIL import Image
from safetensors.torch import load_file
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from importlib import metadata

SEED=20260908
ROOT=Path('results')
TOP={'small':{6:[0],7:[2,4,3],8:[4],9:[3]},'base':{6:[6,1,2],7:[2],8:[10,11]}}
NAMED={'small':(7,4),'base':(6,6)}
def sha(data):
    return hashlib.sha256(data).hexdigest()
def save(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=1,allow_nan=False))
    tmp.replace(path)
def check():
    if shutil.disk_usage('.').free<2500000000: raise RuntimeError('low scratch space')
    if int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))<32000000: raise RuntimeError('low RAM')
def setup():
    check()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.cuda.set_per_process_memory_fraction(0.55)
    info={'python':sys.version,'os':platform.platform(),'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),
          'gpu':torch.cuda.get_device_name(),'driver':subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip(),
          'packages':{k:metadata.version(k) for k in ['torch','torchvision','timm','numpy','scipy','safetensors','pyarrow','pillow','huggingface-hub','filelock','fsspec','packaging','typing-extensions','pyyaml','tqdm','requests']}}
    save(ROOT/'environment.json',info)
def model(name):
    m=timm.create_model(f'vit_{name}_patch16_rope_224.naver_in1k',pretrained=False,dynamic_img_size=True)
    m.load_state_dict(load_file(f'inputs/{name}.safetensors'),strict=True)
    m.eval().cuda()
    assert len(m.blocks)==12 and m.num_prefix_tokens==1 and m.pos_embed is None
    cfg=timm.data.resolve_model_data_config(m)
    return m,timm.data.create_transform(**cfg,is_training=False)
def images(transform,start,n,batch):
    table=pq.ParquetFile('inputs/val.parquet')
    data=next(table.iter_batches(batch_size=start+n)).slice(start,n)
    assert len(data)==n
    records=data.to_pylist()
    digest=sha(b''.join(hashlib.sha256(r['image']['bytes']).digest() for r in records))
    print('data',start,n,digest,'classes',len({r['label'] for r in records}),flush=True)
    chunks=[]
    for i in range(0,n,batch):
        sel=records[i:i+batch]
        x=torch.stack([transform(Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB')) for r in sel])
        y=torch.tensor([r['label'] for r in sel])
        chunks.append((x,y))
    save(ROOT/f'data_{start}_{n}_{batch}.json',dict(start=start,count=n,batch=batch,transform=str(transform),sha256=digest,
             batch_sha256=[sha(x.numpy().tobytes()+y.numpy().tobytes()) for x,y in chunks]))
    return chunks
def rpi_batches(chunks):
    # DataLoader iterator consumes one CPU int64 before the first hook.
    g=torch.Generator().manual_seed(SEED)
    torch.empty((),dtype=torch.int64).random_(generator=g)
    for x,y in chunks:
        yield x,y,torch.randperm(196,generator=g)
def embed(m,x,perm=None):
    x=m.patch_embed(x.cuda())
    if perm is not None:x=x.flatten(1,2)[:,perm].reshape_as(x)
    z,r=m._pos_embed(x)
    assert r.shape==(z.shape[1]-1,128)
    return m.norm_pre(z),r
def ssdc(mat):
    i,j=np.triu_indices(196,1)
    d=abs(i//14-j//14)+abs(i%14-j%14)
    return float(spearmanr(-d,mat.numpy()[i,j])[0])
def sim(z):
    z=z/z.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    return (z@z.transpose(-2,-1)).sum(0).cpu()
def masked(r,hs,heads):
    a=r.expand(heads,-1,-1).clone()
    a[hs,:,:64]=0
    a[hs,:,64:]=1
    return a[None]
def provenance(names):
    return {f:sha(Path(f).read_bytes()) for f in names}
