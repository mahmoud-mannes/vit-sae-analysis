import hashlib, json, shutil, time, urllib.request, pathlib, concurrent.futures
from pathlib import Path
spec = {
 'val.parquet': ('datasets/benjamin-paine/imagenet-1k-256x256/resolve/1bd0400450249a7fe90c0aece37d0d03e7ea956a/data/validation-00000-of-00002.parquet',351766666,'399ae54c309fa71f99b6f3c121ad4507ae3103f0205923e6695b6a6bac52c6eb'),
 'small.safetensors':('timm/vit_small_patch16_rope_224.naver_in1k/resolve/91eb2b2dbd275277ba865c63d20b8c26c7cfbfb5/model.safetensors',87952704,'1dd7ee99ea8ce47b882d10473c2ce2e35be5dd2c9e126dd6740559108993d844'),
 'base.safetensors':('timm/vit_base_patch16_rope_224.naver_in1k/resolve/7845c682313a4e85dd3eef793812130b9385b795/model.safetensors',345755224,'dceceb74a1201af5006126c87020717d784a9f554b320c12f886402dc43173bc')
}
def fetch(name):
 url,size,digest=spec[name]
 dest=Path('inputs')/name
 if dest.exists():
  assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
  return
 part=dest.with_suffix('.partial')
 for attempt in range(3):
  try:
   h=hashlib.sha256()
   with urllib.request.urlopen('https://huggingface.co/'+url,timeout=60) as response,part.open('wb') as out:
    while data:=response.read(2**20):
     assert out.tell()+len(data)<=size and shutil.disk_usage('.').free>2500000000
     h.update(data)
     out.write(data)
   assert part.stat().st_size==size and h.hexdigest()==digest
   part.replace(dest)
   print('verified',name,digest,flush=True)
   return
  except Exception as exc:
   if attempt==2: raise
   print(name,type(exc).__name__,flush=True)
   time.sleep(3)
if __name__=='__main__':
 assert shutil.disk_usage('.').free>2500000000+sum(v[1] for k,v in spec.items() if not (Path('inputs')/k).exists())
 with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(fetch,spec))
 Path('results/inputs.json').write_text(json.dumps(spec,indent=2))
 import pyarrow.parquet as pq
 t=pq.ParquetFile('inputs/val.parquet')
 print(t.schema,t.metadata.num_rows)
