"""Fetch pinned inputs only. Run with a separate writable data directory."""
from pathlib import Path
import hashlib, sys, time, requests

expected={name:digest for name,sz,digest in (row.split() for row in Path(__file__).with_name('inputs.txt').read_text().splitlines())}
def fetch(name,url):
    path = root / name
    for attempt in range(4):
        try:
            if not path.exists():
                with requests.get(url,stream=True,timeout=60) as r:
                    r.raise_for_status()
                    with path.with_suffix('.part').open('wb') as f:
                        for b in r.iter_content(1<<20):
                            f.write(b)
                path.with_suffix('.part').replace(path)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest!=expected[name]:
                raise ValueError('Input digest mismatch for '+name)
            print(name,path.stat().st_size,digest,flush=True)
            return
        except requests.RequestException:
            if attempt==3: raise
            time.sleep(2**attempt)

root=Path(sys.argv[1])
root.mkdir(exist_ok=True,parents=True)
for t,rev in [('14m','cf967c0a9a04383db6f7b1108d86b2962634b4ac'),('70m','a39f36b100fe8a5377810d56c3f4789b9c53ac42')]:
    for f in ['config.json','tokenizer.json','model.safetensors']:
        fetch(t+f,'https://huggingface.co/EleutherAI/pythia-'+t+'/resolve/'+rev+'/'+f)
for mod in 'argparse pathlib subprocess random heapq functools statistics csv gzip textwrap tarfile string fractions shutil'.split():
    for src in ['Doc/library/'+mod+'.rst','Lib/'+mod+'.py']:
        fetch(src.split('/')[-1],'https://raw.githubusercontent.com/python/cpython/v3.11.9/'+src)
