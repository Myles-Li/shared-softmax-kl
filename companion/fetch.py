"""Obtain third-party inputs separately and reject any unexpected bytes."""
import hashlib,sys,time,zipfile
from pathlib import Path
from corpus import files,books_url
def sources():
    for model,rev in [
        ('HuggingFaceTB/SmolLM2-135M','93efa2f097d58c2a74874c7e644dbc9b0cee75a2'),
        ('HuggingFaceTB/SmolLM2-360M','f8027fd0eaeea54caa13c31d31b9fdc459c38b49'),
        ('HuggingFaceTB/SmolLM2-1.7B','effd688a12921b4cc83e3312b6feb579f70f9c71'),
        ('Qwen/Qwen2.5-0.5B','060db6499f32faf8b98477b0a26969ef7d8b9987'),
        ('Qwen/Qwen2.5-1.5B','8faed761d45a263340a0528343f099c05c9a4323')]:
        for f in ('config.json','tokenizer.json','model.safetensors'):
            yield model.split('/')[1]+'-'+f,'https://huggingface.co/'+model+'/resolve/'+rev+'/'+f
    for _,_,n,u in files():
        if u.startswith('https'):yield n,u
    yield 'gutenberg.zip',books_url
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def acquire(root,check):
    hashes=dict(r.split() for r in Path(__file__).with_name('inputs.txt').read_text().splitlines())
    def verify(p):
        if digest(p)!=hashes[p.name]:raise ValueError('Unexpected input '+p.name)
    root.mkdir(exist_ok=True,parents=True)
    for n,u in sources():
        p=root/n
        if not p.exists() and not check:
            import requests
            temp=root/(n+'.part')
            for trial in range(3):
                try:
                    with requests.get(u,stream=True,timeout=(20,120)) as r:
                        r.raise_for_status()
                        with temp.open('wb') as f:
                            for b in r.iter_content(1<<20):f.write(b)
                    if digest(temp)!=hashes[n]:raise ValueError('Unexpected download '+n)
                    temp.replace(p)
                    break
                except requests.RequestException:
                    if trial==2:raise
                    time.sleep(3)
        verify(p)
    with zipfile.ZipFile(root/'gutenberg.zip') as z:
        for _,_,n,u in files():
            if u.endswith('.zip'):
                p=root/n
                if not p.exists() and not check:p.write_bytes(z.read('gutenberg/'+n))
                verify(p)
    print('Verified',len(hashes),'pinned inputs')
if __name__=='__main__':acquire(Path(sys.argv[1]),'--check' in sys.argv)
