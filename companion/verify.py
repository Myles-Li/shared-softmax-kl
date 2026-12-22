"""Check an extracted copy. Reproduce the CPU calculations with NumPy, no network."""
from pathlib import Path
import hashlib,csv,re,shutil,tempfile,json
import numpy as np
from summary import summary
from report import report,rows
import rounding,window
root=Path(__file__).resolve().parent
data=root/'results'
def content(path):
    b=path.read_bytes()
    return b if path.suffix=='.pdf' else b.replace(b'\r\n',b'\n')
def check():
    if not __debug__:raise ValueError('Use Python without -O')
    hashes={n:h for h,n in (s.split('  ',1) for s in (root/'SHA256SUMS').read_text().splitlines())}
    assert len(hashes)>80
    for n,h in hashes.items():
        p=(root/n).resolve()
        assert p.is_relative_to(root) and p.is_file(),n
        assert hashlib.sha256(content(p)).hexdigest()==h,n
    for md in root.glob('*.md'):
        for url in re.findall(r'\]\(([^)]+)\)',md.read_text(encoding='utf-8')):
            if not url.startswith('https://'):assert (root/url).is_file(),url
    lean=(root/'Fork.lean').read_text(encoding='utf-8')
    assert not re.search(r'\b(sorry|admit|axiom)\b',lean)
    assert len(re.findall('^(?:lemma|theorem) ',lean,re.M))==39
    receipt=(root/'axioms.txt').read_text()
    names=re.findall(r'^#print axioms (\w+)',lean,re.M)
    assert len(names)==15 and all(('.'+n+"' depends on axioms: [propext, Classical.choice, Quot.sound]") in receipt for n in names)
    assert len((root/'inputs.txt').read_text().splitlines())==126
    assert (root/'paper.pdf').read_bytes().startswith(b'%PDF-')
    assert summary(data)==(data/'summary.txt').read_text()
    assert len(rows(data/'independent.csv'))==36
    assert max(abs(float(r['main'])-float(r['alternate'])) for r in rows(data/'independent.csv'))<1.1e-9
    for key,count in [('smol',439),('mid',463),('qwen',460)]:
        a=rows(data/f'{key}-ceiling.csv')
        assert len(a)==870 and all(float(r['box_gap'])<1e-6 for r in a)
        assert sum(r['domain']!='books' and float(r['certified_margin'])>1e-7 for r in a)==count
        assert all(abs(float(r['gain'])-float(r['box_gap'])-float(r['certified_margin']))<1e-12 for r in a)
        for x in rows(data/f'{key}-generated.csv'):
            assert 1<=float(x['tokens_per_round'])<=5.001 and 0<=float(x['overlap'])<=1.00001
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp)
        for p in data.glob('*-scores.csv'):shutil.copyfile(p,dst/p.name)
        report(dst)
        rounding.run(dst)
        window.run(dst)
        for filename in ('metrics.csv','paired.csv','rounding.csv','window.csv'):
            a,b=[rows(q/filename) for q in (data,dst)]
            assert len(a)==len(b)
            for i,j in zip(a,b):
                assert i.keys()==j.keys()
                for k in i:
                    if i[k]!=j[k]:assert np.isclose(float(i[k]),float(j[k]),atol=1e-11,rtol=1e-10),(filename,k)
    print('OK',len(hashes),'file hashes, 39 Lean declarations, 15 axiom outputs, summaries, numerical records and finite checks')
if __name__=='__main__':check()
