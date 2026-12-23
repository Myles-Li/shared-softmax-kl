"""Verify the release files, raw-table summaries and Lean receipt. Standard library only."""
import ast, csv, hashlib, math, re, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('assertions required')
def read(p):
    return (root/p).read_text(encoding='utf-8').splitlines()
entries=read('SHA256SUMS')
for line in entries:
    digest,name=line.split('  ',1)
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
for src in root.glob('*.py'):ast.parse(src.read_text(encoding='utf-8'))
for file in root.glob('*.md'):
    for target in re.findall(r'\]\(([^)]+)\)',file.read_text(encoding='utf8')):
        if not target.startswith('https://'):assert (root/target.split('#')[0]).exists(),target
lean=read('Shared.lean')
assert not re.search(r'\b(sorry|admit|sorryAx|axiom)\b','\n'.join(lean))
names=[x.split()[-1] for x in lean if x.startswith('#print axioms')]
assert len(set(names))==len(names)==36
assert {x.split('.')[1] for x in names}=={x.split()[1] for x in lean if x.startswith("theorem ")}
assert read('results/window.txt')[:2]==['lattice cases 20328','balanced bipartitions up to sign 174']
probe=[line.split() for line in read('results/window.txt')[3:]]
assert len(probe)==15 and sum(float(row[-1])<0 for row in probe[:9])==0
assert sum(float(row[-1])<0 for row in probe[9:])==2
gaps=[float(row.split()[-2])-float(row.split()[-1]) for row in read('results/integer.txt')[1:]]
assert len(gaps)==8 and min(gaps)>.8854
assert read('axioms.txt')==["'%s' depends on axioms: [propext, Classical.choice, Quot.sound]"%x for x in names]
out=subprocess.check_output([sys.executable,'-B',str(root/'summary.py')],text=True)
assert out.splitlines()==read('results/summary.txt')
chart=subprocess.check_output([sys.executable,'-B',str(root/'plot.py')],text=True)
assert chart.splitlines()==read('uniform.svg')
picture=subprocess.check_output([sys.executable,'-B',str(root/'figure.py')],text=True)
assert picture.splitlines()==read('uniform.tex')
for batch,n,m in [('pilot',22,2),('extended',28,3)]:
    with (root/'results'/(batch+'.csv')).open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==n*7+(n-1)*(m-1)
    for a in rows:
        if a['file']!='-1':continue
        samples=[b for b in rows if b['seed']==a['seed'] and b['head']==a['head'] and b['file'] not in ('','-1')]
        assert sorted(x['file'] for x in samples)==list('012345')
        for col in ('KL','NLL','acc','four'):
            assert abs(sum(float(x[col]) for x in samples)/6-float(a[col]))<2e-6
print(len(entries),'file hashes, 36 Lean receipt lines, links, chart, held-out splits and summaries verified')
