"""Recompute tables and paired contrasts from raw rows. No model dependencies."""
import csv, math, statistics as st, sys
from pathlib import Path
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'results'
def rows(name):
    with (root/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def avg(v,k):return st.mean(float(a[k]) for a in v)
def table(v,keys):return ' '.join(f'{avg(v,k):.6f}' for k in keys.split())
def delta(v,k,l):return [float(a[k])-float(a[l]) for a in v]
def paired(v,k,l):
    diff=delta(v,k,l)
    return '%d/%d mean %.6f min %.6f max %.6f'%(sum(x>0 for x in diff),len(diff),st.mean(diff),min(diff),max(diff))
g=rows('gaussian')
assert len(g)==168 and max(delta(g,'wide','lo'))<1e-4
for key in dict.fromkeys((a['V'],a['k'],a['d'],a['target']) for a in g):
    rec=[a for a in g if tuple(a[k] for k in ('V','k','d','target'))==key]
    print(*key,paired(rec,'lo','joint'),paired(rec,'lo','per'),'mean wide, joint, per / L',
        *(round(avg(rec,k)/math.log(int(key[0])/int(key[1])),5) for k in ['wide','joint','per']))
for tag in ('left','right','fresh'):
    rec=[a for a in g if int(a['seed'])>8000 and a['columns']==tag]
    print(tag,paired(rec,'lo','joint'))
o=rows('refined')
for key in ['natural','permuted','top32','flat32']:
    v=[a for a in o if a['target']==key]
    assert len(v)==256
    print(key,table(v,'mass32 student lo one two total cold_lo cold two_cold'),paired(v,'lo','two'))
    for a in v:
        a['best']=min(float(a[k]) for k in ['one','two','restart','total'])
        a['bestcold']=min(float(a[k]) for k in ['cold','two_cold','restart_cold'])
    print('pooled',table(v,'best bestcold'),paired(v,'lo','best'),paired(v,'cold_lo','bestcold'))
    if key=='natural':
        print('matched',paired(v,'lo','total'))
        for i in range(4):
            print('file',i,paired(v[64*i:64*i+64],'lo','best'))
cert=(root/'integer.txt').read_text().splitlines()[1:]
assert len(cert)==8
print('integer gap bits',min(float(x.split()[-2])-float(x.split()[-1]) for x in cert))
ctrl=(root/'controls.txt').read_text().splitlines()
assert len(ctrl)==29
assert all(float(t.split()[4])>float(t.split()[3]) for t in ctrl[1:13])
assert all(float(t.split()[4])<float(t.split()[3])<float(t.split()[2]) for t in ctrl[14:])
print('group checks',12,15)
for experiment in ['pilot','extended']:
    assert (root/(experiment+'.csv')).exists()
    raw=rows(experiment)
    sel=[a for a in raw if a['file']=='-1']
    print(experiment,'head trainable stored seconds extraMiB KL NLL ECE acc four ms rate sample_ms')
    for key in dict.fromkeys(a['head'] for a in sel):
        v=[a for a in sel if a['head']==key]
        for a in v:
            assert float(a['vKL'])==min(float(b['vKL']) for b in raw if (b['head'],b['seed'])==(key,a['seed']))
        print(key,table(v,'trainable stored seconds extraMiB KL NLL ECE acc four ms rate sample_ms'))
    for key in ('one','mlp','table','wide','max','gate'):
        def group(h):return [a for a in raw if a['head']==h and a['file'] not in ('-1','')]
        b=group(key)
        if not b:continue
        m=group('mix')
        assert len(m)==len(b)==18
        diff=[float(a['NLL'])-float(c['NLL']) for a,c in zip(m,b)]
        print('mix minus',key,'seeds',*[round(st.mean(diff[i:i+6]),6) for i in (0,6,12)],
              'files',*[round(st.mean(diff[i::6]),6) for i in range(6)])
    print('total training seconds',sum(float(a['seconds']) for a in raw if a['file'] in ('','-1')))


