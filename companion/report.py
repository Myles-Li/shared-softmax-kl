"""Paired differences across held-out source files. Negative differences favor the first method."""
from pathlib import Path
import sys,csv,numpy as np
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def arr(rs,m):
    a=sorted([r for r in rs if r['method']==m],key=lambda x:x['file'])
    return np.array([[float(r[x]) for x in list(r)[4:]] for r in a])
def compare(data,x,y):
    a,b=arr(data,x),arr(data,y)
    d=a-b
    rng=np.random.default_rng(8331)
    levels=np.quantile(d[rng.integers(len(d),size=(5000,len(d)))].mean(1),[.025,.975],axis=0)
    return np.stack((a.mean(0),d.mean(0),levels[0],levels[1],(d<0).sum(0)),1)
def report(path,show=False):
    w=[]
    z=[]
    for src in sorted(path.glob('*-scores.csv')):
        key=src.stem[:-7]
        a=rows(src)
        for mode in sorted(set(r['mode'] for r in a)):
            for domain in ['docs','python','in','books']:
                s=[r for r in a if r['mode']==mode and (r['domain']==domain or (domain=='in' and r['domain']!='books'))]
                methods=list(dict.fromkeys(r['method'] for r in s))
                for m in methods:
                    t=arr(s,m)
                    av=t.mean(0)
                    w.append([key,mode,domain,m,len(t),*av[:5],np.abs(av[5:]).sum()])
                pairs=[('adaptive','base'),('temp','base'),('history','adaptive'),('history2','history'),('temp2','adaptive'),('compact','linear'),('compact','base'),('cache2','cache'),('bias2','bias'),('spectral','history'),('history2','negative'),('history2','adaptive'),('history2','base'),('cache2','flex'),('bias','base'),('rank4','base')]
                for x,y in pairs:
                    if x not in methods or y not in methods:continue
                    j={'kd':0,'tv':1,'label':2}[mode]
                    c=compare(s,x,y)[j]
                    z.append([key,mode,domain,x,y,*c])
                if show and domain in ['in','books']:
                    print(key,mode,domain,' '.join(f'{v[3]} {v[5+j]:.6f}' for v in w[-len(methods):]))
    for out,header,records in [('metrics','model objective domain method files kl tv nll accuracy confidence ece',w),('paired','model objective domain first second mean_first difference lower upper wins',z)]:
        with (path/(out+'.csv')).open('w',newline='') as f:
            a=csv.writer(f)
            a.writerow(header.split())
            a.writerows(records)
if __name__=='__main__':report(Path(sys.argv[1]),True)
