"""Compact data behind the tables. All averages are equal-weight file averages."""
from report import *
def summary(path):
    def avg(rs,field):return np.mean([float(r[field]) for r in rs])
    def med(rs,field):return np.median([float(r[field]) for r in rs])
    lines=[]
    def line(*args):lines.append(' '.join(str(v) if isinstance(v,str) else f'{v:.7f}' for v in args))
    for k in ['smol','mid','qwen','smol-large','qwen-large']:
        for label in ['in','books']:
            def read(what):
                return [r for r in rows(path/f'{k}-{what}.csv') if (r['domain']=='books')==(label=='books')]
            for mode in (['label'] if 'large' in k else ['kd','tv']):
                field={'label':'nll','kd':'kl','tv':'tv'}[mode]
                def means(what,methods):
                    a=read(what)
                    vals=[]
                    for m in methods:
                        v=[r for r in a if r['mode']==mode and r['method']==m]
                        assert len(v)==(18 if label=='books' else 40)*(3 if what=='context' else 1)
                        vals.append(avg(v,field))
                    return vals
                line(k,label,mode,'base temp adaptive history split bias rank4',
                    *means('scores',['base','temp','adaptive','history','history2','bias','rank4']))
                line(k,label,mode,'diag affine14 hidden_temp hidden_affine hidden_split hidden_tanh',
                    *means('controls',['diag','affine14']),*means('context',['temperature','affine','split','tanh']))
            if 'large' in k:continue
            a=read('ceiling')
            assert len(a)==(270 if label=='books' else 600)
            margins=np.array([float(r['certified_margin']) for r in a])
            line(k,label,'oracle kl gap eig_pos gain count mean_positive naked limited',
                avg(a,'kl'),avg(a,'box_gap'),np.mean([float(r['eig'])>0 for r in a]),avg(a,'gain'),
                str(sum(margins>1e-7)),np.maximum(margins,0).mean(),avg(a,'original'),avg(a,'limited'))
            a=read('moment')
            line(k,label,'pooled whitened curvature oracle_pos error',avg(a,'mean_directional'),
                avg(a,'oracle_pos_fraction'),max(float(r['whiten_error']) for r in a))
        if 'large' in k:continue
        a=rows(path/f'{k}-generated.csv')
        assert len(a)==58*8
        for m in ['base','temp','adaptive','history','history2','bias']:
            v=[r for r in a if r['method']==m]
            line(k,'generated',m,*[avg(v,t) for t in ('overlap','tokens_per_round','nll')])
        for arm in (['draft'] if k=='mid' else ['draft','large']):
            a=rows(path/f'{k}-{arm}-time.csv')
            assert len(a)==25
            for m in ['base','temp','history2']:
                v=[r for r in a if r['method']==m]
                line(k,arm,m,*[med(v,t) for t in ('step_ms','prefill_plus_24_ms','peak_MiB')])
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    out=summary(Path(sys.argv[1]))
    (Path(sys.argv[1])/'summary.txt').write_text(out)
    print(out,end='')
