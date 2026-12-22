"""Independent arithmetic on frozen rows. Only requires saved logits' source tensors.
Use the same BF16 vocabulary GEMM, then NumPy float64 and explicit normalized branches.
"""
from features import *
import csv,numpy as np,math
def norm(z):
    a=z-z.max()
    return a-np.log(np.exp(a).sum())
def dot(p,x):
    return (p*x).sum()
def redo(z,m,t,a,b):
    X=np.stack([z,m],1)
    T=np.exp(norm(t))
    mid=a*z+b*m
    lp=norm(mid)
    p=np.exp(lp)
    grad=(X*(p-T)[:,None]).sum(0)
    gap=abs(grad).sum()+grad@np.array([a-1,b])
    Z=X-(X*p[:,None]).sum(0)
    def cov(r):
        return np.array([[dot(r,x*y) for x in Z.T] for y in Z.T])
    C=np.linalg.cholesky(cov(p))
    B=np.linalg.inv(C)
    H=B@cov(T)@B.T-np.eye(2)
    vals,R=np.linalg.eigh(H)
    v=B.T@R[:,1]
    u=Z[:,0]*v[0]+Z[:,1]*v[1]
    cap=.999999*min((1-abs(a-1))/max(1e-30,abs(v[0])),(1-abs(b))/max(1e-30,abs(v[1])))
    gain=0.
    for step in (.001,.003,.01,.03,.08,.16,.32,.64):
        d=u*min(step,cap)
        x,y=mid+d,mid-d
        lx,ly=norm(x),norm(y)
        ax,ay=x[0]-lx[0],y[0]-ly[0]
        ld=np.logaddexp(ax,ay)
        lq=np.logaddexp(lx+(ax-ld),ly+(ay-ld))
        gain=max(gain,dot(T,lq-lp))
    return gain-gap
def main(root,path):
    records=[]
    for key in ('smol','mid','qwen'):
        with (path/f'{key}-ceiling.csv').open() as f:
            a=list(csv.DictReader(f))
        args=load(root,key)
        for block in blocks(args,{'test','transfer'}):
            kind,name,_,_,z,m,t,*_=block
            if name not in ('ast.rst','calendar.py','typing.py','carroll-alice.txt'):continue
            for row in [r for r in a if r['file']==name][::7]:
                i=int(row['position_index'])
                margin=redo(*[x[i].double().cpu().numpy() for x in (z,m,t)],float(row['a']),float(row['b']))
                records.append([key,name,i,float(row['certified_margin']),margin])
    diff=np.abs(np.array([r[3]-r[4] for r in records]))
    print('Independent margin checks',len(records),'maximum discrepancy',diff.max())
    assert len(records)==36 and diff.max()<2e-5
    with (path/'independent.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('model file index main alternate'.split())
        w.writerows(records)
if __name__=='__main__':
    with torch.no_grad():main(Path(sys.argv[1]),Path(sys.argv[2]))
