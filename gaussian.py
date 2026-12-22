"""Finite Gaussian controls. All numbers here are floating point."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np, csv, sys, time
from scipy.optimize import minimize
from scipy.special import logsumexp

def fit(A,p,r,L,seed,mode,initial=None):
    n=len(p)
    d=A.shape[1]
    per=mode=='per'
    rows=r if per else 1
    # Slack coordinate on each ball. Random initialization without grouping.
    shape=(rows,r*d//rows+1)
    h0=np.random.default_rng(seed+83500).normal(size=shape)
    if initial is not None:h0=initial
    def loss(x,detail=False):
        a=x.reshape(shape)
        u=a/np.linalg.norm(a,axis=1,keepdims=True)
        h=u[:,:-1].reshape(r,d)*np.sqrt(L)
        logits=A@h.T
        l=logits-logsumexp(logits,axis=0)
        m=logsumexp(l[:n],axis=1)-np.log(r)
        val=p@(np.log(p)-m)
        post=p[:,None]*np.exp(l[:n]-np.log(r)-m[:,None])
        grad=np.exp(l)*post.sum(0)
        grad[:n]-=post
        g=grad.T@A
        if detail:
            assert np.max(np.sum(h*h,1) if per else np.sum(h*h))<=L*(1+2e-14)
            return val,val-(g*h).sum()-np.sqrt(L)*np.linalg.norm(g),h
        b=np.zeros_like(a)
        b[:,:-1]=g.reshape(rows,-1)*np.sqrt(L)
        b-=u*(u*b).sum(1,keepdims=True)
        return val,(b/np.linalg.norm(a,axis=1,keepdims=True)).ravel()
    opt=minimize(loss,h0.ravel(),jac=True,method='L-BFGS-B',
                 options={'ftol':1e-14,'gtol':1e-10,'maxiter':220 if r==1 else 105,'maxcor':20})
    v,lo,h=loss(opt.x,True)
    # Recompute by explicitly forming probabilities.
    z=h@A.T
    P=np.exp(z-z.max(1,keepdims=True))
    mix=(P/P.sum(1,keepdims=True)).mean(0)
    assert abs(p@np.log(p/mix[:n])-v)<1e-9
    return v,lo,h

def run(path):
    with open(path,'w',newline='') as out:
        w=csv.writer(out)
        w.writerow('V k d seed target columns lo wide joint per seconds'.split())
        for V,n,c,seeds in [(2048,128,.1,range(1181,1185)),(16384,128,.1,range(1181,1185)),
                            (65536,128,.1,range(1181,1185)),(2048,64,.1,range(8310,8316)),
                            (8192,64,.1,range(8340,8346)),(4096,32,.55,range(8510,8516)),
                            (8192,32,1.4,range(8510,8516))]:
            L=np.log(V/n)
            d=int(c*n*L)
            for seed in seeds:
                rng=np.random.default_rng(seed)
                A=rng.normal(size=(V,2*d))
                Bs={'left':A[:,:d].copy()}
                if seed>8000:Bs.update(right=A[:,d:].copy(),fresh=rng.normal(size=(V,d)))
                for name,f,m in [('flat',.5,.5),('tiers',.125,.25)]:
                    j=int(n*f)
                    p=np.r_[np.full(j,m/j),np.full(n-j,(1-m)/(n-j))]
                    hi,lo,_=fit(A,p,1,L,seed,'total')
                    for tag,B in Bs.items():
                        start=time.perf_counter()
                        jv,_,h=fit(B,p,2,L,seed,'total')
                        # Per-branch relaxation includes the joint candidate.
                        init=np.c_[h,np.sqrt(np.maximum(0,L-(h*h).sum(1)))]
                        pv=fit(B,p,2,L,seed,'per',init)[0]
                        w.writerow([V,n,d,seed,name,tag,lo,hi,jv,min(pv,jv),time.perf_counter()-start])
                        out.flush()
            print(V,n,d,'done',flush=True)
if __name__=='__main__':run(sys.argv[1])

