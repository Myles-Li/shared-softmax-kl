"""Numerical evaluation of the deterministic spectrum formula for r=1,2.
Input one entry per distinct positive k*pi level. Complexity in the product
of multiplicities can be large. Only for small histograms.
"""
from itertools import product
from math import sqrt, isqrt
import numpy as np

def costs(count,w,k,c,t):
    # Enumerate how many upper levels saturate (levels in descending order).
    idx=count>0
    n=count[idx]/k
    a=w[idx]
    F=1+t*t/2
    if not len(a):return t*0
    out=np.full_like(t,np.inf)
    budget=c*t*t
    for j in range(len(a)):
        q=n[j:]@(a[j:]**2)
        rem=budget-F*F*n[:j].sum()
        z=np.sqrt(np.maximum(0,rem)/q)
        ok=(rem>=-1e-12)&(a[j]*z<=F+1e-12)
        if j:ok&=a[j-1]*z>=F-1e-12
        out[ok]=F[ok]*(n[j:]@a[j:])-z[ok]*q
    out[budget>=n.sum()*F**2-1e-12]=0
    assert np.isfinite(out).all()
    return out

def solve(count,w,c,R=1.,mesh=512,total=True):
    count=np.asarray(count,dtype=int)
    w=np.asarray(w,dtype=float)
    k=count.sum()
    assert (count>0).all() and (w>0).all() and (np.diff(w)<=0).all()
    assert abs(count@w/k-1)<1e-10 and c>0 and R>0 and mesh>0
    bound=min(R,sqrt(2))
    step=bound/mesh
    t=np.arange(mesh+1)*step
    limits=np.full(mesh+1,mesh)
    if total:
        if R<=sqrt(2):
            limits=np.array([isqrt(mesh**2-i**2) for i in range(mesh+1)])
        else:limits=np.minimum(mesh,np.sqrt(np.maximum(0,R**2-t*t))/step).astype(int)
    best=np.inf
    for split in product(*(range(m+1) for m in count)):
        s=np.asarray(split)
        if split>tuple(count-s):continue
        first=costs(s,w,k,c,t)
        second=costs(count-s,w,k,c,t)
        val=first+np.minimum.accumulate(second)[limits]
        i=val.argmin()
        if val[i]<best:
            best=val[i]
            j=second[:limits[i]+1].argmin()
            solution=(tuple(map(int,s)),float(t[i]),float(t[j]))
    wide=costs(count,w,k,2*c,t).min()
    gap=step*sqrt(2*c*(count@(w*w))/k)
    return float(best),float(wide),float(gap),solution

if __name__=='__main__':
    for n,w,c in [([32],[1],.1),([32],[1],.55),([4,28],[2,6/7],.1),
                  ([8,32],[3,.5],.05),([2,6,8],[3,1,.5],.08),
                  ([4,28],[2,6/7],.55),([32],[1],1.4)]:
        for total in [True,False]:
            a,b,e,s=solve(n,w,c,total=total)
            if len(w)==1:
                def theory(cap):
                    t=min(cap,sqrt(2*c))
                    return max(0,1-t*sqrt(2*c)+.5*t*t)
                assert -.0000001<=a-theory(2**-.5 if total else 1)<=e+1e-10
                assert -.0000001<=b-theory(1)<=e+1e-10
            print(n,w,c,'total' if total else 'per',round(a,7),round(b,7),round(e,7),s)
