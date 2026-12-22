"""Finite diagnostic. Uses no vocabulary with exp(L) rows. No claim of a rate from this grid."""
import csv,sys,math
from pathlib import Path
from fractions import Fraction as F
import numpy as np
def exact():
    a=[F(4)**i for i in range(-2,3)]
    t=[6,0,13,0,6]
    assert sum(t)==25 and sum(v*i*i for v,i in zip(t,range(-2,3)))==48
    prod=math.prod(((F(99,100)+z*5/sum(a)/100)**j) for j,z in zip(t,a))
    assert prod>1
    # A pooled test without equal student energies can fail.
    ratio=1
    for i,j in [(0,4),(100,99)]:
        C=lambda n:(F(2)**n+F(2)**(-n))/2
        ratio*=100*C(j)/(99*C(i)+C(j))
    assert 16 < 100**2-99**2 and ratio>1
    print('Remote rational improvement',float(prod))
def run(path):
    exact()
    rng=np.random.default_rng(814)
    with (path/'window.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow('k L rep even_balanced contrast cross common mean direct predicted'.split())
        for k in [9,10,13,14]:
            bits=(np.arange(2**(k-1))[:,None]>>np.arange(k))&1
            s=(2*bits-1).astype(float)
            s=s[np.abs(s.sum(1))<=3]
            p=(1+s.mean(1))/2
            ok=np.abs(s.sum(1))<=1
            for rep in range(48):
                Z=rng.normal(size=(k,k))
                H=(Z+Z.T)/math.sqrt(2*k)
                e=((s@H)*s).sum(1)/k
                w=H.sum()/k
                z=(s@H).sum(1)/k
                gp=(w+e+2*z)/(4*p)
                gn=(w+e-2*z)/(4*(1-p))
                assert np.max(np.abs(gp+gn-w-e+2*(p-.5)*(gp-gn)))<1e-12
                best=np.argmax(np.where(ok,e,-np.inf))
                for L in (k*k,64*k*k,k**4):
                    shift=.54 # illustration, not a numerical estimate of a limit
                    A=1.5
                    c=(A-shift/math.sqrt(L))**2/2
                    def cost(q,g):
                        C=np.sqrt(c+math.sqrt(c/L)*g)
                        return np.maximum(0,A*q-C*np.sqrt(q))*math.sqrt(L)
                    direct=cost(p,gp)+cost(1-p,gn)
                    middle=shift-(e+w)/(2*math.sqrt(2))
                    dev=A*math.sqrt(L)*(p-.5)-z/math.sqrt(2)
                    app=np.maximum(np.maximum(0,middle),(middle+np.abs(dev))*.5)
                    assert np.allclose(app,(np.maximum(0,middle+dev)+np.maximum(0,middle-dev))*.5)
                    out.writerow([k,L,rep,int(k%2==0),e[best],z[best],w,middle[best],direct.min(),app.min()])
if __name__=='__main__':run(Path(sys.argv[1]))
