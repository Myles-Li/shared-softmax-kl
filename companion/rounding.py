"""Independent check of the joint-budget radius adjustment. Decimal arithmetic, no sampling."""
from decimal import Decimal as D, getcontext
from pathlib import Path
import sys,csv
def run(path):
    getcontext().prec=62
    with (path/'rounding.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('A k coefficient adjusted_ratio searched_ratio h predicted_h'.split())
        for T in map(D,['0.4','0.8','1','1.2','1.38']):
            F=1+T*T/2
            x=F/T
            h=F/(x-T)
            K=2*T*h+x*(h-T)**2/(2*T)
            for k in [1001,10001,100001,1000001,10000001,100000001]:
                d=1/D(2*k)
                def costs(q):
                    m=(T*T-q*q).sqrt()
                    return tuple((D('.5')+s*d)*(1+(m+s*q)**2/2)-x*(m+s*q)*(1+s*2*d).sqrt()/2 for s in [1,-1])
                q0=h*d*T/(T*T+(h*d)**2).sqrt()
                def obj(q):return sum(max(0,a) for a in costs(q))
                lo,hi=-T/3,T/3
                # Symmetric perturbation over a local interval. No assumption about the global minimizer.
                for i in range(160):
                    a,b=(2*lo+hi)/3,(lo+2*hi)/3
                    if obj(a)<obj(b):hi=b
                    else:lo=a
                q=(hi+lo)/2
                aa,bb=obj(q0)/(K*d*d),obj(q)/(K*d*d)
                w.writerow([T,k,K,aa,bb,q/d,h])
                if k>100000000:
                    assert abs(bb-1)<D('1e-4') and abs(aa-1)<D('1e-4') and abs(q/d/h-1)<D('1e-4')
            print(T,'K',float(K),'ratios',float(aa),float(bb))
if __name__=='__main__':run(Path(sys.argv[1]))
