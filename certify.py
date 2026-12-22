"""Integer proofs for the eight fixed supports. Run without -O."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import hashlib, json, sys, re, math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from scipy.linalg import qr
from fractions import Fraction
if not __debug__:raise RuntimeError('assertions required')
root=Path(sys.argv[1])
raw=(root/'14mmodel.safetensors').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1'
tok=(root/'14mtokenizer.json').read_bytes()
assert hashlib.sha256(tok).hexdigest()=='870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2'
F=1<<24
def tensor(name,shape):
    h=int.from_bytes(raw[:8],'little')
    t=json.loads(raw[8:8+h])[name]
    s,e=t['data_offsets']
    assert t['dtype']=='F16' and t['shape']==shape
    return np.frombuffer(raw[8+h+s:8+h+e],dtype='<f2').astype(float).reshape(shape)
A=tensor('embed_out.weight',[50304,128])
b,g=[tensor('gpt_neox.final_layer_norm.'+k,[128]) for k in ['bias','weight']]
def asint(M):
    v=(M*F).astype(np.int64)
    assert np.array_equal(M*F,v) and abs(v).max()<2**30
    return v
X=np.c_[np.ones(len(A),dtype=np.int64)*F,asint(A)]
Q=np.ascontiguousarray(np.linalg.qr(A-A.mean(0))[0]*np.sqrt(len(A)))
def product(M,n):
    # Nonnegative integer vector times narrow signed matrix.
    assert min(n)>=0 and max(n)<1<<60 and M.dtype==np.int64
    assert len(n)*65535*int(abs(M).max())<1<<63
    return sum((((n>>s)&65535)@M).astype(object)*(1<<s) for s in range(0,60,16))
def proof(S,rank):
    k=len(S)
    def loss(x):
        z=Q@x
        if rank:z[S]=-np.inf
        y=-Q[S]@x
        p=np.exp(z-logsumexp(z))
        m=np.exp(y-logsumexp(y)) if rank else np.full(k,1/k)
        return logsumexp(z)+(logsumexp(y) if rank else y.mean()),p@Q-m@Q[S]
    u=minimize(loss,np.zeros(128),jac=True,method='L-BFGS-B',
        options=dict(maxiter=440,ftol=1e-15,gtol=1e-11,maxcor=35)).x
    z=Q@u
    if rank:z[S]=-np.inf
    p=np.exp(z-logsumexp(z))
    y=-Q[S]@u
    m=np.exp(y-logsumexp(y)) if rank else np.full(k,1/k)
    if not rank:
        # Refine moment matching by Newton before the integer check.
        for _ in range(4):
            mu=p@Q
            u-=np.linalg.solve((Q.T*p)@Q-np.outer(mu,mu),mu-m@Q[S])
            z=Q@u
            p=np.exp(z-logsumexp(z))
    order=np.argsort(-p)[:1024]
    J=order[qr(np.c_[np.ones(len(order)),Q[order]].T,pivoting=True,mode='economic')[2][:129]]
    T,D=1<<57,1<<64
    n=np.rint(T*p).astype(np.int64)
    v=np.rint(T*m).astype(np.int64)
    if rank:
        assert set(J).isdisjoint(S) and not n[S].any() and min(v)>0
    else:assert all(int(a)*k==T for a in v)
    assert len(set(J))==129
    B=X[J].T.astype(object)
    Y=np.vectorize(int,otypes=[object])(np.rint(np.linalg.inv(B.astype(float))*D))
    E=int(abs(D*np.eye(129,dtype=object)-B@Y).sum(1).max())
    assert E<D
    residual=product(X[S],v)-product(X,n)
    num=int(abs(Y).sum(1).max())*int(abs(residual).max())
    r=(num+D-E-1)//(D-E)
    assert 0<=r<int(n[J].min())
    if rank:return E,r,int(n[J].min())
    # The corrected integer-scaled masses lie in [lo,hi].
    lo=n.copy()
    hi=n.copy()
    lo[J]-=r
    hi[J]+=r
    assert int(max(hi))<T
    ent=sum(int(a)*(57*32-(int(h)**32).bit_length()) for a,h in zip(lo,hi))
    return Fraction(ent,32*T)-(k.bit_length()-1)
def feasible(S):
    W=A*g
    W-=W.mean(1,keepdims=True)
    off=A@b
    def loss(x):
        t=np.linalg.norm(x)
        u=x/t
        z=W@u[:-1]*128**.5+off
        dz=np.exp(z-logsumexp(z))
        dz[S]-=1/len(S)
        grad=np.r_[dz@W,0.]*128**.5
        return logsumexp(z)-z[S].mean(),(grad-u*(u@grad))/t
    u=minimize(loss,np.r_[W[S].mean(0),.03],jac=True,method='L-BFGS-B',
        options=dict(maxiter=170,maxcor=24,ftol=1e-13)).x
    R=1<<14
    h=np.rint(u[:-1]/np.linalg.norm(u)*128**.5*.9999*R).astype(np.int64)
    h=128*h-h.sum()
    assert sum(int(x)**2 for x in h)<128*(128*R)**2 and sum(map(int,h))==0
    a=asint(g).astype(object)*h+asint(b).astype(object)*(128*R)
    # Compute every logit as an exact rational with denominator 128 R F^2.
    assert max(abs(a))<1<<60
    M=X[:,1:]
    logits=product(M.T,np.maximum(a,0).astype(np.int64))-product(M.T,np.maximum(-a,0).astype(np.int64))
    den=128*R*F**2
    top=max(logits)
    G=1<<90
    def bracket(t):
        # (1-t/N)^N <= exp(-t) <= (1+t/N)^(-N), fixed point rounding.
        N=(1<<18)*den
        l=max(0,(N-t)*G//N)
        u=(N*G+N+t-1)//(N+t)
        for _ in range(18):
            l=l*l//G
            u=(u*u+G-1)//G
        return l,u
    pairs=[bracket(int(top-x)) for x in logits]
    norm=sum(y for _,y in pairs)
    return [Fraction(pairs[i][0],norm) for i in support]

vocab=json.loads(tok)['model']['vocab']
pool=sorted(i for t,i in vocab.items() if re.fullmatch(chr(288)+'[a-z]{3,}',t))
assert len(pool)==18350
rng=np.random.default_rng(822074)
print('k trial residual_bound inverse_correction min_pivot single_lower_bits mix_upper_bits')
for k in [16,32]:
    for trial in range(4):
        support=rng.choice(pool,k,replace=False)
        ranking=proof(support,True)
        lower=proof(support,False)
        p,q=[feasible(s) for s in np.split(support,2)]
        mass=math.prod(k*(a+b)/2 for a,b in zip(p,q))
        assert 0<mass<=1
        upper=Fraction(1+mass.denominator.bit_length()-mass.numerator.bit_length(),k)
        assert lower-upper > Fraction(8854,10000)
        print(k,trial,*ranking,float(lower),float(upper),flush=True)


