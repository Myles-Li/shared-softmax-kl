"""Fixed constructions from the exploratory checks, including failures."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys, json, math, itertools
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from gaussian import fit
root=Path(sys.argv[1])
print('V seed lower upper means')
for V in (2048,16384,65536):
    k=128
    L=math.log(V/k)
    d=int(.1*k*L)
    for seed in range(1181,1185):
        A=np.random.default_rng(seed).normal(size=(V,2*d))
        pi=np.r_[np.full(16,.25/16),np.full(112,.75/112)]
        hi,lo,_=fit(A,pi,1,L,seed,'total')
        W=A[:,:d]
        h=[]
        for g in [W[:16],W[16:k]]:
            m=g.mean(0)
            h.append(m/np.linalg.norm(m)*math.sqrt(d/len(g)))
        assert np.sum(np.square(h))<=L
        z=W@np.array(h).T
        mix=logsumexp(z[:k]-logsumexp(z,axis=0)+np.log([.25,.75]),axis=1)
        loss=pi@(np.log(pi)-mix)
        print(V,seed,lo,hi,loss,flush=True)
        assert loss>hi

vocab=json.loads((root/'14mtokenizer.json').read_bytes())['model']['vocab']
raw=(root/'14mmodel.safetensors').read_bytes()
def read(key):
    n=int.from_bytes(raw[:8],'little')
    s=json.loads(raw[8:8+n])[key]
    l,h=s['data_offsets']
    return np.frombuffer(raw[8+n+l:8+n+h],dtype='<f2').astype(float).reshape(s['shape'])
A=read('embed_out.weight')
off=A@read('gpt_neox.final_layer_norm.bias')
W=A*read('gpt_neox.final_layer_norm.weight')
W-=W.mean(1,keepdims=True)
words=['A B C D E F G H','January February March April May June July August',
       '0 1 2 3 4 5 6 7','red blue green yellow black white orange purple',
       'open close walk read write drive run listen','apple train window music house flower river sky']
sets=[[vocab[chr(288)+t] for t in s.split()] for s in words]
def oracle(S,T):
    def loss(u,final=False):
        v=u/np.linalg.norm(u)
        logits=(W@v[:-1]*math.sqrt(128)+off)/T
        l=logits-logsumexp(logits)
        if final:return l
        g=np.r_[(np.exp(l)@W-W[S].mean(0))*math.sqrt(128)/T,0.]
        return -l[S].mean(),(g-v*(v@g))/np.linalg.norm(u)
    out=minimize(loss,np.r_[W[S].mean(0),.04],method='L-BFGS-B',jac=True,
                 options=dict(ftol=1e-14,maxiter=240,maxcor=22))
    return loss(out.x,True)
parts=[oracle(S,1) for S in sets]
print('groups single mix cold')
for i,j in itertools.combinations(range(6),2):
    S=sets[i]+sets[j]
    def risk(l):return -l[S].mean()-math.log(len(S))
    mix=risk(np.logaddexp(parts[i],parts[j])-math.log(2))
    print(i,j,risk(oracle(S,1)),mix,risk(oracle(S,.5)),flush=True)

