"""Fit corrections from scratch on training prefixes. Select by separate dev files."""
from features import *
import math,csv
# number of score coordinates, context features, nonlinear component
spec={'base':(0,0,''),'temp':(1,1,''),'adaptive':(1,4,''),'history':(2,4,''),
      'temp2':(1,4,'mix'),'history2':(2,4,'mix'),'negative':(2,4,'neg'),
      'cache':(3,4,''),'cache2':(3,4,'mix'),'flex':(3,4,'tanh'),
      'bias':(3,4,'bias'),'rank4':(3,4,'rank'),'compact':(2,1,'mix'),
      'linear':(2,1,''),'bias2':(3,4,'both'),'temp_mem':(2,4,'quad')}
def init(method,X,f,z,p,ids,q,training,seed,V):
    torch.manual_seed(seed)
    n,k,typ=spec[method]
    a=[torch.zeros(k,n,device=D)]
    if typ in ('mix','tanh','neg','both'):
        u=torch.randn(n,device=D)
        a.extend((.06*u/u.norm(),torch.zeros(k,device=D)))
    if typ=='quad':a.append(torch.zeros(n,device=D))
    if typ in ('bias','rank','both'):
        a.append(torch.zeros(V,device=D))
        if typ=='rank':
            a.extend((torch.randn(q.size(-1),4,device=D)/math.sqrt(q.size(-1)),torch.zeros(V,4,device=D)))
    return [v.requires_grad_() for v in a]
def delta(method,a,X,f,ids,q):
    n,k,typ=spec[method]
    if n==0:return 0.
    x=X[:,:,:n]
    b=f[:,:k]@a[0]
    y=(x*b[:,None]).sum(-1)
    if typ in ('mix','tanh','neg','both'):
        u=(x*a[1]).sum(-1)+(f[:,:k]@a[2])[:,None]
        if typ=='tanh':y=y+u.tanh()
        else:y=y+(1 if typ=='mix' else -1)*(F.softplus(2*u)-u-math.log(2))
    if typ=='quad':
        y=y+(x.square()*a[1]).sum(-1)
    if typ in ('bias','rank','both'):
        bias=a[3] if typ=='both' else a[1]
        y=y+(bias[ids] if ids is not None else bias)
        if typ=='rank':
            r=q.float()@a[2]
            y=y+((r[:,None]*a[3][ids]).sum(-1) if ids is not None else r@a[3].T)
    return y
def risk(y,p,mode):
    if mode=='kd':return (p*(p.clamp_min(1e-38).log()-y.log_softmax(1))).sum(1)
    if mode=='tv':return (y.softmax(1)-p).abs().sum(1)*.5
    if mode=='label':return -y.log_softmax(1)[:,0]
    raise ValueError(mode)
def train(root,key,mode,store,out,seeds):
    start=time.perf_counter()
    X,f,z,t,ids,q,fix=torch.load(root/(key+'-fit.pt'),weights_only=True,map_location=D)
    V=151936 if key.startswith(('qwen','half')) else 49152
    p=t.softmax(1)
    train=len(X)*40//52
    assert train*52==len(X)*40 and (mode=='label')==key.endswith('-large')
    result={}
    for method in spec:
        kind=spec[method][2]
        best,where,params=1e20,None,[]
        for seed in seeds if kind in ('mix','neg','tanh','rank','both') else seeds[:1]:
            a=init(method,X,f,z,p,ids,q,train,seed,V)
            opt=torch.optim.Adam(a,lr=.001 if kind=='quad' else (.003 if kind=='rank' else .016),foreach=False)
            for epoch in range(41 if method!='base' else 1):
                if epoch:
                    ix=torch.randint(train,(768,),device=D)
                    opt.zero_grad(set_to_none=True)
                    loss=risk(z[ix]+delta(method,a,X[ix],f[ix],ids[ix],q[ix]),p[ix],mode).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(a,1.)
                    opt.step()
                if epoch%4==0:
                    with torch.no_grad():
                        s=slice(train,None)
                        ondev=float(risk(z[s]+delta(method,a,X[s],f[s],ids[s],q[s]),p[s],mode).mean())
                        if ondev<best:
                            best,where,params=ondev,(epoch,seed),[x.detach().cpu().clone() for x in a]
        result[method]=[x.tolist() for x in params] if kind not in ('rank','bias','both') else None
        if result[method] is None:torch.save(params,root/f'{key}-{mode}-{method}.pt')
        print(key,mode,method,*where,round(best,7),sum(x.numel() for x in params),flush=True)
        out.writerow([key,mode,method,*where,best,sum(x.numel() for x in params)])
    store.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    print('seconds incl validation',round(time.perf_counter()-start,2),'peak MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)
def read(root,key,mode,path):
    obj=json.loads(path.read_text())
    return {m:([torch.tensor(v,device=D) for v in a] if a is not None else torch.load(root/f'{key}-{mode}-{m}.pt',map_location=D,weights_only=True)) for m,a in obj.items()}
if __name__=='__main__':
    root,path=map(Path,sys.argv[1:3])
    for key in sys.argv[3:]:
        for mode in (['label'] if key.endswith('-large') else ['kd','tv']):
            with (path/f'{key}-{mode}-dev.csv').open('w',newline='') as out:
                w=csv.writer(out)
                w.writerow('model objective method epoch seed dev params'.split())
                train(root,key,mode,path/f'{key}-{mode}.json',w,[37,43,71])
