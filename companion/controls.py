"""Additional diagonal log-probability scaling and parameter-matched affine controls."""
from learn import *
def phi(x,f):
    # Eight existing coefficients and three more context features for each slope.
    return torch.cat([f,f[:,1:2].square(),f[:,2:3].square(),f[:,1:2]*f[:,2:3]],1)
def correct(kind,A,x,f,z,ids):
    if kind=='diag':
        return z+z*((A[ids] if ids is not None else A)+0.)
    return z+(x[:,:,:2]*(phi(x,f)@A)[:,None]).sum(2)
def fit(root,key,mode):
    torch.manual_seed(37)
    X,f,z,t,ids,q,fix=torch.load(root/(key+'-fit.pt'),weights_only=True,map_location=D)
    p=t.softmax(1)
    cut=len(X)*40//52
    store={}
    lp=z.log_softmax(1)-fix
    for kind in ['diag','affine14']:
        a=torch.zeros((151936 if key.startswith('qwen') else 49152,) if kind=='diag' else (7,2),device=D,requires_grad=True)
        opt=torch.optim.Adam([a],lr=.005 if kind=='diag' else .016)
        best=1e20
        for step in range(41):
            if step:
                i=torch.randint(cut,(768,),device=D)
                opt.zero_grad(set_to_none=True)
                pr=correct(kind,a,X[i],f[i],lp[i],ids[i])+fix[i]
                risk(pr,p[i],mode).mean().backward()
                torch.nn.utils.clip_grad_norm_([a],1.)
                opt.step()
            if step%4==0:
                with torch.no_grad():
                    i=slice(cut,None)
                    dev=float(risk(correct(kind,a,X[i],f[i],lp[i],ids[i])+fix[i],p[i],mode).mean())
                    if dev<best:
                        store[kind]=(a.detach().clone(),dev,step)
                        best=dev
    return store
def check(root,path,key):
    modes=['label'] if key.endswith('-large') else ['kd','tv']
    store={mode:fit(root,key,mode) for mode in modes}
    with torch.no_grad(),(path/f'{key}-controls.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow('mode method step dev domain file kl tv nll'.split())
        for domain,name,y,c,z,m,t,l,q,bq in blocks(load(root,key.removesuffix('-large')),{'test','transfer'}):
            if modes==['label']:z,m=t,l
            X,f=factors(z,m,c)
            for mode in modes:
                for kind,(a,dev,step) in store[mode].items():
                    pred=correct(kind,a,X,f,z.log_softmax(1),None)
                    kl=risk(pred,t.softmax(1),'kd').mean()
                    tv=risk(pred,t.softmax(1),'tv').mean()
                    nll=F.cross_entropy(pred,y)
                    w.writerow([mode,kind,step,dev,domain,name,*torch.stack([kl,tv,nll]).tolist()])
    print('controls',key,torch.cuda.max_memory_allocated()//2**20,flush=True)
if __name__=='__main__':
    for key in sys.argv[3:]:check(Path(sys.argv[1]),Path(sys.argv[2]),key)
