"""Exact held-out full-vocabulary reductions. No token pruning at test time."""
from learn import *
def stats(z,t,y):
    l=z.log_softmax(1)
    p=l.exp()
    r=t.log_softmax(1)
    u=r.exp()
    kl=(u*(r-l)).sum(1)
    tv=(p-u).abs().sum(1)*.5
    conf,guess=p.max(1)
    acc=(guess==y).float()
    nll=-l.gather(1,y[:,None]).flatten()
    bins=F.one_hot((10*conf).long().clamp_max(9),10).float()
    return torch.cat((torch.stack([kl,tv,nll,acc,conf],1),bins*(conf-acc)[:,None]),1).mean(0)
def certificate(X,z,t):
    # Recenter at the fitted midpoint. Unit variance in the two-dimensional whitened coordinates.
    p=z.softmax(1)
    u=t.softmax(1)
    x=X[:,:,:2]
    mean=(p[:,:,None]*x).sum(1,keepdim=True)
    x=x-mean
    def moment(x,p):
        a,b=x.unbind(2)
        return torch.stack(((a*a*p).sum(1),(a*b*p).sum(1),(a*b*p).sum(1),(b*b*p).sum(1)),1).reshape(-1,2,2)
    P=moment(x,p).double()
    Y=torch.linalg.solve_triangular(torch.linalg.cholesky(P),x.transpose(1,2).double(),upper=False).transpose(1,2).float()
    S=moment(Y,u)-moment(Y,p)
    return Y,S,(moment(Y,p)-torch.eye(2,device=D)).abs().max()
def spectral(root,key,params):
    # Fit and choose a single amplitude on training data only. Dev available for diagnostics.
    X,f,z,t,ids,q,fix=torch.load(root/(key+'-fit.pt'),weights_only=True,map_location=D)
    cut=len(X)*40//52
    mid=z+delta('history',params['history'],X,f,ids,q)
    Y,S,err=certificate(X,mid,t)
    lam,Q=torch.linalg.eigh(S[:cut].mean(0))
    v=Q[:,-1]
    d=Y@v
    def check(b):
        ret=F.softplus(2*b*d)-b*d-math.log(2)
        return risk(mid+ret,t.softmax(1),'kd')
    base=check(0)
    b=0
    best=0.
    for e in range(-14,0):
        gain=float((base-check(2.**e))[:cut].mean())
        if gain>best and lam[-1]>0:best=gain;b=2.**e
    return v,b,[*lam.tolist(),*v.tolist(),b,best,float((base-check(b))[cut:].mean()),float(err)]
def evaluate(root,path,key):
    start=time.perf_counter()
    modes=['label'] if key.endswith('-large') else ['kd','tv']
    params={mode:read(root,key,mode,path/f'{key}-{mode}.json') for mode in modes}
    large='label' in params
    if not large:
        v,b,fit=spectral(root,key,params['kd'])
        print(key,'spectral',fit,flush=True)
        (path/f'{key}-spectral.json').write_text(json.dumps(fit)+'\n')
    args=load(root,key.removesuffix('-large'))
    header=['mode','domain','file','method','kl','tv','nll','acc','confidence']+['bin'+str(i) for i in range(10)]
    with (path/f'{key}-scores.csv').open('w',newline='') as out,(path/f'{key}-moment.csv').open('w',newline='') as check:
        w=csv.writer(out)
        w.writerow(header)
        cwriter=csv.writer(check)
        cwriter.writerow(['domain','file','entry11','entry12','entry22','mean_directional','oracle_pos_fraction','whiten_error','local_step_gain'])
        for kind,name,y,c,z,m,t,l,q,bq in blocks(args,{'test','transfer'}):
            if large:z,m,q=t,l,bq
            X,f=factors(z,m,c)
            rows=[]
            labels=[]
            for mode in modes:
                for method,a in params[mode].items():
                    pred=z+delta(method,a,X,f,None,q)
                    st=stats(pred,t,y)
                    rows.append(st)
                    labels.append([mode,kind,name,method])
                    if mode=='kd' and method=='history':
                        Y,S,err=certificate(X,pred,t)
                        proj=Y@v
                        d=proj*b
                        adj=F.softplus(2*d)-d-math.log(2)
                        rows.append(stats(pred+adj,t,y))
                        labels.append([mode,kind,name,'spectral'])
                        M=S.mean(0)
                        # Per-prefix direction with teacher access, for the sign diagnostic only.
                        val,U=torch.linalg.eigh(S)
                        best=(Y*U[:,None,:,-1]).sum(-1)
                        step=torch.minimum(.04*torch.ones_like(val[:,1]),1/best.abs().amax(-1))
                        d=best*step[:,None]
                        a=F.softplus(2*d)-d-math.log(2)
                        gain=(t.softmax(1)*a).sum(1)-(pred.log_softmax(1)+a).logsumexp(1)
                        cwriter.writerow([kind,name]+torch.stack((M[0,0],M[0,1],M[1,1],v@M@v,(val[:,1]>0).float().mean(),err,gain.mean())).tolist())
            for label,vv in zip(labels,torch.stack(rows).cpu().tolist()):
                w.writerow(label+vv)
    print('evaluated',key,time.perf_counter()-start,torch.cuda.max_memory_allocated()//2**20,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        for key in sys.argv[3:]:
            evaluate(Path(sys.argv[1]),Path(sys.argv[2]),key)
