"""Actual KV-cached generation and paired diagnostics on sampled target trajectories."""
from learn import *
import statistics
def sample(logp):
    # Exponential race without truncation.
    return (logp-torch.empty_like(logp).exponential_().log()).argmax(-1,keepdim=True)

def logits(model,ids,cache,all_tokens=False):
    h=model(ids,cache)
    return F.linear(h if all_tokens else h[:,-1],model.table).float()

def adjust(z,m,counts,method,params):
    if method=='base':return z
    if method=='temp':return z*(1+params[method][0].reshape(()))
    X,f=factors(z,m,counts)
    return z+delta(method,params[method],X,f,None,None)

def prompts(root,key):
    ids,_=torch.load(root/(names[key][0]+'.pt'),weights_only=True)
    idx=[i for i,(s,*_) in enumerate(files()) if s in ('test','transfer')]
    return ids[idx,0,:64].to(D),[list(files())[i][2] for i in idx]

def paired(root,path,key,draft,target,params):
    ids,source=prompts(root,key)
    torch.manual_seed(729)
    methods=['base','temp','adaptive','history','history2','temp2','bias','bias2']
    with (path/f'{key}-generated.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['file','method','overlap','tokens_per_round','nll'])
        for begin in range(0,len(ids),8):
            prompt=ids[begin:begin+8]
            cd,ct=[],[]
            hist=logits(draft,prompt,cd,True)
            total=hist.sum(1)
            z=hist[:,-1]
            t=logits(target,prompt,ct)
            counts=torch.zeros_like(z)
            counts.scatter_add_(1,prompt,torch.ones_like(prompt,dtype=z.dtype))
            measurements=[]
            for i in range(32):
                lp=t.log_softmax(-1)
                y=sample(lp)
                metrics=[]
                for method in methods:
                    lq=adjust(z,total/(64+i),counts.log1p(),method,params).log_softmax(-1)
                    alpha=torch.minimum(lq.exp(),lp.exp()).sum(-1)
                    ran=(lq-lp).gather(1,y).flatten().clamp_max(0).exp()
                    metrics.append(torch.stack([alpha,ran,-lq.gather(1,y).flatten()],-1))
                measurements.append(torch.stack(metrics,1))
                if i<31:
                    t=logits(target,y,ct)
                    z=logits(draft,y,cd)
                    total+=z
                    counts.scatter_add_(1,y,torch.ones_like(y,dtype=z.dtype))
            mat=torch.stack(measurements).reshape(8,4,len(prompt),len(methods),3)
            weight=torch.ones_like(mat[:,0,:,:,0])
            expected=weight.clone()
            for j in range(4):
                expected+=weight*mat[:,j,:,:,0]
                weight*=mat[:,j,:,:,1]
            values=torch.stack([mat[...,0].mean((0,1)),expected.mean(0),mat[...,2].mean((0,1))],-1).cpu().tolist()
            for i,row in enumerate(values):
                for method,val in zip(methods,row):
                    w.writerow([source[begin+i],method,*val])
            del cd,ct

def generate(model,x,m,params,n):
    """Teacher-free generator with one output matmul per step, including the last input token."""
    cache=[]
    if m in ('base','temp'):
        z=logits(model,x,cache)
        total=z
    else:
        ls=logits(model,x,cache,True)
        z=ls[:,-1]
        total=ls.sum(1)
        count=torch.zeros_like(z)
        count.scatter_add_(1,x,torch.ones_like(x,dtype=z.dtype))
    result=[]
    for j in range(n):
        if m in ('base','temp'):pred=adjust(z,None,None,m,params)
        else:pred=adjust(z,total/(x.size(1)+j),count.log1p(),m,params)
        tok=sample(pred)
        result.append(tok)
        if j<n-1:
            z=logits(model,tok,cache)
            if m not in ('base','temp'):
                total=total+z
                count.scatter_add_(1,tok,torch.ones_like(tok,dtype=z.dtype))
    return torch.cat(result,1)

def timed(root,path,key,params,net,who):
    xs,source=prompts(root,key)
    with (path/f'{key}-{who}-time.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['method','rep','step_ms','prefill_plus_24_ms','peak_MiB'])
        methods=['base','temp','adaptive','history2','compact']
        torch.manual_seed(473)
        for rep in range(-1,5):
            x=xs[rep:rep+1] if rep>=0 else xs[:1]
            for method in methods[rep:]+methods[:rep]:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start=time.perf_counter()
                generate(net,x,method,params,24)
                torch.cuda.synchronize()
                ms=(time.perf_counter()-start)*1000
                peak=torch.cuda.max_memory_allocated()/2**20
                h=net(x)[:,-1]
                old=F.linear(h,net.table).float()
                null=torch.zeros_like(old)
                null.scatter_add_(1,x,torch.ones_like(x,dtype=old.dtype))
                def head():
                    z=F.linear(h,net.table).float()
                    if method in ('base','temp'):return sample(adjust(z,None,None,method,params))
                    return sample(adjust(z,(old+z)/65,null.log1p(),method,params))
                for _ in range(4):head()
                torch.cuda.synchronize()
                start=time.perf_counter()
                for _ in range(80):head()
                torch.cuda.synchronize()
                step=(time.perf_counter()-start)*1000/80
                if rep>=0:w.writerow([method,rep,step,ms,peak])
def run(root,path,key):
    draft=LM(root,names[key][0])
    target=LM(root,names[key][1])
    params=read(root,key,'tv',path/f'{key}-tv.json')
    paired(root,path,key,draft,target,params)
    print('paired done',key,torch.cuda.max_memory_allocated()//2**20,flush=True)
    del target
    timed(root,path,key,params,draft,'draft')
    del draft
    if key!='mid':
        target=LM(root,names[key][1])
        params=read(root,key+'-large','label',path/f'{key}-large-label.json')
        timed(root,path,key,params,target,'large')
    print('timed',key,flush=True)
if __name__=='__main__':
    with torch.inference_mode():
        for key in sys.argv[3:]:
            run(Path(sys.argv[1]),Path(sys.argv[2]),key)
