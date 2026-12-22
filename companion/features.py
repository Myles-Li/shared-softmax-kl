"""Build train and dev data. Only offline training knows the next ID or teacher."""
from lm import *
from safetensors import safe_open
names={'small':('SmolLM2-135M','SmolLM2-135M'),'half':('Qwen2.5-0.5B','Qwen2.5-0.5B'),'smol':('SmolLM2-135M','SmolLM2-1.7B'),'qwen':('Qwen2.5-0.5B','Qwen2.5-1.5B'),'mid':('SmolLM2-360M','SmolLM2-1.7B')}
def table(root,name):
    with safe_open(root/(name+'-model.safetensors'),framework='pt') as f:
        return f.get_tensor('model.embed_tokens.weight').to(D)
def load(root,key):
    (stu,big)=names[key]
    ids,h=torch.load(root/(stu+'.pt'),weights_only=True)
    ids2,h2=torch.load(root/(big+'.pt'),weights_only=True)
    assert torch.equal(ids,ids2)
    w,v=table(root,stu),table(root,big)
    assert w.size(0)==v.size(0)
    return ids,h,h2,w,v
def blocks(args,split):
    ids,h,h2,w,v=args
    for i,(s,kind,name,url) in enumerate(files()):
        if s not in split:continue
        rows=torch.arange(17,N,3,device=D)
        x=ids[i].to(D)
        labels=x[:,rows+1].reshape(-1)
        # All positions through and including current input ID. No next ID.
        prefix=x[:,None,:N].expand(B,len(rows),N)
        prev=torch.arange(N,device=D)<=rows[:,None]
        counts=torch.zeros(B,len(rows),w.size(0),device=D)
        counts.scatter_add_(2,prefix,prev.float().expand(B,-1,-1))
        counts=counts.flatten(0,1).log1p_()
        def logits(t,u):
            a=t[i].to(D)
            q=a[:,rows].flatten(0,1)
            raw=F.linear(a,u).float()
            mean=(raw.cumsum(1)[:,rows]/(rows+1)[:,None]).flatten(0,1)
            return raw[:,rows].flatten(0,1),mean,q
        z,m,q=logits(h,w)
        t,l,bq=logits(h2,v)
        yield kind,name,labels,counts,z,m,t,l,q,bq
def factors(z,m,c):
    x=z.log_softmax(-1)
    p=x.exp()
    h=-(p*x).sum(-1,keepdim=True)
    m=m-(p*m).sum(-1,keepdim=True)
    f=torch.cat((torch.ones_like(h),(h-3)/3,x.amax(-1,keepdim=True).exp()-.5,(p*c).sum(-1,keepdim=True)-.5),-1)
    return torch.stack((x+h,m,c),-1),f
def trainset(root,key,large=False):
    torch.manual_seed(928)
    start=time.perf_counter()
    a=load(root,key) if isinstance(key,str) and key in names else None
    lists=[]
    for kind,name,y,c,z,m,t,l,q,bq in blocks(a,{'fit','dev'}):
        if large:z,m,q=t,l,bq
        # A quadrature rule for sums over tokens. Keep the label and P/T peaks, stratify the residual.
        X,f=factors(z,m,c)
        p=z.softmax(-1)
        u=t.softmax(-1)
        r=(p+u)*.5
        r.scatter_(1,y[:,None],2)
        top=r.topk(128).indices
        r.scatter_(1,top,0)
        s=r.sum(1,keepdim=True)
        r=r/s.clamp_min(1e-35)
        n=256
        uni=(torch.arange(n,device=D)+torch.rand(len(p),1,device=D))/n
        sample=torch.searchsorted(r.cumsum(1),uni).clamp_max_(p.size(1)-1)
        ids=torch.cat((top,sample),1)
        fix=torch.cat((torch.zeros_like(top,dtype=p.dtype),-(n*r.gather(1,sample)).clamp_min(1e-30).log()),1)
        assert torch.equal(ids[:,0],y)
        def take(x):
            if x.ndim==3:return x.gather(1,ids[:,:,None].expand(-1,-1,x.size(-1)))
            return x.gather(1,ids)
        lists.append([a.cpu() for a in [take(X),f,take(z)+fix,take(t)+fix,ids.int(),q,fix]])
    out=[torch.cat(a) for a in zip(*lists)]
    torch.save(out,root/(key+('-large' if large else '')+'-fit.pt'))
    print(key,large,out[0].shape,'sec',time.perf_counter()-start,'peak MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)
if __name__=='__main__':
    with torch.no_grad():
        for k in sys.argv[2:]:
            trainset(Path(sys.argv[1]),k.removesuffix('-large'),k.endswith('-large'))
