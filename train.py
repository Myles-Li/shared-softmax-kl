"""Frozen-body distillation pilot. Run with data folder and output CSV."""
from models import *
import csv, statistics
from torch import nn

second='--second' in sys.argv
data,x,y,a,b=prepare(2 if second else True)
assert [len(v) for v in data]==[48]*8+[16]*8
x=x.flatten(0,1)
y=y.flatten(0,1)
ids=torch.cat(data)[:,1:].flatten()
W=weight(a)
U=weight(b)
V,d=W.shape
n=384*64
valid=slice(n,n+2048)
test=slice(n+2048,None)
# Identity plus a small trainable perturbation. The fixed normalized features
# still let the two branches start at different points.
def norm(x):return F.layer_norm(x,(d,))
class Head(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        self.scale=nn.Parameter(torch.zeros((),device=dev),requires_grad=name!='base')
        if name=='bias':self.bias=nn.Parameter(W.new_zeros(V))
        if name in ('table','wide'):
            self.W=nn.Parameter(W.clone())
        if name in ('one','mix','mlp','wide','max','gate'):
            self.linear=nn.Linear(d,d*2 if name in ('mix','gate','max') else d,bias=False,device=dev)
            if name=='mlp':
                self.out=nn.Linear(d,d,bias=False,device=dev)
                self.out.weight.data.zero_()
            elif name=='wide':
                self.extra=nn.Parameter(W.new_zeros(V,d))
            else:self.linear.weight.data.mul_(.04 if name in ('mix','gate','max') else 0)
        if name=='gate':
            self.gate=nn.Linear(d,1,bias=False,device=dev)
            self.gate.weight.data.zero_()
    def forward(self,x,sample=False):
        t=self.scale.exp()
        k=self.name
        if k in ('mix','gate','max'):
            h=x[:,None]+self.linear(norm(x)).view(-1,2,d)
            if k=='max':return ((h@W.T).amax(1)*t).log_softmax(-1)
            if sample:
                g=self.gate(norm(x)).sigmoid() if k=='gate' else .5
                z=torch.where(torch.rand(len(x),1,device=dev)<g,h[:,0],h[:,1])
                return (z@W.T*t).log_softmax(-1)
            l=((h@W.T)*t).log_softmax(-1)
            if k=='gate':
                g=self.gate(norm(x))
                return torch.logaddexp(l[:,0]+F.logsigmoid(g),l[:,1]+F.logsigmoid(-g))
            return torch.logaddexp(l[:,0],l[:,1])-math.log(2)
        if k=='one':x=x+self.linear(norm(x))
        if k=='mlp':x=x+self.out(F.gelu(self.linear(norm(x))))
        if k=='wide':
            z=x@self.W.T+F.gelu(self.linear(norm(x)))@self.extra.T
        else:z=x@(self.W if k=='table' else W).T
        if k=='bias':z=z+self.bias
        return (t*z).log_softmax(-1)

def sync():
    if dev=='cuda':torch.cuda.synchronize()
    return time.perf_counter()
@torch.no_grad()
def metrics(net,sl):
    vals=[]
    for X,Y,I in zip(x[sl].split(128),y[sl].split(128),ids[sl].split(128)):
        p=net(X)
        t=(Y@U.T).log_softmax(-1)
        confidence,pred=p.max(1)
        vals.append(torch.stack([(t.exp()*(t-p)).sum(1),-p.gather(1,I[:,None])[:,0],
                                confidence.exp(),(pred==I).float()],1))
    return torch.cat(vals)
def report(v):
    kl,nll,p,ok=v.unbind(1)
    ece=sum(((p-ok)*((p*10).long().clamp_max(9)==i)).sum().abs() for i in range(10))/len(v)
    return [kl.mean().item(),nll.mean().item(),ece.item(),ok.mean().item(),ok.view(-1,4).prod(1).mean().item()]
@torch.no_grad()
def bench(net):
    # Full student prefill through last-site distribution, batch 8, length 64.
    tokens=data[-1][:8,:64].contiguous()
    timings=[]
    draws=[]
    for _ in range(26):
        t=sync()
        p=net(network(student,tokens)[:,-1])
        timings.append((sync()-t)*1000)
    for _ in range(26):
        t=sync()
        p=net(network(student,tokens)[:,-1],True)
        torch.multinomial(p.exp(),1)
        draws.append((sync()-t)*1000)
    ms=statistics.median(timings[6:])
    return [ms,8000/ms,statistics.median(draws[6:])]
student=(a[0],{k:v.float() for k,v in a[1].items() if k!='embed_out.weight'})
def trial(k,seed,lr):
    torch.manual_seed(seed)
    net=Head(k)
    gen=torch.Generator(device=dev).manual_seed(seed+75)
    paths=torch.randint(n,(384 if second else 192,128),device=dev,generator=gen)
    opt=torch.optim.AdamW(net.parameters(),lr,weight_decay=0)
    if dev=='cuda':
        torch.cuda.reset_peak_memory_stats()
        startmem=torch.cuda.memory_allocated()
    t=sync()
    if k!='base':
        for ix in paths:
            target=(y[ix]@U.T).softmax(1)
            loss=-(target*net(x[ix])).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    elapsed=sync()-t
    peak=(torch.cuda.max_memory_allocated()-startmem)/2**20 if dev=='cuda' else -1
    val=report(metrics(net,valid))
    count=sum(p.numel() for p in net.parameters() if p.requires_grad)
    total=count+(0 if k in ('table','wide') else W.numel())
    return net,[k,seed,lr,count,total,elapsed,peak]+val
f=open(sys.argv[2],'w',newline='')
writer=csv.writer(f)
writer.writerow('head seed lr trainable stored seconds extraMiB vKL vNLL vECE vacc vfour picked ms rate sample_ms file KL NLL ECE acc four'.split())
pilot=dict(base=[0],temp=[.001,.01],bias=[.001,.01],one=[.0003,.003],mlp=[.0003,.003],mix=[.0003,.003],table=[.0001,.001],wide=[.0001,.001])
extended=dict(base=[0],temp=[.001,.01,.03],bias=[.001,.01,.03],one=[.0005,.002,.006],
    mlp=[.0005,.002,.006],mix=[.0005,.002,.006],max=[.0005,.002,.006],gate=[.0005,.002,.006],
    table=[.00003,.0001,.0003],wide=[.00003,.0001,.0003])
for k,rates in (extended if second else pilot).items():
    for seed in ([10] if k=='base' else [40,50,60] if second else [10,20,30]):
        runs=[trial(k,seed,lr) for lr in rates]
        best=min(range(len(runs)),key=lambda i:runs[i][1][7])
        for i,(net,meta) in enumerate(runs):
            if i!=best:writer.writerow(meta+[0]+['']*9)
        net,meta=runs[best]
        v=metrics(net,test)
        speed=bench(net)
        for j,part in enumerate([v]+list(v.split(1024))):
            writer.writerow(meta+[1]+speed+[j-1]+report(part))
        print(k,seed,meta[2],report(v),speed,flush=True)
        f.flush()
        del net,runs
f.close()

