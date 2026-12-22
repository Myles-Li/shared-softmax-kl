"""A stronger gate. Learn query-specific coefficients from the last hidden state."""
from learn import *
class Adapter(torch.nn.Module):
    def __init__(self,n,method):
        super().__init__()
        self.first=torch.nn.Linear(n+4,24)
        self.last=torch.nn.Linear(24,5)
        self.method=method
        with torch.no_grad():
            self.last.weight.mul_(.1)
            self.last.bias.zero_()
            self.last.bias[2]=.15
            self.last.bias[3]=-.15
    def forward(self,X,f,z,q):
        h=F.normalize(q.float(),dim=1)*math.sqrt(q.size(1))
        f0=torch.cat([h,f*3],1)
        a=self.last(F.silu(self.first(f0)))
        u=X[:,:,0]
        y=z+u*.25*a[:,0:1].tanh()
        if self.method=='temperature':return y
        y=y+X[:,:,1]*.25*a[:,1:2].tanh()
        if self.method=='affine':return y
        v=(X[:,:,:2]*(.25*a[:,2:4].tanh())[:,None]).sum(-1)+a[:,4:]
        if self.method=='split':return y+F.softplus(2*v)-v-math.log(2)
        return y+v.tanh()
def fit(root,key,mode):
    X,f,z,t,ids,q,fix=torch.load(root/(key+'-fit.pt'),weights_only=True,map_location=D)
    p=t.softmax(1)
    n=len(X)*40//52
    out={}
    for method in ['temperature','affine','split','tanh']:
        for seed in [37,43,71]:
            torch.manual_seed(seed)
            net=Adapter(q.size(1),method).to(D)
            opt=torch.optim.AdamW(net.parameters(),lr=.002)
            best=1e9
            for step in range(81):
                if step:
                    i=torch.randint(n,(384,),device=D)
                    opt.zero_grad(set_to_none=True)
                    pred=net(X[i],f[i],z[i],q[i])
                    risk(pred,p[i],mode).mean().backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
                    opt.step()
                if step%8==0:
                    with torch.no_grad():
                        i=slice(n,None)
                        score=float(risk(net(X[i],f[i],z[i],q[i]),p[i],mode).mean())
                        if score<best:
                            best,chosen=score,step
                            state={k:v.detach().clone() for k,v in net.state_dict().items()}
            net.load_state_dict(state)
            out[(method,seed)]=(net.eval(),best,chosen)
    return out
def check(root,path,key):
    modes=['label'] if key.endswith('-large') else ['kd','tv']
    store={mode:fit(root,key,mode) for mode in modes}
    with torch.inference_mode(),(path/f'{key}-context.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow('mode method seed step dev domain file kl tv nll'.split())
        for domain,name,y,c,z,m,t,l,q,bq in blocks(load(root,key.removesuffix('-large')),{'test','transfer'}):
            if modes==['label']:z,m,q=t,l,bq
            X,f=factors(z,m,c)
            vals=[]
            meta=[]
            for mode in modes:
                for (method,seed),(net,dev,step) in store[mode].items():
                    pred=net(X,f,z,q)
                    kl=risk(pred,t.softmax(1),'kd').mean()
                    tv=risk(pred,t.softmax(1),'tv').mean()
                    nll=F.cross_entropy(pred,y)
                    vals.append(torch.stack([kl,tv,nll]))
                    meta.append([mode,method,seed,step,dev,domain,name])
            for row,rec in zip(meta,torch.stack(vals).tolist()):w.writerow(row+rec)
    print('context',key,torch.cuda.max_memory_allocated()//2**20,flush=True)
if __name__=='__main__':
    for key in sys.argv[3:]:check(Path(sys.argv[1]),Path(sys.argv[2]),key)
