"""Fit each test context separately, including its target. This is an oracle experiment."""
from models import *
import csv

def fit(P,A,off,r=1,T=1.,shared=False,steps=300,init=None):
    n,d=len(P),A.shape[1]
    R=d**.5
    D=r*d
    parts=1 if shared else r
    def dot(x,y):return (x*y).sum(1,True)
    def norm(x):return dot(x,x).sqrt()
    def proj(x):
        z=x.reshape(n*parts,-1)
        return (z/norm(z)*R).view(n,parts,-1)
    H=(P*P.clamp_min(1e-37).log()).sum(-1,True)
    def evalp(x):
        h=proj(x)
        u=h[:,:,:-1].reshape(n*r,d)
        y=((u@A.T+off)/T).log_softmax(1).reshape(n,r,-1)
        ll=y[:,0] if r==1 else torch.logaddexp(y[:,0],y[:,1])-math.log(2)
        v=H-dot(P,ll)
        post=P[:,None] if r==1 else P[:,None]*(y-ll[:,None]-math.log(2)).exp()
        g=((y.exp()*post.sum(2,True)-post).reshape(n*r,-1)@A/T)
        lo=v-dot(u,g)-R*norm(g) if r==1 else torch.zeros_like(v)
        g=F.pad(g.view(n,parts,-1),(0,1))
        grad=(g-h*(g*h).sum(-1,True)/d).reshape(n,-1)
        den=x.view(n,parts,-1).norm(dim=-1,keepdim=True)
        return v,(grad.view(n,parts,-1)*R/den).reshape(n,-1),lo
    x=torch.randn(n,parts,D//parts+1,device=dev)*.1
    x[:,:,-1]=R
    if init is not None:
        x[:,:,:-1]=init.view(n,parts,-1)+x[:,:,:-1]
        x[:,:,-1]=(R**2-init.view(n,parts,-1).square().sum(2)).clamp_min(.01).sqrt()
    x=x.flatten(1)
    v,g,lo=evalp(x)
    s=torch.ones_like(v)
    hist=[]
    scale=s
    for step in range(steps):
        p=-g
        alpha=[]
        for y,z,rho in reversed(hist):
            al=rho*dot(y,p)
            p=p-al*z
            alpha.append(al)
        p=p*scale
        for (y,z,rho),al in zip(hist,reversed(alpha)):
            p=p+y*(al-rho*dot(z,p))
        dx=s*p
        vn,gn,l=evalp(x+dx)
        lo=torch.maximum(lo,l)
        ok=(vn<=v+1e-4*dot(dx,g))
        dg=gn-g
        c=dot(dx,dg)
        good=ok & (c>1e-11)
        hist.append((torch.where(good,dx,0.),torch.where(good,dg,0.),torch.where(good,c.reciprocal(),0.)))
        if len(hist)>12:hist.pop(0)
        scale=torch.where(good,c/dot(dg,dg),scale)
        s=torch.where(ok,(s*1.6).clamp_max(1.),s*.35)
        x,v,g=[torch.where(ok,a,b) for a,b in [(x+dx,x),(vn,v),(gn,g)]]
    # Reevaluate each final direction in binary64 and re-normalize the target.
    u=proj(x.double())[:,:,:-1].reshape(n*r,d)
    PP=P.double()
    PP/=PP.sum(-1,True)
    z=((u@A.double().T+off.double())/T).log_softmax(1)
    ll=z.reshape(n,r,-1).logsumexp(1)-math.log(r)
    vd=dot(PP,PP.clamp_min(1e-300).log()-ll)
    assert (vd-v).abs().max()<.001
    if r==1:
        g=(z.exp()-PP)@A.double()/T
        lo=vd-dot(u,g)-R*norm(g)
    return vd[:,0],lo[:,0].clamp_min(0),u.float()

if __name__=='__main__':
    torch.manual_seed(814)
    data,x,y,a,b=prepare()
    out=open(sys.argv[2],'w',newline='')
    writer=csv.writer(out)
    M=weight(a)
    A=M*a[1]['gpt_neox.final_layer_norm.weight'].float()
    A=A-A.mean(1,keepdim=True)
    off=M@a[1]['gpt_neox.final_layer_norm.bias'].float()
    p=(y[-64:,15::16].reshape(-1,512)@weight(b).T).softmax(1)
    s=(x[-64:,15::16].reshape(-1,128)@M.T).log_softmax(1)
    top,idx=p.topk(32)
    cut=torch.zeros_like(p).scatter(1,idx,top/top.sum(1,True))
    cols=['target','i','mass32','student','lo','one','two','total','cold_lo','cold','two_cold','restart','restart_cold']
    writer.writerow(cols)
    for label,target in [('natural',p),('permuted',p[:,torch.randperm(p.shape[1])]),('top32',cut),('flat32',torch.zeros_like(p).scatter(1,idx,1/32))]:
        rows=[]
        for i in range(0,len(p),64):
            P=target[i:i+64]
            one,lo,h=fit(P,A,off)
            two,_,_=fit(P,A,off,2)
            total,_,_=fit(P,A,off,2,shared=True) if label=='natural' else (torch.full_like(one,float('nan')),None,None)
            cold,lc,hc=fit(P,A,off,1,.5)
            tc,_,_=fit(P,A,off,2,.5)
            rw=fit(P,A,off,2,init=h.repeat(1,2))[0]
            rc=fit(P,A,off,2,.5,init=hc.repeat(1,2))[0]
            stud=(P*(P.clamp_min(1e-37).log()-s[i:i+64])).sum(1)
            values=torch.stack([top[i:i+64].sum(1),stud,lo,one,two,total,lc,cold,tc,rw,rc],1)
            rows.append(values)
            for j,row in enumerate(values.tolist()):writer.writerow([label,i+j]+row)
            print(label,i,values.mean(0).tolist(),flush=True)
            out.flush()
        print(label,'average',torch.cat(rows).mean(0).tolist(),flush=True)
    out.close()

