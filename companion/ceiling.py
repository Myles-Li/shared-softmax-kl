"""Two-coordinate oracle and a pilot rule that does not use the teacher at test time.
The box and direction span are part of this diagnostic. Numbers are floating-point estimates."""
from evaluate import *
def summarize(a,b,p):
    ea=(a*p).sum(1)
    eb=(b*p).sum(1)
    x=a-ea[:,None]
    y=b-eb[:,None]
    xx=(p*x.square()).sum(1)
    xy=(p*x*y).sum(1)
    yy=(p*y.square()).sum(1)
    return ea,eb,xx,xy,yy
def oracle(a,b,t):
    p=t.softmax(1)
    ta,tb=(a*p).sum(1),(b*p).sum(1)
    c=torch.ones_like(ta)
    d=torch.zeros_like(c)
    def obj(c,d):
        return (c[:,None]*a+d[:,None]*b).logsumexp(1)-c*ta-d*tb
    best=obj(c,d)
    for _ in range(24):
        z=c[:,None]*a+d[:,None]*b
        ea,eb,xx,xy,yy=summarize(a,b,z.softmax(1))
        u,v=ea-ta,eb-tb
        den=(xx*yy-xy.square()).clamp_min(1e-18)
        dc,dd=(xy*v-yy*u)/den,(xy*u-xx*v)/den
        fixc=((c==0)&(u>=0))|((c==2)&(u<=0))
        fixd=((d==-1)&(v>=0))|((d==1)&(v<=0))
        dc=torch.where(fixc,0.,torch.where(fixd,-u/xx.clamp_min(1e-18),dc))
        dd=torch.where(fixd,0.,torch.where(fixc,-v/yy.clamp_min(1e-18),dd))
        bad=dc*u+dd*v>=0
        dc=torch.where(bad,-u/(xx+yy).clamp_min(1e-18),dc)
        dd=torch.where(bad,-v/(xx+yy).clamp_min(1e-18),dd)
        j=torch.maximum(dc.abs(),dd.abs()).clamp_min(1.)
        cc,bb=c,d
        for r in (1.,.25,.0625,.015625,0.):
            if not r:
                dc=-u/(xx+yy).clamp_min(1e-18)
                dd=-v/(xx+yy).clamp_min(1e-18)
                j=torch.maximum(dc.abs(),dd.abs()).clamp_min(1.)
                r=.5
            C=(c+r*dc/j).clamp(0,2)
            B=(d+r*dd/j).clamp(-1,1)
            val=obj(C,B)
            take=val<best
            best=torch.minimum(best,val)
            cc,bb=torch.where(take,C,cc),torch.where(take,B,bb)
        c,d=cc,bb
    z=c[:,None]*a+d[:,None]*b
    l=z.log_softmax(1)
    ea,eb,xx,xy,yy=summarize(a,b,l.exp())
    u,v=ea-ta,eb-tb
    gap=(u*(c-1)+u.abs()+v*d+v.abs()).clamp_min(0.)
    Y,S,err=certificate(torch.stack((a,b),2),z,t)
    lam,Q=torch.linalg.eigh(S)
    vec=Q[:,:,-1].double()
    x=xx.clamp_min(1e-30).sqrt()
    y=(yy-xy.square()/xx).clamp_min(1e-30).sqrt()
    db=vec[:,1]/y
    da=vec[:,0]/x-xy/xx*db
    proj=(a-ea[:,None])*da[:,None]+(b-eb[:,None])*db[:,None]
    # Keep the two slopes in the box with a strict rounding cushion.
    cap=.999999*torch.minimum((1-(c-1).abs())/da.abs().clamp_min(1e-30),
                          (1-d.abs())/db.abs().clamp_min(1e-30))
    gain=torch.zeros_like(c)
    for step in (.001,.003,.01,.03,.08,.16,.32,.64):
        w=proj*cap.clamp_max(step)[:,None]
        g=improvement(l,p,w)
        gain=torch.maximum(gain,g)
    kl=(p*(t.log_softmax(1)-l)).sum(1)
    return torch.stack((kl,gap,lam[:,-1],gain,gain-gap,c,d),1)
def improvement(l,p,w):
    correction=F.softplus(2*w,threshold=40.)-w-math.log(2)
    return (p*correction).sum(1)-(l+correction).logsumexp(1)
def run(root,path,key):
    args=load(root,key)
    par=read(root,key,'kd',path/f'{key}-kd.json')
    fit=json.loads((path/f'{key}-spectral.json').read_text())
    v=torch.tensor(fit[2:4],device=D,dtype=torch.double)
    def pilot(z,m,c,t):
        X,f=factors(z,m,c)
        mid=(z+delta('history',par['history'],X,f,None,None)).double()
        l=mid.log_softmax(1)
        p=t.double().softmax(1)
        Y,S,err=certificate(X.double(),mid,t.double())
        e=Y.double()@v
        # Temper by log rarity. The bound depends only on the student scores.
        cap=(e.abs()/(1-l)).amax(1).clamp_min(1e-12).reciprocal()*.5
        diag=[improvement(l,p,e*fit[4]),cap]
        return torch.stack(diag+[improvement(l,p,e*cap.clamp_max(scale)[:,None])
                         for scale in (0,.003,.01,.03,.08,.16,.32,.64)],1)
    def select(block):
        kind,name,y,c,z,m,t,*_=block
        return name,kind,[x[::12].contiguous() for x in (z,m,c,t)]
    train=[]
    for block in blocks(args,{'fit'}):
        _,_,x=select(block)
        train.append(pilot(*x)[:,2:].cpu())
    fitgain=torch.cat(train).mean(0)
    chosen=int(fitgain.argmax())
    print(key,'chosen',chosen,fitgain.tolist(),flush=True)
    with (path/f'{key}-ceiling.csv').open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow('domain file position_index kl box_gap eig gain certified_margin a b original cap scale_id limited'.split())
        for block in blocks(args,{'test','transfer'}):
            name,kind,x=select(block)
            z,m,c,t=x
            test=pilot(*x)
            val=oracle(z.double(),m.double(),t.double())
            for j,(a,b) in enumerate(zip(val.tolist(),test.tolist())):
                writer.writerow([kind,name,j*12,*a,b[0],b[1],chosen,b[2+chosen]])
    print('peak',torch.cuda.max_memory_allocated()//2**20,flush=True)
if __name__=='__main__':
    with torch.inference_mode():
        for key in sys.argv[3:]:
            run(Path(sys.argv[1]),Path(sys.argv[2]),key)
