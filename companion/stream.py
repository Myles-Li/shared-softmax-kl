"""A small standalone PyTorch adapter for raw LM scores. No teacher or target at inference."""
from pathlib import Path
import math,json
import torch
import torch.nn.functional as F

class PrefixHead:
    """One unpadded stream or equal-length batch. Feed each new input position once."""
    choices=('base','temp','adaptive','history','history2','temp2','compact','linear')
    def __init__(self,filename,method):
        if method not in self.choices:raise ValueError(method)
        self.method=method
        self.coef=json.loads(Path(filename).read_text())[method]
        self.reset()
    def reset(self):
        self.total=None
        self.count=None
        self.size=0
        self.a=None
    @torch.no_grad()
    def update(self,ids,raw):
        """Take [batch,time] IDs with matching [batch,time,vocab] pre-sampling logits.
        Return float32 scores for the next token at the last input position.
        Use continuous sequences without branching. Reset and replay after branching.
        """
        if ids.ndim!=2 or raw.ndim!=3 or raw.shape[:2]!=ids.shape or ids.size(1)<1:
            raise ValueError('Expected aligned, nonempty ID and logit blocks')
        z=raw[:,-1].float()
        m=self.method
        if m=='base':return z
        if self.a is None:self.a=[torch.tensor(a,device=z.device,dtype=z.dtype) for a in self.coef]
        if m=='temp':return z*(1+self.a[0].reshape(()))
        if self.total is None:
            self.total=torch.zeros_like(z)
            self.count=torch.zeros_like(z)
        if self.total.shape!=z.shape:raise ValueError('Batch or vocabulary changed. Reset and replay.')
        self.size+=ids.size(1)
        self.total+=raw.sum(1,dtype=torch.float)
        self.count.scatter_add_(1,ids,torch.ones_like(ids,dtype=z.dtype))
        x=z.log_softmax(-1)
        p=x.exp()
        h=-(x*p).sum(-1,keepdim=True)
        hist=self.total/self.size
        mean=hist-(p*hist).sum(-1,keepdim=True)
        feat=torch.cat((torch.ones_like(h),(h-3)/3,x.amax(-1,keepdim=True).exp()-.5,
                        (p*self.count.log1p()).sum(-1,keepdim=True)-.5),-1)
        k,n=self.a[0].shape
        f=feat[:,:k]
        X=torch.stack([x+h,mean],2)[:,:,:n]
        mid=z+(X*(f@self.a[0])[:,None,:]).sum(-1)
        if len(self.a)==1:return mid
        d=(X*self.a[1]).sum(-1)+(f@self.a[2])[:,None]
        return mid+F.softplus(2*d)-d-math.log(2)

def test():
    torch.set_num_threads(2)
    torch.manual_seed(642)
    ids=torch.randint(100,(3,19))
    z=torch.randn(3,19,100)*2
    for key,objective in [('smol','tv'),('mid','kd'),('qwen','tv'),('qwen-large','label'),('smol-large','label')]:
        filename=Path(__file__).parent/'results'/f'{key}-{objective}.json'
        for method in PrefixHead.choices:
            model=PrefixHead(filename,method)
            direct=model.update(ids,z)
            model.reset()
            model.update(ids[:,:13],z[:,:13])
            for j in range(13,19):
                stepped=model.update(ids[:,j:j+1],z[:,j:j+1])
            torch.testing.assert_close(stepped,direct,atol=2e-6,rtol=2e-6)
            if method!='history2':continue
            # Direct two-softmax reference with explicit gates.
            y=z[:,-1].double()
            p=y.softmax(1)
            h=-(p*p.log()).sum(1)
            counts=F.one_hot(ids,100).sum(1).double()
            v=z.double().mean(1)
            X=torch.stack([y-(p*y).sum(1,keepdim=True),v-(p*v).sum(1,keepdim=True)],2)
            f=torch.stack([torch.ones_like(h),(h-3)/3,p.max(1).values-.5,(p*counts.log1p()).sum(1)-.5],1)
            a,b,c=[u.double() for u in model.a]
            mid=y+torch.einsum('bvn,bh,hn->bv',X,f,a)
            d=X@b+(f@c)[:,None]
            both=torch.stack([mid+d,mid-d],2)
            gate=both.logsumexp(1).softmax(1)
            expected=(gate[:,None]*both.softmax(1)).sum(2)
            torch.testing.assert_close(expected,direct.double().softmax(1),atol=1e-6,rtol=2e-6)
    print('40 streaming comparisons and 5 explicit mixtures passed')

if __name__=='__main__':test()
