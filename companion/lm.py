"""Frozen Llama / Qwen2 base decoder for the four pinned checkpoints. No remote code."""
import json,sys,time,hashlib
from pathlib import Path
from tokenizers import Tokenizer
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from corpus import files
torch.set_num_threads(2)
D='cuda'
B=3
N=192
def tokens(root,name):
    t=Tokenizer.from_file(str(root/(name+'-tokenizer.json')))
    batches=[]
    for split,domain,file,_ in files():
        data=(root/file).read_bytes()[:32000].decode('latin1' if domain=='books' else 'utf8',errors='ignore')
        ids=t.encode(data,add_special_tokens=False).ids
        assert len(ids)>=(N+1)*B,(file,len(ids))
        total=len(ids)-(N+1)*B
        batches.append(torch.tensor([ids[i*(N+1)+(2*i+1)*total//(2*B): (i+1)*(N+1)+(2*i+1)*total//(2*B)] for i in range(B)]))
    return torch.stack(batches)

class LM:
    def __init__(self,root,name):
        c=json.loads((root/(name+'-config.json')).read_bytes())
        assert c['tie_word_embeddings'] and not c.get('rope_scaling') and not c.get('use_sliding_window')
        self.cfg=c
        w=load_file(str(root/(name+'-model.safetensors')),device='cpu')
        self.w={k.removeprefix('model.'):v.to(D) for k,v in w.items()}
        self.table=self.w['embed_tokens.weight']
        assert self.table.dtype==torch.bfloat16
        if 'lm_head.weight' in self.w: assert torch.equal(self.w['lm_head.weight'],self.table)
        self.h=c['num_attention_heads']
        self.g=c['num_key_value_heads']
        self.d=c['hidden_size']//self.h
        self.eps=c['rms_norm_eps']
        a=(1.0/(c['rope_theta']**(torch.arange(0,self.d,2).float()/self.d))).to(D)
        x=torch.outer(torch.arange(2048,device=D).float(),a).repeat(1,2)
        self.cs=x.cos().bfloat16()
        self.sn=x.sin().bfloat16()
    def norm(self,x,scale):
        a=x.float()
        return (a*torch.rsqrt(a.square().mean(-1,keepdim=True)+self.eps)).to(x.dtype)*scale
    def __call__(self,ids,cache=None):
        b,n=ids.shape
        x=self.table[ids]
        start=0 if not cache else cache[0][0].shape[2]
        assert start==0 or n==1
        c,s=self.cs[start:start+n],self.sn[start:start+n]
        def rot(y):
            l,r=y.chunk(2,-1)
            return c*y+s*torch.cat((-r,l),-1)
        for i in range(self.cfg['num_hidden_layers']):
            p=f'layers.{i}.'
            t=self.norm(x,self.w[p+'input_layernorm.weight'])
            def proj(a):
                pref=p+'self_attn.'+a+'_proj.'
                return F.linear(t,self.w[pref+'weight'],self.w.get(pref+'bias')).view(b,n,-1,self.d).transpose(1,2)
            q,k,v=rot(proj('q')),rot(proj('k')),proj('v')
            if cache is not None:
                if start:
                    k,v=(torch.cat((old,new),2) for old,new in zip(cache[i],(k,v)))
                    cache[i]=(k,v)
                else:cache.append((k,v))
            if self.h!=self.g:
                k=k.repeat_interleave(self.h//self.g,1)
                v=v.repeat_interleave(self.h//self.g,1)
            a=F.scaled_dot_product_attention(q.contiguous(),k.contiguous(),v.contiguous(),is_causal=n>1,scale=self.d**-.5)
            x=x+F.linear(a.transpose(1,2).reshape(b,n,-1),self.w[p+'self_attn.o_proj.weight'])
            t=self.norm(x,self.w[p+'post_attention_layernorm.weight'])
            m=p+'mlp.'
            x=x+F.linear(F.silu(F.linear(t,self.w[m+'gate_proj.weight']))*F.linear(t,self.w[m+'up_proj.weight']),self.w[m+'down_proj.weight'])
        return self.norm(x,self.w['norm.weight'])

@torch.inference_mode()
def extract(root,name):
    start=time.perf_counter()
    ids=tokens(root,name)
    print(name,'inputs',ids.shape,hashlib.sha256(ids.numpy().tobytes()).hexdigest(),flush=True)
    model=LM(root,name)
    a=ids[0,:1,:64].to(D)
    cache=[]
    model(a[:,:-1],cache)
    z1=F.linear(model(a[:,-1:],cache),model.table).float()
    z2=F.linear(model(a)[:,-1:],model.table).float()
    print('cache test',z1.argmax().item(),z2.argmax().item(),'logit MAE',float((z1-z2).abs().mean()),flush=True)
    outputs=[]
    for batch in ids.flatten(0,1).split(9):
        outputs.append(model(batch[:,:-1].to(D)).cpu())
    h=torch.cat(outputs).view(len(ids),B,N,-1)
    torch.save((ids,h),root/(name+'.pt'))
    print('sec incl load',round(time.perf_counter()-start,2),'MiB allocated',torch.cuda.max_memory_allocated()//2**20,flush=True)

if __name__=='__main__':
    for name in sys.argv[2:]:
        extract(Path(sys.argv[1]),name)
