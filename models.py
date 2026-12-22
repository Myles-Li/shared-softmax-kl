"""Evaluation-only GPT-NeoX for the two pinned parallel-residual checkpoints."""
import json, sys, torch, math, time
from pathlib import Path
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer
torch.set_num_threads(2)
torch.set_float32_matmul_precision('highest')
root=Path(sys.argv[1])
dev='cuda' if torch.cuda.is_available() else 'cpu'
def load(size):
    cfg=json.loads((root/(size+'config.json')).read_bytes())
    w={k:v.double().to(dev) for k,v in load_file(str(root/(size+'model.safetensors'))).items()}
    return cfg,w

def network(model,ids):
    c,w=model
    x=w['gpt_neox.embed_in.weight'][ids]
    b,l,d=x.shape
    n=c['num_attention_heads']
    h=d//n
    r=h//4
    angle=torch.arange(l,device=dev)[:,None]*10000**(-torch.arange(0,r,2,device=dev,dtype=x.dtype)/r)
    cs=angle.cos().repeat(1,2)
    sn=angle.sin().repeat(1,2)
    def rotate(u):
        y=u[...,:r]
        a,b=y.chunk(2,-1)
        return torch.cat([cs*y+sn*torch.cat([-b,a],-1),u[...,r:]],-1)
    for i in range(6):
        p='gpt_neox.layers.%d.'%i
        def pair(k):return w[p+k+'.weight'],w[p+k+'.bias']
        def lin(u,k):return F.linear(u,*pair(k))
        q,k,v=lin(F.layer_norm(x,(d,),*pair('input_layernorm')),'attention.query_key_value').view(b,l,n,3*h).transpose(1,2).chunk(3,-1)
        y=F.scaled_dot_product_attention(rotate(q),rotate(k),v,is_causal=True)
        y=lin(y.transpose(1,2).reshape(b,l,d),'attention.dense')
        t=F.layer_norm(x,(d,),*pair('post_attention_layernorm'))
        x=x+(y+lin(F.gelu(lin(t,'mlp.dense_h_to_4h')),'mlp.dense_4h_to_h'))
    return F.layer_norm(x,(d,),w['gpt_neox.final_layer_norm.weight'],w['gpt_neox.final_layer_norm.bias'])

def corpus(fresh=False):
    toks=[Tokenizer.from_file(str(root/(s+'tokenizer.json'))) for s in ['14m','70m']]
    toks=[t if hasattr(t,'encode') else t.compile() for t in toks]
    assert toks[0].get_vocab()==toks[1].get_vocab()
    data=[]
    for i,m in enumerate(('argparse pathlib subprocess random heapq string fractions shutil' if fresh==2 else 'argparse pathlib subprocess random heapq gzip textwrap tarfile' if fresh else 'argparse pathlib subprocess random heapq functools statistics csv').split()):
        for ext in ['rst','py']:
            text=(root/(m+'.'+ext)).read_text(encoding='utf8')
            a,b=[t.encode(text,add_special_tokens=False).ids for t in toks]
            assert a==b
            z=torch.tensor(a[:len(a)//65*65],device=dev).view(-1,65)
            data.append(z[:(48 if i<4 else 16)])
    return data

def prepare(fresh=False):
    data=corpus(fresh)
    print('blocks',list(map(len,data)),dev,torch.__version__,flush=True)
    a,b=load('14m'),load('70m')
    x,y=[],[]
    for v in torch.cat(data).split(16):
        x.append(network(a,v[:,:64]))
        y.append(network(b,v[:,:64]))
    for model,seq in [(a,x),(b,y)]:
        diff=(network(model,data[0][:1,:36])-seq[0][:1,:36]).abs().max().item()
        print('prefix check',diff)
        assert diff<1e-7
    return data,torch.cat(x).float(),torch.cat(y).float(),a,b

def weight(model):return model[1]['embed_out.weight'].float()
if __name__=='__main__':
    data,x,y,a,b=prepare()
    print(x.shape,y.shape)
    for z,w in [(x,weight(a)),(y,weight(b))]:
        print(F.cross_entropy(z[:20,-1]@w.T,torch.cat(data)[:20,-1]).item())



