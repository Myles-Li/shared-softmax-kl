"""Optional second implementation check on fixed held-out prefixes, without network access."""
from lm import *
from transformers import AutoModelForCausalLM,LlamaConfig,Qwen2Config
import gc
@torch.inference_mode()
def check(root,name):
    ids,h=torch.load(root/(name+'.pt'),weights_only=True)
    cfg=json.loads((root/(name+'-config.json')).read_bytes())
    config=(Qwen2Config if name.startswith('Qwen') else LlamaConfig)(**cfg)
    with torch.device('meta'):
        ref=AutoModelForCausalLM.from_config(config,torch_dtype=torch.bfloat16,attn_implementation='sdpa')
    w=load_file(str(root/(name+'-model.safetensors')))
    w['lm_head.weight']=w['model.embed_tokens.weight']
    ref.load_state_dict(w,assign=True)
    ref.model.rotary_emb.inv_freq=ref.model.rotary_emb.rope_init_fn(config,device='cpu')[0]
    ref.eval().to(D)
    inp=ids[54:57,:,:-1].flatten(0,1).to(D)
    our=h[54:57].flatten(0,1).to(D)
    actual=ref.model(inp).last_hidden_state
    print(name,'mean abs hidden error',float((our-actual).float().abs().mean()),'cosine',float(F.cosine_similarity(our.float(),actual.float(),dim=-1).mean()))
    aa,bb=[ref.lm_head(u[:,-8:]).float().log_softmax(-1) for u in [our,actual]]
    print('top1 agreement',float((aa.argmax(-1)==bb.argmax(-1)).float().mean()),'KL',float(((aa-bb)*aa.exp()).sum(-1).mean()),flush=True)
if __name__=='__main__':
    for name in sys.argv[2:]:
        check(Path(sys.argv[1]),name)
        gc.collect()
        torch.cuda.empty_cache()
