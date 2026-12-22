"""Optional CPU reference check with transformers 4.46.3 and tokenizers 0.20.3."""
import models as custom
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
custom.dev='cpu'
torch.manual_seed(614)
for size in ['14m','70m']:
    cfg,state=custom.load(size)
    c=GPTNeoXConfig(**cfg)
    c._attn_implementation='eager'
    model=GPTNeoXForCausalLM(c).double().eval()
    missing=model.load_state_dict(state,strict=False)
    print(size,missing)
    assert not missing.missing_keys and all(k.endswith(('rotary_emb.inv_freq','attention.bias','attention.masked_bias')) for k in missing.unexpected_keys)
    with torch.no_grad():
        x=custom.corpus()[0][:2,:64]
        q=custom.network((cfg,state),x)@state['embed_out.weight'].T
        p=model(x).logits
        print('max abs logit difference',float((q-p).abs().max()),'max TV',float((q.softmax(2)-p.softmax(2)).abs().sum(2).max()/2))
        assert (q.softmax(2)-p.softmax(2)).abs().sum(2).max()<.002


