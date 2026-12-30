from teacher import *
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer
import random
t.manual_seed(709);rng=random.Random(709)
tok=Tokenizer.from_file('qwen/tokenizer.json')
model=AutoModelForCausalLM.from_pretrained('qwen',torch_dtype=t.bfloat16).eval().cuda()
# Only the user text is passed to the generator. Explicit non-thinking assistant prefix.
def prompt(s):
 return tok.encode('<|im_start|>user\n'+s+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',add_special_tokens=False).ids
items=[]
for sp,count in enumerate([1400,300,300]):
 items.extend(rng.sample([i for i,r in enumerate(rows) if r['split']==sp and 5<=r['input']<=128],count))
rng.shuffle(items)
old=[dict(id=i,ids=[],y=0,capped=True) for i in items]
import numpy as np
a=[r for r in old if r['capped']]
with t.inference_mode():
 while a:
  b=sorted(a,key=lambda r:len(r['ids']))[:24]
  seq=[prompt(rows[r['id']]['text'])+r['ids'] for r in b];w=max(map(len,seq))
  x=t.tensor([[151643]*(w-len(s))+s for s in seq],device='cuda')
  step=min(256,model.config.max_position_embeddings-w)
  pred=model.generate(x,attention_mask=(x!=151643).long(),max_new_tokens=step,pad_token_id=151643,eos_token_id=[151645,151643],do_sample=False,temperature=None,top_p=None,top_k=None,use_cache=True)[:,w:].tolist()
  for r,v in zip(b,pred):
   n=next((k for k,u in enumerate(v) if u in [151643,151645]),len(v));z=r['ids'];z.extend(v[:n]);r['y']=len(z)
   if n<step:r['capped']=False
   elif any(z[-i:]*4==z[-4*i:] for i in range(8,min(257,len(z)//4+1))):r['stop']='repeat'
   elif w+step>=model.config.max_position_embeddings:r['stop']='context'
   else:continue
   a.remove(r)
  print(len(a),w,flush=True)
  with open('natural.jsonl','w') as f:
   for r in old: print(json.dumps(r),file=f)
y=np.array([r['y'] for r in old if not r['capped']])
for z in [y,np.minimum(y,192),np.minimum(y,512)]:print(len(z),z.mean(),np.percentile(z,[50,95,99,100]))
