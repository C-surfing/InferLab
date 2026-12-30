import torch as t,numpy as np,json,copy,time,sys
from torch import nn
from scipy.stats import spearmanr,kendalltau
from pathlib import Path
t.set_num_threads(4)
z=np.load('data.npz');X,F,S,Y=[t.from_numpy(z[k]) for k in 'XFSY'];F=F.float();Y=Y.float()
tr,va,te=[t.where(S==j)[0] for j in range(3)]
mu=F[tr].mean(0);sd=F[tr].std(0).clamp_min(.01);F=(F-mu)/sd

from data import feat
import torch.nn.functional as fn
rows=json.load(open("rows.json"))
cuts=t.tensor([16,32,64,128,256,512])
from transformers import BertModel,get_linear_schedule_with_warmup
from tokenizers import Tokenizer
device='cuda' if t.cuda.is_available() else 'cpu'
t.set_num_threads(6)
class Teacher(nn.Module):
 def __init__(self,kind):
  super().__init__();self.enc=BertModel.from_pretrained('mini',add_pooling_layer=False)
  self.enc.requires_grad_(kind=='all')
  if kind=='partial':self.enc.encoder.layer[-2:].requires_grad_(True)
  self.head=nn.Sequential(nn.Linear(390,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,8))
 def forward(self,x,mask,f):
  h=self.enc(x,attention_mask=mask).last_hidden_state
  h=(h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
  o=self.head(t.cat([h,f],1)).float()
  return t.cat([o[:,:1]+3.7,o[:,1:]],1)
def tok128():
 a=Tokenizer.from_file('mini/tokenizer.json');a.enable_truncation(max_length=128);a.enable_padding(length=128);return a
def fit(kind):
 t.manual_seed(42);path=Path(kind+'.pt');net=Teacher(kind).to(device)
 aa=tok128().encode_batch([r['text'] for r in rows]);xx=t.tensor([i.ids for i in aa],device=device);mask=t.tensor([i.attention_mask for i in aa],device=device);f=F.to(device);y=Y.to(device)
 opt=t.optim.AdamW([dict(params=net.enc.parameters(),lr=2e-5),dict(params=net.head.parameters(),lr=2e-4)],weight_decay=.01)
 total=len(tr.split(32))*4;sch=get_linear_schedule_with_warmup(opt,total//10,total)
 best=-2;hist=[]
 def forward(i):
  n=max(2,int(mask[i].sum(1).max()))
  with t.autocast('cuda',dtype=t.bfloat16,enabled=device=='cuda'):return net(xx[i,:n],mask[i,:n],f[i])
 for epoch in range(4):
  net.train();ls=[]
  if kind=='head':net.enc.eval()
  order=tr[t.randperm(len(tr))];batches=order[mask[order].sum(1).cpu().argsort(stable=True)].split(32)
  for j,idx in enumerate(t.randperm(len(batches))):
   i=batches[idx]
   z=forward(i);target=y[i];reg=fn.smooth_l1_loss(z[:,0],target.log1p(),beta=.5)
   cost=reg+.35*fn.cross_entropy(z[:,1:],(target[:,None]>cuts.to(device)).sum(1))
   opt.zero_grad();cost.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step();sch.step();ls.append(cost.item())
   if j%100==0:print(device,kind,epoch,j,np.mean(ls),flush=True)
  net.eval()
  with t.no_grad():v=t.cat([forward(i) for i in va.split(64)]).cpu()
  rho=float(spearmanr(v[:,0],Y[va]).statistic);hist.append([float(np.mean(ls)),rho]);print('val',rho,flush=True)
  if rho>best:best=rho;t.save(net.state_dict(),path)
 net.load_state_dict(t.load(path,weights_only=True));net.eval()
 with t.no_grad():out=t.cat([forward(i) for i in t.arange(len(rows)).split(64)]).cpu().numpy()
 np.save(kind+'.npy',out);json.dump(dict(val=best,hist=hist,device=device),open(kind+'.json','w'))
if __name__=='__main__':
 for k in sys.argv[1:]:fit(k)
