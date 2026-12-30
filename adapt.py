from pathlib import Path
import json,numpy as np
d=Path('.')
raw=list(map(json.loads,open(d/'natural.jsonl')))
assert len(raw)==2000
rows=json.load(open('rows.json'))
a=[dict(id=r['id'],text=rows[r['id']]['text'],split=rows[r['id']]['split'],y=r['y']) for r in raw if not r['capped']]
print(len(a),np.percentile([i['y'] for i in a],[50,95,99,100]),flush=True)
import numpy as np,json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.isotonic import IsotonicRegression
from scipy.stats import spearmanr
d=Path('.')
y=np.array([q['y'] for q in a]);ix=np.array([q['id'] for q in a]);s=np.array([q['split'] for q in a]);tr,va,te=[np.where(s==k)[0] for k in range(3)]
z=np.expm1(np.load(d/'scores.npy')[ix,0]).clip(1)
v=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=2)
x=v.fit_transform([a[i]['text'] for i in tr]);xt=v.transform([a[i]['text'] for i in te])
tf=np.expm1(Ridge(alpha=2).fit(x,np.log1p(y[tr])).predict(xt)).clip(1)
m=IsotonicRegression(out_of_bounds='clip').fit(z[tr],y[tr])
def score(p):
 u=y[te];i,j=np.triu_indices(len(u),1);dif=u[i]-u[j];ok=dif!=0
 return list(map(float,[spearmanr(p,u).statistic,abs(p-u).mean(),50+50*np.sign(dif*(p[i]-p[j]))[ok].mean()]))
res=dict(count=[len(tr),len(va),len(te)],tf=score(tf),raw=score(z[te].clip(1)),cal=score(m.predict(z[te])),completed=len(a))
qscore=score
r=Path('.')
from teacher import *
t.manual_seed(909);m=Teacher('all')
m.enc.encoder.layer=nn.ModuleList([m.enc.encoder.layer[i] for i in [0,2,5]]);m.enc.config.num_hidden_layers=3
m.load_state_dict(t.load(r/'student.pt',map_location='cpu',weights_only=True));m.to(device)
tok=tok128();a=tok.encode_batch([rows[i]['text'] for i in ix]);xx=t.tensor([v.ids for v in a],device=device);mask=t.tensor([v.attention_mask for v in a],device=device);f=F[ix].to(device);target=t.tensor(y,device=device,dtype=t.float32)
opt=t.optim.AdamW(m.parameters(),lr=2e-5)
def run(i):
 n=int(mask[i].sum(1).max())
 with t.autocast('cuda',dtype=t.bfloat16):return m(xx[i,:n],mask[i,:n],f[i])
# Keep local split indices separate from the imported Dolly globals.
tr,va,te=[t.tensor(np.where(s==k)[0]) for k in range(3)]
best=-2;hist=[]
for e in range(5):
 m.train()
 for i in tr[t.randperm(len(tr))].split(32):
  u=target[i];pred=run(i);p=pred[:,0]
  ls=fn.smooth_l1_loss(p,u.log1p(),beta=.5)+.35*fn.cross_entropy(pred[:,1:],(u[:,None]>cuts.to(device)).sum(1))
  opt.zero_grad();ls.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
 m.eval()
 with t.no_grad():v=t.cat([run(i)[:,0] for i in va.split(48)]).expm1().clip(1).cpu().numpy()
 rho=float(spearmanr(v,y[va.numpy()]).statistic);hist.append(rho);print(e,rho)
 if rho>best:best=rho;t.save(m.state_dict(),r/'adapt.pt')
m.load_state_dict(t.load(r/'adapt.pt',weights_only=True));m.eval()
with t.no_grad():p=t.cat([run(i)[:,0] for i in te.split(48)]).expm1().clip(1).cpu().numpy()
te=te.numpy()
res.update(adapt=qscore(p),val=hist)
print(res);json.dump(res,open(r/'eos.json','w'))
