from teacher import *
from time import perf_counter
r=Path('.')
t.manual_seed(99)
m=Teacher('all');m.load_state_dict(t.load('all.pt',map_location='cpu',weights_only=True))
print('teacher',sum(a.numel() for a in m.parameters()))
m.enc.encoder.layer=nn.ModuleList([m.enc.encoder.layer[i] for i in [0,2,5]])
m.enc.config.num_hidden_layers=3
m.to(device)
print('student',sum(a.numel() for a in m.parameters()))
tok=tok128();a=tok.encode_batch([x['text'] for x in rows])
x=t.tensor([v.ids for v in a],device=device);mask=t.tensor([v.attention_mask for v in a],device=device);f=F.to(device);y=Y.to(device);z=t.from_numpy(np.load('all.npy')).to(device)
opt=t.optim.AdamW(m.parameters(),lr=2e-5)
def run(i):
 n=int(mask[i].sum(1).max())
 with t.autocast('cuda',dtype=t.bfloat16):return m(x[i,:n],mask[i,:n],f[i])
best=-2;hist=[]
for e in range(4):
 m.train();idx=tr[t.randperm(len(tr))];batches=idx[mask[idx].sum(1).cpu().argsort(stable=True)].split(48)
 for k in t.randperm(len(batches)):
  i=batches[k];p=run(i);target=z[i];q=p[:,0];u=target[:,0]
  ls=.4*fn.smooth_l1_loss(q,y[i].log1p())+fn.mse_loss(q,u)+fn.kl_div(p[:,1:].log_softmax(1),target[:,1:].softmax(1),reduction='batchmean')+.5*fn.binary_cross_entropy_with_logits(q[:,None]-q,(u[:,None]-u).sigmoid())
  opt.zero_grad();ls.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
 m.eval()
 with t.no_grad():v=t.cat([run(i) for i in va.split(64)]).cpu()
 rho=float(spearmanr(v[:,0],Y[va]).statistic);hist.append(rho);print(e,rho)
 if rho>best:best=rho;t.save(m.state_dict(),r/'student.pt')
m.load_state_dict(t.load(r/'student.pt',weights_only=True));m.eval()
with t.no_grad():out=t.cat([run(i) for i in t.arange(len(rows)).split(64)]).cpu().numpy()
np.save(r/'scores.npy',out)
def score(v):
 a,b=np.triu_indices(len(te),1);u=Y[te].numpy();d=u[a]-u[b];ok=d!=0
 return [float(spearmanr(v,u).statistic),float(abs(v-u).mean()),float(50*(1+np.sign(d*(v[a]-v[b]))[ok].mean()))]
p=np.expm1(out[:,0]).clip(1);conf=t.tensor(out[:,1:]).softmax(1).numpy().max(1);cut=float(np.quantile(conf[va],.2));route=conf<cut
mix=np.where(route,np.expm1(z[:,0].cpu().numpy()),p)
print('metrics',score(p[te]),score(mix[te]))
m.cpu();t.set_num_threads(4);ms=[]
with t.no_grad():
 for i in va[:120]:
  start=perf_counter();s=rows[i]['text'];a=tok.encode(s);n=sum(a.attention_mask);m(t.tensor([a.ids[:n]]),t.tensor([a.attention_mask[:n]]),((t.tensor(feat(s))-mu)/sd)[None,:]);ms.append(1000*(perf_counter()-start))
res=dict(history=hist,student=score(p[te]),route=score(mix[te]),cut=cut,rate=float(route[te].mean()),ms=float(np.median(ms[20:])))
print(res);json.dump(res,open(r/'metrics.json','w'))
