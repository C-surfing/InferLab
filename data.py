import json,random,re,math,collections
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
D=Path(__file__).resolve().parent
def words(s):return re.findall("[a-z]+|[0-9]+|[?!.,:;]",s.lower())
def feat(s):
 w=words(s)
 return [math.log1p(len(w)),math.log1p(len(s)),math.log1p(len(set(w))),math.log1p(s.count('?')),math.log1p(s.count(',')),math.log1p(s.count('\n'))]
def vector(s,v):return ([v.get(x,1) for x in words(s)[:64]]+[0]*64)[:64]
def norm(s):return ' '.join(s.lower().split())
if __name__=='__main__':
 tok=Tokenizer.from_file('tokenizer/tokenizer.json')
 raw=list(map(json.loads,open('dolly.jsonl')))
 seen=set();rows=[];parent={};groups={}
 def find(x):
  while parent[x]!=x:
   parent[x]=parent[parent[x]];x=parent[x]
  return x
 for i,r in enumerate(raw):
  ins,c,a=[r[x].strip() for x in ['instruction','context','response']]
  text=ins+('\n'+c if c else '')
  if not ins or not a or norm(text) in seen:continue
  seen.add(norm(text));parent[i]=i
  for key in [('instruction',norm(ins)),('context',norm(c))]:
   if key[1]:
    j=groups.setdefault(key,i);parent[find(i)]=find(j)
  rows.append(dict(id=i,text=text,category=r['category'],input=len(tok.encode(text).ids),y=len(tok.encode(a).ids)))
 rng=random.Random(251229);keys=sorted(set(find(r['id']) for r in rows));rng.shuffle(keys)
 splits={k:int(i>=.7*len(keys))+int(i>=.85*len(keys)) for i,k in enumerate(keys)}
 for r in rows:r.update(group=find(r['id']),split=splits[find(r['id'])])
 rows.sort(key=lambda r:r['split'])
 counts=collections.Counter(w for r in rows if not r['split'] for w in words(r['text'])[:64])
 vocab={w:i+2 for i,(w,n) in enumerate(counts.most_common(12000)) if n>=2}
 X=np.array([vector(r['text'],vocab) for r in rows]);F=np.array([feat(r['text']) for r in rows]);S=np.array([r['split'] for r in rows]);Y=np.array([r['y'] for r in rows])
 np.savez('data.npz',X=X,F=F,S=S,Y=Y)
 Path('vocab.json').write_text(json.dumps(vocab));Path('rows.json').write_text(json.dumps(rows))
 print(len(rows),np.bincount(S),len(keys),len(vocab),np.percentile(Y,[0,25,50,75,95,100]))

