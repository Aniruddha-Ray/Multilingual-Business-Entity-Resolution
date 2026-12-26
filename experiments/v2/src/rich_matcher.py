"""Original-text, corpus-rarity and within-query evidence for supervised matching."""
import json,math,re
from functools import lru_cache
import numpy as np
import tantivy
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from common import norm,LEGAL
from matcher import Retriever,features as base_features,overlaps

STOP=LEGAL|set('and the of www com net org mr mrs ms dr sri shri m s'.split())

def digits(s):return re.sub(r'\d+',lambda m:str(int(m.group())),s)

def sims(s,t):
 return [fuzz.ratio(s,t)/100,fuzz.token_sort_ratio(s,t)/100,fuzz.token_set_ratio(s,t)/100,fuzz.partial_ratio(s,t)/100,Levenshtein.normalized_similarity(s,t),float(bool(s) and s==t)]

@lru_cache(maxsize=50000)
def variants(name,address,raw_name,raw_address):
 rn=norm(raw_name);ra=norm(raw_address)
 core=' '.join(t for t in name.split() if t not in STOP)
 compact=''.join(core.split());rawcompact=''.join(rn.split())
 initials=''.join(t[0] for t in core.split())
 numbers={str(int(x)) for x in re.findall(r'\d+',address)}
 return rn,ra,core,compact,rawcompact,initials,digits(address),numbers

class RichRetriever(Retriever):
 def __init__(self,path,k=40,expanded=False):
  super().__init__(path,k);self.expanded=expanded;self.total=self.searcher.num_docs
 @lru_cache(maxsize=200000)
 def idf(self,field,word):
  return math.log1p(self.total/(1+self.doc_freq(field,word)))
 def retrieve(self,r):
  found={};modes=[('combined',self.k),('name',20),('address',25),('grams',15)]
  if self.expanded:modes=[('combined',100),('name',60),('address',60),('grams',40)]
  for mode,k in modes:
   q=self.query(r,mode)
   if q is None:continue
   if self.expanded:
    country=tantivy.Query.term_query(self.schema,'country',r['country'],index_option='basic')
    q=tantivy.Query.boolean_query([(tantivy.Occur.Must,q),(tantivy.Occur.Must,country)])
   for rank,(score,address) in enumerate(self.searcher.search(q,limit=k,count=False).hits):
    key=(address.segment_ord,address.doc)
    if key not in found:
     d=self.document(*key)
     if d['country'][0]!=r['country']:continue
     c={f:d[f][0] for f in ['entity_id','name','address','country']}
     c['raw_name'],c['raw_address']=json.loads(d['raw'][0]);found[key]=(c,[0.,0.,0.,0.])
    found[key][1][['combined','name','address','grams'].index(mode)]=1/(rank+1)
  return sorted(found.values(),key=lambda z:z[0]['entity_id'])
 def rarity(self,field,a,b):
  aa=set(a.split());bb=set(b.split());shared=aa&bb
  aw={w:self.idf(field,w) for w in aa};bw={w:self.idf(field,w) for w in bb}
  sa=sum(aw.values());sb=sum(bw.values());common=sum(aw[w] for w in shared)
  out=[common/max(1,sa),common/max(1,sb),common/max(1,sa+sb-common),common,max((aw[w] for w in shared),default=0),max(aw.values(),default=0),max(bw.values(),default=0)]
  for left,right,weights,total in [(aa,bb,aw,sa),(bb,aa,bw,sb)]:
   best={w:max((fuzz.ratio(w,v)/100 for v in right),default=0) for w in left}
   out += [sum(weights[w]*best[w] for w in left)/max(1,total),sum(weights[w] for w in left if best[w]>=.8)/max(1,total),max((weights[w] for w in left if best[w]>=.8),default=0)]
  return out
 def pair_features(self,a,b,ranks):
  out=base_features(a,b,ranks)
  av=variants(a['name'],a['address'],a['raw_name'],a['raw_address'])
  bv=variants(b['name'],b['address'],b['raw_name'],b['raw_address'])
  for i in [0,1,2,3,4,6]:out+=sims(av[i],bv[i])
  out+=overlaps(av[7],bv[7]);out+=sims(av[5],bv[3])+sims(av[3],bv[5])
  out+=self.rarity('name',a['name'],b['name'])+self.rarity('address',a['address'],b['address'])
  out+=[len(a['raw_name']),len(b['raw_name']),float(any(ord(c)>127 for c in a['raw_name'])),float(any(ord(c)>127 for c in b['raw_name']))]
  return out
 def extract(self,r):
  candidates=self.retrieve(r)
  if not candidates:return candidates,[]
  X=np.asarray([self.pair_features(r,c,rank) for c,rank in candidates],dtype=np.float32)
  # Context is computed from unlabeled retrieved records, identically at inference.
  indices=[0,1,2,8,9,10,16,20,62,68,80,98,111,112,114,117,124]
  selected=X[:,indices];best=selected.max(axis=0)
  sorted_values=np.sort(selected,axis=0)
  runner=sorted_values[-2] if len(X)>1 else np.zeros(len(indices))
  context=np.concatenate([np.broadcast_to(best,selected.shape),selected-best,selected-runner],axis=1)
  return candidates,np.concatenate([X,context],axis=1).tolist()
