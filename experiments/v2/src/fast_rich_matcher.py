"""Equivalent rich features with token alignments reused across feature families."""
import numpy as np
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein,JaroWinkler
from matcher import attributes,overlaps
from rich_matcher import RichRetriever,variants,sims

class FastRichRetriever(RichRetriever):
 def pair_features(self,a,b,ranks):
  n,m=a['name'],b['name'];x,y=a['address'],b['address']
  an,aa,anum,ap,af,ai,ag=attributes(n,x);bn,ba,bnum,bp,bf,bi,bg=attributes(m,y)
  out=[]
  for s,t in [(n,m),(x,y)]:
   out += [fuzz.ratio(s,t)/100,fuzz.token_sort_ratio(s,t)/100,fuzz.token_set_ratio(s,t)/100,fuzz.partial_ratio(s,t)/100,Levenshtein.normalized_similarity(s,t),JaroWinkler.normalized_similarity(s,t),min(len(s),len(t))/max(1,len(s),len(t)),float(bool(s) and s==t)]
  out+=overlaps(an,bn)+overlaps(aa,ba)+overlaps(anum,bnum)+overlaps(ap,bp)+overlaps(set(ag),set(bg))
  out+=[float(bool(af) and af==bf),float(bool(anum) and bool(bnum) and not anum&bnum),float(bool(ap) and bool(bp) and not ap&bp),float(bool(ai) and ai==bi),fuzz.ratio(ai,bi)/100,float(not x),float(not y),len(an),len(bn),len(aa),len(ba)]
  align=[]
  for s,t in [(an,bn),(bn,an),(aa,ba),(ba,aa)]:
   values={w:max((fuzz.ratio(w,v)/100 for v in t),default=0) for w in s};align.append(values)
   out += [sum(values.values())/max(1,len(values)),min(values.values(),default=0)]
  out+=ranks
  av=variants(n,x,a['raw_name'],a['raw_address']);bv=variants(m,y,b['raw_name'],b['raw_address'])
  for i in [0,1,2,3,4,6]:out+=sims(av[i],bv[i])
  out+=overlaps(av[7],bv[7]);out+=sims(av[5],bv[3])+sims(av[3],bv[5])
  for field,left,right,bests in [('name',an,bn,align[:2]),('address',aa,ba,align[2:])]:
   shared=left&right;aw={w:self.idf(field,w) for w in left};bw={w:self.idf(field,w) for w in right}
   sa=sum(aw.values());sb=sum(bw.values());common=sum(aw[w] for w in shared)
   out += [common/max(1,sa),common/max(1,sb),common/max(1,sa+sb-common),common,max((aw[w] for w in shared),default=0),max(aw.values(),default=0),max(bw.values(),default=0)]
   for tokens,weights,total,best in [(left,aw,sa,bests[0]),(right,bw,sb,bests[1])]:
    out += [sum(weights[w]*best[w] for w in tokens)/max(1,total),sum(weights[w] for w in tokens if best[w]>=.8)/max(1,total),max((weights[w] for w in tokens if best[w]>=.8),default=0)]
  out+=[len(a['raw_name']),len(b['raw_name']),float(any(ord(c)>127 for c in a['raw_name'])),float(any(ord(c)>127 for c in b['raw_name']))]
  return out
