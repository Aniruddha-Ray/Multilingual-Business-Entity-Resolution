"""Predeclared secondary wrapper; original655 primary remains unchanged."""
import json
import numpy as np
from pathlib import Path
from reanchor_three_head_inference99 import ThreeHeadMissingPredictor
class SecondaryHead:
 def __init__(self,original,assets):
  self.original=original;self.root=Path(assets);self.model=ThreeHeadMissingPredictor(assets,threads=2)
  with np.load(self.root/'cleaning99_pairhmm647/channel_models.npz') as z:self.hmm={k:z[k] for k in z.files}
  self.vocab=json.loads((self.root/'cleaning99_pairhmm647/vocabulary.json').read_text())
 def predict(self,features344,reference_records,candidate_records,group,collective_feature_cache=None):
  from cleaning99_pairhmm import normalize,feature_matrix
  import numba
  numba.set_num_threads(2)
  sel,p,extra,appended=self.original.predict(features344,reference_records,candidate_records,group,collective_feature_cache=collective_feature_cache);x=np.asarray(features344,np.float32);g=np.asarray(group)
  local=np.flatnonzero(((x[sel,41]>0)|(x[sel,42]>0))&np.array([reference_records[g[j]]['country'] in ('india','us') for j in sel]));rows=sel[local];pairs=[]
  for j in rows:
   a=reference_records[g[j]];b=candidate_records[j];pairs.append(((normalize(a['raw_name']),normalize(b['raw_name'])),(normalize(a['name']),normalize(b['name']))))
  if len(rows):
   h=feature_matrix(pairs,np.full(len(pairs),5,np.int64),self.hmm,self.vocab);prior=.25*x[rows,273]+.375*x[rows,274]+.375*x[rows,275];p[local]=self.model.predict(np.c_[x[rows],extra[local],appended[local]],h,prior)['prob']
  return sel,p,extra,appended
