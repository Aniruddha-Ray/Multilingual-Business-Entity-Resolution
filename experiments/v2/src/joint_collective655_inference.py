"""Observable655-feature head joining edit, rival and collective evidence."""
from pathlib import Path
import numpy as np
import xgboost as xgb
from cleaning99_country_char_inference import CountryCharEditPredictor
from reanchor_specialist471_inference99 import PortableNameRival,PortableCollectiveGraph,observable_record
class MissingCollectiveEditPredictor:
 def __init__(self,global_assets,country_assets,char_assets,combined_assets,rival_assets,partner_index,reference_index,observable_owners,threads=2):
  self.base=CountryCharEditPredictor(global_assets,country_assets,char_assets,combined_assets,threads=threads);self.rival=PortableNameRival(partner_index,reference_index);self.graph=PortableCollectiveGraph(partner_index,observable_owners);self.threads=threads;self.model=xgb.Booster();self.model.load_model(Path(rival_assets)/'joint655.json');self.model.set_param({'device':'cpu','nthread':threads})
  if self.model.num_features()!=655:raise ValueError('Expected655 feature checkpoint')
 def predict(self,features344,reference_records,candidate_records,group,collective_feature_cache=None):
  refs=[observable_record(r) for r in reference_records];partners=[observable_record(r) if r is not None else None for r in candidate_records];names=[(r['raw_name'],r['name']) for r in refs];cn=[(r['raw_name'],r['name']) if r is not None else None for r in partners];countries=[r['country'] for r in refs];selected,p,extra=self.base.predict(features344,names,cn,group,countries);x=np.asarray(features344,np.float32);g=np.asarray(group)
  appended=np.zeros((len(selected),99),np.float32)
  if collective_feature_cache is not None:
   cache=np.asarray(collective_feature_cache,np.float32)
   if cache.shape!=(len(x),32) or not np.isfinite(cache).all():raise ValueError('Invalid observable collective feature cache')
  if not len(selected):return selected,p,extra,appended
  eligible=((x[selected,41]>0)|(x[selected,42]>0))&np.array([countries[int(g[j])] in ('india','us') for j in selected]);local=np.flatnonzero(eligible)
  for k in local:
   j=selected[k];a=refs[int(g[j])];b=partners[j]
   if b is None or a['country']!=b['country']:raise ValueError('Missing or country-mismatched candidate')
   appended[k,:67]=self.rival.features(a,b['entity_id']);appended[k,67:]=self.graph.features(a,b['entity_id']) if collective_feature_cache is None else cache[j]
  if len(local):
   rows=selected[local];prior=.25*x[rows,273]+.375*x[rows,274]+.375*x[rows,275];p[local]=self.model.predict(xgb.DMatrix(np.c_[x[rows],extra[local],appended[local]],base_margin=np.log(prior/(1-prior)),nthread=self.threads))
  return selected,p,extra,appended
