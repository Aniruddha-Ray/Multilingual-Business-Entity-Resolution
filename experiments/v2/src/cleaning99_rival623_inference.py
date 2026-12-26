"""Missing-address edit/rival interaction, observable inputs and explicit indexes."""
from pathlib import Path
import numpy as np
import xgboost as xgb
from cleaning99_country_char_inference import CountryCharEditPredictor
from reanchor_specialist471_inference99 import PortableNameRival,observable_record
class MissingRivalEditPredictor:
 def __init__(self,global_assets,country_assets,char_assets,combined_assets,rival_assets,partner_index,reference_index,threads=2):
  self.base=CountryCharEditPredictor(global_assets,country_assets,char_assets,combined_assets,threads=threads);self.rival=PortableNameRival(partner_index,reference_index);self.threads=threads;self.model=xgb.Booster();self.model.load_model(Path(rival_assets)/'rival623.json');self.model.set_param({'device':'cpu','nthread':threads})
  if self.model.num_features()!=623:raise ValueError('Expected frozen623 missing-address model')
 def predict(self,features344,reference_records,candidate_records,group):
  refs=[observable_record(r) for r in reference_records];partners=[observable_record(r) if r is not None else None for r in candidate_records];names=[(r['raw_name'],r['name']) for r in refs];cn=[(r['raw_name'],r['name']) if r is not None else None for r in partners];countries=[r['country'] for r in refs];selected,p,extra=self.base.predict(features344,names,cn,group,countries);x=np.asarray(features344,np.float32);g=np.asarray(group)
  rival=np.zeros((len(selected),67),np.float32)
  if not len(selected):return selected,p,extra,rival
  eligible=((x[selected,41]>0)|(x[selected,42]>0))&np.array([countries[int(g[j])] in ('india','us') for j in selected]);local=np.flatnonzero(eligible)
  for k in local:
   j=selected[k];a=refs[int(g[j])];b=partners[j]
   if a['country']!=b['country']:raise ValueError('Reference and candidate countries differ')
   rival[k]=self.rival.features(a,b['entity_id'])
  if len(local):
   rows=selected[local];prior=.25*x[rows,273]+.375*x[rows,274]+.375*x[rows,275];p[local]=self.model.predict(xgb.DMatrix(np.c_[x[rows],extra[local],rival[local]],base_margin=np.log(prior/(1-prior)),nthread=self.threads))
  return selected,p,extra,rival
