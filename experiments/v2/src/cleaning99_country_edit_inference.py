"""Label-free frozen country-conditioned name edit inference."""
import json
from pathlib import Path
import numpy as np
import xgboost as xgb
from name_edit_inference99 import NameEditPredictor
from decision99_name_edit import edits,summarize

class CountryNameEditPredictor:
 def __init__(self,global_assets,country_assets,threads=2):
  self.global_head=NameEditPredictor(global_assets,threads=threads);self.global_head.model.set_param({'device':'cpu','nthread':threads});self.threads=threads;country_assets=Path(country_assets)
  self.maps={country:{tuple(r['event']):float(r['log_odds']) for r in json.loads((country_assets/(country+'_map.json')).read_text())['events']} for country in ['india','us']}
  self.model=xgb.Booster();self.model.load_model(country_assets/'country486.json');self.model.set_param({'device':'cpu','nthread':threads})
  if self.model.num_features()!=486:raise ValueError('Expected frozen486 country-conditioned name-edit model')
 def predict(self,features344,reference_names,candidate_names,group,reference_countries):
  """Return selected indices, head probabilities and142 appended features.

  features344 is the original full gated source context. Names are raw/normalized
  tuples; country is the frozen normalized observable country per reference.
  No truth, class labels, split or learned training state is accepted as input.
  Unknown country uses the unchanged frozen global414 head.
  """
  if len(reference_countries)!=len(reference_names):raise ValueError('Country/reference alignment is invalid')
  selected,prob,global_extra=self.global_head.predict(features344,reference_names,candidate_names,group)
  if not len(selected):return selected,prob,np.empty((0,142),np.float32)
  x=np.asarray(features344,np.float32);group=np.asarray(group);countries=np.array([reference_countries[int(group[j])] for j in selected]);flags=np.column_stack([countries=='india',countries=='us']).astype(np.float32);known=np.isin(countries,['india','us']);conditional=[]
  for j,country in zip(selected,countries):
   raw_a,norm_a=reference_names[int(group[j])];raw_b,norm_b=candidate_names[j];mapping=self.maps.get(country,self.global_head.mapping)
   conditional.append(summarize(edits(raw_a,raw_b,'raw')+edits(norm_a,norm_b,'normalized'),mapping))
  extra=np.column_stack([global_extra,flags,np.asarray(conditional,np.float32)]).astype(np.float32)
  if known.any():
   rows=selected[known];prior=.25*x[rows,273]+.375*x[rows,274]+.375*x[rows,275];margin=np.log(prior/(1-prior));matrix=xgb.DMatrix(np.column_stack([x[rows],extra[known]]),base_margin=margin,nthread=self.threads);prob[known]=self.model.predict(matrix)
  return selected,prob,extra
