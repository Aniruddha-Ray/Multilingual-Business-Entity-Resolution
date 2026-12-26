"""Label-free frozen country/character edit final-head inference."""
import json
from pathlib import Path
import numpy as np
import xgboost as xgb
from cleaning99_country_edit_inference import CountryNameEditPredictor
from decision99_char_edit import edits,summarize
class CountryCharEditPredictor:
 def __init__(self,global_assets,country_assets,char_assets,combined_assets,threads=2):
  self.country=CountryNameEditPredictor(global_assets,country_assets,threads=threads);self.threads=threads
  self.mapping={tuple(r['event']):float(r['log_odds']) for r in json.loads((Path(char_assets)/'edit_map.json').read_text())['events']}
  self.model=xgb.Booster();self.model.load_model(Path(combined_assets)/'country_char556.json');self.model.set_param({'device':'cpu','nthread':threads})
  if self.model.num_features()!=556:raise ValueError('Expected frozen556 country-character edit model')
 def predict(self,features344,reference_names,candidate_names,group,reference_countries):
  selected,prob,country_extra=self.country.predict(features344,reference_names,candidate_names,group,reference_countries)
  if not len(selected):return selected,prob,np.empty((0,212),np.float32)
  x=np.asarray(features344,np.float32);group=np.asarray(group);extra=[]
  for j in selected:
   raw_a,norm_a=reference_names[int(group[j])];raw_b,norm_b=candidate_names[j]
   extra.append(summarize(edits(raw_a,raw_b,'raw')+edits(norm_a,norm_b,'normalized'),self.mapping))
  appended=np.column_stack([country_extra,np.asarray(extra,np.float32)]).astype(np.float32);known=np.array([reference_countries[int(group[j])] in ('india','us') for j in selected])
  if known.any():
   rows=selected[known];prior=.25*x[rows,273]+.375*x[rows,274]+.375*x[rows,275];margin=np.log(prior/(1-prior));prob[known]=self.model.predict(xgb.DMatrix(np.column_stack([x[rows],appended[known]]),base_margin=margin,nthread=self.threads))
  return selected,prob,appended
