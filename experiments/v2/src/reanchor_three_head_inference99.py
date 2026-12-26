"""Frozen equal-thirds missing-address head; caller preserves unknown-country fallback."""
from pathlib import Path
import numpy as np
import xgboost as xgb
class ThreeHeadMissingPredictor:
 def __init__(self,assets,threads=2):
  self.threads=threads;root=Path(assets);self.models=[]
  for path in ['joint_collective655/joint655.json','global_collective583/global583.json','joint_channel679_converged/joint679.json']:
   model=xgb.Booster();model.load_model(root/path);model.set_param({'device':'cpu','nthread':threads});self.models.append(model)
 def predict(self,features655,hmm24,prior):
  x=np.asarray(features655,np.float32);h=np.asarray(hmm24,np.float32);p=np.asarray(prior,np.float32)
  if x.shape!=(len(p),655) or h.shape!=(len(p),24):raise ValueError('Feature alignment/width mismatch')
  if not (np.isfinite(x).all() and np.isfinite(h).all() and np.isfinite(p).all() and ((p>0)&(p<1)).all()):raise ValueError('Invalid features/prior')
  if not len(p):return {'prob':np.empty(0,np.float32),'individual':np.empty((3,0),np.float32)}
  matrices=[x,np.c_[x[:,:414],x[:,486:]],np.c_[x,h]];margin=np.log(p/(1-p))
  individual=np.stack([model.predict(xgb.DMatrix(matrix,base_margin=margin,nthread=self.threads)) for model,matrix in zip(self.models,matrices)])
  return {'prob':individual.mean(axis=0,dtype=np.float64).astype(np.float32),'individual':individual}
