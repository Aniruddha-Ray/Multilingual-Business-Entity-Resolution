"""Frozen graph/cross novel verifier with observable-only input contract."""
import json
from pathlib import Path
import numpy as np
import xgboost as xgb
from decision99_novel_train import build_features,logit

class NovelVerifierPredictor:
    def __init__(self,assets,threads=2):
        assets=Path(assets);report=json.loads((assets/'report.json').read_text());self.countries=report['countries'];self.threshold=report['threshold'];self.threads=threads;self.width=report['feature_count']
        self.model=xgb.Booster(params={'device':'cpu','nthread':threads});self.model.load_model(assets/'model.json');self.model.set_param({'device':'cpu','nthread':threads})
        if self.model.num_features()!=self.width:raise ValueError('Model/feature contract mismatch')
    def predict(self,novel229,teacher3,partner_ids,group,reference_countries,full_candidate_counts,core_group,core_probability):
        """Score every novel candidate using its entire reference pool context.

        Novel rows must be contiguous by reference. Country and original candidate
        counts are observable reference fields. Core probabilities are frozen OOS
        teacher mixture, not current corrected champion probabilities. No labels,
        truth, reference IDs or fold state are accepted.
        """
        x=np.asarray(novel229,np.float32);teacher=np.asarray(teacher3,np.float32);ids=np.asarray(partner_ids);g=np.asarray(group);cg=np.asarray(core_group);cp=np.asarray(core_probability,np.float32);counts=np.asarray(full_candidate_counts);n=len(reference_countries)
        if x.ndim!=2 or x.shape[1]!=229 or teacher.shape!=(len(x),3) or not np.isfinite(x).all() or not np.isfinite(teacher).all():raise ValueError('Expected finite229 novel features and3 teacher probabilities')
        if ids.shape!=(len(x),) or g.shape!=(len(x),) or not np.issubdtype(g.dtype,np.integer) or np.any(g<0) or np.any(g>=n) or np.any(np.diff(g)<0):raise ValueError('Novel reference alignment invalid or not grouped')
        if cg.ndim!=1 or cp.shape!=cg.shape or not np.issubdtype(cg.dtype,np.integer) or np.any(cg<0) or np.any(cg>=n):raise ValueError('Core reference alignment invalid')
        if counts.shape!=(n,) or np.any(counts<0) or not np.isfinite(counts).all() or not np.isfinite(cp).all() or np.any(cp<0) or np.any(cp>1) or np.any(teacher<0) or np.any(teacher>1):raise ValueError('Invalid observable counts/probabilities')
        if not len(x):return np.empty(0,np.float32),np.empty(0,np.float32)
        meta=[{'country':country,'full_candidate_count':int(count)} for country,count in zip(reference_countries,counts)]
        features,prior=build_features(x,teacher,ids,g,meta,{'group':cg,'prob':cp},self.countries)
        if features.shape[1]!=self.width:raise ValueError('Unexpected feature width')
        p=self.model.predict(xgb.DMatrix(features,base_margin=logit(prior),nthread=self.threads));return p,prior
