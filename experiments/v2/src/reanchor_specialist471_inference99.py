"""Portable label-free 471-feature specialist and fixed .5 composition.

Construct ownership once from observable frozen teachers for the inference
cohort. Supply full grouped gated candidates; never truncate candidate peers.
Indexes and checkpoint are explicit, so train/test indexes cannot be mixed by
an implicit path default. No training truth, fold, or numeric ID is a feature.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
import xgboost as xgb
from rich_matcher import RichRetriever
from reanchor_pilot import Reanchor
from reanchor_graph99_pilot import CollectiveNameGraph
from decision99_name_rival_features import NameRivalEvidence
from decision99_missing_specialist import features as missing_features
from meta_features import make_features
from ensemble_predict import aligned_decision_score
from reanchor_meta_inference99 import lengths_checked, probabilities_checked

FIELDS=('entity_id','name','address','country','raw_name','raw_address')
def observable_record(record):return {key:record[key] for key in FIELDS}

def add_observable_owners(owners,ids,group,references,teachers):
    """Stable highest-confidence owner; equal-confidence ties keep first input."""
    p=probabilities_checked(teachers,(len(ids),4));g=np.asarray(group)
    if g.shape!=(len(ids),) or (len(g) and (g.min()<0 or g.max()>=len(references))):raise ValueError('Invalid owner groups')
    confidence=p[:,1:].min(1)
    for i in np.flatnonzero(confidence>=.98):
        pid=str(ids[i]);r=references[int(g[i])];entry=(r['entity_id'],float(confidence[i]),r['address'])
        if pid not in owners or entry[1]>owners[pid][1]:owners[pid]=entry

class PortableNameRival(NameRivalEvidence):
    def __init__(self,partner_index,reference_index):
        self.partners=RichRetriever(str(partner_index));self.refs=RichRetriever(str(reference_index))

class PortableCollectiveGraph(CollectiveNameGraph):
    def __init__(self,partner_index,owners):
        self.reader=Reanchor(partner_index);self.r=self.reader.r;self.owners=owners

class Specialist471:
    feature_count=471
    threshold=.6500000000000005
    weight=.5
    def __init__(self,checkpoint,partner_index,reference_index,owners,threads=2):
        self.model=xgb.XGBClassifier(n_jobs=threads);self.model.load_model(checkpoint);self.model.set_params(device='cpu',n_jobs=threads)
        if self.model.n_features_in_!=471:raise ValueError('Expected 471-feature checkpoint')
        self.rival=PortableNameRival(partner_index,reference_index)
        self.graph=PortableCollectiveGraph(partner_index,owners)
        self.reference_reader=Reanchor(reference_index)

    def features_gated(self,x272,ids,lengths,teachers,references,reference_ids):
        ids=np.asarray(ids,dtype=str);lengths=lengths_checked(lengths,len(ids));p=probabilities_checked(teachers,(len(ids),4))
        rows=[observable_record(r) for r in references]
        if len(rows)!=len(lengths) or [r['entity_id'] for r in rows]!=list(reference_ids):raise ValueError('Reference IDs do not align with grouped teachers')
        if len(set(reference_ids))!=len(reference_ids):raise ValueError('Duplicate reference IDs')
        x=np.asarray(x272,dtype=np.float32)
        if x.shape!=(len(ids),272) or not np.isfinite(x).all() or not np.array_equal(x[:,192],p[:,0]):raise ValueError('Frozen features and teacher prior do not align')
        g=np.repeat(np.arange(len(rows)),lengths)
        base,mask=missing_features(make_features(x,p,lengths),ids,g,len(rows))
        position=np.flatnonzero(mask);extra=[]
        for group in np.unique(g[position]):
            r=rows[group];indexed=self.reference_reader.record(r['entity_id'])
            if any(indexed[key]!=r[key] for key in FIELDS):raise ValueError('Reference record or country disagrees with reference index')
        for i in position:
            r=rows[g[i]];candidate=self.graph.reader.record(str(ids[i]))
            if candidate['country']!=r['country']:raise ValueError('Partner and reference country mismatch')
            extra.append(np.r_[self.rival.features(r,str(ids[i])),self.graph.features(r,str(ids[i]))])
        extra=np.asarray(extra,dtype=np.float32).reshape(-1,99)
        return np.concatenate([base,extra],axis=1),position

    def predict_gated(self,*args):
        features,position=self.features_gated(*args)
        probability=self.model.predict_proba(features)[:,1] if len(features) else np.empty(0,np.float32)
        return {'probability':probability,'position':position,'features':features}

    def compose(self,core_probability,core_threshold,full_ids,full_lengths,gated_position,gated_result):
        ids=np.asarray(full_ids,dtype=str);lengths_checked(full_lengths,len(ids));core=probabilities_checked(core_probability,(len(ids),))
        gated_position=np.asarray(gated_position);local=np.asarray(gated_result['position']);position=gated_position[local]
        if len(position) and (position.min()<0 or position.max()>=len(ids) or len(np.unique(position))!=len(position)):raise ValueError('Invalid specialist positions')
        expert=probabilities_checked(gated_result['probability'],(len(position),))
        aligned=aligned_decision_score(core,core_threshold,self.threshold)
        probability=aligned.copy();probability[position]=(1-self.weight)*aligned[position]+self.weight*expert
        return {'combined':probability,'aligned_core':aligned,'position':position}
