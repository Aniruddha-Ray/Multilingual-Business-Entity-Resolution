"""Exact novel-only adapter avoiding unused original anchor features and coarse support work."""
from functools import lru_cache
import numpy as np
from rapidfuzz import fuzz
from common import norm
from rich_matcher import digits,sims
from graph_features import CONTEXT_INDICES
from graph_cross_features import cross_candidates,extend

@lru_cache(maxsize=50000)
def _raw(name,address):return norm(name),digits(norm(address))

def fast_support(a,b):
    ar,aa=_raw(a['raw_name'],a['raw_address']);br,ba=_raw(b['raw_name'],b['raw_address'])
    result=[]
    for left,right in [(a['name'],b['name']),(a['address'],b['address']),(ar,br),(aa,ba)]:result.extend(sims(left,right))
    return result


def expand_novel(retriever,model,record,originals,base,probability,cap=10):
    nbase=len(originals)
    if not nbase:return originals,np.empty((0,226),dtype=np.float32)
    seeds=np.flatnonzero(probability>=.95);seeds=seeds[np.argsort(-probability[seeds],kind='stable')[:2]]
    original_ids={c['entity_id'] for c,_ in originals};novel={}
    for seed_index in seeds:
        seed=originals[seed_index][0];ranked=[]
        for candidate,ranks in retriever.retrieve(seed):
            if candidate['entity_id'] in original_ids:continue
            similarity=(fuzz.ratio(seed['name'],candidate['name'])/100)*(fuzz.ratio(seed['address'],candidate['address'])/100)
            ranked.append((similarity,candidate['entity_id'],candidate,ranks))
        ranked.sort(key=lambda row:(-row[0],row[1]))
        for similarity,entity_id,candidate,ranks in ranked[:cap]:
            if entity_id not in novel:novel[entity_id]=[candidate,np.zeros(4,dtype=np.float32),0,0.]
            novel[entity_id][1]=np.maximum(novel[entity_id][1],ranks);novel[entity_id][2]+=1;novel[entity_id][3]=max(novel[entity_id][3],similarity)
    output=np.zeros((nbase+len(novel),226),dtype=np.float32);output[:nbase,:192]=base;output[:nbase,192]=probability
    expanded=list(originals)
    if not novel:return expanded,output
    selected=base[:,CONTEXT_INDICES];best=selected.max(axis=0);runner=np.sort(selected,axis=0)[-2] if nbase>1 else np.zeros(len(CONTEXT_INDICES))
    for entity_id in sorted(novel):
        candidate,ranks,count,similarity=novel[entity_id];row=output[len(expanded)]
        pair=np.asarray(retriever.pair_features(record,candidate,[0.,0.,0.,0.]),dtype=np.float32)
        row[:192]=np.concatenate([pair,best,pair[CONTEXT_INDICES]-best,pair[CONTEXT_INDICES]-runner])
        row[220:]=[1,count,similarity,*ranks[:3]];expanded.append((candidate,[0.,0.,0.,0.]))
    output[nbase:,192]=model.predict_proba(output[nbase:,:192])[:,1]
    for i,(candidate,_) in enumerate(expanded[nbase:],nbase):
        output[i,193]=len(seeds)
        if len(seeds):
            evidence=np.asarray([fast_support(candidate,originals[j][0]) for j in seeds]);output[i,194:218]=evidence.max(axis=0);output[i,218]=probability[seeds].max();output[i,219]=max(v[0]*v[6] for v in evidence)
    return expanded,output


class GraphCrossFastInference:
    """Same score API and exact novel outputs as GraphCrossInference.

    Original anchor columns are never scored or consumed downstream, so they are
    not computed. Original192 features and stage1 probabilities remain unchanged.
    """
    def __init__(self,retriever,stage1_model,graph_model,cross_model):
        self.retriever=retriever;self.stage1=stage1_model;self.graph=graph_model;self.cross=cross_model

    def score(self,record,original_candidates,original_features,stage1_probability):
        originals=[(item,[0.,0.,0.,0.]) if isinstance(item,dict) else item for item in original_candidates]
        features=np.asarray(original_features,dtype=np.float32)
        if not len(originals):features=features.reshape(0,192)
        probability=np.asarray(stage1_probability,dtype=np.float32)
        if features.shape!=(len(originals),192) or probability.shape!=(len(originals),):raise ValueError('Expected aligned original candidates,192features and stage1 probabilities')
        if not np.isfinite(features).all() or not np.isfinite(probability).all() or np.any((probability<0)|(probability>1)):raise ValueError('Invalid features or probabilities')
        original_ids={c['entity_id'] for c,_ in originals}
        if len(original_ids)!=len(originals):raise ValueError('Duplicate original candidate ID')
        graph_candidates,graph_features=expand_novel(self.retriever,self.stage1,record,originals,features,probability)
        graph_ids=[c['entity_id'] for c,_ in graph_candidates];cross_results=cross_candidates(self.retriever,record)
        union_features,union_ids=extend(self.retriever,self.stage1,record,originals,graph_features,graph_ids,cross_results=cross_results,support_fn=fast_support)
        nbase=len(originals);ngraph=len(graph_candidates)-nbase
        graph_probability=self.graph.predict_proba(graph_features[nbase:])[:,1] if ngraph else np.empty(0)
        cross_probability=self.cross.predict_proba(union_features[nbase:])[:,1] if len(union_ids)>nbase else np.empty(0)
        objects={c['entity_id']:c for c,_ in graph_candidates[nbase:]};objects.update({c['entity_id']:c for c,_ in cross_results if c['entity_id'] not in original_ids})
        result=[{'candidate':objects[entity_id],'branch':'graph' if j<ngraph else 'cross','graph_probability':float(graph_probability[j]) if j<ngraph else None,'cross_probability':float(cross_probability[j])} for j,entity_id in enumerate(union_ids[nbase:])]
        assert len({v['candidate']['entity_id'] for v in result})==len(result) and not original_ids&{v['candidate']['entity_id'] for v in result}
        return result
