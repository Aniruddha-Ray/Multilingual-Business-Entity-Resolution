"""Batch frozen novel-branch tree calls without changing query or feature semantics."""
import numpy as np
from graph_cross_fast_inference import expand_novel,fast_support
from graph_cross_features import cross_candidates,extend

class _ZeroProbability:
    def predict_proba(self,X):
        return np.tile(np.array([1.,0.],dtype=np.float32),(len(X),1))

class GraphCrossBatchInference:
    def __init__(self,retriever,stage1_model,graph_model,cross_model):
        self.retriever=retriever;self.stage1=stage1_model;self.graph=graph_model;self.cross=cross_model

    def score_many(self,jobs):
        prepared=[];stage_inputs=[];graph_inputs=[];cross_inputs=[];zero=_ZeroProbability()
        for record,original_candidates,original_features,stage1_probability in jobs:
            originals=[(item,[0.,0.,0.,0.]) if isinstance(item,dict) else item for item in original_candidates]
            base=np.asarray(original_features,dtype=np.float32).reshape(len(originals),192)
            probability=np.asarray(stage1_probability,dtype=np.float32)
            if probability.shape!=(len(originals),) or not np.isfinite(base).all() or not np.isfinite(probability).all() or np.any((probability<0)|(probability>1)):
                raise ValueError('Invalid aligned original features or probabilities')
            original_ids={c['entity_id'] for c,_ in originals}
            if len(original_ids)!=len(originals):raise ValueError('Duplicate original candidate ID')
            expanded,gf=expand_novel(self.retriever,zero,record,originals,base,probability)
            gids=[c['entity_id'] for c,_ in expanded];cross_results=cross_candidates(self.retriever,record)
            uf,uids=extend(self.retriever,zero,record,originals,gf,gids,cross_results=cross_results,support_fn=fast_support)
            nbase=len(originals);ngraph=len(expanded)-nbase
            objects={c['entity_id']:c for c,_ in expanded[nbase:]}
            objects.update({c['entity_id']:c for c,_ in cross_results if c['entity_id'] not in original_ids})
            gf=gf[nbase:];uf=uf[nbase:];uids=uids[nbase:]
            assert len(uids)==len(set(uids)) and not original_ids&set(uids)
            prepared.append((objects,uids,ngraph,gf,uf));stage_inputs.append(uf[:,:192])
        total=sum(len(x) for x in stage_inputs)
        if not total:return [[] for _ in prepared]
        sp=self.stage1.predict_proba(np.concatenate(stage_inputs))[:,1];offset=0
        for objects,uids,ngraph,gf,uf in prepared:
            size=len(uids);uf[:,192]=sp[offset:offset+size];gf[:,192]=sp[offset:offset+ngraph];offset+=size
            graph_inputs.append(gf);cross_inputs.append(uf)
        ng=sum(len(x) for x in graph_inputs)
        gp=self.graph.predict_proba(np.concatenate(graph_inputs))[:,1] if ng else np.empty(0)
        cp=self.cross.predict_proba(np.concatenate(cross_inputs))[:,1]
        results=[];go=co=0
        for objects,uids,ngraph,gf,uf in prepared:
            result=[{'candidate':objects[eid],'branch':'graph' if j<ngraph else 'cross','graph_probability':float(gp[go+j]) if j<ngraph else None,'cross_probability':float(cp[co+j])} for j,eid in enumerate(uids)]
            results.append(result);go+=ngraph;co+=len(uids)
        return results

    def score(self,record,original_candidates,original_features,stage1_probability):
        return self.score_many([(record,original_candidates,original_features,stage1_probability)])[0]
