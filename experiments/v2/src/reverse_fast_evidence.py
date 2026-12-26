"""Equivalent support evidence with repeated normalization cached by record text."""
from functools import lru_cache
import numpy as np
from common import norm
from rich_matcher import digits,sims
from reverse_features import ReverseEvidence


@lru_cache(maxsize=50000)
def support_forms(name,address,raw_name,raw_address):
    return name,address,norm(raw_name),digits(norm(raw_address))


def support(a,b):
    av=support_forms(*(a[k] for k in ['name','address','raw_name','raw_address']))
    bv=support_forms(*(b[k] for k in ['name','address','raw_name','raw_address']))
    result=[]
    for left,right in zip(av,bv):result.extend(sims(left,right))
    return result


def anchor_features(candidates,probability,threshold=.95,max_anchors=2):
    p=np.asarray(probability);eligible=np.flatnonzero(p>=threshold)
    eligible=eligible[np.argsort(-p[eligible],kind='stable')[:max_anchors]]
    result=np.zeros((len(candidates),28),dtype=np.float32);result[:,0]=p
    for i,candidate in enumerate(candidates):
        others=[j for j in eligible if j!=i];result[i,1]=len(others)
        if others:
            evidence=np.asarray([support(candidate,candidates[j]) for j in others])
            result[i,2:26]=evidence.max(axis=0);result[i,26]=max(p[j] for j in others);result[i,27]=max(v[0]*v[6] for v in evidence)
    return result


class FastReverseEvidence(ReverseEvidence):
    def features(self,reference,candidate,probability):
        result=np.zeros(52,dtype=np.float32)
        if probability<.01:return result
        neighbors=self.neighbors(*(candidate[k] for k in ['entity_id','name','address','country']))
        evidence=np.asarray([support(c,candidate) for c in neighbors if c['entity_id']!=reference['entity_id']],dtype=np.float32)
        result[0]=1
        if not len(evidence):return result
        strength=evidence[:,0]*evidence[:,6];order=np.argsort(-strength,kind='stable');best=evidence[order[0]];own=np.asarray(support(reference,candidate))
        result[1:25]=best;result[25:49]=own-best;result[49]=strength[order[0]];result[50]=strength[order[1]] if len(order)>1 else 0;result[51]=np.sum(strength>=own[0]*own[6])
        return result
