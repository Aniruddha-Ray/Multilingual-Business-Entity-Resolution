"""Additional name-only reverse evidence; frozen reverse features are untouched."""
import json
from functools import lru_cache
import numpy as np
import tantivy
from common import norm
from rich_matcher import RichRetriever,sims

class NameRivalEvidence:
    def __init__(self):
        root='experiments/v2/artifacts/'
        self.partners=RichRetriever(root+'train_rich_alias501')
        self.refs=RichRetriever(root+'reference_train_alias501')

    @lru_cache(maxsize=20000)
    def partner(self,entity_id):
        q=tantivy.Query.term_query(self.partners.schema,'entity_id',entity_id,index_option='basic')
        hits=self.partners.searcher.search(q,limit=2,count=False).hits
        assert len(hits)==1
        d=self.partners.document(hits[0][1].segment_ord,hits[0][1].doc)
        result={k:d[k][0] for k in ['entity_id','name','address','country']}
        result['raw_name'],result['raw_address']=json.loads(d['raw'][0])
        return result

    @lru_cache(maxsize=15000)
    def neighbors(self,name,country):
        Q,O=tantivy.Query,tantivy.Occur;found={};conj_count=0
        countryq=Q.term_query(self.refs.schema,'country',country,index_option='basic')
        record={'name':name,'address':'','country':country}
        nameq=self.refs.query(record,'name')
        queries=[]
        if nameq is not None:queries.append((Q.boolean_query([(O.Must,countryq),(O.Must,nameq)]),20,False))
        words=sorted(set(name.split()))
        if words:
            conj=Q.boolean_query([(O.Must,countryq)]+[(O.Must,Q.term_query(self.refs.schema,'name',w,index_option='basic')) for w in words])
            queries.append((conj,64,True))
        for q,limit,count in queries:
            result=self.refs.searcher.search(q,limit=limit,count=count)
            if count:conj_count=result.count
            for _,address in result.hits:
                d=self.refs.document(address.segment_ord,address.doc)
                rid=d['entity_id'][0]
                if rid not in found:
                    raw=json.loads(d['raw'][0])[0]
                    found[rid]=(rid,d['name'][0],norm(raw))
        return tuple(found.values()),conj_count

    def features(self,reference,partner_id):
        candidate=self.partner(partner_id)
        assert candidate['country']==reference['country']
        neighbors,conj_count=self.neighbors(candidate['name'],candidate['country'])
        own=np.asarray(sims(reference['name'],candidate['name'])+sims(norm(reference['raw_name']),norm(candidate['raw_name'])))
        raw=norm(candidate['raw_name'])
        rival=[r for r in neighbors if r[0]!=reference['entity_id']]
        evidence=np.asarray([sims(r[1],candidate['name'])+sims(r[2],raw) for r in rival])
        best=second=np.zeros(12)
        counts=np.zeros(12)
        if len(evidence):
            order=np.lexsort((-evidence[:,6],-evidence[:,0]));best=evidence[order[0]]
            if len(evidence)>1:second=evidence[order[1]]
            counts=(evidence>=own).sum(0)
        exact=sum(r[1]==candidate['name'] for r in rival)
        exactraw=sum(r[2]==raw for r in rival)
        # Exact counts are exhaustive when conjunction is complete, otherwise
        # explicitly lower bounds. No claim that capped hits count all rivals.
        summary=[len(rival),conj_count,float(conj_count<=64),exact,exactraw,float(any(r[0]==reference['entity_id'] for r in neighbors)),float(not candidate['address'])]
        return np.r_[own,best,second,own-best,counts,summary].astype('float32')
