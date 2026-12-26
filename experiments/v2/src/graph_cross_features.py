"""Union cross-field first-hop search with the frozen two-hop graph feature branch."""
import json
import numpy as np
import tantivy
from anchor_features import support
from graph_features import CONTEXT_INDICES


def cross_candidates(retriever, record, limit=20):
    clauses = []
    for field, count in [('name', 8), ('address', 12)]:
        words = sorted(set(record[field].split()), key=lambda w: (retriever.doc_freq(field,w),w))
        words = [w for w in words if retriever.doc_freq(field,w)>0][:count]
        if not words:
            return []
        clause = tantivy.Query.boolean_query([(tantivy.Occur.Should, tantivy.Query.term_query(retriever.schema,field,w,index_option='freq')) for w in words])
        clauses.append((tantivy.Occur.Must,clause))
    country = tantivy.Query.term_query(retriever.schema,'country',record['country'],index_option='basic')
    query = tantivy.Query.boolean_query(clauses+[(tantivy.Occur.Must,country)])
    result=[]
    for rank,(_,doc) in enumerate(retriever.searcher.search(query,limit=limit,count=False).hits):
        document=retriever.document(doc.segment_ord,doc.doc)
        candidate={f:document[f][0] for f in ['entity_id','name','address','country']}
        candidate['raw_name'],candidate['raw_address']=json.loads(document['raw'][0])
        result.append((candidate,1/(rank+1)))
    return result


def extend(retriever, model, record, originals, features, ids, cross_results=None, support_fn=support):
    features=np.asarray(features,dtype=np.float32)
    nbase=len(originals)
    assert [c['entity_id'] for c,_ in originals]==list(ids[:nbase])
    assert np.all(features[:nbase,220]==0) and np.all(features[nbase:,220]==1)
    lookup={entity_id:i for i,entity_id in enumerate(ids)}
    cross=cross_candidates(retriever,record) if cross_results is None else cross_results
    new=[(c,rank) for c,rank in cross if c['entity_id'] not in lookup]
    output=np.zeros((len(features)+len(new),229),dtype=np.float32)
    output[:len(features),:226]=features
    output[nbase:len(features),228]=1
    output_ids=list(ids)
    for candidate,rank in cross:
        if candidate['entity_id'] in lookup:
            output[lookup[candidate['entity_id']],226:228]=[1,rank]
    if not new:
        return output,output_ids
    base=features[:nbase,:192]
    selected=base[:,CONTEXT_INDICES];best=selected.max(axis=0) if nbase else np.zeros(len(CONTEXT_INDICES))
    runner=np.sort(selected,axis=0)[-2] if nbase>1 else np.zeros(len(CONTEXT_INDICES))
    seeds=np.flatnonzero(features[:nbase,192]>=.95)
    seeds=seeds[np.argsort(-features[seeds,192],kind='stable')[:2]]
    extra=[]
    for candidate,rank in new:
        pair=np.asarray(retriever.pair_features(record,candidate,[0.,0.,0.,0.]),dtype=np.float32)
        extra.append(np.concatenate([pair,best,pair[CONTEXT_INDICES]-best,pair[CONTEXT_INDICES]-runner]))
    extra=np.asarray(extra,dtype=np.float32);probability=model.predict_proba(extra)[:,1]
    for j,(candidate,rank) in enumerate(new):
        row=output[len(features)+j];row[:192]=extra[j];row[192]=probability[j];row[193]=len(seeds)
        if len(seeds):
            evidence=np.asarray([support_fn(candidate,originals[k][0]) for k in seeds])
            row[194:218]=evidence.max(axis=0);row[218]=features[seeds,192].max();row[219]=max(v[0]*v[6] for v in evidence)
        row[220]=1;row[226:228]=[1,rank]
        output_ids.append(candidate['entity_id'])
    return output,output_ids
