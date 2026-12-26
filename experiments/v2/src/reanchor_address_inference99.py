"""Observable-only frozen address query and feature adapter, never alters old scores."""
import json
import numpy as np
import tantivy
from graph_cross_features import extend
from graph_cross_fast_inference import fast_support
from graph_cross_batch_inference import _ZeroProbability
STOP=set('road rd street st avenue ave lane ln drive dr boulevard blvd court ct place pl unit apt flat apartment suite ste floor fl flr building bldg no number house h colony industrial estate east west north south e w n s'.split())

def address_candidates(retriever,record):
    words=set(record['address'].split())
    numeric=sorted((w for w in words if any(c.isdigit() for c in w) and len(w)<=8),key=lambda w:(retriever.doc_freq('address',w),w))[:4]
    lexical=sorted((w for w in words if w.isalpha() and len(w)>=4 and w not in STOP),key=lambda w:(retriever.doc_freq('address',w),w))[:3]
    if not numeric or not lexical:return []
    variants=set(numeric)
    for word in numeric:
        if word.isascii() and word.isdigit():
            canonical=str(int(word));variants.update([canonical,canonical.zfill(len(canonical)+1),canonical.zfill(len(canonical)+2)])
    q,o=tantivy.Query,tantivy.Occur
    nq=q.boolean_query([(o.Should,q.term_query(retriever.schema,'address',w,index_option='freq')) for w in sorted(variants)])
    aq=q.boolean_query([(o.Should,q.fuzzy_term_query(retriever.schema,'address',w,distance=1,transposition_cost_one=True) if len(w)>=6 else q.term_query(retriever.schema,'address',w,index_option='freq')) for w in lexical])
    query=q.boolean_query([(o.Must,nq),(o.Must,aq),(o.Must,q.term_query(retriever.schema,'country',record['country'],index_option='basic'))])
    result=[]
    for rank,(_,doc) in enumerate(retriever.searcher.search(query,limit=20,count=True).hits):
        d=retriever.document(doc.segment_ord,doc.doc);p={k:d[k][0] for k in ['entity_id','name','address','country']};p['raw_name'],p['raw_address']=json.loads(d['raw'][0]);result.append((p,1/(rank+1)))
    return result

def extra_features229(retriever,record,originals,original192,stage_probability,existing_pool_ids):
    """No labels/folds; existing pool must include original+graph/cross+all rescue."""
    base=np.asarray(original192,np.float32).reshape(-1,192);prob=np.asarray(stage_probability,np.float32);existing=set(existing_pool_ids)
    if base.shape!=(len(originals),192) or prob.shape!=(len(originals),):raise ValueError('Original context alignment mismatch')
    if not {p['entity_id'] for p,_ in originals}<=existing:raise ValueError('Existing pool omits original candidates')
    extras=[(p,r) for p,r in address_candidates(retriever,record) if p['entity_id'] not in existing]
    context=np.zeros((len(originals),226),np.float32);context[:,:192]=base;context[:,192]=prob
    uf,uids=extend(retriever,_ZeroProbability(),record,originals,context,[p['entity_id'] for p,_ in originals],cross_results=extras,support_fn=fast_support)
    return uf[len(originals):],np.asarray(uids[len(originals):],dtype=str)

def score_extra_context(predictor,old229,old_teacher,old_ids,new229,new_teacher,new_ids,reference_country,full_candidate_count,core_probability):
    """Only new predictions returned. Old predictions are neither accepted nor changed."""
    x=np.concatenate([old229,new229]);teacher=np.concatenate([old_teacher,new_teacher]);ids=np.r_[old_ids,new_ids];group=np.zeros(len(x),np.int32);cp=np.asarray(core_probability,np.float32)
    p,prior=predictor.predict(x,teacher,ids,group,[reference_country],[full_candidate_count],np.zeros(len(cp),np.int32),cp)
    return p[len(old229):],prior[len(old229):]

def select_unclaimed(partner_ids,reference_group,probability,claimed_partner_ids,threshold=.55):
    """Select only new owners. Existing owners are immutable, including ties."""
    from ownership import winners
    ids=np.asarray(partner_ids);group=np.asarray(reference_group);p=np.asarray(probability)
    if ids.ndim!=1 or group.shape!=ids.shape or p.shape!=ids.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('Invalid address score alignment')
    claimed=set(claimed_partner_ids);use=np.flatnonzero((p>=threshold)&np.array([str(pid) not in claimed for pid in ids],dtype=bool))
    return use[winners(ids[use],group[use],p[use],threshold)]
