"""Fit-only supervised name-edit likelihoods with reference cross-fitting.

Raw Unicode and existing normalized names are separate channels. The original
normalizers/index and frozen344 features are never changed. No address or numeric
tokens enter new features, and unsupported edits have exactly zero contribution.
"""
import hashlib,json,time,unicodedata
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
from reanchor_pilot import Reanchor

ROOT=Path('experiments/v2/artifacts');DATA=ROOT/'decision99_minilm_data122750';OUT=ROOT/'decision99_name_edit'
OPS=('add','delete','substitute','repeat')
def words(text):
    # Combining marks belong to Unicode names (especially Indic scripts).
    # Python's regex word class drops them, so preserve L/M categories directly.
    text=unicodedata.normalize('NFC',text.casefold())
    return ''.join(c if unicodedata.category(c)[0] in ('L','M') else ' ' for c in text).split()
def edits(left,right,channel):
    a,b=words(left),words(right);events=set();ca,cb=Counter(a),Counter(b)
    for kind,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
        aa,bb=a[i:j],b[k:l]
        if kind=='equal':continue
        if kind in ('insert','delete'):
            op='add' if kind=='insert' else 'delete';tokens=bb if kind=='insert' else aa
            events.update((channel,op,'word:'+token) for token in tokens)
            if len(tokens)>1:events.add((channel,op,'block:'+' '.join(tokens)))
        else:
            events.add((channel,'substitute','block:'+' '.join(aa)+' → '+' '.join(bb)))
            events.update((channel,'substitute','from:'+token) for token in aa)
            events.update((channel,'substitute','to:'+token) for token in bb)
            events.update((channel,'substitute','pair:'+x+' → '+y) for x,y in zip(aa,bb))
    for token in ca.keys()|cb.keys():
        if max(ca[token],cb[token])>1 and ca[token]!=cb[token]:
            events.add((channel,'repeat',('more:' if cb[token]>ca[token] else 'less:')+token))
    return sorted(events)
def summarize(events,mapping):
    features=[]
    for channel in ('raw','normalized'):
        for operation in ('all',)+OPS:
            values=[mapping[e] for e in events if e in mapping and e[0]==channel and (operation=='all' or e[1]==operation)]
            if not values:features.extend([0.]*7);continue
            v=np.asarray(values);features.extend([v.sum(),v.mean(),v.min(),v.max(),v[v>0].sum(),v[v<0].sum(),len(v)])
    return features
def build_mapping(stat,denom,excluded=None):
    den=denom.sum(1)-(denom[:,excluded] if excluded is not None else 0);mapping={};details=[]
    for event,count in stat.items():
        counts=count.sum(1)-(count[:,excluded] if excluded is not None else 0);positive,negative,support=map(int,counts)
        if support<8:continue
        value=float(np.clip((np.log((positive+2)/(negative+2))-np.log((den[0]+4)/(den[1]+4)))*support/(support+20),-3,3))
        mapping[event]=value
        if excluded is None:details.append({'event':list(event),'match_references':positive,'nonmatch_references':negative,'distinct_references':support,'log_odds':value})
    return mapping,details
def main():
    started=time.time();OUT.mkdir(exist_ok=True)
    with np.load(DATA/'gated.npz') as z:d={k:z[k] for k in z.files}
    meta=json.loads((DATA/'entities.json').read_text());hashes=[int(hashlib.sha256(('name-edit-noise-v1:'+r['entity_id']).encode()).hexdigest()[:16],16) for r in meta]
    refsplit=np.array([h%10 for h in hashes]);crossfold=np.array([(h//10)%5 for h in hashes]);split=refsplit[d['group']]
    reader=Reanchor();all_events=[]
    for i,(g,pid) in enumerate(zip(d['group'],d['ids'])):
        a=meta[int(g)];b=reader.record(str(pid));all_events.append(edits(a['raw_name'],b['raw_name'],'raw')+edits(a['name'],b['name'],'normalized'))
        if i%10000==0:print(json.dumps({'name_pairs':i,'seconds':time.time()-started}),flush=True)
    by_reference=defaultdict(list)
    for i in np.flatnonzero(split>=3):by_reference[int(d['group'][i])].append(i)
    stat={};denom=np.zeros((2,5),int)
    for ref,indices in by_reference.items():
        fold=crossfold[ref];sets=[set(),set()]
        for i in indices:sets[0 if d['y'][i] else 1].update(all_events[i])
        for label,events in enumerate(sets):
            denom[label,fold]+=int(any(bool(d['y'][i])==(label==0) for i in indices))
            for event in events:
                if event not in stat:stat[event]=np.zeros((3,5),int)
                stat[event][label,fold]+=1
        for event in sets[0]|sets[1]:stat[event][2,fold]+=1
    final,details=build_mapping(stat,denom);foldmaps=[build_mapping(stat,denom,k)[0] for k in range(5)]
    extra=np.asarray([summarize(events,foldmaps[crossfold[d['group'][i]]] if split[i]>=3 else final) for i,events in enumerate(all_events)],dtype='float32')
    assert extra.shape==(len(d['y']),70) and np.isfinite(extra).all()
    np.savez_compressed(OUT/'data.npz',X=d['X'],extra=extra,y=d['y'],prior=d['prior'],group=d['group'],position=d['position'],split=split,reference_split=refsplit)
    (OUT/'edit_map.json').write_text(json.dumps({'minimum_distinct_reference_support':8,'fit_class_reference_counts':denom.sum(1).tolist(),'events':details},ensure_ascii=False))
    supported=sorted([r for r in details if r['distinct_references']>=20],key=lambda r:r['log_odds'])
    report={'status':'features_ready','references':len(meta),'uncertain_pairs':len(d['y']),'base_features':344,'appended_features':70,'learned_events':len(final),
        'crossfit_events':[len(m) for m in foldmaps],'fit_pairs':int((split>=3).sum()),'stopping_pairs':int((split==2).sum()),'heldout_pairs':int((split<2).sum()),
        'raw_or_normalized_name_only':True,'numeric_and_address_tokens_excluded':True,'minimum_distinct_reference_support':8,'training_encoding':'Five reference folds; a fitting reference never contributes labels to its own encoding. Stopping/heldout use map fitted to all fitting references only.',
        'unsupported_edits':'All likelihood/statistic contributions exactly zero.','positive_associations':supported[-15:][::-1],'negative_associations':supported[:15],
        'association_warning':'Observational associations in uncertain retrieved training pairs, not universal stopword/removal rules or evidence of causation.',
        'source_manifest_sha256':hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest(),'fresh_audit_evaluated':False,'fixed40k_scored':False,'seconds':time.time()-started}
    (OUT/'features_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False));print(json.dumps({k:v for k,v in report.items() if 'associations' not in k},indent=2))
if __name__=='__main__':main()
