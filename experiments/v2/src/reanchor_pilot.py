"""Paired CPU pilot for stronger out-of-sample teacher seeded re-anchoring.

No labels enter feature construction. Candidate self-support is excluded. Only
verified extra-reference shards fit models; original tuning is evaluation only.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse, hashlib, json, time
from pathlib import Path
from functools import lru_cache
import numpy as np
import tantivy
import xgboost as xgb
from rich_matcher import RichRetriever
from anchor_features import support
from meta_features import make_features
from neural_thresholds import macro_curve
from train import scores
ROOT=Path('experiments/v2/artifacts')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Reanchor:
    def __init__(self, index=None): self.r=RichRetriever(str(index or ROOT/'train_rich_alias501'))
    @lru_cache(maxsize=30000)
    def record(self, eid):
        q=tantivy.Query.term_query(self.r.schema,'entity_id',str(eid),index_option='basic')
        hits=self.r.searcher.search(q,limit=2,count=False).hits
        assert len(hits)==1, (eid,len(hits))
        d=self.r.searcher.doc(hits[0][1]).to_dict()
        out={k:d[k][0] for k in ['entity_id','name','address','country']}
        out['raw_name'],out['raw_address']=json.loads(d['raw'][0]);return out
    def features(self,ids,p,lengths):
        result=np.zeros((len(ids),56),np.float32);offset=0
        # Ensemble probabilities used for seed selection are out of sample.
        confidence=np.mean(p[:,1:],axis=1)
        for n in lengths:
            stop=offset+n;prob=confidence[offset:stop];local_ids=ids[offset:stop]
            seeds=np.flatnonzero(prob>=.9)
            seeds=seeds[np.lexsort((local_ids[seeds],-prob[seeds]))[:4]]
            if len(seeds):
                records=[self.record(eid) for eid in local_ids]
                for i in range(n):
                    for mode in [0,1]:
                        other=[j for j in seeds if j!=i and (mode==0 or local_ids[j][:2]!=local_ids[i][:2])]
                        base=mode*28
                        if not other: continue
                        evidence=np.asarray([support(records[i],records[j]) for j in other])
                        result[offset+i,base]=len(other)
                        result[offset+i,base+1:base+25]=evidence.max(0)
                        result[offset+i,base+25]=max(prob[j] for j in other)
                        result[offset+i,base+26]=max(evidence[:,0]*evidence[:,6])
                        result[offset+i,base+27]=max(np.minimum(evidence[:,0],evidence[:,6]))
            offset=stop
        assert offset==len(ids)
        return result

def main(a):
    start=time.time();out=ROOT/a.out;out.mkdir(exist_ok=True)
    prov=json.loads((ROOT/'meta_disjoint122k/provenance.json').read_text())
    assert prov['old_cohort_and_audit_overlap']==0
    subset=list(prov['shards'])[:a.shards]
    feature=Reanchor();parts=[];ys=[];gs=[];meta=[];consumed={}
    cache=out/'fit.npz'
    if cache.exists():
        with np.load(cache) as z: X,y,group=[z[k] for k in ['X','y','group']]
        meta=json.loads((out/'fit_entities.json').read_text())
    else:
        for number,name in enumerate(subset):
            src=ROOT/'features_gated272_additional300k'/name;teacher=ROOT/'teachers_gated272_additional300k'/name
            assert sha(src)==prov['shards'][name]['features'] and sha(teacher)==prov['shards'][name]['teachers']
            with np.load(src) as z:
                x,y,g,ids=[z[k] for k in ['X','y','group','ids']];rows=json.loads(str(z['meta']))
            lengths=np.bincount(g,minlength=len(rows));assert np.array_equal(g,np.repeat(np.arange(len(rows)),lengths))
            with np.load(teacher) as z:
                for key,val in [('y',y),('group',g),('ids',ids)]:np.testing.assert_array_equal(z[key],val)
                assert str(z['source_sha256'])==sha(src)
                assert z['reference_ids'].tolist()==[r['entity_id'] for r in rows]
                p=np.column_stack([x[:,192],z['teacher_prob']])
            parts.append(np.concatenate([make_features(x,p,lengths),feature.features(ids,p,lengths)],1))
            ys.append(y);gs.append(g+len(meta));meta.extend(rows);consumed[name]=prov['shards'][name]
            if number%10==0:print(json.dumps({'stage':'features_fit','shards':number+1,'seconds':time.time()-start}),flush=True)
        X,y,group=np.concatenate(parts),np.concatenate(ys),np.concatenate(gs)
        np.savez_compressed(cache,X=X,y=y,group=group)
        (out/'fit_entities.json').write_text(json.dumps(meta))
        (out/'provenance.json').write_text(json.dumps({'parent':str(ROOT/'meta_disjoint122k/provenance.json'),'parent_sha256':sha(ROOT/'meta_disjoint122k/provenance.json'),'shards':consumed,'feature_count':X.shape[1],'references':len(meta),'label_free_seeds':True,'self_support_excluded':True,'fresh_audit_evaluated':False},indent=2))
    del parts,ys,gs
    with np.load(ROOT/'meta_tuning_data/gated.npz') as z:
        tx,position,ty,tg,tids,tp=[z[k] for k in ['X','position','y','group','ids','teacher_prob']]
    tmeta=json.loads((ROOT/'meta_tuning_data/tuning_entities.json').read_text())
    assert not set(r['entity_id'] for r in meta)&set(r['entity_id'] for r in tmeta)
    with np.load(ROOT/'meta_tuning_data/full.npz') as z:full={k:z[k] for k in z.files}
    for key,val in [('y',ty),('group',tg),('ids',tids)]:np.testing.assert_array_equal(full[key][position],val)
    cache=Path(a.reuse_tune) if a.reuse_tune else out/'tune_extra.npy'
    if cache.exists():extra=np.load(cache)
    else:
        lengths=np.bincount(tg,minlength=len(tmeta));chunks=[];offset=0
        for gstart in range(0,len(lengths),1000):
            lens=lengths[gstart:gstart+1000];stop=offset+lens.sum()
            chunks.append(feature.features(tids[offset:stop],tp[offset:stop],lens));offset=stop
            if gstart%5000==0: print(json.dumps({'stage':'features_tune','references':gstart+len(lens),'seconds':time.time()-start}),flush=True)
        extra=np.concatenate(chunks);np.save(cache,extra)
    tx=np.concatenate([tx,extra],1)
    with np.load(ROOT/'meta_expert_combined122k/blend_predictions.npz') as z:
        for key in ['y','group','ids']:np.testing.assert_array_equal(full[key],z[key])
        champion=z['prob']
    hold=np.asarray([int(hashlib.sha256(r['entity_id'].encode()).hexdigest()[:8],16)%10==0 for r in meta]);fit=~hold[group]
    weight=(1/np.maximum(1,np.array([len(r['truth']) for r in meta])))[group].astype('float32');weight/=weight[fit].mean()
    thresholds=np.arange(.4,.901,.005);truth=[len(r['truth']) for r in tmeta];results=[]
    for size,name in ([(372,'reanchor')] if a.skip_baseline else [(316,'baseline'),(372,'reanchor')]):
        directory=out/name;directory.mkdir(exist_ok=True)
        model=xgb.XGBClassifier(n_estimators=a.trees,max_depth=5,learning_rate=.05,min_child_weight=20,reg_lambda=10,subsample=.85,colsample_bytree=.9,tree_method='hist',device=a.device,n_jobs=2,random_state=521,early_stopping_rounds=60,objective='binary:logistic',eval_metric='logloss')
        model.fit(X[fit,:size],y[fit],sample_weight=weight[fit],eval_set=[(X[~fit,:size],y[~fit])],sample_weight_eval_set=[weight[~fit]],verbose=100)
        model.save_model(directory/'validation_model.json')
        candidate=full['prob'].copy();candidate[position]=model.predict_proba(tx[:,:size])[:,1]
        np.savez_compressed(directory/'tuning_predictions.npz',**{**full,'prob':candidate})
        rows=[];best=None
        for blend in [0.,.125,.25,.5,1.]:
            prob=(1-blend)*champion+blend*candidate;curve=macro_curve(full['y'],prob,full['group'],truth,thresholds)
            threshold=float(thresholds[int(curve.argmax())]);row={'weight':blend,'threshold':threshold,'tuning':scores(full['y'],prob,full['group'],tmeta,threshold)};rows.append(row)
            if best is None or row['tuning']['macro_f05']>best['tuning']['macro_f05']:best=row;bestp=prob.copy()
        report={'name':name,'best':best,'curve':rows,'trees':model.best_iteration+1,'feature_count':size,'references':len(meta),'tuning_references':len(tmeta),'fresh_audit_evaluated':False,'seconds':time.time()-start}
        (directory/'report.json').write_text(json.dumps(report,indent=2));(directory/'tuning_entities.json').write_text(json.dumps(tmeta))
        np.savez_compressed(directory/'blend_predictions.npz',**{**full,'prob':bestp})
        results.append(report);print(json.dumps(report),flush=True)
    (out/'completion.json').write_text(json.dumps({'status':'COMPLETE','results':results},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='reanchor_pilot20k');p.add_argument('--shards',type=int,default=80);p.add_argument('--trees',type=int,default=700);p.add_argument('--device',default='cpu');p.add_argument('--reuse-tune');p.add_argument('--skip-baseline',action='store_true');main(p.parse_args())
