"""Missing-address specialist with comparison against peers of same missingness.

Fixed disjoint additional122750 references train the specialist. Existing global
and source summaries remain; added source summaries compare only candidates
whose address evidence is similarly absent, avoiding domination by full-address
peers. The single pilot uses a predeclared 50/50 probability blend at frozen .65.
"""
import gc,hashlib,json,time
from pathlib import Path
import numpy as np
import xgboost as xgb
from meta_features import make_features
from source_context_features import augment_source_context
from evaluate_goal_candidate import evaluate

ROOT=Path('experiments/v2/artifacts');OUT=ROOT/'decision99_missing_specialist'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def features(x,ids,g,n):
    missing=(x[:,41]>0)|(x[:,42]>0)
    full=augment_source_context(x,ids,np.bincount(g,minlength=n))
    # Each missingness pattern gets its own within-source competition statistics.
    peers=np.zeros((int(missing.sum()),28),np.float32)
    pattern=(x[missing,41]>0).astype(int)+2*(x[missing,42]>0).astype(int)
    sub=x[missing];sg=g[missing];si=ids[missing]
    for k in [1,2,3]:
        use=pattern==k
        if use.any():peers[use]=augment_source_context(sub[use],si[use],np.bincount(sg[use],minlength=n))[:,316:]
    return np.concatenate([full[missing],peers],axis=1),missing

def main():
    start=time.time();OUT.mkdir(exist_ok=False)
    provenance=json.loads((ROOT/'meta_disjoint122k/provenance.json').read_text())
    manifest=json.loads((ROOT/'teachers_gated272_additional300k/manifest.json').read_text())
    forbidden=set()
    for key in ['excluded_sample','audit']:
        p=Path(manifest['provenance'][key]['path']);assert sha(p)==manifest['provenance'][key]['sha256']
        forbidden.update(json.loads(s)['entity_id'] for s in p.open())
    parts=[];ys=[];gs=[];rows=[];seen=set()
    for i,(name,hashes) in enumerate(sorted(provenance['shards'].items())):
        path=ROOT/'features_gated272_additional300k'/name;teacher=ROOT/'teachers_gated272_additional300k'/name
        assert sha(path)==hashes['features'] and sha(teacher)==hashes['teachers']
        with np.load(path) as z:
            x,y,g,ids=[z[k] for k in ['X','y','group','ids']];meta=json.loads(str(z['meta']))
        refs=[r['entity_id'] for r in meta];assert not seen.intersection(refs) and not forbidden.intersection(refs);seen.update(refs)
        assert all(r['fold']==0 and r['additional_fit'] for r in meta)
        with np.load(teacher) as z:
            assert str(z['source_sha256'])==hashes['features'] and z['reference_ids'].tolist()==refs
            for key,v in [('y',y),('group',g),('ids',ids)]:np.testing.assert_array_equal(z[key],v)
            p=np.column_stack([x[:,192],z['teacher_prob']])
        lengths=np.bincount(g,minlength=len(meta));np.testing.assert_array_equal(g,np.repeat(np.arange(len(meta)),lengths))
        xx,mask=features(make_features(x,p,lengths),ids,g,len(meta))
        parts.append(xx);ys.append(y[mask]);gs.append(g[mask]+len(rows));rows.extend(meta)
        if i%100==0:print(json.dumps({'shards':i+1,'references':len(rows)}),flush=True)
    X=np.concatenate(parts);y=np.concatenate(ys);g=np.concatenate(gs)
    del parts,ys,gs,x,p;gc.collect()
    hold=np.array([int(hashlib.sha256(r['entity_id'].encode()).hexdigest()[:8],16)%10==0 for r in rows]);fit=~hold[g]
    weight=1/np.maximum(1,np.array([len(r['truth']) for r in rows]))[g];weight/=weight[fit].mean()
    model=xgb.XGBClassifier(n_estimators=1400,max_depth=5,learning_rate=.035,min_child_weight=15,reg_lambda=15,subsample=.9,colsample_bytree=.9,
        n_jobs=2,tree_method='hist',objective='binary:logistic',eval_metric='logloss',early_stopping_rounds=80,random_state=927)
    model.fit(X[fit],y[fit],sample_weight=weight[fit],eval_set=[(X[~fit],y[~fit])],sample_weight_eval_set=[weight[~fit]],verbose=100)
    model.save_model(OUT/'model.json')
    info={'references':len(rows),'missing_address_pairs':len(y),'positive_pairs':int(y.sum()),'features':X.shape[1],'trees':model.best_iteration+1}
    print(json.dumps(info),flush=True)
    del X,y,g;gc.collect()
    with np.load(ROOT/'meta_tuning_data/gated.npz') as z:
        tx,tids,tg,position=[z[k] for k in ['X','ids','group','position']]
    base=ROOT/'decision99_source_depth7';meta=json.loads((base/'tuning_entities.json').read_text())
    assert not seen.intersection(r['entity_id'] for r in meta) and len(meta)==40062
    tx,mask=features(tx,tids,tg,len(meta));pred=model.predict_proba(tx)[:,1]
    with np.load(base/'blend_predictions.npz') as z:full={k:z[k] for k in z.files}
    np.testing.assert_array_equal(full['ids'][position],tids);np.testing.assert_array_equal(full['group'][position],tg)
    probability=full['prob'].copy();probability[position[mask]]=.5*probability[position[mask]]+.5*pred
    np.savez_compressed(OUT/'blend_predictions.npz',**{**full,'prob':probability})
    np.savez_compressed(OUT/'specialist_probabilities.npz',prob=pred,position=position[mask])
    threshold=json.loads((base/'report.json').read_text())['best']['threshold']
    nmeta=json.loads((ROOT/'graph_cross_neural_reverse_f05_overlay.entities.json').read_text())
    with np.load(ROOT/'graph_cross_neural_reverse_f05_overlay.npz') as z:novel={k:z[k] for k in z.files}
    v0,before=evaluate(base,'blend_predictions.npz',threshold,meta,novel,nmeta)
    v1,after=evaluate(OUT,'blend_predictions.npz',threshold,meta,novel,nmeta)
    report={'status':'tuning_only','architecture':'missing-address specialist with source and missingness-conditioned competition','training':info,'training_provenance':'meta_disjoint122k/provenance.json',
        'best':{'threshold':threshold,'specialist_weight':.5},'baseline':before,'candidate':after,'macro_delta':float((v1-v0).mean()),
        'improved_references':int((v1>v0+1e-12).sum()),'worsened_references':int((v1<v0-1e-12).sum()),'fresh_audit_evaluated':False,'seconds':time.time()-start}
    (OUT/'report.json').write_text(json.dumps(report,indent=2));(OUT/'tuning_entities.json').write_text(json.dumps(meta));np.savez_compressed(OUT/'goal_per_reference.npz',baseline=v0,candidate=v1)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
