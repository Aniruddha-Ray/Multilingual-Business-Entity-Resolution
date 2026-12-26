"""Bounded-memory disjoint-stage training from rich base plus reverse sidecars."""
import argparse,gc,hashlib,json,time
from pathlib import Path
import numpy as np
import xgboost as xgb
from train import scores
from neural_thresholds import macro_curve


def joined(base,sidecar,excluded):
    with np.load(base) as b,np.load(sidecar) as s:
        rows=s['rows'];metadata=json.loads(str(b['meta']));references=s['reference_ids'].tolist()
        assert len(rows)==len(s['extra']) and s['extra'].shape[1]==80
        assert np.array_equal(b['ids'][rows],s['ids'])
        assert references==[r['entity_id'] for r in metadata if r['entity_id'] not in excluded]
        assert not set(references)&excluded
        assert np.array_equal(rows,np.flatnonzero(np.array([r['entity_id'] not in excluded for r in metadata])[b['group']]))
        return np.concatenate([b['X'][rows],s['extra']],axis=1),b['y'][rows],b['group'][rows],b['ids'][rows],metadata,references


def main(a):
    started=time.time();out=Path(a.out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use fresh model output directory')
    out.mkdir(parents=True,exist_ok=True)
    original=[json.loads(l) for l in Path(a.stage1_sample).read_text().splitlines()]
    excluded={r['entity_id'] for r in original if r['fold']<6}
    original_tune={r['entity_id'] for r in original if 6<=r['fold']<8}
    audit={r['entity_id'] for r in map(json.loads,Path(a.audit).open())}
    sample=[json.loads(l) for l in Path(a.sample).read_text().splitlines()]
    expected={r['entity_id'] for r in sample}-excluded
    assert len({r['entity_id'] for r in sample})==len(sample)
    assert not audit&expected and not excluded&expected
    paths=sorted(Path(a.sidecars).glob('[0-9]'*7+'.npz'));assert paths
    rng=np.random.default_rng(417);seen=set();fit_x=[];fit_y=[];fit_w=[];tune_x=[];tune_y=[];tune_w=[];fit_entities=0;fit_pairs=0
    for j,path in enumerate(paths):
        x,y,g,ids,meta,refs=joined(Path(a.features)/path.name,path,excluded)
        assert not seen&set(refs) and not audit&set(refs);seen.update(refs)
        tune_ref=np.array([6<=r['fold']<8 for r in meta]);valid_ref=np.array([r['entity_id'] in refs for r in meta]);fit_entities+=int((valid_ref&~tune_ref).sum())
        tuning=tune_ref[g];fitting=~tuning;fit_pairs+=int(fitting.sum())
        easy=(y==0)&(x[:,192]<.001);kept=(~easy)|(rng.random(len(y))<a.easy_rate);weight=np.where(easy,1/a.easy_rate,1).astype(np.float32)
        use=fitting&kept;fit_x.append(x[use]);fit_y.append(y[use]);fit_w.append(weight[use])
        use=tuning&kept;tune_x.append(x[use]);tune_y.append(y[use]);tune_w.append(weight[use])
        if j%50==0:print(json.dumps({'loaded_shards':j+1,'expected_shards':len(paths),'entities':len(seen)}),flush=True)
    assert seen==expected,('Incomplete or wrong cohort',len(seen),len(expected))
    del x,y,g,ids,meta;gc.collect()
    xf=np.concatenate(fit_x);yf=np.concatenate(fit_y);wf=np.concatenate(fit_w);del fit_x,fit_y,fit_w;gc.collect()
    xt=np.concatenate(tune_x);yt=np.concatenate(tune_y);wt=np.concatenate(tune_w);del tune_x,tune_y,tune_w;gc.collect()
    print(json.dumps({'fitting_entities':fit_entities,'fitting_pairs_original':fit_pairs,'fitting_pairs_retained':len(yf),'early_stopping_pairs':len(yt),'features':xf.shape[1],'device':a.device}),flush=True)
    model=xgb.XGBClassifier(n_estimators=a.trees,max_depth=a.depth,learning_rate=.06,min_child_weight=10,subsample=.85,colsample_bytree=.9,objective='binary:logistic',eval_metric='logloss',tree_method='hist',device=a.device,n_jobs=a.threads,random_state=417,early_stopping_rounds=80)
    model.fit(xf,yf,sample_weight=wf,eval_set=[(xt,yt)],sample_weight_eval_set=[wt],verbose=100)
    model.save_model(out/'validation_model.json');del xf,yf,wf,xt,yt,wt;gc.collect()
    ps=[];ys=[];gs=[];id_parts=[];entities=[]
    for path in paths:
        x,y,g,ids,meta,refs=joined(Path(a.features)/path.name,path,excluded)
        tune=np.array([6<=r['fold']<8 and r['entity_id'] in refs for r in meta]);remap=np.full(len(meta),-1,dtype=np.int32);remap[tune]=np.arange(tune.sum())+len(entities);use=tune[g]
        if use.any():ps.append(model.predict_proba(x[use])[:,1]);ys.append(y[use]);gs.append(remap[g[use]]);id_parts.append(ids[use])
        entities.extend(r for r,k in zip(meta,tune) if k)
    p=np.concatenate(ps);y=np.concatenate(ys);g=np.concatenate(gs);ids=np.concatenate(id_parts)
    thresholds=np.arange(.1,.996,.005);curve=macro_curve(y,p,g,np.array([len(r['truth']) for r in entities]),thresholds);threshold=float(thresholds[np.argmax(curve)])
    old=np.array([r['entity_id'] in original_tune for r in entities]);report={'status':'tuning_only','threshold':threshold,'trees':model.best_iteration+1,'feature_count':272,'stage1_excluded_references':len(excluded),'cohort_entities':len(seen),'fitting_entities':fit_entities,'fitting_pairs_original':fit_pairs,'fresh_audit_overlap':0,'easy_negative_sampling_rate':a.easy_rate,'importance_weighting':True,'tuning':scores(y,p,g,entities,threshold),'original_tuning':scores(y,p,g,entities,threshold,old),'seconds':time.time()-started,'parameters':model.get_params(),'threshold_curve':[{'threshold':float(t),'macro_f05':v} for t,v in zip(thresholds,curve)]}
    np.savez_compressed(out/'tuning_predictions.npz',prob=p,y=y,group=g,ids=ids);(out/'tuning_entities.json').write_text(json.dumps(entities));(out/'report.json').write_text(json.dumps(report,indent=2))
    provenance={name+'_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest() for name,path in [('sample',a.sample),('stage1_sample',a.stage1_sample),('audit',a.audit),('script',__file__)]};provenance['sidecar_manifest']=json.loads((Path(a.sidecars)/'manifest.json').read_text());(out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['parameters','threshold_curve']},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['features','sidecars','sample','stage1-sample','audit','out']:p.add_argument('--'+key,required=True)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--trees',type=int,default=1200);p.add_argument('--depth',type=int,default=6);p.add_argument('--device',default='cpu');p.add_argument('--easy-rate',type=float,default=.1);a=p.parse_args();assert 0<a.easy_rate<=1;main(a)
