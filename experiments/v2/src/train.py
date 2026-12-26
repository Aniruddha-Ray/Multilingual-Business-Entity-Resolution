"""Entity-disjoint fitting, threshold tuning, and untouched holdout evaluation."""
import argparse,json,time
from pathlib import Path
import numpy as np
import xgboost as xgb

def load(directory):
    xs=[];ys=[];groups=[];ids=[];meta=[]
    for f in sorted(Path(directory).glob('*.npz')):
        with np.load(f) as z:
            xs.append(z['X']);ys.append(z['y']);groups.append(z['group']+len(meta));ids.extend(z['ids']);meta.extend(json.loads(str(z['meta'])))
    if not xs:raise ValueError('No feature shards')
    return np.concatenate(xs),np.concatenate(ys),np.concatenate(groups),np.array(ids),meta

def scores(y,p,g,meta,threshold,mask=None):
    n=len(meta);truth=np.array([len(r['truth']) for r in meta]);selected=p>=threshold
    tp=np.bincount(g,weights=y*selected,minlength=n);pred=np.bincount(g,weights=selected,minlength=n)
    score=np.divide(1.25*tp,0.25*truth+pred,out=np.zeros(n),where=(truth+pred)>0)
    score[(truth==0)&(pred==0)]=1
    if mask is None:mask=np.ones(n,dtype=bool)
    recall=np.bincount(g,weights=y,minlength=n)
    singleton=mask&(truth==0);matched=mask&(truth>0)
    return {'macro_f05':float(score[mask].mean()),'entities':int(mask.sum()),
            'pair_precision':float(tp[mask].sum()/max(1,pred[mask].sum())),
            'pair_recall':float(tp[mask].sum()/max(1,truth[mask].sum())),
            'candidate_recall':float(recall[mask].sum()/max(1,truth[mask].sum())),
            'singleton_accuracy':float(score[singleton].mean()) if singleton.any() else None,
            'matched_entity_macro_f05':float(score[matched].mean()) if matched.any() else None}

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    start=time.time();X,y,g,ids,meta=load(a.features)
    fold=np.array([r['fold'] for r in meta]);pf=fold[g]
    hold_entities=(fold>=8)&np.array([not r.get('pilot',False) for r in meta])
    fit=pf<6;tune=(pf>=6)&(pf<8);hold=pf>=8
    print(json.dumps({'pairs':len(y),'features':X.shape[1],'positives':int(y.sum()),'entities':len(meta)}),flush=True)
    model=xgb.XGBClassifier(n_estimators=800,max_depth=6,learning_rate=.06,min_child_weight=10,subsample=.85,colsample_bytree=.9,
        objective='binary:logistic',eval_metric='logloss',tree_method='hist',n_jobs=a.threads,random_state=417,early_stopping_rounds=50)
    model.fit(X[fit],y[fit],eval_set=[(X[tune],y[tune])],verbose=50)
    p=model.predict_proba(X)[:,1]
    thresholds=np.arange(.05,.996,.005)
    ts=[scores(y,p,g,meta,float(t),(fold>=6)&(fold<8))['macro_f05'] for t in thresholds]
    best=int(np.argmax(ts));threshold=float(thresholds[best])
    report={'threshold':threshold,'trees':model.best_iteration+1,'feature_count':X.shape[1],
      'tuning':scores(y,p,g,meta,threshold,(fold>=6)&(fold<8)),
      'holdout':scores(y,p,g,meta,threshold,hold_entities),
      'holdout_by_country':{c:scores(y,p,g,meta,threshold,hold_entities&np.array([r['country']==c for r in meta])) for c in sorted({r['country'] for r in meta})},
      'threshold_curve':[{'threshold':float(t),'macro_f05':v} for t,v in zip(thresholds,ts)]}
    model.save_model(out/'validation_model.json')
    np.savez_compressed(out/'validation_predictions.npz',prob=p,group=g,y=y,ids=ids)
    (out/'validation_entities.json').write_text(json.dumps(meta,ensure_ascii=False))
    print(json.dumps({k:v for k,v in report.items() if k!='threshold_curve'},indent=2),flush=True)
    # Refit on all sampled labels only after locking evaluation and threshold.
    final=xgb.XGBClassifier(**{**model.get_params(),'early_stopping_rounds':None,'n_estimators':model.best_iteration+1})
    final.fit(X,y,verbose=False);final.save_model(out/'model.json')
    report['seconds']=time.time()-start
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print('Final model saved',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--features',required=True);p.add_argument('--out',required=True);p.add_argument('--threads',type=int,default=6);main(p.parse_args())
