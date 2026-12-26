"""One depth7 residual novel-branch verifier on disjoint extra references.

Core accepted ownership is frozen. Stopping selects the branch threshold on
complete-reference macroF0.5; heldout is evaluated only after selection.
"""
import argparse,hashlib,json,subprocess,time
from collections import Counter
from pathlib import Path
import numpy as np
import xgboost as xgb
from ensemble_predict import aligned_decision_score

ROOT=Path('experiments/v2/artifacts');DATA=ROOT/'decision99_novel50k';OUT=ROOT/'decision99_novel_verifier'
def logit(p):
    p=np.clip(p,1e-6,1-1e-6);return np.log(p/(1-p))
def build_features(X,teacher,ids,group,meta,core,countries):
    n=len(meta);prior=np.where(X[:,228]>0,aligned_decision_score(teacher[:,0],.8,.65),aligned_decision_score(teacher[:,1],.665,.65)).astype('float32')
    cc=np.bincount(core['group'],minlength=n);cs=np.bincount(core['group'],weights=core['prob'],minlength=n);cm=np.zeros(n);np.maximum.at(cm,core['group'],core['prob']);accepted=np.bincount(core['group'],weights=core['prob']>=.65,minlength=n)
    perref=np.c_[cc,cs,cs/np.maximum(1,cc),cm,accepted,np.array([r['full_candidate_count'] for r in meta])].astype('float32')
    source=np.c_[np.char.startswith(ids,'S2-'),np.char.startswith(ids,'S3-')].astype('float32');source=np.c_[source,1-source.sum(1)]
    country=np.array([[float(r['country']==c) for c in countries]+[float(r['country'] not in countries)] for r in meta],np.float32)
    context=np.zeros((len(X),18),np.float32);lengths=np.bincount(group,minlength=n);offset=0
    probabilities=np.c_[prior,teacher[:,2]]
    for size in lengths:
        stop=offset+size
        if size:
            p=probabilities[offset:stop];order=np.sort(p,axis=0);top=order[-1];runner=order[-2] if size>1 else np.zeros(2)
            context[offset:stop]=np.c_[np.full(size,size),np.tile(np.r_[top,runner,p.sum(0),p.mean(0)],(size,1)),p-top,p-runner,np.column_stack([np.searchsorted(order[:,j],p[:,j],side='right')/size for j in range(2)]),np.full((size,1),float(size==1)),np.tile((p>=.65).sum(0),(size,1))]
        offset=stop
    return np.c_[X,teacher,source,country[group],perref[group],context].astype('float32'),prior

def main(a):
    start=time.time();OUT.mkdir(exist_ok=True);manifest=json.loads((DATA/'manifest.json').read_text());assert manifest['status']=='COMPLETE'
    xs=[];ts=[];ys=[];gs=[];ids=[];meta=[];cg=[];cy=[];ci=[];cp=[]
    for name in manifest['shards']:
        with np.load(DATA/name) as z:
            records=json.loads(str(z['meta']));xs.append(z['X']);ts.append(z['teacher']);ys.append(z['y']);gs.append(z['group']+len(meta));ids.append(z['ids'])
            cg.append(z['core_group']+len(meta));cy.append(z['core_y']);ci.append(z['core_ids']);cp.append(z['core_prob']);meta.extend(records)
    raw=np.concatenate(xs);teacher=np.concatenate(ts);y=np.concatenate(ys);group=np.concatenate(gs);ids=np.concatenate(ids)
    core={'group':np.concatenate(cg),'y':np.concatenate(cy),'ids':np.concatenate(ci),'prob':np.concatenate(cp)};del xs,ts,ys,gs,cg,cy,ci,cp
    assert len(meta)==manifest['references'];assert len({r['entity_id'] for r in meta})==len(meta)
    split=np.array([int(hashlib.sha256(('novel-verifier-v1:'+r['entity_id']).encode()).hexdigest()[:8],16)%10 for r in meta]);fit=split>=2;stopping=split==1;held=split==0
    counts=Counter(meta[i]['country'] for i in np.flatnonzero(fit));countries=[k for k,v in counts.most_common(32) if v>=50]
    X,prior=build_features(raw,teacher,ids,group,meta,core,countries);del raw
    truth=np.array([len(r['truth']) for r in meta]);w=(1/np.maximum(1,truth[group])).astype('float32');w/=w[fit[group]].mean()
    if a.device=='cuda':
        used=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']).decode().strip());assert used<4500,used
    params={'objective':'binary:logistic','eval_metric':'logloss','max_depth':7,'eta':.035,'min_child_weight':10,'lambda':15,'subsample':.9,'colsample_bytree':.9,'tree_method':'hist','max_bin':128,'device':a.device,'nthread':2,'seed':993}
    train=xgb.DMatrix(X[fit[group]],label=y[fit[group]],weight=w[fit[group]],base_margin=logit(prior[fit[group]]),nthread=2)
    stop=xgb.DMatrix(X[stopping[group]],label=y[stopping[group]],weight=w[stopping[group]],base_margin=logit(prior[stopping[group]]),nthread=2)
    history={};model=xgb.train(params,train,num_boost_round=900,evals=[(stop,'stopping')],early_stopping_rounds=70,evals_result=history,verbose_eval=100);model=model[:model.best_iteration+1];model.save_model(OUT/'model.json')
    prediction=model.predict(xgb.DMatrix(X,base_margin=logit(prior),nthread=2));assert np.isfinite(prediction).all()
    # Freeze every core accepted partner, including its existing owner.
    claimed={}
    for i in np.flatnonzero(core['prob']>=.65):
        key=str(core['ids'][i]);old=claimed.get(key)
        if old is None or core['prob'][i]>core['prob'][old]:claimed[key]=i
    selected=np.array(list(claimed.values()),int);basecount=np.bincount(core['group'][selected],minlength=len(meta));basetp=np.bincount(core['group'][selected],weights=core['y'][selected],minlength=len(meta))
    available=np.array([str(pid) not in claimed for pid in ids]);core_refids=[r['entity_id'] for r in meta]
    def evaluate(mask,p,threshold,return_values=False):
        use=np.flatnonzero(mask[group]&available&(p>=threshold));owners={}
        for j in use:
            pid=str(ids[j]);old=owners.get(pid)
            if old is None or p[j]>p[old]:owners[pid]=j
        chosen=np.array(list(owners.values()),int);count=basecount.copy();tp=basetp.copy();np.add.at(count,group[chosen],1);np.add.at(tp,group[chosen],y[chosen]);den=.25*truth+count
        values=np.divide(1.25*tp,den,out=np.zeros(len(meta)),where=den>0);values[(truth==0)&(count==0)]=1
        r={'macro_f05':float(values[mask].mean()),'references':int(mask.sum()),'novel_pairs':int(mask[group].sum()),'novel_truth_pairs':int(y[mask[group]].sum()),'selected_novel_pairs':len(chosen),'correct_novel_pairs':int(y[chosen].sum()),'wrong_novel_pairs':int((1-y[chosen]).sum())}
        return (r,values[mask]) if return_values else r
    thresholds=[.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.925,.95,.975,.99]
    choices=[{'threshold':t,**evaluate(stopping,prediction,t)} for t in thresholds];best=max(choices,key=lambda r:(r['macro_f05'],r['threshold']))
    baseline,bv=evaluate(held,prior,.65,True);candidate,cv=evaluate(held,prediction,best['threshold'],True);delta=cv-bv
    ix=held[group];yy=y[ix].astype(np.float64);ww=w[ix]
    def loss(p):
        pp=np.clip(p[ix].astype(np.float64),1e-7,1-1e-7);return float(np.average(-yy*np.log(pp)-(1-yy)*np.log1p(-pp),weights=ww))
    report={'status':'extra_heldout_complete','references':len(meta),'novel_pairs':len(X),'feature_count':X.shape[1],'fit_references':int(fit.sum()),'stopping_references':int(stopping.sum()),'heldout_references':int(held.sum()),'trees':model.num_boosted_rounds(),'countries':countries,
        'stopping_old_policy':evaluate(stopping,prior,.65),'stopping_choices':choices,'threshold':best['threshold'],'heldout_old_policy':baseline,'heldout_candidate':candidate,'heldout_macro_delta':float(delta.mean()),'improved_references':int((delta>1e-12).sum()),'worsened_references':int((delta< -1e-12).sum()),
        'heldout_old_logloss':loss(prior),'heldout_new_logloss':loss(prediction),'promotion_gate':bool(delta.mean()>0),'core_accepted_ownership_unchanged':True,'fresh_audit_evaluated':False,'fixed40k_scored':False,'seconds':time.time()-start}
    (OUT/'report.json').write_text(json.dumps(report,indent=2));(OUT/'history.json').write_text(json.dumps(history));(OUT/'entities.json').write_text(json.dumps(meta))
    np.savez_compressed(OUT/'predictions.npz',prob=prediction,prior=prior,ids=ids,group=group,y=y,reference_split=split,heldout_baseline=bv,heldout_candidate=cv)
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');main(p.parse_args())
