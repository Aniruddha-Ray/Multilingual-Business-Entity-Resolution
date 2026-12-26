"""Global same-name partner graph with label-free confident ownership context.

Candidate -> same-name addressed partner -> confident predicted reference owner
is distinct from within-query anchor similarities. No truth enters this graph.
The extra20k-only hash split fits/early-stops paired CPU residual classifiers;
fixed40k tuning only evaluates them. Outside selected rows remains unchanged.
"""
import json,hashlib,time
from pathlib import Path
from functools import lru_cache
from collections import Counter
import numpy as np
import tantivy
import xgboost as xgb
from reanchor_pilot import Reanchor
from rich_matcher import sims
from source_context_features import augment_source_context
from neural_thresholds import macro_curve
from train import scores
ROOT=Path('experiments/v2/artifacts');OUT=ROOT/'reanchor_graph99_pilot'

class CollectiveNameGraph:
    def __init__(self,owners):self.reader=Reanchor();self.r=self.reader.r;self.owners=owners
    @lru_cache(maxsize=50000)
    def cluster(self,name,country):
        words=sorted(set(name.split()))
        if not words:return (),0
        Q,O=tantivy.Query,tantivy.Occur
        q=Q.boolean_query([(O.Must,Q.term_query(self.r.schema,'country',country,index_option='basic'))]+[(O.Must,Q.term_query(self.r.schema,'name',w,index_option='basic')) for w in words])
        hits=self.r.searcher.search(q,limit=128,count=True);nodes=[]
        for _,addr in hits.hits:
            d=self.r.searcher.doc(addr).to_dict()
            if d['name'][0]==name:nodes.append((d['entity_id'][0],d['address'][0]))
        return tuple(nodes),hits.count
    def features(self,reference,partner_id):
        candidate=self.reader.record(partner_id);nodes,total=self.cluster(candidate['name'],candidate['country'])
        others=[(pid,address) for pid,address in nodes if pid!=partner_id]
        addressed=[(pid,address) for pid,address in others if address]
        result=np.zeros(32,np.float32);result[:6]=[len(nodes),len(addressed),sum(pid[:2]!=partner_id[:2] for pid,_ in addressed),np.log1p(total),float(total<=128),len(set(address for _,address in addressed))]
        if addressed:
            evidence=np.asarray([sims(reference['address'],address) for _,address in addressed]);result[6:12]=evidence.max(0);result[12:18]=evidence.mean(0)
            # Dispersion within the addressed name cluster is independent of truth.
            anchor=max((address for _,address in addressed),key=len)
            result[18:24]=np.asarray([sims(anchor,address) for _,address in addressed]).mean(0)
        owners=[self.owners[pid] for pid,_ in others if pid in self.owners]
        own=[r for r in owners if r[0]==reference['entity_id']];rival=[r for r in owners if r[0]!=reference['entity_id']]
        result[24:]=[len(owners),len(own),len(rival),max((r[1] for r in own),default=0),max((r[1] for r in rival),default=0),len(set(r[0] for r in owners)),max((sims(reference['address'],r[2])[0] for r in rival),default=0),max((sims(reference['address'],r[2])[2] for r in rival),default=0)]
        return result

def load():
    result={}
    for split,path in [('fit','reanchor_text99_data/fit.npz'),('tune','meta_tuning_data/gated.npz')]:
        with np.load(ROOT/path) as z:d={k:z[k] for k in ['X','ids','y','group']};d['position']=z['position']
        meta=json.loads((ROOT/('reanchor_text99_data/fit_entities.json' if split=='fit' else 'meta_tuning_data/tuning_entities.json')).read_text());d['meta']=meta
        d['lengths']=np.bincount(d['group'],minlength=len(meta))
        if d['X'].shape[1]==316:d['X']=augment_source_context(d['X'],d['ids'],d['lengths'])
        assert d['X'].shape[1]==344
        d['target']=(d['X'][:,42]>0)&(d['X'][:,41]==0)
        result[split]=d
    assert not set(r['entity_id'] for r in result['fit']['meta'])&set(r['entity_id'] for r in result['tune']['meta'])
    return result

def main():
    start=time.time();OUT.mkdir(exist_ok=True);data=load();owners={}
    # Both cohorts may contribute observable teacher edges; their labels are
    # deliberately not read here. Teacher training excluded these references.
    for d in data.values():
        strength=d['X'][:,273:276].min(1)
        for i in np.flatnonzero(strength>=.98):
            pid=str(d['ids'][i]);r=d['meta'][d['group'][i]];entry=(r['entity_id'],float(strength[i]),r['address'])
            if pid not in owners or entry[1]>owners[pid][1]:owners[pid]=entry
    graph=CollectiveNameGraph(owners);diagnosis={}
    for split,d in data.items():
        cache=OUT/f'{split}_extra.npy';indices=np.flatnonzero(d['target'])
        if cache.exists():extra=np.load(cache);assert extra.shape==(len(indices),32)
        else:
            extra=[]
            for j,i in enumerate(indices):
                extra.append(graph.features(d['meta'][d['group'][i]],str(d['ids'][i])))
                if j%5000==0:print(json.dumps({'stage':'features','split':split,'pairs':j,'seconds':time.time()-start}),flush=True)
            extra=np.asarray(extra);np.save(cache,extra)
        d['extra']=extra
        diagnosis[split]={'target_pairs':len(indices),'with_addressed_siblings':int((extra[:,1]>0).sum()),'with_other_predicted_owners':int((extra[:,24]>0).sum()),'with_same_reference_owner':int((extra[:,25]>0).sum()),'with_rival_owners':int((extra[:,26]>0).sum()),'complete_name_conjunction':int((extra[:,4]>0).sum())}
    d=data['fit'];mask=d['target'];x=np.concatenate([d['X'][mask],d['extra']],1);y=d['y'][mask];g=d['group'][mask];hold=np.asarray([int(hashlib.sha256(r['entity_id'].encode()).hexdigest()[:8],16)%10==0 for r in d['meta']]);fit=~hold[g]
    weight=(1/np.maximum(1,np.asarray([len(r['truth']) for r in d['meta']])))[g].astype('float32');weight/=weight[fit].mean();prior=np.clip(x[:,273:276].mean(1),1e-6,1-1e-6);margin=np.log(prior/(1-prior))
    t=data['tune'];tm=t['meta'];tx=np.concatenate([t['X'][t['target']],t['extra']],1);tp=np.clip(tx[:,273:276].mean(1),1e-6,1-1e-6);tmargin=np.log(tp/(1-tp))
    with np.load(ROOT/'meta_residual_source122k/depth7/blend_predictions.npz') as z:full={k:z[k] for k in z.files}
    for key in ['ids','y','group']:np.testing.assert_array_equal(full[key][t['position']],t[key])
    champion=full['prob'];positions=t['position'][t['target']];thresholds=np.arange(.45,.801,.005);results={}
    for size,name in [(344,'feature_only'),(376,'collective_graph')]:
        directory=OUT/name;directory.mkdir(exist_ok=True)
        model=xgb.XGBClassifier(n_estimators=700,max_depth=4,learning_rate=.04,min_child_weight=15,reg_lambda=15,subsample=.9,colsample_bytree=.9,n_jobs=2,tree_method='hist',device='cpu',objective='binary:logistic',eval_metric='logloss',early_stopping_rounds=60,random_state=971)
        model.fit(x[fit,:size],y[fit],sample_weight=weight[fit],base_margin=margin[fit],eval_set=[(x[~fit,:size],y[~fit])],sample_weight_eval_set=[weight[~fit]],base_margin_eval_set=[margin[~fit]],verbose=100)
        model.save_model(directory/'model.json');p=model.predict_proba(tx[:,:size],base_margin=tmargin)[:,1];candidate=champion.copy();candidate[positions]=p
        rows=[];best=None
        for blend in [0.,.125,.25,.5,1.]:
            prob=champion.copy();prob[positions]=(1-blend)*champion[positions]+blend*p;curve=macro_curve(full['y'],prob,full['group'],[len(r['truth']) for r in tm],thresholds);threshold=float(thresholds[curve.argmax()]);row={'weight':blend,'threshold':threshold,'tuning':scores(full['y'],prob,full['group'],tm,threshold)};rows.append(row)
            if best is None or row['tuning']['macro_f05']>best['tuning']['macro_f05']:best=row;bestp=prob.copy()
        result={'best':best,'curve':rows,'trees':model.best_iteration+1,'best_hold_logloss':float(model.best_score),'fresh_audit_evaluated':False};results[name]=result
        np.savez_compressed(directory/'tuning_predictions.npz',**{**full,'prob':candidate});np.savez_compressed(directory/'blend_predictions.npz',**{**full,'prob':bestp});(directory/'report.json').write_text(json.dumps(result,indent=2));(directory/'tuning_entities.json').write_text(json.dumps(tm));print(json.dumps({'name':name,**result}),flush=True)
    report={'status':'COMPLETE','diagnosis':diagnosis,'global_confident_owner_nodes':len(owners),'global_owner_rule':'min(rich200k,reverse2131,attention272)>=.98; highest confidence unique owner; labels never consulted','training_references':len(d['meta']),'tuning_references':len(tm),'training_target_pairs':len(y),'results':results,'fresh_audit_evaluated':False,'seconds':time.time()-start}
    (OUT/'completion.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':main()
