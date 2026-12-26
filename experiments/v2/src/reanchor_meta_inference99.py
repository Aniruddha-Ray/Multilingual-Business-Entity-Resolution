"""Portable source-aware residual stacking, preserving the complete candidate set.

This head consumes original 272-feature rows plus frozen teacher predictions.
Teacher columns: rich50k prior, rich200k, reverse2131, attention272_f05.
The previous champion is a separate four-model ensemble using reverse1200.

The head uses prior >= .0001. Outside that gate its probability is the frozen
rich50k prior. The final blend there remains weight*prior +(1-weight)*champion,
exactly as training evaluated it. No candidate is removed or added here.
Graph/cross retrieval and global ownership are separate downstream operations.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import xgboost as xgb
from meta_features import make_features
from source_context_features import augment_source_context


def classifier(path,threads=2):
    model=xgb.XGBClassifier(n_jobs=threads);model.load_model(path)
    model.set_params(device='cpu',n_jobs=threads);return model

def lengths_checked(lengths,n):
    values=np.asarray(lengths)
    if not values.size:values=values.astype(np.int64)
    if values.ndim!=1 or not np.issubdtype(values.dtype,np.integer) or (values<0).any() or int(values.sum())!=n:
        raise ValueError('Complete candidate group lengths must be nonnegative integers summing to N')
    return values.astype(np.int64)

def probabilities_checked(values,shape):
    values=np.asarray(values,dtype=np.float32)
    if values.shape!=shape or not np.isfinite(values).all() or ((values<0)|(values>1)).any():
        raise ValueError('Invalid probability shape or values')
    return values

class ResidualSourceMetaPredictor:
    def __init__(self,bundle,threads=2):
        self.bundle=Path(bundle);self.report=json.loads((self.bundle/'report.json').read_text())
        if not (self.report.get('source_context') and self.report.get('residual_teacher_margin') and self.report.get('feature_count')==344):
            raise ValueError('Requires344 source-context features and a residual teacher margin')
        if self.report.get('margin_recipe')!='logit(mean(rich200k, reverse2131, attention272))':
            raise ValueError('Unsupported residual margin recipe')
        self.weight=float(self.report['best']['meta_weight']);self.threshold=float(self.report['best']['threshold']);self.gate=.0001
        if not 0<=self.weight<=1 or not 0<self.threshold<1:raise ValueError('Invalid blend/threshold')
        self.model=classifier(self.bundle/'validation_model.json',threads)
        self.trees=int(self.report['trees'])
        if not 1<=self.trees<=self.model.get_booster().num_boosted_rounds():raise ValueError('Invalid selected tree count')

    def predict_gated(self,x272,ids,lengths,teachers):
        """Score ONLY gated rows, retaining complete gated groups, including empties."""
        x=np.asarray(x272,dtype=np.float32);ids=np.asarray(ids,dtype=str);lengths=lengths_checked(lengths,len(ids))
        p=probabilities_checked(teachers,(len(ids),4))
        if x.shape!=(len(ids),272) or not np.isfinite(x).all():raise ValueError('Expected finite N x272 features')
        if not np.array_equal(x[:,192],p[:,0]) or (p[:,0]<self.gate).any():raise ValueError('Gate/prior alignment mismatch')
        if not len(x):return np.empty(0,np.float32)
        features=augment_source_context(make_features(x,p,lengths),ids,lengths)
        prior=np.clip(features[:,273:276].mean(1),1e-6,1-1e-6)
        margin=np.log(prior/(1-prior))
        return self.model.predict_proba(features,base_margin=margin,iteration_range=(0,self.trees))[:,1]

    def predict_cached_gated(self,x272,ids,lengths,position,teachers,prior,champion):
        """Memory-bounded full output when only gated feature rows are materialized."""
        ids=np.asarray(ids,dtype=str)
        if ids.ndim!=1:raise ValueError('Expected a flat candidate ID array')
        lengths=lengths_checked(lengths,len(ids));position=np.asarray(position)
        prior=probabilities_checked(prior,(len(ids),));champion=probabilities_checked(champion,(len(ids),))
        expected=np.flatnonzero(prior>=self.gate)
        if position.ndim!=1 or not np.issubdtype(position.dtype,np.integer) or not np.array_equal(position,expected):
            raise ValueError('Gated positions must exactly cover the prior gate in original order')
        group=np.searchsorted(np.r_[0,np.cumsum(lengths)],position,side='right')-1
        counts=np.bincount(group,minlength=len(lengths))
        head=prior.copy();head[position]=self.predict_gated(x272,ids[position],counts,teachers)
        combined=(1-self.weight)*champion+self.weight*head
        return {'head':head,'combined':combined,'position':position.copy()}

    def predict_grouped(self,x272,ids,lengths,teachers,champion):
        """Full original candidate set in, identically ordered full scores out."""
        x=np.asarray(x272,dtype=np.float32);ids=np.asarray(ids,dtype=str);lengths=lengths_checked(lengths,len(ids))
        if x.shape!=(len(ids),272) or not np.isfinite(x).all():raise ValueError('Expected finite N x272 original features')
        p=probabilities_checked(teachers,(len(ids),4))
        if not np.array_equal(x[:,192],p[:,0]):raise ValueError('Frozen prior columns disagree')
        position=np.flatnonzero(x[:,192]>=self.gate)
        return self.predict_cached_gated(x[position],ids,lengths,position,p[position],x[:,192],champion)

class FrozenTeacherBundle:
    """CPU prediction from already-extracted272 features; no retrieval/labels."""
    def __init__(self,assets,threads=2):
        from neural_predict import load as load_neural
        from neural_reverse_predict import load as load_reverse
        root=Path(assets)
        self.tree=classifier(root/'rich_200k_model/validation_model.json',threads)
        self.reverse=classifier(root/'reverse_200k_extended/validation_model.json',threads)
        self.old_reverse=classifier(root/'reverse_200k_model/validation_model.json',threads)
        self.attention272=load_reverse(root/'neural_reverse_272_f05',device='cpu',threads=threads)
        self.attention192=load_neural(root/'neural_attention_200k_cached',device='cpu',threads=threads)
    def predict_grouped(self,x272,lengths):
        x=np.asarray(x272,dtype=np.float32);lengths=lengths_checked(lengths,len(x))
        if x.ndim!=2 or x.shape[1]!=272 or not np.isfinite(x).all():raise ValueError('Expected finite N x272 features')
        if not len(x):return np.empty((0,4),np.float32),np.empty(0,np.float32)
        prior=probabilities_checked(x[:,192],(len(x),));tree=self.tree.predict_proba(x[:,:192])[:,1]
        reverse=self.reverse.predict_proba(x)[:,1];attention=self.attention272.predict_grouped(x,lengths)
        champion=np.zeros(len(x),np.float32)
        # Order deliberately matches the saved four-model champion recipe.
        champion+=.28125*self.old_reverse.predict_proba(x)[:,1]
        champion+=.25*attention
        champion+=.28125*self.attention192.predict_grouped(x[:,:192],lengths)
        champion+=.1875*tree
        return np.column_stack([prior,tree,reverse,attention]),champion

def verify(a):
    root=Path(a.assets);out=root/a.out;out.mkdir(exist_ok=True);started=time.time()
    model=ResidualSourceMetaPredictor(root/a.bundle)
    with np.load(root/'meta_tuning_data/gated.npz') as z:gated={k:z[k] for k in z.files}
    with np.load(root/'meta_tuning_data/full.npz') as z:full={k:z[k] for k in z.files}
    meta=json.loads((root/'meta_tuning_data/tuning_entities.json').read_text());assert len(meta)==40062
    for directory in [root/a.bundle,root/'neural_reverse_f05_core_blend']:
        current=json.loads((directory/'tuning_entities.json').read_text());assert [r['entity_id'] for r in current]==[r['entity_id'] for r in meta]
    def saved(directory,filename):
        with np.load(directory/filename) as z:
            for key in ['ids','y','group']:np.testing.assert_array_equal(z[key],full[key])
            return z['prob']
    champion=saved(root/'neural_reverse_f05_core_blend','tuning_predictions.npz')
    head_expected=saved(root/a.bundle,'tuning_predictions.npz');blend_expected=saved(root/a.bundle,'blend_predictions.npz')
    for key in ['ids','y','group']:np.testing.assert_array_equal(full[key][gated['position']],gated[key])
    lengths=np.bincount(full['group'],minlength=len(meta));result=model.predict_cached_gated(gated['X'][:,:272],full['ids'],lengths,gated['position'],gated['teacher_prob'],full['prob'],champion)
    head_error=float(np.max(abs(result['head']-head_expected)));blend_error=float(np.max(abs(result['combined']-blend_expected)))
    assert head_error<2e-6 and blend_error<2e-6
    mask=full['prob']<model.gate;np.testing.assert_array_equal(result['head'][mask],full['prob'][mask]);np.testing.assert_array_equal(result['combined'][mask],blend_expected[mask])
    np.testing.assert_array_equal(result['combined']>=model.threshold,blend_expected>=model.threshold)
    # Independent frozen-model verification spans20 shards across the whole cohort.
    from reverse_scale_train import joined
    original=[json.loads(s) for s in (root/'sample_rich_50k.jsonl').read_text().splitlines()];excluded={r['entity_id'] for r in original if r['fold']<6};lookup={r['entity_id']:i for i,r in enumerate(meta)}
    offsets=np.r_[0,np.cumsum(lengths)];paths=sorted((root/'reverse_sidecars_200k').glob('[0-9]'*7+'.npz'));parts=[];positions=[];subset_lengths=[];refs=[]
    for path in [paths[i] for i in np.linspace(0,len(paths)-1,20,dtype=int)]:
        x,y,g,ids,rows,_=joined(root/'features_rich_200k_alias501'/path.name,path,excluded)
        for j,row in enumerate(rows):
            if row['entity_id'] not in lookup:continue
            used=g==j;global_group=lookup[row['entity_id']];pos=np.arange(offsets[global_group],offsets[global_group+1]);np.testing.assert_array_equal(ids[used],full['ids'][pos]);np.testing.assert_array_equal(y[used],full['y'][pos]);np.testing.assert_array_equal(full['group'][pos],np.full(len(pos),global_group))
            parts.append(x[used]);positions.append(pos);subset_lengths.append(len(pos));refs.append(row)
    x=np.concatenate(parts);pos=np.concatenate(positions);teacher_bundle=FrozenTeacherBundle(root);p,c=teacher_bundle.predict_grouped(x,subset_lengths)
    teacher_saved=[]
    for directory in ['rich_200k_model','reverse_200k_extended','neural_reverse_272_f05']:teacher_saved.append(saved(root/directory,'tuning_predictions.npz')[pos])
    expected=np.column_stack([x[:,192],*teacher_saved]);teacher_errors=np.max(abs(p-expected),axis=0);assert teacher_errors.max()<4e-6
    champion_error=float(np.max(abs(c-champion[pos])));assert champion_error<4e-6
    fresh=model.predict_grouped(x,full['ids'][pos],subset_lengths,p,c);end_error=float(np.max(abs(fresh['combined']-blend_expected[pos])));assert end_error<1e-5, 'Fresh CPU teacher propagation exceeds floating-point tolerance'
    np.testing.assert_array_equal(fresh['combined']>=model.threshold,blend_expected[pos]>=model.threshold)
    # Empty groups, zero eligible rows, and incomplete gates must behave explicitly.
    empty=model.predict_grouped(np.empty((0,272),np.float32),np.array([],dtype=str),[0,0],np.empty((0,4),np.float32),np.empty(0,np.float32));assert empty['combined'].size==0
    xx=np.zeros((2,272),np.float32);pp=np.zeros((2,4),np.float32);cc=np.array([.2,.8],np.float32)
    zero=model.predict_grouped(xx,np.array(['S2-a','S3-b']),[0,2,0],pp,cc);np.testing.assert_array_equal(zero['combined'],(1-model.weight)*cc)
    try:model.predict_cached_gated(gated['X'][:1,:272],full['ids'],lengths,gated['position'][:1],gated['teacher_prob'][:1],full['prob'],champion)
    except ValueError:pass
    else:raise AssertionError('Incomplete gate was accepted')
    report={'status':'PASS','bundle':a.bundle,'complete_tuning_references':len(meta),'complete_pairs':len(full['ids']),'gated_pairs':len(gated['position']),'full_head_cpu_max_error':head_error,'full_combined_cpu_max_error':blend_error,'full_threshold_decisions':'EXACT','outside_gate_head_and_combined':'EXACT','frozen_models_references':len(refs),'frozen_models_pairs':len(pos),'frozen_models_countries':dict(zip(*np.unique([r['country'] for r in refs],return_counts=True))),'teacher_cpu_max_errors':teacher_errors.tolist(),'previous_champion_cpu_max_error':champion_error,'end_to_end_cpu_max_error':end_error,'end_to_end_cpu_tolerance':1e-5,'end_to_end_threshold_decisions':'EXACT','empty_groups_and_incomplete_gate_checks':'PASS','fresh_audit_evaluated':False,'threshold':model.threshold,'meta_weight':model.weight,'trees':model.trees,'seconds':time.time()-started,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    report['model_sha256']={str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [root/a.bundle/'validation_model.json',root/'rich_200k_model/validation_model.json',root/'reverse_200k_extended/validation_model.json',root/'reverse_200k_model/validation_model.json',root/'neural_reverse_272_f05/model.pt',root/'neural_attention_200k_cached/model.pt']}
    report['frozen_models_countries']={k:int(v) for k,v in report['frozen_models_countries'].items()};(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',default='experiments/v2/artifacts');p.add_argument('--bundle',default='meta_residual_source122k/depth7');p.add_argument('--out',default='reanchor_meta_inference99_verification');verify(p.parse_args())
