"""Compare a new core with frozen graph retrieval and global ownership rules."""
import argparse
import json
from pathlib import Path
import numpy as np
from ensemble_predict import aligned_decision_score
from ownership import winners

ROOT=Path('experiments/v2/artifacts')


def evaluate(directory, filename, threshold, meta, novel, nmeta):
    lookup={r['entity_id']:i for i,r in enumerate(meta)}
    remap=np.array([lookup[r['entity_id']] for r in nmeta])
    assert len(set(lookup))==len(meta)==len(nmeta)==40062
    for r in nmeta:assert set(r['truth'])==set(meta[lookup[r['entity_id']]]['truth'])
    with np.load(directory/filename) as z:core={k:z[k] for k in ['ids','group','prob','y']}
    branch=novel['branch'];np_=np.zeros(len(branch),dtype=np.float64)
    for b,key,t in [(1,'graph_prob',.8),(2,'cross_prob',.665)]:
        mask=branch==b
        np_[mask]=aligned_decision_score(novel[key][mask],t,threshold)
    np.testing.assert_array_equal(np_>=threshold,novel['selected'])
    ids=np.concatenate([core['ids'],novel['ids']]);g=np.concatenate([core['group'],remap[novel['group']]])
    p=np.concatenate([core['prob'].astype('float64'),np_]);y=np.concatenate([core['y'],novel['y']])
    truth=np.array([len(r['truth']) for r in meta]);n=len(meta)
    def score(selected):
        tp=np.bincount(g,weights=y*selected,minlength=n);ct=np.bincount(g,weights=selected,minlength=n)
        values=np.divide(1.25*tp,.25*truth+ct,out=np.zeros(n),where=(truth+ct)>0)
        values[(truth==0)&(ct==0)]=1
        return values,{'macro_f05':float(values.mean()),'pair_precision':float(tp.sum()/max(1,ct.sum())),
                       'pair_recall':float(tp.sum()/max(1,truth.sum())),'selected':int(ct.sum())}
    _,before=score(p>=threshold)
    retained=p>=.01
    keep=winners(ids[retained],g[retained],p[retained],threshold,0.,.01)
    selected=np.zeros(len(p),dtype=bool);selected[np.flatnonzero(retained)[keep]]=True
    assert len(set(ids[selected]))==int(selected.sum())
    values,after=score(selected)
    return values,{'before_ownership':before,'after_ownership':after,'threshold':threshold,'unique_partner_ids':True}


def main(a):
    directory=ROOT/a.bundle
    meta=json.loads((directory/'tuning_entities.json').read_text())
    base=ROOT/'neural_reverse_f05_core_blend'
    bm=json.loads((base/'tuning_entities.json').read_text())
    assert [r['entity_id'] for r in meta]==[r['entity_id'] for r in bm]
    nmeta=json.loads((ROOT/'graph_cross_neural_reverse_f05_overlay.entities.json').read_text())
    with np.load(ROOT/'graph_cross_neural_reverse_f05_overlay.npz') as z:novel={k:z[k] for k in z.files}
    v0,before=evaluate(base,'tuning_predictions.npz',.615,bm,novel,nmeta)
    assert abs(v0.mean()-.983291046638011)<1e-12
    report=json.loads((directory/'report.json').read_text())
    v1,after=evaluate(directory,a.predictions,report['best']['threshold'],meta,novel,nmeta)
    delta=v1-v0;rng=np.random.default_rng(919)
    bootstrap=np.array([delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(1000)])
    result={'status':'tuning_only','references':len(meta),'baseline':before,'candidate':after,
            'macro_delta':float(delta.mean()),'descriptive_paired_bootstrap_95pct':np.quantile(bootstrap,[.025,.975]).tolist(),
            'bootstrap_warning':'Descriptive tuning interval; does not account for model selection.',
            'improved_references':int((delta>1e-12).sum()),'worsened_references':int((delta< -1e-12).sum()),
            'frozen_graph_threshold':.8,'frozen_cross_threshold':.665,'fresh_audit_evaluated':False}
    (directory/'goal_evaluation.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(directory/'goal_per_reference.npz',baseline=v0,candidate=v1)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--predictions',default='blend_predictions.npz');main(p.parse_args())
