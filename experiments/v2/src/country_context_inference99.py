"""Country-aware residual inference, with exact global fallback for unseen countries."""
import hashlib
import json
from pathlib import Path
import numpy as np
from country_context_features import augment_country_context, COUNTRIES
from ensemble_predict import aligned_decision_score
from meta_features import make_features
from source_context_features import augment_source_context
from reanchor_meta_inference99 import ResidualSourceMetaPredictor, classifier, lengths_checked, probabilities_checked

ROOT = Path('experiments/v2/artifacts')

class CountryContextPredictor:
    def __init__(self, assets=ROOT, bundle='meta_country_source300k/depth7', threads=2):
        self.assets = Path(assets); self.bundle = self.assets/bundle
        self.report = json.loads((self.bundle/'report.json').read_text())
        assert self.report['feature_count'] == 346 and self.report['country_context']
        assert self.report['source_context'] and self.report['residual_teacher_margin']
        assert self.report['margin_recipe'] == 'logit(mean(rich200k, reverse2131, attention272))'
        assert tuple(self.report['observed_training_countries']) == COUNTRIES
        self.model = classifier(self.bundle/'validation_model.json', threads)
        self.global_model = ResidualSourceMetaPredictor(self.assets/'meta_residual_source300k/depth7', threads)
        self.threshold = self.report['best']['threshold']; self.weight = self.report['best']['meta_weight']
        self.trees = self.report['trees']; self.gate = .0001

    def predict_cached_gated(self, x272, ids, lengths, position, teachers, prior, champion, countries):
        ids = np.asarray(ids, dtype=str); lengths = lengths_checked(lengths, len(ids))
        countries = np.asarray(countries, dtype=str)
        if countries.shape != lengths.shape:
            raise ValueError('One country is required for every reference, including empty groups')
        prior = probabilities_checked(prior, (len(ids),)); champion = probabilities_checked(champion, (len(ids),))
        position = np.asarray(position)
        if not np.array_equal(position, np.flatnonzero(prior >= self.gate)):
            raise ValueError('Gated positions do not match the original prior')
        p = probabilities_checked(teachers, (len(position), 4))
        x = np.asarray(x272, dtype=np.float32)
        if x.shape != (len(position), 272) or not np.isfinite(x).all() or not np.array_equal(x[:,192], p[:,0]):
            raise ValueError('Invalid or misaligned gated feature data')
        if not np.array_equal(p[:,0], prior[position]):
            raise ValueError('Teacher and full prior disagree')
        group = np.searchsorted(np.r_[0,np.cumsum(lengths)], position, side='right')-1
        counts = np.bincount(group, minlength=len(lengths))
        known_ref = np.isin(countries, COUNTRIES)
        known_pair = np.repeat(known_ref, lengths)
        head = prior.copy()
        if known_ref.any() and len(position):
            features = augment_source_context(make_features(x, p, counts), ids[position], counts)
            features = augment_country_context(features, countries, counts)
            used = known_ref[group]
            if used.any():
                margin_prior = np.clip(features[used,273:276].mean(1), 1e-6, 1-1e-6)
                margin = np.log(margin_prior/(1-margin_prior))
                head[position[used]] = self.model.predict_proba(features[used], base_margin=margin, iteration_range=(0,self.trees))[:,1]
        combined = (1-self.weight)*champion + self.weight*head
        if not known_ref.all():
            fallback_result = self.global_model.predict_cached_gated(x, ids, lengths, position, p, prior, champion)
            fallback = fallback_result['combined']
            head[~known_pair] = fallback_result['head'][~known_pair]
            # Preserve the global model's decisions despite differing decision scales.
            aligned = aligned_decision_score(fallback, self.global_model.threshold, self.threshold)
            combined = combined.astype(np.float64)
            combined[~known_pair] = aligned[~known_pair]
        return {'combined':combined, 'head':head, 'used_global_fallback':~known_pair}

def verify():
    model = CountryContextPredictor()
    with np.load(ROOT/'meta_tuning_data/gated.npz') as z: gated = {k:z[k] for k in z.files}
    with np.load(ROOT/'meta_tuning_data/full.npz') as z: full = {k:z[k] for k in z.files}
    meta = json.loads((ROOT/'meta_tuning_data/tuning_entities.json').read_text())
    with np.load(ROOT/'neural_reverse_f05_core_blend/tuning_predictions.npz') as z:
        for key in ['ids','group','y']: np.testing.assert_array_equal(full[key],z[key])
        champion = z['prob']
    lengths = np.bincount(full['group'], minlength=len(meta))
    args = (gated['X'][:,:272], full['ids'], lengths, gated['position'], gated['teacher_prob'], full['prob'], champion)
    actual = model.predict_cached_gated(*args, [r['country'] for r in meta])
    with np.load(model.bundle/'blend_predictions.npz') as z:
        for key in ['ids','group','y']: np.testing.assert_array_equal(full[key],z[key])
        expected = z['prob']
    error = float(np.abs(actual['combined']-expected).max(initial=0))
    assert error < 1e-5
    np.testing.assert_array_equal(actual['combined'] >= model.threshold, expected >= model.threshold)
    outside = np.flatnonzero(full['prob'] < model.gate)
    np.testing.assert_array_equal(actual['combined'][outside], expected[outside])
    # Country-agnostic fallback must reproduce its own saved decisions for every pair.
    fallback = model.predict_cached_gated(*args, ['france']*len(meta))
    with np.load(ROOT/'meta_residual_source300k/depth7/blend_predictions.npz') as z: global_expected = z['prob']
    np.testing.assert_array_equal(fallback['combined'] >= model.threshold, global_expected >= model.global_model.threshold)
    assert fallback['used_global_fallback'].all()
    report = {'status':'PASS','references':len(meta),'pairs':len(expected),'gated_pairs':len(gated['position']),
        'maximum_cpu_difference':error,'threshold_decisions':'EXACT','outside_gate':'EXACT',
        'unseen_country_fallback_decisions':'EXACT global baseline on all pairs',
        'country_inputs':'Observed country field only; no label or numeric ID feature',
        'fresh_audit_evaluated':False,'model_sha256':hashlib.sha256((model.bundle/'validation_model.json').read_bytes()).hexdigest(),
        'adapter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (model.bundle/'portable_verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__ == '__main__': verify()
