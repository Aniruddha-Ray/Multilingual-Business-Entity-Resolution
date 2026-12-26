"""Score atomic gated feature shards with three frozen, disjoint teachers."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from neural_reverse_predict import ReverseNeuralPredictor


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


class Teachers:
    def __init__(self, rich, reverse, neural, device='cpu'):
        self.rich = xgb.XGBClassifier(n_jobs=1, device='cpu')
        self.rich.load_model(rich)
        self.rich.set_params(n_jobs=1, device='cpu')
        self.reverse = xgb.XGBClassifier(n_jobs=1, device='cpu')
        self.reverse.load_model(reverse)
        self.reverse.set_params(n_jobs=1, device='cpu')
        self.neural = ReverseNeuralPredictor(neural, device=device, threads=1)

    def predict(self, x, lengths):
        if not len(x):
            return np.empty((0, 3), dtype=np.float32)
        return np.column_stack([
            self.rich.predict_proba(np.ascontiguousarray(x[:, :192]))[:, 1],
            self.reverse.predict_proba(x)[:, 1],
            self.neural.predict_grouped(x, lengths),
        ]).astype(np.float32)


def score_shard(path, destination, teachers, forbidden):
    source_sha = sha(path)
    with np.load(path) as z:
        x, y, group, ids = z['X'], z['y'], z['group'], z['ids']
        meta = json.loads(str(z['meta']))
    refs = [r['entity_id'] for r in meta]
    assert not set(refs) & forbidden, 'Teacher input overlaps old cohort or audit'
    assert all(r['fold'] == 0 and r['additional_fit'] for r in meta)
    lengths = np.bincount(group, minlength=len(meta))
    assert np.array_equal(group, np.repeat(np.arange(len(meta)), lengths))
    assert np.array_equal(lengths, [r['gated_candidate_count'] for r in meta])
    assert x.shape == (len(ids), 272) and len(y) == len(ids)
    assert (x[:, 192] >= teachers.neural.gate).all()
    prob = teachers.predict(x, lengths)
    assert prob.shape == (len(ids), 3) and np.isfinite(prob).all()
    assert ((prob >= 0) & (prob <= 1)).all()
    np.savez_compressed(destination.with_suffix('.tmp.npz'), teacher_prob=prob,
                        ids=ids, group=group, y=y, reference_ids=np.array(refs),
                        source_sha256=np.array(source_sha))
    os.replace(destination.with_suffix('.tmp.npz'), destination)
    # Read back the saved row identities rather than relying on write success.
    with np.load(destination) as saved:
        assert np.array_equal(saved['ids'], ids)
        assert np.array_equal(saved['group'], group)
        assert np.array_equal(saved['y'], y)
        assert saved['reference_ids'].tolist() == refs
        assert np.array_equal(saved['teacher_prob'], prob)
    return len(refs), len(ids)


def main(a):
    source, out = Path(a.features), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    old = {r['entity_id'] for r in map(json.loads, Path(a.excluded_sample).open())}
    audit = {r['entity_id'] for r in map(json.loads, Path(a.audit).open())}
    files = {'rich_model': a.rich, 'reverse_model': a.reverse,
             'neural_model': Path(a.neural)/'model.pt',
             'neural_normalization': Path(a.neural)/'normalization.npz',
             'neural_report': Path(a.neural)/'report.json',
             'script': __file__, 'neural_predict': Path(__file__).with_name('neural_reverse_predict.py'),
             'neural_network': Path(__file__).with_name('neural_reverse_network.py'),
             'excluded_sample': a.excluded_sample, 'audit': a.audit}
    provenance = {key: {'path': str(path), 'sha256': sha(path)} for key, path in files.items()}
    manifest = {'status': 'RUNNING', 'columns': ['rich_200k', 'reverse_200k_extended_2131', 'neural_reverse_272_f05'],
                'frozen_rich_prior': 'Source X[:,192], retained separately without duplication',
                'source': str(source), 'provenance': provenance, 'device': a.device,
                'teacher_fit_excluded_whole_old_cohort': len(old), 'audit_excluded': len(audit),
                'group_context': 'Complete gated candidate set for each reference',
                'row_alignment': 'Exact ids, groups, labels and reference IDs saved and read back',
                'threads': 1}
    manifest_path = out/'manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        for key in ['columns', 'source', 'provenance', 'device']:
            assert previous[key] == manifest[key], ('Incompatible resume', key)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    teachers = Teachers(a.rich, a.reverse, a.neural, a.device)
    started = time.time()
    while True:
        paths = sorted(source.glob('[0-9]'*7+'.npz'))
        for path in paths:
            destination = out/path.name
            if destination.exists():
                continue
            refs, pairs = score_shard(path, destination, teachers, old | audit)
            print(json.dumps({'shard': path.name, 'references': refs, 'pairs': pairs,
                              'seconds': time.time()-started}), flush=True)
        source_manifest = json.loads((source/'manifest.json').read_text())
        if source_manifest['status'] == 'COMPLETE':
            completed = sorted(out.glob('[0-9]'*7+'.npz'))
            if len(completed) == source_manifest['shards']:
                assert [p.name for p in completed] == [p.name for p in paths]
                manifest.update(status='COMPLETE', shards=len(completed), seconds=time.time()-started,
                                source_manifest=source_manifest)
                manifest_path.write_text(json.dumps(manifest, indent=2))
                break
        time.sleep(10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ['features', 'out', 'excluded-sample', 'audit', 'rich', 'reverse', 'neural']:
        parser.add_argument('--'+key, required=True)
    parser.add_argument('--device', default='cpu')
    main(parser.parse_args())
