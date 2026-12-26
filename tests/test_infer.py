"""Small correctness checks for global decode, resume integrity, and empty gates."""
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
import infer
from ownership import winners


def test_global_decode_matches_frozen_rule_across_batches(tmp_path):
    # Same partner appears in different shards and branches. Core ties can be
    # claimed by novel; rescue ties keep first; address ties remain unclaimed.
    edges = [
        [('a', 0, .8), ('a', 1, .9), ('b', 0, .75), ('b', 2, .75)],
        [('a', 2, .99), ('b', 2, .8), ('c', 0, .8), ('c', 1, .8)],
        [('b', 0, .99), ('c', 1, .96), ('c', 2, .96)],
        [('c', 0, .99), ('d', 0, .9), ('d', 2, .9), ('e', 2, .8)],
    ]
    rng = np.random.default_rng(986457)
    for branch in range(4):
        for i in range(60):
            edges[branch].append((f'random-{i % 19}', i % 3,
                                  float(rng.choice([.96, .97, .98, .99]))))
    expected = {}
    for branch, values in enumerate(edges):
        values = sorted(values, key=lambda z: z[1])
        ids = np.array([v[0] for v in values])
        rows = np.array([v[1] for v in values])
        prob = np.array([v[2] for v in values])
        eligible = np.flatnonzero((prob >= infer.THRESHOLDS[branch]) &
                                  np.array([pid not in expected for pid in ids]))
        if branch == 2:
            picked = {}
            for j in eligible:
                if ids[j] not in picked or prob[j] > prob[picked[ids[j]]]:
                    picked[ids[j]] = j
            selected = list(picked.values())
        else:
            selected = eligible[winners(ids[eligible], rows[eligible], prob[eligible],
                                        infer.THRESHOLDS[branch])]
        expected.update({str(ids[j]): (int(rows[j]), branch) for j in selected})
    for row in range(3):
        directory = tmp_path / 'scores' / f'{row:09d}'
        directory.mkdir(parents=True)
        arrays = {}
        for name, values in zip(infer.BRANCHES, edges):
            subset = [v for v in values if v[1] == row]
            arrays[name + '_ids'] = np.array([v[0] for v in subset], dtype=str)
            arrays[name + '_rows'] = np.array([v[1] for v in subset], dtype=np.int64)
            arrays[name + '_prob'] = np.array([v[2] for v in subset])
        infer.save_npz(directory / 'edges.npz', **arrays)
        infer.checkpoint(directory, ['edges.npz'], start=row, entities=1)
    db = infer.resolve(SimpleNamespace(work=tmp_path, batch_size=1, min_free_gb=0), 3)
    actual = {p: (r, b) for p, r, b in db.execute('SELECT * FROM selected')}
    db.close()
    assert actual == expected
    assert actual['a'] == (1, 0)
    assert actual['b'] == (2, 1)
    assert actual['c'] == (1, 2)
    assert 'd' not in actual
    assert actual['e'] == (2, 3)


def test_corrupt_completed_checkpoint_rejected(tmp_path):
    (tmp_path / 'data').write_text('original')
    infer.checkpoint(tmp_path, ['data'], entities=1)
    assert infer.completed(tmp_path)['entities'] == 1
    (tmp_path / 'data').write_text('changed')
    with pytest.raises(ValueError, match='Corrupt checkpoint'):
        infer.completed(tmp_path)


def test_uncommitted_checkpoint_is_not_reused(tmp_path):
    (tmp_path / 'data').write_text('partial')
    assert infer.completed(tmp_path) is None


def test_empty_uncertainty_gate_preserves_frozen_noop():
    class Original:
        def predict(self, *args, **kwargs):
            return 'unchanged'
    class Secondary:
        original = Original()
        def predict(self, *args, **kwargs):
            return 'three-head'
    wrapper = infer.EmptySafeSecondary(Secondary())
    assert wrapper.predict(np.empty((0, 344), np.float32)) == 'unchanged'
    x = np.zeros((3, 344), np.float32)
    assert wrapper.predict(x) == 'unchanged'
    x[0, 273:276] = .5
    assert wrapper.predict(x) == 'three-head'


def test_owner_store_preserves_exact_confidence(tmp_path):
    path = tmp_path / 'owners.sqlite'
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE owners(partner TEXT PRIMARY KEY, reference TEXT, confidence REAL, address TEXT)')
        db.execute('INSERT INTO owners VALUES(?,?,?,?)', ('p', 'r', .987654321, 'address'))
    owners = infer.OwnerStore(path)
    assert owners['p'] == ('r', .987654321, 'address')
    assert 'missing' not in owners
    with pytest.raises(KeyError):
        owners['missing']


def test_preflight_does_not_bind_device_or_write_config(tmp_path):
    infer.prepare_configuration(tmp_path, {'device': 'cpu'}, check_only=True)
    assert not (tmp_path / 'config.json').exists()
    infer.prepare_configuration(tmp_path, {'device': 'cuda'})
    assert json.loads((tmp_path / 'config.json').read_text()) == {'device': 'cuda'}


def test_legacy_unused_preflight_can_switch_device(tmp_path):
    infer.atomic_json(tmp_path / 'config.json', {'device': 'cpu', 'runner_sha256': 'old'})
    (tmp_path / 'run.lock').touch()
    current = {'device': 'cuda', 'runner_sha256': 'new'}
    infer.prepare_configuration(tmp_path, current, check_only=True)
    assert json.loads((tmp_path / 'config.json').read_text())['device'] == 'cpu'
    infer.prepare_configuration(tmp_path, current)
    assert json.loads((tmp_path / 'config.json').read_text()) == current


@pytest.mark.parametrize('payload', ['owners', 'scores', 'state.json'])
def test_changed_run_with_partial_work_is_never_rebound(tmp_path, payload):
    infer.atomic_json(tmp_path / 'config.json', {'device': 'cpu'})
    (tmp_path / payload).touch()
    with pytest.raises(ValueError, match='device.*Checkpoints preserved'):
        infer.prepare_configuration(tmp_path, {'device': 'cuda'})
    assert json.loads((tmp_path / 'config.json').read_text()) == {'device': 'cpu'}
