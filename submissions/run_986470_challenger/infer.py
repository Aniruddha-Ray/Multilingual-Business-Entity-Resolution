#!/usr/bin/env python3
"""Resumable full-test inference for the missing-address challenger (98.6470336% reused tuning).

Run from any directory. Dense features are rebuilt per batch, never accumulated
over the test set. Global observable owners and final decisions live in SQLite.
No labels, training-owner caches, or saved validation predictions are read.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import csv
import fcntl
from functools import lru_cache
import gc
import gzip
import hashlib
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / 'experiments/v2/artifacts'
CONTRACT = ASSETS / 'reanchor_three_head_ensemble99/inference_config.json'
DATA = REPO / '6ab10eb3b23ba_student_resource/student_resource'
sys.path[:0] = [str(REPO / '.deps'), str(REPO / 'experiments/v2/src'),
               str(REPO / 'code/business_entity_resolution/src')]
os.environ['ER_ALIASES'] = str(ASSETS / 'aliases_200k.json')
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['NUMBA_NUM_THREADS'] = '2'

import numpy as np
from tqdm import tqdm

THRESHOLDS = (.6500000000000005, .55, .95, .55)
BRANCHES = ('core', 'novel', 'rescue', 'address')
RAW = TEACHERS = OLD = REVERSE = COUNTRY = ADAPTER = READER = None


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temp, path)


def save_npz(path, **arrays):
    path = Path(path)
    temp = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


def checkpoint(directory, names, **info):
    info['sha256'] = {name: sha(directory / name) for name in names}
    atomic_json(directory / 'complete.json', info)
    return info


def completed(directory):
    marker = directory / 'complete.json'
    if not marker.exists():
        return None
    result = json.loads(marker.read_text())
    for name, digest in result['sha256'].items():
        if sha(directory / name) != digest:
            raise ValueError(f'Corrupt checkpoint: {directory / name}')
    return result


def disk_guard(work, minimum):
    free = shutil.disk_usage(work).free / 2**30
    if free < minimum:
        raise RuntimeError(f'Only {free:.2f} GiB free; need at least {minimum:g} GiB. '
                           'Checkpoints preserved. Free space or use --work on a larger disk.')


def release_caches():
    # These inherited class-level LRUs otherwise grow across long inference runs.
    for module_name in ('matcher', 'rich_matcher', 'reverse_features',
                        'reverse_fast_evidence', 'graph_cross_fast_inference',
                        'decision99_name_rival_features', 'reanchor_pilot',
                        'reanchor_graph99_pilot', 'joint_collective655_inference'):
        module = sys.modules.get(module_name)
        if module:
            for obj in vars(module).values():
                if hasattr(obj, 'cache_clear'):
                    obj.cache_clear()
                elif isinstance(obj, type):
                    for member in vars(obj).values():
                        if hasattr(member, 'cache_clear'):
                            member.cache_clear()
    OwnerStore.get.cache_clear()
    gc.collect()
    import ctypes
    libc = ctypes.CDLL(None)
    if hasattr(libc, 'malloc_trim'):
        libc.malloc_trim(0)


class OwnerStore:
    """Read-only bounded lookup implementing the frozen graph's dict interface."""
    def __init__(self, path):
        self.db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
        self.db.execute('PRAGMA cache_size=-8192')

    @lru_cache(maxsize=10000)
    def get(self, key):
        return self.db.execute('SELECT reference, confidence, address FROM owners '
                               'WHERE partner=?', (str(key),)).fetchone()

    def __contains__(self, key):
        return self.get(key) is not None

    def __getitem__(self, key):
        value = self.get(key)
        if value is None:
            raise KeyError(key)
        return value


class EmptySafeSecondary:
    """The frozen wrapper assumes a nonempty uncertainty gate; preserve its no-op."""
    def __init__(self, secondary):
        self.secondary = secondary

    def predict(self, features344, *args, **kwargs):
        x = np.asarray(features344, np.float32)
        prior = .25 * x[:, 273] + .375 * x[:, 274] + .375 * x[:, 275]
        if not np.any((prior >= .05) & (prior <= .95)):
            return self.secondary.original.predict(features344, *args, **kwargs)
        return self.secondary.predict(features344, *args, **kwargs)


def initialize(partners, references, device, owner_path=None):
    global RAW, TEACHERS, OLD, REVERSE, COUNTRY, ADAPTER, READER
    os.chdir(REPO)
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Use --device cpu.')
    import decision99_frozen_validation_raw as raw
    from fast_rich_matcher import FastRichRetriever
    from reverse_fast_evidence import FastReverseEvidence
    from cleaning99_inference import Cleaning99Inference
    from reverse_teacher_sidecars import Teachers
    RAW = raw
    RAW.R = FastRichRetriever(partners)
    RAW.V = FastReverseEvidence(references)
    RAW.S = RAW.load('rich_depth8')
    TEACHERS = Teachers(ASSETS / 'rich_200k_model/validation_model.json',
                        ASSETS / 'reverse_200k_extended/validation_model.json',
                        ASSETS / 'neural_reverse_272_f05', device=device)
    if owner_path is None:
        return
    from neural_predict import NeuralPredictor
    from country_context_inference99 import CountryContextPredictor
    from decision99_unified_address_inference import UnifiedAddressMatchingPredictor
    from decision99_frozen_validation_secondary import SecondaryHead
    from reanchor_pilot import Reanchor
    RAW.G, RAW.C, RAW.T = RAW.load('graph_model'), RAW.load('graph_cross_model'), TEACHERS.rich
    RAW.RES = Cleaning99Inference(RAW.R, RAW.S, RAW.C)
    OLD = NeuralPredictor(ASSETS / 'neural_attention_200k_cached', device=device, threads=1)
    REVERSE = RAW.load('reverse_200k_model')
    COUNTRY = CountryContextPredictor(ASSETS, threads=1)
    READER = Reanchor(partners)
    ADAPTER = UnifiedAddressMatchingPredictor(ASSETS, partners, references,
                                             OwnerStore(owner_path), threads=1)
    ADAPTER.name = EmptySafeSecondary(SecondaryHead(ADAPTER.name, ASSETS))
    from failure_fix_inference99 import MissingAddressHeadRoute
    ADAPTER = MissingAddressHeadRoute(ADAPTER)


def original(record):
    from reverse_fast_evidence import anchor_features
    found, features = RAW.R.extract(record)
    x = np.asarray(features, np.float32).reshape(-1, 192)
    p = RAW.S.predict_proba(x)[:, 1] if len(x) else np.empty(0, np.float32)
    candidates = [candidate for candidate, _ in found]
    reverse = np.asarray([RAW.V.features(record, c, float(q))
                          for c, q in zip(candidates, p)], np.float32).reshape(-1, 52)
    return (np.column_stack([x, anchor_features(candidates, p), reverse]).astype(np.float32),
            np.asarray([c['entity_id'] for c in candidates], dtype=str))


def owner_batch(job):
    start, records, work = job
    dest = Path(work) / 'owners' / f'{start:09d}'
    dest.mkdir(parents=True, exist_ok=True)
    try:
        matrices, ids = zip(*(original(r) for r in records))
        lengths = np.array([len(v) for v in ids], dtype=np.int64)
        x, ids = np.concatenate(matrices), np.concatenate(ids)
        group = np.repeat(np.arange(len(records)), lengths)
        pos = np.flatnonzero(x[:, 192] >= .0001)
        teacher3 = TEACHERS.predict(x[pos], np.bincount(group[pos], minlength=len(records)))
        confidence = teacher3.min(1)
        use = confidence >= .98
        save_npz(dest / 'owners.npz', ids=ids[pos][use], group=group[pos][use],
                 confidence=confidence[use])
        atomic_json(dest / 'records.json', records)
        return checkpoint(dest, ['owners.npz', 'records.json'], start=start, entities=len(records))
    finally:
        release_caches()


def combine(parts):
    data = {key: np.concatenate([z[key] for z in parts]) for key in parts[0]}
    for group, ids in [('group', 'ids'), ('ng', 'ni'), ('rg', 'ri'), ('ag', 'ai')]:
        data[group] = np.repeat(np.arange(len(parts)), [len(z[ids]) for z in parts])
    data['counts'] = np.array([len(z['ids']) for z in parts], dtype=np.int64)
    return data


def score_data(records, d):
    """Same raw recipe as the sealed secondary; preserve complete candidate groups."""
    from ensemble_predict import aligned_decision_score
    x, lengths = d['X'], d['counts']
    pos = np.flatnonzero(x[:, 192] >= .0001)
    t3 = TEACHERS.predict(x[pos], np.bincount(d['group'][pos], minlength=len(records)))
    t4 = np.column_stack([x[pos, 192], t3])
    champion = np.zeros(len(x), np.float32)
    if len(x):
        for weight, probability in [
            (.28125, REVERSE.predict_proba(x)[:, 1]),
            (.25, TEACHERS.neural.predict_grouped(x, lengths)),
            (.28125, OLD.predict_grouped(x[:, :192], lengths)),
            (.1875, TEACHERS.rich.predict_proba(x[:, :192])[:, 1]),
        ]:
            champion += weight * probability
    head = COUNTRY.predict_cached_gated(x[pos], d['ids'], lengths, pos, t4,
                                        x[:, 192], champion, [r['country'] for r in records])
    return ADAPTER.predict(
        reference_records=records, full_partner_ids=d['ids'], full_group=d['group'],
        country_probability=head['head'], champion_probability=champion,
        gated_position=pos, features272=x[pos], teacher_probability4=t4,
        candidate_records=[READER.record(str(pid)) for pid in d['ids'][pos]],
        novel229=d['nx'], novel_teacher3=d['nt'], novel_partner_ids=d['ni'], novel_group=d['ng'],
        full_candidate_counts=lengths, rescue_partner_ids=d['ri'], rescue_group=d['rg'],
        rescue_probability=d['rp'], address229=d['ax'], address_teacher3=d['at'],
        address_partner_ids=d['ai'], address_group=d['ag'],
        unknown_country_aligned_core_probability=aligned_decision_score(
            head['combined'], COUNTRY.threshold, THRESHOLDS[0]))


def scoring_batch(job):
    start, records, work = job
    dest = Path(work) / 'scores' / f'{start:09d}'
    dest.mkdir(parents=True, exist_ok=True)
    try:
        d = combine([RAW.extract(r) for r in records])
        result = score_data(records, d)
        arrays = {}
        for branch, ik, gk, probability, threshold in zip(
            BRANCHES, ('ids', 'ni', 'ri', 'ai'), ('group', 'ng', 'rg', 'ag'),
            (result['core_probability'], result['novel_probability'], d['rp'],
             result['address_probability']), THRESHOLDS):
            # Do NOT retain only locally selected edges: a different batch can
            # outbid them, tie them, or change which later branch may claim them.
            use = probability >= threshold
            arrays[branch + '_ids'] = d[ik][use]
            arrays[branch + '_rows'] = (d[gk][use] + start).astype(np.int64)
            arrays[branch + '_prob'] = probability[use]
        save_npz(dest / 'edges.npz', **arrays)
        temporary = dest / 'candidates.tsv.gz.tmp'
        with gzip.open(temporary, 'wt', newline='', compresslevel=1) as stream:
            writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
            for i, r in enumerate(records):
                pool = np.concatenate([d[k][d[g] == i] for k, g in
                                       [('ids', 'group'), ('ni', 'ng'), ('ri', 'rg'), ('ai', 'ag')]])
                if len(pool) != len(set(pool)):
                    raise ValueError('Duplicate candidate IDs within a reference')
                writer.writerow([r['entity_id'], ','.join(pool)])
        os.replace(temporary, dest / 'candidates.tsv.gz')
        return checkpoint(dest, ['edges.npz', 'candidates.tsv.gz'], start=start, entities=len(records))
    finally:
        release_caches()


def jobs(args):
    from common import rows, prepare
    source = rows(args.test)
    if args.limit:
        source = itertools.islice(source, args.limit)
    start = 0
    while True:
        raw = list(itertools.islice(source, args.batch_size))
        if not raw:
            return
        records = [{**prepare(r), 'raw_name': r['business_name'], 'raw_address': r['business_address']}
                   for r in raw]
        yield start, records, str(args.work)
        start += len(records)


def run_phase(args, total, phase, worker, owner_path=None):
    pending, exhausted = set(), False
    source = iter(jobs(args))
    started = time.monotonic()
    processed = 0
    with tqdm(total=total, desc=phase, unit='ref', dynamic_ncols=True) as bar:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'),
                                 initializer=initialize,
                                 initargs=(str(args.partners), str(args.references),
                                           args.device, owner_path)) as executor:
            while pending or not exhausted:
                disk_guard(args.work, args.min_free_gb)
                while not exhausted and len(pending) < args.workers * 2:
                    try:
                        job = next(source)
                    except StopIteration:
                        exhausted = True
                        break
                    done = completed(args.work / phase / f'{job[0]:09d}')
                    if done is not None:
                        if done['start'] != job[0] or done['entities'] != len(job[1]):
                            raise ValueError('Checkpoint reference count mismatch')
                        # Move the initial position without inflating measured speed.
                        bar.n += done['entities']
                        bar.last_print_n = bar.n
                        bar.refresh()
                    else:
                        pending.add(executor.submit(worker, job))
                if not pending:
                    continue
                ready, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for future in ready:
                    info = future.result()
                    processed += info['entities']
                    bar.update(info['entities'])
                elapsed = time.monotonic() - started
                rate = processed / elapsed if processed else None
                atomic_json(args.work / 'progress.json', {
                    'phase': phase, 'completed_references': bar.n, 'total_references': total,
                    'elapsed_seconds_this_session': elapsed, 'references_per_second': rate,
                    'phase_eta_seconds': (total - bar.n) / rate if rate else None,
                    'updated_at': time.time(), 'pid': os.getpid()})
            if bar.n != total:
                raise ValueError('Incomplete reference coverage')


def connect_work(path):
    db = sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=OFF')
    db.execute('PRAGMA synchronous=OFF')
    db.execute('PRAGMA cache_size=-32768')
    db.execute('PRAGMA temp_store=FILE')
    return db


def build_owners(args, total):
    output = args.work / 'owners.sqlite'
    marker = args.work / 'owners_complete.json'
    if marker.exists():
        info = json.loads(marker.read_text())
        if info['sha256'] != sha(output) or info['references'] != total:
            raise ValueError('Owner database changed')
        return
    temp = args.work / 'owners.tmp.sqlite'
    temp.unlink(missing_ok=True)
    with connect_work(temp) as db:
        db.execute('CREATE TABLE owners(partner TEXT PRIMARY KEY, reference TEXT NOT NULL, '
                   'confidence REAL NOT NULL, address TEXT NOT NULL) WITHOUT ROWID')
        count = 0
        with tqdm(total=total, desc='Build global owners', unit='ref', dynamic_ncols=True) as bar:
            for start, records, _ in jobs(args):
                disk_guard(args.work, args.min_free_gb)
                dest = args.work / 'owners' / f'{start:09d}'
                info = completed(dest)
                if info is None or json.loads((dest / 'records.json').read_text()) != records:
                    raise ValueError('Incomplete or misaligned owner shard')
                with np.load(dest / 'owners.npz') as z:
                    entries = [(str(pid), records[int(g)]['entity_id'], float(p), records[int(g)]['address'])
                               for pid, g, p in zip(z['ids'], z['group'], z['confidence'])]
                db.executemany('INSERT INTO owners VALUES(?,?,?,?) ON CONFLICT(partner) DO UPDATE SET '
                               'reference=excluded.reference,confidence=excluded.confidence,address=excluded.address '
                               'WHERE excluded.confidence>owners.confidence', entries)
                db.commit()
                count += len(records)
                bar.update(len(records))
        owners = db.execute('SELECT COUNT(*) FROM owners').fetchone()[0]
    db.close()
    if count != total:
        raise ValueError('Owner coverage mismatch')
    os.replace(temp, output)
    atomic_json(marker, {'references': total, 'owners': owners, 'sha256': sha(output),
                         'scope': 'This test cohort only; frozen teachers, no truth labels',
                         'tie_rule': 'Highest confidence; equal confidence keeps first input reference'})


def merge_edges(db, entries):
    """Track highest probability and its tie count across arbitrary batch boundaries."""
    db.executemany('INSERT INTO contenders VALUES(?,?,?,1) ON CONFLICT(partner) DO UPDATE SET '
                   'row_number=CASE WHEN excluded.probability>contenders.probability '
                   'THEN excluded.row_number ELSE contenders.row_number END, '
                   'ties=CASE WHEN excluded.probability>contenders.probability THEN 1 '
                   'WHEN excluded.probability=contenders.probability THEN contenders.ties+1 '
                   'ELSE contenders.ties END, '
                   'probability=MAX(contenders.probability,excluded.probability)', entries)


def resolve(args, total):
    temp = args.work / 'selected.tmp.sqlite'
    temp.unlink(missing_ok=True)
    db = connect_work(temp)
    db.execute('CREATE TABLE selected(partner TEXT PRIMARY KEY, row_number INTEGER NOT NULL, '
               'branch INTEGER NOT NULL) WITHOUT ROWID')
    db.execute('CREATE TABLE contenders(partner TEXT PRIMARY KEY, row_number INTEGER NOT NULL, '
               'probability REAL NOT NULL, ties INTEGER NOT NULL) WITHOUT ROWID')
    directories = [args.work / 'scores' / f'{start:09d}' for start in range(0, total, args.batch_size)]
    for branch, name in enumerate(BRANCHES):
        db.execute('DELETE FROM contenders')
        with tqdm(total=total, desc=f'Resolve {name}', unit='ref', dynamic_ncols=True) as bar:
            for dest in directories:
                disk_guard(args.work, args.min_free_gb)
                info = completed(dest)
                if info is None:
                    raise ValueError('Incomplete scored shard')
                with np.load(dest / 'edges.npz') as z:
                    merge_edges(db, ((str(pid), int(row), float(p)) for pid, row, p in
                                     zip(z[name + '_ids'], z[name + '_rows'], z[name + '_prob'])))
                db.commit()
                bar.update(info['entities'])
        # Rescue uses first-in-input ties. Core, novel, and address reject ties.
        condition = '' if name == 'rescue' else ' WHERE ties=1'
        db.execute('INSERT OR IGNORE INTO selected SELECT partner,row_number,? FROM contenders' + condition,
                   (branch,))
        db.commit()
    db.execute('DROP TABLE contenders')
    db.execute('CREATE INDEX selected_rows ON selected(row_number,partner)')
    db.commit()
    return db


def write_output(args, total, db):
    from common import rows
    out = args.work / 'output'
    out.mkdir(exist_ok=True)
    temp = out / 'matching_results.tsv.tmp'
    expected = rows(args.test)
    selected = iter(db.execute('SELECT row_number,partner FROM selected ORDER BY row_number,partner'))
    current = next(selected, None)
    count = matches = singletons = 0
    with temp.open('w', newline='') as stream, tqdm(total=total, desc='Write and check TSV',
                                                  unit='ref', dynamic_ncols=True) as bar:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(['source1_entity_id', 'matched_entity_ids'])
        for start in range(0, total, args.batch_size):
            disk_guard(args.work, args.min_free_gb)
            path = args.work / 'scores' / f'{start:09d}' / 'candidates.tsv.gz'
            with gzip.open(path, 'rt', newline='') as candidates:
                for reference, pool in csv.reader(candidates, delimiter='\t'):
                    raw = next(expected)
                    if reference != raw['entity_id']:
                        raise ValueError('Output references differ from test order')
                    chosen = []
                    while current is not None and current[0] == count:
                        chosen.append(current[1])
                        current = next(selected, None)
                    if not set(chosen) <= set(pool.split(',')):
                        raise ValueError('Prediction outside the retrieved candidate pool')
                    writer.writerow([reference, ','.join(chosen)])
                    count += 1
                    matches += len(chosen)
                    singletons += not chosen
                    bar.update(1)
    if count != total or current is not None or (not args.limit and next(expected, None) is not None):
        raise ValueError('Output coverage mismatch')
    # Independently parse the serialized TSV to verify schema, counts and order.
    with temp.open(newline='') as stream:
        reader = csv.reader(stream, delimiter='\t')
        if next(reader) != ['source1_entity_id', 'matched_entity_ids']:
            raise ValueError('Invalid output header')
        reread = 0
        expected = iter(itertools.islice(rows(args.test), total))
        for row, raw in itertools.zip_longest(reader, expected):
            if row is None or raw is None or len(row) != 2 or row[0] != raw['entity_id']:
                raise ValueError('Serialized TSV failed independent readback')
            reread += 1
    if reread != total:
        raise ValueError('Serialized TSV row count mismatch')
    result = {'status': 'PASS', 'entities': count, 'matches': matches, 'singletons': singletons,
              'matching_sha256': sha(temp), 'global_unique_ownership': True,
              'candidate_membership': 'PASS', 'reference_order_and_readback': 'PASS',
              'scope': 'SMOKE ONLY' if args.limit else 'FULL TEST',
              'model': 'missing_address_full_head_challenger', 'local_tuning_macro_f05': .9864703355603405,
              'test_accuracy': None}
    if not args.limit:
        from validate_official_matching import run
        tqdm.write('Running supplied official matching validator with ID checks...')
        official = run(DATA / 'utils/validate_submission.py', temp, args.test.parent)
        official['candidate_checks'] = 'Every selected ID checked against its retrieved pool during TSV assembly'
        atomic_json(out / 'official_validation.json', official)
        if official['status'] != 'PASS':
            raise ValueError(official)
    os.replace(temp, out / 'matching_results.tsv')
    atomic_json(out / 'validation.json', result)
    return result


def signature(args):
    contract = json.loads(CONTRACT.read_text())
    for key in ('primary_manifest', 'secondary_declaration'):
        info = contract[key]
        if sha(REPO / info['path']) != info['sha256']:
            raise ValueError(f'Frozen {key} changed')
    primary = json.loads((REPO / contract['primary_manifest']['path']).read_text())
    hashes = {**primary['assets_sha256'], **contract['shared_runtime_asset_hashes'],
              **contract['additional_and_wrapper_hashes']}
    for name, digest in tqdm(hashes.items(), desc='Verify frozen assets', unit='file', dynamic_ncols=True):
        if sha(REPO / name) != digest:
            raise ValueError(f'Frozen asset changed: {name}')
    # Include every imported model/map/normalization and current implementation.
    source = {}
    for directory in (REPO / 'experiments/v2/src', REPO / 'code/business_entity_resolution/src'):
        source.update({str(p.relative_to(REPO)): sha(p) for p in directory.glob('*.py')})
    indexes = {}
    for path in (args.partners, args.references):
        if not (path / 'complete.json').exists():
            raise ValueError(f'Index is incomplete: {path}')
        indexes[str(path)] = {p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                              for p in sorted(path.iterdir()) if p.is_file() and not p.name.startswith('.')}
        indexes[str(path)]['metadata_sha256'] = sha(path / 'meta.json')
    import torch
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Use --device cpu.')
    from importlib.metadata import version
    return {'model': 'missing_address_full_head_challenger', 'contract_sha256': sha(CONTRACT),
            'runner_sha256': sha(__file__), 'assets': hashes, 'source': source, 'indexes': indexes,
            'test': str(args.test), 'test_sha256': sha(args.test), 'batch_size': args.batch_size,
            'limit': args.limit, 'device': args.device, 'thresholds': THRESHOLDS,
            'versions': {p: version(p) for p in ('numpy', 'torch', 'xgboost', 'numba', 'tqdm')},
            'owner_scope': 'Complete requested test cohort only; no training/validation owner caches'}


def prepare_configuration(work, config, check_only=False):
    """Only bind a run once inference starts; an unused preflight is replaceable."""
    path = work / 'config.json'
    if path.exists():
        previous = json.loads(path.read_text())
        changed = sorted(key for key in previous.keys() | config.keys()
                         if previous.get(key) != config.get(key))
        if changed:
            # Fail closed even for partial shards or a failed run's state. The
            # legacy --check-only created only config.json and run.lock.
            payload = [p for p in work.iterdir() if p.name not in ('config.json', 'run.lock')]
            if payload:
                raise ValueError('Saved inference configuration changed: ' + ', '.join(changed)
                                 + '. Checkpoints preserved; restore the original settings '
                                 'or use a new --work directory.')
            tqdm.write('Unused preflight configuration can be replaced (changed: '
                       + ', '.join(changed) + '). No inference checkpoints exist.')
    if not check_only:
        atomic_json(path, config)


def main(args):
    os.chdir(REPO)
    args.work = args.work.resolve()
    for name in ('test', 'partners', 'references'):
        setattr(args, name, getattr(args, name).resolve())
    args.work.mkdir(parents=True, exist_ok=True)
    # flock is released by the OS on exit/crash; it cannot leave a stale PID lock.
    with (args.work / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another inference process already holds this work directory') from None
        config = json.loads(json.dumps(signature(args)))
        prepare_configuration(args.work, config, check_only=True)
        from common import rows
        total = sum(1 for _ in itertools.islice(rows(args.test), args.limit or None))
        if total == 0:
            raise ValueError('No test references')
        if args.limit and total != args.limit:
            raise ValueError('--limit exceeds input reference count')
        tqdm.write(f'{total:,} references; {args.work}; device={args.device}; workers={args.workers}. '
                   'ETAs are per phase and update after completed batches.')
        state = args.work / 'state.json'
        if state.exists():
            previous = json.loads(state.read_text())
            if previous['status'] in ('COMPLETE', 'SMOKE_COMPLETE'):
                output = args.work / 'output/matching_results.tsv'
                if sha(output) != previous['result']['matching_sha256']:
                    raise ValueError('Completed output was modified')
                tqdm.write(f'Already verified: {output}')
                return
        if args.check_only:
            tqdm.write(f'Preflight passed. Free disk: {shutil.disk_usage(args.work).free / 2**30:.2f} GiB; '
                       f'run requires at least {args.min_free_gb:g} GiB free. No inference started.')
            return
        started = time.time()
        prepare_configuration(args.work, config)
        atomic_json(state, {'status': 'RUNNING', 'pid': os.getpid(), 'started_at': started})
        try:
            disk_guard(args.work, args.min_free_gb)
            run_phase(args, total, 'owners', owner_batch)
            build_owners(args, total)
            run_phase(args, total, 'scores', scoring_batch, str(args.work / 'owners.sqlite'))
            db = resolve(args, total)
            try:
                result = write_output(args, total, db)
            finally:
                db.close()
            result['seconds_this_invocation'] = time.time() - started
            atomic_json(state, {'status': 'SMOKE_COMPLETE' if args.limit else 'COMPLETE',
                                'result': result, 'finished_at': time.time()})
            tqdm.write(f"Verified TSV: {args.work / 'output/matching_results.tsv'}")
        except BaseException as error:
            atomic_json(state, {'status': 'FAILED', 'error': repr(error), 'updated_at': time.time()})
            raise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--work', type=Path, default=REPO / 'submissions/run_986470_challenger/full')
    parser.add_argument('--test', type=Path, default=DATA / 'dataset/test/test_source1.tsv')
    parser.add_argument('--partners', type=Path, default=ASSETS / 'test_rich_alias501')
    parser.add_argument('--references', type=Path, default=ASSETS / 'reference_test_alias501')
    parser.add_argument('--workers', type=int, default=4, help='Concurrent batch workers (default: 4)')
    parser.add_argument('--batch-size', type=int, default=100)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--limit', type=int, default=0, help='Smoke-test prefix only; 0 means all references')
    parser.add_argument('--min-free-gb', type=float, default=3, help='Stop below this many free GiB (default: 3)')
    parser.add_argument('--check-only', action='store_true', help='Verify frozen files and input configuration; do not infer')
    args = parser.parse_args()
    if args.workers < 1 or args.batch_size < 1 or args.limit < 0 or args.min_free_gb < 0:
        parser.error('workers/batch-size must be positive; limit/min-free-gb must be nonnegative')
    return args


if __name__ == '__main__':
    main(parse_args())
