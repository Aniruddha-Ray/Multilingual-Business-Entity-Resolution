#!/usr/bin/env python3
"""Controlled ablation: does ANN evidence on EXISTING BM25 candidates add
information beyond the leader's existing features?

Candidates come only from the unmodified production retriever
(`FastRichRetriever.extract`, which also yields the existing 192-dim feature
block). ANN never adds candidates. For every candidate we add:
  SIM    Phase 3 SVD cosines (name / address / combined)
  POOL   pool-local rank + gap-to-best per cosine (cheap, no global index)
  GLOBAL ANN provenance from a corpus-wide exact ANN search (expensive)

Protocol (identical for every config):
  * 5-fold GroupKFold by S1 entity -> out-of-fold probabilities;
    a fresh XGBoost per fold, fixed hyperparameters and seed.
  * Entity-level macro F0.5 with the challenge's exact per-entity rule
    (`common.f05`: empty truth scores 1 iff nothing predicted). Truth is the
    full ground-truth set, so matches BM25 never retrieved count as misses.
  * Fold k's decision threshold is chosen on the OTHER folds' out-of-fold
    predictions only, then applied to fold k.
  * Paired bootstrap over S1 entities for every delta.

Secondary configs add the frozen first-stage scorer `rich_depth8`'s
probability. That model was trained on train-split rows, so its score may be
in-sample for these S1 rows; those configs are reported separately and are
not used for the decision.

This is a proxy (a single fresh XGBoost, not the frozen teacher ensemble /
graph / decoder, and a 1M-row haystack, not ~10M), so it measures whether
the evidence carries new signal, not the final leaderboard delta.

Example:
    python point22_eval_ann_evidence.py --data ".../student_resource/dataset" \\
        --spaces experiments/v2/artifacts/point22_svd --sample-s1 5000 --distractors 1000000 --seed 31
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import psutil
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from common import prepare
from fast_rich_matcher import FastRichRetriever
from point22_ann_evidence import (
    GLOBAL_FEATURE_NAMES, POOL_FEATURE_NAMES, global_features, similarity_and_pool_features,
)
from point22_ann_retrieval import ADDRESS_K, NAME_K
from point22_haystack import build_ann_index, build_haystack, query_ann
from point22_svd_embeddings import FEATURE_NAMES as SIM_FEATURE_NAMES
from point22_svd_embeddings import SVDSpaces

ASSETS = Path('experiments/v2/artifacts')
XGB_PARAMS = dict(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
                  tree_method='hist', random_state=0, n_jobs=8)
THRESHOLDS = np.round(np.linspace(0.05, 0.95, 91), 4)


def bucket(n):
    return 'zero' if n == 0 else 'one' if n == 1 else 'multi'


def per_entity_f05(p, y, qidx, true_counts, threshold):
    """Vectorized `common.f05` for every S1 entity at one threshold."""
    pred = p >= threshold
    n = len(true_counts)
    tp = np.bincount(qidx, weights=pred & y, minlength=n)
    predicted = np.bincount(qidx, weights=pred, minlength=n)
    with np.errstate(divide='ignore', invalid='ignore'):
        score = 1.25 * tp / (0.25 * true_counts + predicted)
    return np.where(true_counts == 0, (predicted == 0).astype(float), score), tp, predicted


def evaluate(p, y, qidx, true_counts, fold_of_query):
    """Fold-honest thresholds: fold k's threshold maximizes macro F0.5 on the other folds."""
    scores_by_t = [per_entity_f05(p, y, qidx, true_counts, t) for t in THRESHOLDS]
    f05 = np.empty(len(true_counts))
    tp = np.empty(len(true_counts))
    predicted = np.empty(len(true_counts))
    chosen = {}
    for k in np.unique(fold_of_query):
        others = fold_of_query != k
        best = int(np.argmax([s[0][others].mean() for s in scores_by_t]))
        chosen[int(k)] = float(THRESHOLDS[best])
        here = ~others
        f05[here], tp[here], predicted[here] = (a[here] for a in scores_by_t[best])
    return f05, tp, predicted, chosen


def bootstrap_delta(a, b, rng, n=1000):
    idx = rng.integers(0, len(a), size=(n, len(a)))
    deltas = (b[idx] - a[idx]).mean(axis=1)
    return {'delta': round(float((b - a).mean()), 5),
            'ci95': [round(float(np.percentile(deltas, 2.5)), 5), round(float(np.percentile(deltas, 97.5)), 5)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--spaces', type=Path, required=True)
    parser.add_argument('--sample-s1', type=int, default=5000)
    parser.add_argument('--distractors', type=int, default=1_000_000)
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--work', type=Path, default=ASSETS / 'point22_phase5')
    parser.add_argument('--out', type=Path, default=ASSETS / 'point22_ann_evidence')
    args = parser.parse_args()
    process = psutil.Process()
    timing = {}
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    truth, s1, pool, index_dir = build_haystack(args.data, args.sample_s1, args.distractors, args.seed, args.work)
    timing['sample_and_index_seconds'] = round(time.time() - t0, 1)
    t0 = time.time()
    spaces = SVDSpaces.load(args.spaces)
    ann = build_ann_index(pool, spaces)
    query_ids = [i for i in truth if i in s1]
    query_rows = [s1[i] for i in query_ids]
    ann_hits, _ = query_ann(ann, spaces, query_rows, NAME_K, ADDRESS_K)
    del ann
    timing['ann_seconds'] = round(time.time() - t0, 1)
    print(f'haystack={len(pool)} queries={len(query_ids)}', flush=True)

    retriever = FastRichRetriever(str(index_dir))
    blocks = {'X': [], 'SIM': [], 'POOL': [], 'GLOBAL': []}
    y, qidx, cand_ids, cand_names = [], [], [], []
    t0 = time.time()
    for q, (qid, row) in enumerate(zip(query_ids, query_rows)):
        r = {**prepare(row), 'raw_name': row['business_name'], 'raw_address': row['business_address']}
        originals, x = retriever.extract(r)
        if not originals:
            continue
        candidates = [c for c, _ in originals]
        similarity, pool_block = similarity_and_pool_features(r, candidates, spaces)
        blocks['X'].append(np.asarray(x, np.float32).reshape(-1, 192))
        blocks['SIM'].append(similarity)
        blocks['POOL'].append(pool_block)
        blocks['GLOBAL'].append(np.asarray([global_features(ranks, ann_hits[q].get(c['entity_id']))
                                            for c, ranks in originals], np.float32))
        for c in candidates:
            y.append(c['entity_id'] in truth[qid])
            qidx.append(q)
            cand_ids.append(c['entity_id'])
            cand_names.append(c['raw_name'])
        if (q + 1) % 500 == 0:
            print(f'extracted {q + 1}/{len(query_ids)} queries, {len(y)} pairs, {time.time() - t0:.0f}s', flush=True)
    timing['extract_seconds'] = round(time.time() - t0, 1)
    blocks = {k: np.vstack(v) for k, v in blocks.items()}
    y, qidx = np.asarray(y), np.asarray(qidx)
    true_counts = np.array([len(truth[qid]) for qid in query_ids], dtype=float)

    frozen = xgb.XGBClassifier(n_jobs=8, device='cpu')
    frozen.load_model(ASSETS / 'rich_depth8' / 'validation_model.json')
    blocks['FROZEN'] = frozen.predict_proba(blocks['X'])[:, 1:2].astype(np.float32)

    configs = {
        'A_existing192': ['X'],
        'B_+sim': ['X', 'SIM'],
        'C_+sim+pool': ['X', 'SIM', 'POOL'],
        'D_+sim+pool+global': ['X', 'SIM', 'POOL', 'GLOBAL'],
        'E_+sim+global': ['X', 'SIM', 'GLOBAL'],
        'S1_existing192+frozen(secondary)': ['X', 'FROZEN'],
        'S2_D+frozen(secondary)': ['X', 'SIM', 'POOL', 'GLOBAL', 'FROZEN'],
    }
    folds = list(GroupKFold(n_splits=args.folds).split(blocks['X'], y, qidx))
    fold_of_query = np.full(len(query_ids), -1)
    for k, (_, test) in enumerate(folds):
        fold_of_query[np.unique(qidx[test])] = k
    # queries with no candidates: spread across folds so every query is evaluated
    unassigned = np.flatnonzero(fold_of_query < 0)
    fold_of_query[unassigned] = np.arange(len(unassigned)) % args.folds

    results, per_query, timing['train_seconds'] = {}, {}, {}
    for name, parts in configs.items():
        t0 = time.time()
        X = np.hstack([blocks[p] for p in parts])
        oof = np.zeros(len(y), np.float32)
        for train, test in folds:
            model = xgb.XGBClassifier(**XGB_PARAMS)
            model.fit(X[train], y[train])
            oof[test] = model.predict_proba(X[test])[:, 1]
        f05, tp, predicted, chosen = evaluate(oof, y, qidx, true_counts, fold_of_query)
        per_query[name] = (f05, oof)
        buckets = np.array([bucket(int(c)) for c in true_counts])
        results[name] = {
            'features': int(X.shape[1]),
            'macro_f05': round(float(f05.mean()), 5),
            'precision': round(float(tp.sum() / max(1, predicted.sum())), 5),
            'recall': round(float(tp.sum() / true_counts.sum()), 5),
            'predicted_matches': int(predicted.sum()),
            'pair_average_precision': round(float(average_precision_score(y, oof)), 5),
            'pair_roc_auc': round(float(roc_auc_score(y, oof)), 5),
            'thresholds_by_fold': chosen,
            'macro_f05_by_bucket': {b: round(float(f05[buckets == b].mean()), 5) for b in ('zero', 'one', 'multi')},
        }
        timing['train_seconds'][name] = round(time.time() - t0, 1)
        print(f"{name:34} feats={X.shape[1]:4} F0.5={results[name]['macro_f05']:.5f} "
              f"P={results[name]['precision']:.4f} R={results[name]['recall']:.4f} "
              f"AP={results[name]['pair_average_precision']:.4f}", flush=True)

    rng = np.random.default_rng(0)
    base = per_query['A_existing192'][0]
    deltas = {name: bootstrap_delta(base, f05, rng) for name, (f05, _) in per_query.items() if name != 'A_existing192'}
    deltas['D_vs_C(global over pool)'] = bootstrap_delta(per_query['C_+sim+pool'][0], per_query['D_+sim+pool+global'][0], rng)
    deltas['C_vs_B(pool over sim)'] = bootstrap_delta(per_query['B_+sim'][0], per_query['C_+sim+pool'][0], rng)

    # Error analysis (Section 19): which S1 entities changed between A and D.
    a_f, d_f = per_query['A_existing192'][0], per_query['D_+sim+pool+global'][0]
    changed = {'improved': int((d_f > a_f + 1e-9).sum()), 'worsened': int((d_f < a_f - 1e-9).sum()),
               'unchanged': int((np.abs(d_f - a_f) <= 1e-9).sum()), 'examples': {'improved': [], 'worsened': []}}
    thr_a, thr_d = results['A_existing192']['thresholds_by_fold'], results['D_+sim+pool+global']['thresholds_by_fold']
    pa, pd = per_query['A_existing192'][1], per_query['D_+sim+pool+global'][1]
    for kind, mask in (('improved', d_f > a_f + 1e-9), ('worsened', d_f < a_f - 1e-9)):
        for q in np.flatnonzero(mask)[:6]:
            rows_q = np.flatnonzero(qidx == q)
            k = int(fold_of_query[q])
            sel_a = {cand_ids[i] for i in rows_q if pa[i] >= thr_a[k]}
            sel_d = {cand_ids[i] for i in rows_q if pd[i] >= thr_d[k]}
            name_of = {cand_ids[i]: cand_names[i] for i in rows_q}
            t = truth[query_ids[q]]
            changed['examples'][kind].append({
                's1': [query_rows[q]['business_name'], query_rows[q]['business_address']],
                'f05_A': round(float(a_f[q]), 3), 'f05_D': round(float(d_f[q]), 3),
                'added_by_D': [[c, name_of[c], c in t] for c in sorted(sel_d - sel_a)],
                'dropped_by_D': [[c, name_of[c], c in t] for c in sorted(sel_a - sel_d)],
            })

    report = {
        'experiment_id': 'EXP-ANN-EVIDENCE',
        'config': {'sample_s1': args.sample_s1, 'distractors': args.distractors, 'seed': args.seed,
                   'folds': args.folds, 'xgb_params': XGB_PARAMS, 'ann_k': [NAME_K, ADDRESS_K],
                   'retriever': 'FastRichRetriever (unmodified production class)'},
        'feature_blocks': {'SIM': SIM_FEATURE_NAMES, 'POOL': POOL_FEATURE_NAMES, 'GLOBAL': GLOBAL_FEATURE_NAMES},
        'haystack_documents': len(pool), 'queries': len(query_ids), 'pairs': int(len(y)),
        'positive_pairs': int(y.sum()), 'true_edges': int(true_counts.sum()),
        'candidate_recall_ceiling': round(float(y.sum() / true_counts.sum()), 5),
        'results': results, 'macro_f05_deltas_vs_A_unless_named': deltas,
        'changed_entities_A_to_D': changed,
        'timing': timing, 'rss_mb': round(process.memory_info().rss / 1e6, 1),
    }
    out = args.out / f'exp_ann_evidence_s{args.seed}_n{args.sample_s1}_d{args.distractors}.json'
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('pairs', 'positive_pairs', 'candidate_recall_ceiling',
                                             'macro_f05_deltas_vs_A_unless_named', 'timing', 'rss_mb')}, indent=2))
    print(f'changed entities A->D: improved={changed["improved"]} worsened={changed["worsened"]} '
          f'unchanged={changed["unchanged"]}')
    print(f'full report: {out}')


if __name__ == '__main__':
    main()
