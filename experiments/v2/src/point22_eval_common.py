"""Shared evaluation harness for Point 22 feature-family ablations
(`point22_eval_ann_evidence.py`, `point22_eval_pairwise_evidence.py`, ...).

One protocol, reused rather than re-implemented per experiment, so results
across experiments stay comparable:
  * 5-fold GroupKFold by S1 entity -> out-of-fold probabilities; a fresh
    XGBoost per fold, fixed hyperparameters and seed.
  * Entity-level macro F0.5 with the challenge's exact per-entity rule
    (`common.f05`: empty truth scores 1 iff nothing predicted).
  * Fold k's decision threshold is chosen on the OTHER folds' out-of-fold
    predictions only, then applied to fold k.
  * Paired bootstrap over S1 entities for every delta.
"""
import time

import numpy as np
import xgboost as xgb
from sklearn.model_selection import GroupKFold

from common import prepare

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


def assign_folds(query_ids, blocks_x, y, qidx, folds_n):
    """GroupKFold by S1 entity; queries with zero candidates get spread evenly
    across folds (they can't appear in any split) so every query is still scored."""
    folds = list(GroupKFold(n_splits=folds_n).split(blocks_x, y, qidx))
    fold_of_query = np.full(len(query_ids), -1)
    for k, (_, test) in enumerate(folds):
        fold_of_query[np.unique(qidx[test])] = k
    unassigned = np.flatnonzero(fold_of_query < 0)
    fold_of_query[unassigned] = np.arange(len(unassigned)) % folds_n
    return folds, fold_of_query


def run_config(X, y, folds, qidx, true_counts, fold_of_query):
    """Trains one fresh XGBoost per fold (out-of-fold predictions), then scores.
    Returns (f05_per_query, oof_probabilities, summary_dict)."""
    oof = np.zeros(len(y), np.float32)
    for train, test in folds:
        model = xgb.XGBClassifier(**XGB_PARAMS)
        model.fit(X[train], y[train])
        oof[test] = model.predict_proba(X[test])[:, 1]
    f05, tp, predicted, chosen = evaluate(oof, y, qidx, true_counts, fold_of_query)
    buckets = np.array([bucket(int(c)) for c in true_counts])
    from sklearn.metrics import average_precision_score, roc_auc_score
    summary = {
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
    return f05, oof, summary


def extract_pairs(retriever, query_ids, query_rows, truth, per_query_extra=None, progress_every=500):
    """Runs the unmodified production retriever once per query and collects
    the existing 192-dim feature block ('X') plus whatever `per_query_extra`
    returns for each query's candidates.

    per_query_extra(q, r, candidates, originals) -> {block_name: 2D array},
    aligned row-for-row with `candidates` (BM25 order); may return {} to add
    no extra evidence for a query. `r` is the query record in the existing
    pipeline's shape ({**common.prepare(row), raw_name, raw_address});
    `originals`/`candidates` are `FastRichRetriever.extract`'s own output
    (list of (candidate_dict, ranks) / candidate_dict).

    Returns (blocks, y, qidx, cand_ids, cand_names): `blocks['X']` and any
    extra block are stacked to shape (n_pairs, dim); `y`/`qidx` are aligned
    with them; `cand_ids`/`cand_names` are plain lists for error analysis.
    """
    blocks, extra_blocks = {'X': []}, {}
    y, qidx, cand_ids, cand_names = [], [], [], []
    t0 = time.time()
    for q, (qid, row) in enumerate(zip(query_ids, query_rows)):
        r = {**prepare(row), 'raw_name': row['business_name'], 'raw_address': row['business_address']}
        originals, x = retriever.extract(r)
        if not originals:
            continue
        candidates = [c for c, _ in originals]
        blocks['X'].append(np.asarray(x, np.float32).reshape(-1, 192))
        if per_query_extra:
            for name, values in per_query_extra(q, r, candidates, originals).items():
                extra_blocks.setdefault(name, []).append(values)
        for c in candidates:
            y.append(c['entity_id'] in truth[qid])
            qidx.append(q)
            cand_ids.append(c['entity_id'])
            cand_names.append(c['raw_name'])
        if (q + 1) % progress_every == 0:
            print(f'extracted {q + 1}/{len(query_ids)} queries, {len(y)} pairs, {time.time() - t0:.0f}s', flush=True)
    blocks.update(extra_blocks)
    blocks = {k: np.vstack(v) for k, v in blocks.items()}
    return blocks, np.asarray(y), np.asarray(qidx), cand_ids, cand_names


def changed_entity_examples(query_rows, query_ids, cand_ids, cand_names, qidx, truth,
                            f05_a, f05_b, p_a, p_b, thr_a, thr_b, fold_of_query, limit=6):
    """Which S1 entities changed between two configs, with the candidates each
    one added/dropped at its own fold threshold (Section 19 error analysis)."""
    changed = {'improved': int((f05_b > f05_a + 1e-9).sum()), 'worsened': int((f05_b < f05_a - 1e-9).sum()),
               'unchanged': int((np.abs(f05_b - f05_a) <= 1e-9).sum()), 'examples': {'improved': [], 'worsened': []}}
    for kind, mask in (('improved', f05_b > f05_a + 1e-9), ('worsened', f05_b < f05_a - 1e-9)):
        for q in np.flatnonzero(mask)[:limit]:
            rows_q = np.flatnonzero(qidx == q)
            k = int(fold_of_query[q])
            sel_a = {cand_ids[i] for i in rows_q if p_a[i] >= thr_a[k]}
            sel_b = {cand_ids[i] for i in rows_q if p_b[i] >= thr_b[k]}
            name_of = {cand_ids[i]: cand_names[i] for i in rows_q}
            t = truth[query_ids[q]]
            changed['examples'][kind].append({
                's1': [query_rows[q]['business_name'], query_rows[q]['business_address']],
                'f05_A': round(float(f05_a[q]), 3), 'f05_B': round(float(f05_b[q]), 3),
                'added_by_B': [[c, name_of[c], c in t] for c in sorted(sel_b - sel_a)],
                'dropped_by_B': [[c, name_of[c], c in t] for c in sorted(sel_a - sel_b)],
            })
    return changed
