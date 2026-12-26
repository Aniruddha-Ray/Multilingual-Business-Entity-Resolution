#!/usr/bin/env python3
"""Controlled ablation: do the Phase 2 address/numeric/missingness pairwise
features add information beyond the leader's existing 192 features?

Same protocol as `point22_eval_ann_evidence.py` (see `point22_eval_common.py`
for the shared harness), so results are directly comparable: 5-fold GroupKFold
by S1 entity, out-of-fold thresholds, exact per-entity F0.5, paired bootstrap.
Same default seed/sample/distractor sizes as that experiment too, so this run
reuses its cached haystack index and its 'A_existing192' baseline numbers are
the same experiment, not a re-estimate.

Candidates come only from the unmodified production retriever
(`FastRichRetriever.extract`). This experiment adds no candidates and changes
no retrieval; it only asks whether `point22_pairwise_features.pairwise_features`
(so far checked only on synthetic examples) carries real signal on real data.

Two treatment blocks, split because the brief asked specifically about
address/numeric/missingness, and because name-alias effects are a different
hypothesis (already probed indirectly by the SVD-similarity experiment):
  ADDR_NUM  the 19 address+numeric+missingness columns (address junk flags,
            junk-cleaned similarity, the MISSING/MATCHING/CONFLICTING
            one-hot, unit/house number presence+agreement+conflict) --
            everything in `point22_pairwise_features.FEATURE_NAMES` that
            doesn't start with 'name_'.
  FULL      ADDR_NUM plus the 13 name-alias/prefix/suffix/missingness columns
            (the complete Phase 2 feature set), reported for reference only.

Example:
    python point22_eval_pairwise_evidence.py --data ".../student_resource/dataset" \\
        --sample-s1 5000 --distractors 1000000 --seed 31
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import psutil
import xgboost as xgb

from point22_eval_common import (
    assign_folds, bootstrap_delta, changed_entity_examples, extract_pairs, run_config,
)
from point22_haystack import build_haystack
from point22_pairwise_features import FEATURE_NAMES as PAIRWISE_NAMES
from point22_pairwise_features import pairwise_features
from fast_rich_matcher import FastRichRetriever

ASSETS = Path('experiments/v2/artifacts')
ADDR_NUM_INDEX = [i for i, name in enumerate(PAIRWISE_NAMES) if not name.startswith('name_')]
ADDR_NUM_NAMES = [PAIRWISE_NAMES[i] for i in ADDR_NUM_INDEX]


def make_extractor():
    def per_query_extra(q, r, candidates, originals):
        rows = np.asarray([pairwise_features(r, c) for c in candidates], np.float32)
        return {'PAIRWISE_FULL': rows, 'PAIRWISE_ADDR_NUM': rows[:, ADDR_NUM_INDEX]}
    return per_query_extra


def address_numeric_diagnostics(pairwise_addr_num, y):
    """Distribution of the new evidence among TRUE pairs vs all pairs --
    independent of the F0.5 ablation: how often is this evidence even present?"""
    idx = {name: i for i, name in enumerate(ADDR_NUM_NAMES)}

    def rate(mask, name):
        return round(float(pairwise_addr_num[mask, idx[name]].mean()), 4) if mask.any() else None

    out = {}
    for label, mask in (('all_pairs', np.ones(len(y), bool)), ('true_pairs', y.astype(bool))):
        out[label] = {
            'n': int(mask.sum()),
            'address_state_missing': rate(mask, 'address_state_missing'),
            'address_state_matching': rate(mask, 'address_state_matching'),
            'address_state_conflicting': rate(mask, 'address_state_conflicting'),
            'either_address_junk': round(float(np.maximum(pairwise_addr_num[mask, idx['address_a_junk']],
                                                          pairwise_addr_num[mask, idx['address_b_junk']]).mean()), 4) if mask.any() else None,
            'unit_number_present_both_sides': rate(mask, 'unit_number_a_present'),  # present_a; a/b symmetric in expectation
            'unit_number_agreement_rate_when_both_present': None,
            'house_number_present_both_sides': rate(mask, 'house_number_a_present'),
            'house_number_agreement_rate_when_both_present': None,
        }
        both_unit = mask & (pairwise_addr_num[:, idx['unit_number_a_present']] > 0) & (pairwise_addr_num[:, idx['unit_number_b_present']] > 0)
        if both_unit.any():
            out[label]['unit_number_agreement_rate_when_both_present'] = round(
                float(pairwise_addr_num[both_unit, idx['unit_number_agreement']].mean()), 4)
        both_house = mask & (pairwise_addr_num[:, idx['house_number_a_present']] > 0) & (pairwise_addr_num[:, idx['house_number_b_present']] > 0)
        if both_house.any():
            out[label]['house_number_agreement_rate_when_both_present'] = round(
                float(pairwise_addr_num[both_house, idx['house_number_agreement']].mean()), 4)
    return out


def f05_by_address_state(f05, oof, qidx, y, pairwise_addr_num, thresholds_by_fold, fold_of_query):
    """For each S1 entity, the address_state of its highest-address-similarity
    TRUE candidate (if any) -- does the new evidence help differently for
    entities whose true match has a conflicting vs. missing vs. matching address?"""
    idx = {name: i for i, name in enumerate(ADDR_NUM_NAMES)}
    state_of_query = {}
    for q in np.unique(qidx):
        rows_q = np.flatnonzero((qidx == q) & y.astype(bool))
        if len(rows_q) == 0:
            continue
        best = rows_q[np.argmax(pairwise_addr_num[rows_q, idx['address_state_matching']] -
                                pairwise_addr_num[rows_q, idx['address_state_conflicting']])]
        for state in ('missing', 'matching', 'conflicting'):
            if pairwise_addr_num[best, idx[f'address_state_{state}']] > 0:
                state_of_query[q] = state
                break
    out = {}
    for state in ('missing', 'matching', 'conflicting'):
        qs = np.array([q for q, s in state_of_query.items() if s == state])
        out[state] = {'entities': int(len(qs)), 'macro_f05': round(float(f05[qs].mean()), 5) if len(qs) else None}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--sample-s1', type=int, default=5000)
    parser.add_argument('--distractors', type=int, default=1_000_000)
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--work', type=Path, default=ASSETS / 'point22_phase5')
    parser.add_argument('--out', type=Path, default=ASSETS / 'point22_pairwise_evidence')
    args = parser.parse_args()
    process = psutil.Process()
    timing = {}
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    truth, s1, pool, index_dir = build_haystack(args.data, args.sample_s1, args.distractors, args.seed, args.work)
    timing['sample_and_index_seconds'] = round(time.time() - t0, 1)
    query_ids = [i for i in truth if i in s1]
    query_rows = [s1[i] for i in query_ids]
    print(f'haystack={len(pool)} queries={len(query_ids)}', flush=True)

    retriever = FastRichRetriever(str(index_dir))
    t0 = time.time()
    blocks, y, qidx, cand_ids, cand_names = extract_pairs(retriever, query_ids, query_rows, truth, make_extractor())
    timing['extract_seconds'] = round(time.time() - t0, 1)
    true_counts = np.array([len(truth[qid]) for qid in query_ids], dtype=float)

    frozen = xgb.XGBClassifier(n_jobs=8, device='cpu')
    frozen.load_model(ASSETS / 'rich_depth8' / 'validation_model.json')
    blocks['FROZEN'] = frozen.predict_proba(blocks['X'])[:, 1:2].astype(np.float32)

    configs = {
        'A_existing192': ['X'],
        'B_+address_numeric': ['X', 'PAIRWISE_ADDR_NUM'],
        'C_+address_numeric+name_alias': ['X', 'PAIRWISE_FULL'],
        'S1_existing192+frozen(secondary)': ['X', 'FROZEN'],
        'S2_B+frozen(secondary)': ['X', 'PAIRWISE_ADDR_NUM', 'FROZEN'],
    }
    folds, fold_of_query = assign_folds(query_ids, blocks['X'], y, qidx, args.folds)

    results, per_query, timing['train_seconds'] = {}, {}, {}
    for name, parts in configs.items():
        t0 = time.time()
        X = np.hstack([blocks[p] for p in parts])
        f05, oof, summary = run_config(X, y, folds, qidx, true_counts, fold_of_query)
        per_query[name] = (f05, oof)
        results[name] = summary
        timing['train_seconds'][name] = round(time.time() - t0, 1)
        print(f"{name:34} feats={summary['features']:4} F0.5={summary['macro_f05']:.5f} "
              f"P={summary['precision']:.4f} R={summary['recall']:.4f} "
              f"AP={summary['pair_average_precision']:.4f}", flush=True)

    rng = np.random.default_rng(0)
    base = per_query['A_existing192'][0]
    deltas = {name: bootstrap_delta(base, f05, rng) for name, (f05, _) in per_query.items() if name != 'A_existing192'}
    deltas['C_vs_B(name_alias over addr_num)'] = bootstrap_delta(
        per_query['B_+address_numeric'][0], per_query['C_+address_numeric+name_alias'][0], rng)

    changed = changed_entity_examples(
        query_rows, query_ids, cand_ids, cand_names, qidx, truth,
        per_query['A_existing192'][0], per_query['B_+address_numeric'][0],
        per_query['A_existing192'][1], per_query['B_+address_numeric'][1],
        results['A_existing192']['thresholds_by_fold'], results['B_+address_numeric']['thresholds_by_fold'],
        fold_of_query)

    diagnostics = address_numeric_diagnostics(blocks['PAIRWISE_ADDR_NUM'], y)
    by_state = f05_by_address_state(per_query['B_+address_numeric'][0], per_query['B_+address_numeric'][1],
                                    qidx, y, blocks['PAIRWISE_ADDR_NUM'],
                                    results['B_+address_numeric']['thresholds_by_fold'], fold_of_query)
    by_state_baseline = f05_by_address_state(per_query['A_existing192'][0], per_query['A_existing192'][1],
                                             qidx, y, blocks['PAIRWISE_ADDR_NUM'],
                                             results['A_existing192']['thresholds_by_fold'], fold_of_query)

    report = {
        'experiment_id': 'EXP-PAIRWISE-EVIDENCE',
        'config': {'sample_s1': args.sample_s1, 'distractors': args.distractors, 'seed': args.seed,
                   'folds': args.folds, 'retriever': 'FastRichRetriever (unmodified production class)'},
        'feature_blocks': {'PAIRWISE_ADDR_NUM': ADDR_NUM_NAMES, 'PAIRWISE_FULL': PAIRWISE_NAMES},
        'haystack_documents': len(pool), 'queries': len(query_ids), 'pairs': int(len(y)),
        'positive_pairs': int(y.sum()), 'true_edges': int(true_counts.sum()),
        'candidate_recall_ceiling': round(float(y.sum() / true_counts.sum()), 5),
        'results': results, 'macro_f05_deltas_vs_A_unless_named': deltas,
        'changed_entities_A_to_B': changed,
        'address_numeric_evidence_prevalence': diagnostics,
        'macro_f05_by_true_match_address_state': {'config_B_addr_num': by_state, 'config_A_baseline': by_state_baseline},
        'timing': timing, 'rss_mb': round(process.memory_info().rss / 1e6, 1),
    }
    out = args.out / f'exp_pairwise_evidence_s{args.seed}_n{args.sample_s1}_d{args.distractors}.json'
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: report[k] for k in (
        'pairs', 'positive_pairs', 'candidate_recall_ceiling', 'macro_f05_deltas_vs_A_unless_named',
        'address_numeric_evidence_prevalence', 'macro_f05_by_true_match_address_state', 'timing', 'rss_mb')}, indent=2))
    print(f'changed entities A->B: improved={changed["improved"]} worsened={changed["worsened"]} '
          f'unchanged={changed["unchanged"]}')
    print(f'full report: {out}')


if __name__ == '__main__':
    main()
