#!/usr/bin/env python3
"""Diagnose a single S1 entity's retrieval/scoring behavior against a cached
Point 22 haystack: was each true match retrieved by the unmodified production
retriever, what does the frozen `rich_depth8` score give it, and what do the
new evidence features (name_alias, address state, unit/house number) say
about the pair? Answers "retrieval problem vs. representation/scoring problem
vs. threshold problem" for one entity without changing anything.

Example:
    python point22_diagnose_entity.py --data ".../student_resource/dataset" \\
        --seed 31 --sample-s1 5000 --distractors 1000000 --name "White It Pvt Ltd"
"""
import argparse
from pathlib import Path

import numpy as np
import xgboost as xgb

from common import prepare
from fast_rich_matcher import FastRichRetriever
from point22_haystack import build_haystack
from point22_pairwise_features import FEATURE_NAMES as PAIRWISE_NAMES
from point22_pairwise_features import pairwise_features

ASSETS = Path('experiments/v2/artifacts')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--sample-s1', type=int, default=5000)
    parser.add_argument('--distractors', type=int, default=1_000_000)
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--work', type=Path, default=ASSETS / 'point22_phase5')
    parser.add_argument('--name', required=True, help='Exact business_name to find among sampled S1 rows')
    args = parser.parse_args()

    truth, s1, pool, index_dir = build_haystack(args.data, args.sample_s1, args.distractors, args.seed, args.work)
    matches = [qid for qid, row in s1.items() if row['business_name'] == args.name]
    if not matches:
        print(f'{args.name!r} not found among the {len(s1)} sampled S1 rows for this seed/size.')
        return
    frozen = xgb.XGBClassifier(n_jobs=1, device='cpu')
    frozen.load_model(ASSETS / 'rich_depth8' / 'validation_model.json')
    retriever = FastRichRetriever(str(index_dir))

    for qid in matches:
        row = s1[qid]
        r = {**prepare(row), 'raw_name': row['business_name'], 'raw_address': row['business_address']}
        originals, x = retriever.extract(r)
        x = np.asarray(x, np.float32).reshape(-1, 192)
        scores = frozen.predict_proba(x)[:, 1] if len(x) else np.empty(0)
        candidates = {c['entity_id']: (c, s) for (c, _), s in zip(originals, scores)}
        true_ids = truth[qid]

        print(f'=== S1 {qid}: {row["business_name"]!r} | {row["business_address"]!r} | {row["country"]!r} ===')
        print(f'true matches: {sorted(true_ids)}')
        print(f'candidates retrieved: {len(originals)}; score range '
              f'[{scores.min() if len(scores) else float("nan"):.4f}, {scores.max() if len(scores) else float("nan"):.4f}]')
        rank_by_score = {eid: rank for rank, eid in
                         enumerate(sorted(candidates, key=lambda e: -candidates[e][1]))}
        for tid in sorted(true_ids):
            target = pool.get(tid)
            if target is None:
                print(f'  {tid}: NOT IN HAYSTACK POOL (outside this experiment\'s sampled distractor set)')
                continue
            if tid not in candidates:
                print(f'  {tid}: NOT RETRIEVED by FastRichRetriever -> retrieval/normalization/blocking problem')
                print(f'      target: {target["business_name"]!r} | {target["business_address"]!r} | {target["country"]!r}')
                continue
            candidate, score = candidates[tid]
            pf = dict(zip(PAIRWISE_NAMES, pairwise_features(r, candidate)))
            print(f'  {tid}: RETRIEVED, rank {rank_by_score[tid]} of {len(candidates)}, rich_depth8 score={score:.4f}')
            print(f'      target: {candidate["raw_name"]!r} | {candidate["raw_address"]!r}')
            print(f'      name_alias_token_set_ratio={pf["name_alias_token_set_ratio"]:.3f} '
                  f'name_alias_ratio={pf["name_alias_ratio"]:.3f} name_is_nonlatin(a)={pf.get("name_a_missing")} '
                  f'address_state=' + next(s for s in ('missing', 'matching', 'conflicting')
                                          if pf[f'address_state_{s}'] > 0))
        # is the true match the top-ranked candidate, or outranked by a distractor?
        if candidates:
            top_id = max(candidates, key=lambda e: candidates[e][1])
            print(f'  top-ranked candidate overall: {top_id} (true={top_id in true_ids}), '
                  f'score={candidates[top_id][1]:.4f}, name={candidates[top_id][0]["raw_name"]!r}')
        print()


if __name__ == '__main__':
    main()
