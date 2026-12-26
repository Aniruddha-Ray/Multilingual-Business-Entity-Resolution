#!/usr/bin/env python3
"""Every true match the unmodified production retriever misses, on a cached
Point 22 haystack -- for manual categorization (Section 19: use actual
observed examples, don't invent categories without evidence).

Example:
    python point22_analyze_missed_matches.py --data ".../student_resource/dataset" \\
        --sample-s1 5000 --distractors 1000000 --seed 31
"""
import argparse
import json
from pathlib import Path

from common import prepare
from fast_rich_matcher import FastRichRetriever
from point22_haystack import build_haystack

ASSETS = Path('experiments/v2/artifacts')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--sample-s1', type=int, default=5000)
    parser.add_argument('--distractors', type=int, default=1_000_000)
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--work', type=Path, default=ASSETS / 'point22_phase5')
    parser.add_argument('--out', type=Path, default=ASSETS / 'point22_missed_matches.json')
    args = parser.parse_args()

    truth, s1, pool, index_dir = build_haystack(args.data, args.sample_s1, args.distractors, args.seed, args.work)
    retriever = FastRichRetriever(str(index_dir))
    query_ids = [i for i in truth if i in s1]

    missed, total_true, total_in_haystack = [], 0, 0
    for qid in query_ids:
        row = s1[qid]
        r = {**prepare(row), 'raw_name': row['business_name'], 'raw_address': row['business_address']}
        true_ids = truth[qid] & pool.keys()
        total_true += len(truth[qid])
        total_in_haystack += len(true_ids)
        if not true_ids:
            continue
        found = {c['entity_id'] for c, _ in retriever.retrieve(r)}
        for tid in true_ids - found:
            target = pool[tid]
            missed.append({
                's1_id': qid, 's1_name': row['business_name'], 's1_address': row['business_address'],
                's1_country': row['country'],
                'target_id': tid, 'target_name': target['business_name'],
                'target_address': target['business_address'], 'target_country': target['country'],
            })

    print(f'queries={len(query_ids)} true_edges_total={total_true} true_edges_in_haystack={total_in_haystack} '
          f'missed={len(missed)} ({100 * len(missed) / max(1, total_in_haystack):.2f}% of in-haystack true edges)')
    args.out.write_text(json.dumps(missed, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'all {len(missed)} missed pairs written to {args.out}')
    for m in missed:
        print(f"S1 {m['s1_id']}: {m['s1_name']!r} | {m['s1_address']!r} | {m['s1_country']!r}")
        print(f"  -> {m['target_id']}: {m['target_name']!r} | {m['target_address']!r} | {m['target_country']!r}")


if __name__ == '__main__':
    main()
