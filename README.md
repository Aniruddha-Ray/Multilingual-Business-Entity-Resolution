# Multilingual Business Entity Resolution

Team project for the Amazon ML Challenge 2026: find the records that refer to the same business across three noisy sources, including non-Latin scripts and a country (France) that is absent from the training data.

## Approach

1. **Normalize** names and addresses: transliteration, learned token aliases, legal-suffix and address cleanup.
2. **Retrieve** candidate records with local lexical search, so that not every pair is compared.
3. **Score** candidates with gradient-boosted trees and small neural networks over name and address features.
4. **Decide** matches with thresholds that favour precision (macro F0.5), giving each partner record one owner.

The `point22` modules and `prototype.ipynb` explore character n-gram TF-IDF + SVD similarity and further evidence features. They are experiments and are not used by the final inference run.

## Results

98.6470% macro F0.5 on local tuning data. This is not a leaderboard score.

## Team

Aniruddha Ray, Deepon, Aparup and Supritam. I (Aniruddha) designed the architecture; the team implemented it.

## Running it

The challenge dataset is not included.

## 1. Install

You need **Linux, Python 3.13**, and a copy of this repository. A GPU is optional.

```bash
git clone https://github.com/Aniruddha-Ray/Multilingual-Business-Entity-Resolution.git
cd Multilingual-Business-Entity-Resolution
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py verify
```

Run the remaining commands from this folder.

## 2. Add your data

Copy the three original challenge test files into this layout:

```text
data/test/
├── test_source1.tsv
├── test_source2.tsv
└── test_source3.tsv
```

Keep their original columns and row order. Data is excluded from Git.

## 3. Build the search indexes

```bash
.venv/bin/python run.py build-indexes --data data --indexes indexes
```

Run this once. A matching completed index is reused. If a build is interrupted, use a fresh index directory.

## 4. Run the model

```bash
.venv/bin/python run.py infer \
  --test data/test/test_source1.tsv \
  --partners indexes/partners --references indexes/references \
  --work runs/full --workers 1 --batch-size 100 --device auto
```

The result is saved to:

```text
runs/full/output/matching_results.tsv
```

Each row contains a source-1 ID and its comma-separated matching IDs. The final file appears after validation passes.

## Useful options

| Need | What to do |
| --- | --- |
| Check setup without running | Add `--check-only` to the run command. |
| Try 100 rows first | Replace `--work runs/full` with `--work runs/smoke100 --limit 100`. This output is only a smoke test. |
| Resume an interrupted run | Repeat the same command. Keep inputs, indexes, batch size, device and weights unchanged. |
| Use CPU explicitly | Replace `--device auto` with `--device cpu`. |
| Increase concurrency | Try `--workers 4` if memory permits. Each worker loads its own models. |

Allow space for the data, environment, indexes (about 2.2 GiB), and several GiB of run files. The runner also keeps a 3 GiB free-space reserve. Full-run time and memory use for this version are unmeasured.

**Verified:** 17 tests passed; the 100-row GPU output matched the original run exactly. Technical checks are recorded in [verification.json](verification.json).
