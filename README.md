# Multilingual Business Entity Resolution

Team project for the Amazon ML Challenge 2026: find the records that refer to the same business across three noisy sources, including non-Latin scripts and a country (France) that is absent from the training data.

## Approach

1. **Normalize** names and addresses: transliteration, learned token aliases, legal-suffix and address cleanup.
2. **Retrieve** candidate records with local lexical search, so that not every pair is compared.
3. **Score** candidates with gradient-boosted trees and small neural networks over name and address features.
4. **Decide** matches with thresholds that favour precision (macro F0.5), giving each partner record one owner.

The `point22` modules and `prototype.ipynb` explore character n-gram TF-IDF + SVD similarity and further evidence features. They are experiments and are not used by the final inference run.

## Data

| Measure | Value |
| --- | ---: |
| Total records | 24.2 million |
| Training / test records | 12.5 million / 11.7 million |
| Labelled true match links | 7.6 million |
| Training businesses with two or more matches | 89.0% |
| Indian-script names in training sources 2 and 3 | about 753,000 (7.3%) |
| Countries | US and India in training; France appears only in test |

## Results

**Final pipeline:** 98.65% macro F0.5 on a local tuning set of 40,062 businesses.

**Held-out check:** the closely related ensemble that preceded the final version, on a separate set of 10,000 businesses:

| Measure | Value |
| --- | ---: |
| Macro F0.5 | 98.53% |
| Pair precision | 99.71% |
| Pair recall | 96.64% |
| Macro F0.5, India / US | 98.46% / 98.57% |

**Main score models**, each on the 40,062-business tuning set, before the later refinement steps:

| Model | Macro F0.5 |
| --- | ---: |
| XGBoost, base features | 97.36% |
| XGBoost, reverse features | 97.80% |
| Attention network, base features | 97.78% |
| Attention network, reverse features | 97.98% |
| Weighted blend of the four | 98.14% |

These are local validation results, not leaderboard scores. France has no training labels, so its accuracy is not measured.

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
