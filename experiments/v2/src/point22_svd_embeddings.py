"""Point 22, Phase 3: TF-IDF -> SVD embedding similarity -- additive evidence only.

Two spaces are fit, not four. The prototype's own experiments
(prototype.ipynb, Sub-phase 2) found that char n-gram TF-IDF on
*transliterated* text already separates non-Latin true matches (mean cosine
0.41) from random pairs (mean 0.05). The leader pipeline additionally has an
alias dictionary (~200k terms, `common.ALIASES`) the prototype never used, so
this module fits its name space on Phase 1's `name_alias` representation
(transliteration + alias substitution) instead of plain transliteration. For
Latin names alias substitution is a no-op, so this single space plays both
the "name embedding" and "transliterated-name embedding" roles the brief
lists separately, instead of fitting two nearly-identical vectorizers for a
marginal gain (Section 14: evidence diversity, not more models). Address gets
its own space, fit on Phase 2's junk-cleaned + normalized address text.

Config (`NAME_NGRAM_RANGE`, `ADDRESS_NGRAM_RANGE`, `MAX_FEATURES`, `SVD_DIM`)
mirrors the prototype's own validated, memory-budgeted settings.

This never builds a dense S1 x S2/S3 similarity matrix (Section 13 hard
constraint): `svd_features` only ever embeds the two records of one already-
retrieved candidate pair. Fitting the vectorizer/SVD themselves does require
a bounded, streamed sample of raw text -- see `point22_fit_svd.py`, which is
the one place that touches the real corpus at scale.
"""
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from common import normalize_address
from point22_preprocessing import alias_form, clean_address_junk

NAME_NGRAM_RANGE = (2, 5)
ADDRESS_NGRAM_RANGE = (3, 6)
MAX_FEATURES = 200_000
SVD_DIM = 128
MIN_DF = 2

# Independently disableable per Section 20; nothing consumes this yet since
# the module isn't wired into scoring in Phase 3.
USE_SVD_FEATURES = True

FEATURE_NAMES = ['name_svd_cosine', 'address_svd_cosine', 'combined_svd_cosine']


def name_text(raw_name):
    """Text the name space is fit and queried on (Phase 1 alias form)."""
    return alias_form(raw_name)


def address_text(raw_address):
    """Text the address space is fit and queried on (junk-cleaned, normalized)."""
    return normalize_address(clean_address_junk(raw_address)) if raw_address else ''


def fit_space(texts, ngram_range, svd_dim=SVD_DIM, max_features=MAX_FEATURES, min_df=MIN_DF, seed=42):
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=ngram_range, min_df=min_df,
                                  max_features=max_features, dtype=np.float32)
    matrix = vectorizer.fit_transform(texts)
    svd = TruncatedSVD(n_components=min(svd_dim, matrix.shape[1] - 1, matrix.shape[0] - 1), random_state=seed)
    svd.fit(matrix)
    return vectorizer, svd


def embed(texts, vectorizer, svd):
    return svd.transform(vectorizer.transform(texts)).astype(np.float32)


def cosine(u, v):
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    return float(np.dot(u, v) / denom) if denom > 0 else 0.0


class SVDSpaces:
    """Holds the two fitted (vectorizer, SVD) pairs used at candidate-scoring time."""

    def __init__(self, name_vectorizer, name_svd, address_vectorizer, address_svd):
        self.name_vectorizer, self.name_svd = name_vectorizer, name_svd
        self.address_vectorizer, self.address_svd = address_vectorizer, address_svd

    @classmethod
    def load(cls, path):
        path = Path(path)
        return cls(joblib.load(path / 'name_vectorizer.joblib'), joblib.load(path / 'name_svd.joblib'),
                    joblib.load(path / 'address_vectorizer.joblib'), joblib.load(path / 'address_svd.joblib'))

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.name_vectorizer, path / 'name_vectorizer.joblib')
        joblib.dump(self.name_svd, path / 'name_svd.joblib')
        joblib.dump(self.address_vectorizer, path / 'address_vectorizer.joblib')
        joblib.dump(self.address_svd, path / 'address_svd.joblib')

    def name_embed(self, texts):
        return embed(texts, self.name_vectorizer, self.name_svd)

    def address_embed(self, texts):
        return embed(texts, self.address_vectorizer, self.address_svd)


def svd_features(a, b, spaces):
    """a, b: record dicts shaped like the existing pipeline's records (keys
    include raw_name, raw_address). Returns [name_svd_cosine,
    address_svd_cosine, combined_svd_cosine] in `FEATURE_NAMES` order --
    additional evidence, appended alongside the existing 272 + Phase 2 dims.

    Embeds one pair at a time for parity with `point22_pairwise_features`;
    at real batch-scoring time, prefer embedding every unique text in a
    candidate batch once via `SVDSpaces.name_embed`/`address_embed` and
    looking up cosines from that, rather than calling this per-pair.
    """
    name_a, name_b = name_text(a['raw_name']), name_text(b['raw_name'])
    addr_a, addr_b = address_text(a['raw_address']), address_text(b['raw_address'])

    va, vb = spaces.name_embed([name_a])[0], spaces.name_embed([name_b])[0]
    name_sim = cosine(va, vb)
    if addr_a and addr_b:
        aa, ab = spaces.address_embed([addr_a])[0], spaces.address_embed([addr_b])[0]
        address_sim = cosine(aa, ab)
        combined_sim = (name_sim + address_sim) / 2
    else:
        address_sim = 0.0
        combined_sim = name_sim
    return [name_sim, address_sim, combined_sim]
