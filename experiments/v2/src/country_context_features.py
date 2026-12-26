"""Explicit observed country context; numeric record identifiers are never used."""
import numpy as np

COUNTRIES = ('india', 'us')

def augment_country_context(x, countries, lengths):
    countries = np.asarray(countries, dtype=str)
    lengths = np.asarray(lengths, dtype=np.int64)
    if len(countries) != len(lengths) or (lengths < 0).any() or lengths.sum() != len(x):
        raise ValueError('Country/reference/candidate alignment mismatch')
    reference_features = np.column_stack([countries == country for country in COUNTRIES]).astype(np.float32)
    return np.concatenate([x, np.repeat(reference_features, lengths, axis=0)], axis=1)
