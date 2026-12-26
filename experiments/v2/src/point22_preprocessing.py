"""Point 22, Phase 1: additive multi-view preprocessing.

This module extends the frozen leader preprocessing (`common.py`) rather than
replacing it. `common.prepare` still produces exactly one canonical
name/address/country string per record, and every existing consumer
(`build_index.py`'s tantivy schema, the frozen 272-feature scoring pipeline)
keeps reading that untouched single-string output. Nothing here is imported
by those modules yet, so importing or calling this file has zero effect on
the sealed `missing_address_full_head_challenger` run.

`prepare_multiview` exposes the representations the prototype notebook
(prototype.ipynb) found necessary for multilingual robustness instead of
collapsing them into one string:

    name_raw            business_name, verbatim
    name_transliterated anyascii + casefold + tokenize, no alias/suffix work
    name_alias          name_transliterated with the ~200k alias dictionary
                         applied (non-Latin tokens only), before suffix removal
    name_normalized     identical to common.prepare(r)['name'] (byte-for-byte)

and the equivalent raw/junk-cleaned/normalized split for addresses, plus
explicit missingness/junk indicators so "no address" and "junk address" are
never conflated (see prototype.ipynb Phase 1 sub-phase 1: `NULL`, `<NULL>`
and `##...` sentinels appear in ~5.2-5.5% of S2/S3 addresses, but a real
locality like "Null Bazar"/"Null Bazaar" must survive cleaning).
"""
import re
import unicodedata

from common import ALIASES, norm, normalize_name, normalize_address

# Verified in prototype.ipynb (Phase 1, sub-phase 1): protect "null bazar(r)"
# localities before stripping bare NULL/<NULL> tokens and leading/embedded ##.
NULL_WHITELIST_CONTEXT = re.compile(r'\bnull\s+(bazar|bazaar)\b', re.IGNORECASE)
JUNK_TOKEN_PATTERN = re.compile(r'<null>|(?<![a-z])null(?![a-z])', re.IGNORECASE)
HASH_PREFIX_PATTERN = re.compile(r'^#+|(?<=\s)#+')

# Detection-only pattern (matches the notebook's measurement step) used to set
# the address_junk indicator before any cleaning is applied.
_JUNK_DETECT = re.compile(r'\bNULL\b|^##|#{2,}', re.IGNORECASE)


def is_junk_address(value):
    """True if the raw address contains a NULL/<NULL>/## sentinel token."""
    return bool(value) and bool(_JUNK_DETECT.search(value))


def clean_address_junk(value):
    """Strip NULL/<NULL>/## sentinel noise; whitelist-protect real "Null Bazar(r)" text."""
    if not value:
        return value
    placeholders = {}

    def protect(match):
        key = f'\x00P{len(placeholders)}\x00'  # no 'null' substring possible
        placeholders[key] = match.group(0)
        return key

    protected = NULL_WHITELIST_CONTEXT.sub(protect, value)
    cleaned = JUNK_TOKEN_PATTERN.sub('', protected)
    cleaned = HASH_PREFIX_PATTERN.sub('', cleaned)
    for key, val in placeholders.items():
        cleaned = cleaned.replace(key, val)
    cleaned = re.sub(r'\s*,\s*,+', ',', cleaned)
    cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip(' ,')
    return cleaned


def is_nonlatin(value):
    """Same script test `common.normalize_name` uses internally, exposed standalone."""
    return bool(value) and any(
        c.isalpha() and 'LATIN' not in unicodedata.name(c, '') for c in value)


def transliterate(value):
    """anyascii + casefold + tokenize only: no alias substitution, no suffix removal."""
    return norm(value)


def alias_form(value):
    """Transliterated tokens with alias-dictionary substitution, before suffix removal.

    Distinct from `common.normalize_name`, which also drops legal-suffix
    tokens; this representation keeps them so it can be compared independently.
    """
    tokens = norm(value).split()
    if is_nonlatin(value):
        tokens = [ALIASES.get(t, t) for t in tokens]
    return ' '.join(tokens)


def is_missing(value):
    return not bool(value and value.strip())


def prepare_multiview(r):
    """Superset preprocessing record. Additive: does not change `common.prepare`.

    `name_normalized`, `address_normalized` and `country` are guaranteed
    identical to the corresponding `common.prepare(r)` values (see
    tests/test_point22_preprocessing.py), so anything already relying on
    `common.prepare` is unaffected if this is adopted alongside it.
    """
    raw_name = r['business_name']
    raw_address = r['business_address']
    raw_country = r.get('country', '')
    return {
        'entity_id': r['entity_id'],
        'name_raw': raw_name,
        'name_transliterated': transliterate(raw_name),
        'name_alias': alias_form(raw_name),
        'name_normalized': normalize_name(raw_name),
        'name_is_nonlatin': is_nonlatin(raw_name),
        'name_missing': is_missing(raw_name),
        'address_raw': raw_address,
        'address_junk_cleaned': clean_address_junk(raw_address),
        'address_normalized': normalize_address(raw_address),
        'address_missing': is_missing(raw_address),
        'address_junk': is_junk_address(raw_address),
        'country': norm(raw_country),
        'country_missing': is_missing(raw_country),
    }
