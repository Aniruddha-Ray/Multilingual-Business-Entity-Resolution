"""Point 22, Phase 2: field-aware pairwise features -- additional evidence only.

These are appended alongside, never in place of, the existing 272-dim feature
vector (`matcher.features` + `rich_matcher.pair_features`). Nothing in this
file is imported by the frozen scoring pipeline yet; `pairwise_features()` is
meant to be concatenated onto `x` once a retrained ensemble can consume the
extra columns (see the EXP-1 ablation in the project brief).

Before writing this, `matcher.features` and `rich_matcher.pair_features` were
read in full to avoid duplicating what the leader already computes. Already
covered there and deliberately NOT repeated here: raw/normalized character
similarity (ratio/token_sort/token_set/partial_ratio), Levenshtein and
Jaro-Winkler edit similarity, char-length ratio, token-set overlap, n-gram
(`grams`) overlap, generic digit-set overlap/exact-match/conflict, and
postal-code (5+ digit token) overlap/conflict. Those are real, tested
evidence channels already; re-deriving them here would just add correlated
noise columns.

What's genuinely new, and why the existing 272 dims don't have it:

  name_alias_*        Fuzzy/edit similarity on the alias-substituted-but-not-
                       suffix-stripped name form. The leader only ever
                       compares the raw-transliterated form (`rn` in
                       rich_matcher.variants) against the fully normalized
                       form (alias substitution AND legal-suffix removal
                       combined into one string) -- the alias-only midpoint
                       is never materialized or compared on its own.
  name_prefix/suffix   Localized character-prefix/-suffix similarity. The
                       existing metrics are all global-string or token-set
                       based; none specifically rewards a shared prefix or
                       suffix (useful for truncated/padded name variants).
  name_token_count_diff  Word-count difference, distinct from the existing
                       char-length ratio.
  address_junk_*       The frozen `normalize_address` never strips NULL/
                       <NULL>/## sentinel noise (prototype.ipynb finding,
                       ~5.2-5.5% of S2/S3 addresses), so junk tokens can
                       currently pollute every address similarity score.
                       These features expose per-side junk flags and a
                       similarity computed AFTER junk-cleaning (with the
                       "Null Bazar" whitelist preserved), as a second,
                       cleaner evidence channel alongside the existing one.
  address_state_*      Explicit ADDRESS_MISSING / ADDRESS_MATCHING /
                       ADDRESS_CONFLICTING one-hot (prototype.ipynb Section
                       10). The leader has per-side missingness booleans and
                       continuous similarity, but never a joint categorical
                       signal distinguishing "no evidence" from "negative
                       evidence".
  unit_number_*        Apartment/suite/unit/flat number. The leader's one
                       numeric-role feature (`firstnum` in matcher.py) is
                       "first digit run in the address", which conflates
                       house and unit numbers; unit numbers are never
                       extracted at all today.
  house_number_*       Refined version of `firstnum`: the first digit run
                       that is NOT already claimed by a unit-number match,
                       so a house number and a unit number on the same
                       address no longer collide into one signal.
"""
import re

from rapidfuzz import fuzz

from common import normalize_address
from point22_preprocessing import (
    alias_form, clean_address_junk, is_junk_address, is_missing, transliterate,
)
from rich_matcher import sims

# Independently disableable per Section 20 of the Point 22 brief; nothing
# consumes this yet since the module isn't wired into scoring in Phase 2.
USE_FIELD_AWARE_FEATURES = True

_UNIT_KEYWORD = r'(?:apt|apartment|suite|ste|unit|flat|fl|#)\.?\s*[:\-]?\s*'
UNIT_NUMBER_RE = re.compile(_UNIT_KEYWORD + r'([a-z0-9]+)', re.IGNORECASE)
NUMBER_RE = re.compile(r'\d+')

ADDRESS_MATCH_THRESHOLD = 0.82  # token_set_ratio above which two present addresses count as MATCHING

FEATURE_NAMES = [
    'name_alias_ratio', 'name_alias_token_sort_ratio', 'name_alias_token_set_ratio',
    'name_alias_partial_ratio', 'name_alias_levenshtein_similarity', 'name_alias_exact_match',
    'name_prefix_similarity', 'name_suffix_similarity', 'name_token_count_diff',
    'name_a_missing', 'name_b_missing', 'name_either_missing', 'name_both_missing',
    'address_a_junk', 'address_b_junk',
    'address_junk_cleaned_ratio', 'address_junk_cleaned_token_sort_ratio',
    'address_junk_cleaned_token_set_ratio', 'address_junk_cleaned_partial_ratio',
    'address_junk_cleaned_levenshtein_similarity', 'address_junk_cleaned_exact_match',
    'address_state_missing', 'address_state_matching', 'address_state_conflicting',
    'unit_number_a_present', 'unit_number_b_present', 'unit_number_agreement', 'unit_number_conflict',
    'house_number_a_present', 'house_number_b_present', 'house_number_agreement', 'house_number_conflict',
]


def extract_unit_number(address):
    if not address:
        return None
    match = UNIT_NUMBER_RE.search(address)
    return match.group(1).upper() if match else None


def extract_house_number(address):
    """First digit run not already claimed by a unit-number match."""
    if not address:
        return None
    unit_match = UNIT_NUMBER_RE.search(address)
    unit_span = unit_match.span(1) if unit_match else None
    for match in NUMBER_RE.finditer(address):
        if unit_span and unit_span[0] <= match.start() < unit_span[1]:
            continue
        return match.group()
    return None


def _prefix_similarity(s, t):
    if not s or not t:
        return 0.0
    limit = min(len(s), len(t))
    shared = 0
    while shared < limit and s[shared] == t[shared]:
        shared += 1
    return shared / max(len(s), len(t))


def _suffix_similarity(s, t):
    if not s or not t:
        return 0.0
    return _prefix_similarity(s[::-1], t[::-1])


def _role_agreement(value_a, value_b):
    present_a, present_b = value_a is not None, value_b is not None
    agreement = float(present_a and present_b and value_a == value_b)
    conflict = float(present_a and present_b and value_a != value_b)
    return float(present_a), float(present_b), agreement, conflict


def _address_state(missing_a, missing_b, normalized_junk_cleaned_a, normalized_junk_cleaned_b):
    if missing_a or missing_b or not normalized_junk_cleaned_a or not normalized_junk_cleaned_b:
        return 'missing'
    score = fuzz.token_set_ratio(normalized_junk_cleaned_a, normalized_junk_cleaned_b) / 100
    return 'matching' if score >= ADDRESS_MATCH_THRESHOLD else 'conflicting'


def pairwise_features(a, b):
    """a, b: record dicts shaped like the existing pipeline's source/candidate
    records (keys: name, address, country, raw_name, raw_address) -- the same
    shape `rich_matcher.pair_features` already consumes, so no reindexing or
    schema change is required to call this per retrieved candidate.

    Returns a list of floats in `FEATURE_NAMES` order, meant to be appended
    (via np.column_stack or similar) onto the existing 272-dim vector.
    """
    raw_name_a, raw_name_b = a['raw_name'], b['raw_name']
    raw_address_a, raw_address_b = a['raw_address'], b['raw_address']

    alias_a, alias_b = alias_form(raw_name_a), alias_form(raw_name_b)
    translit_a, translit_b = transliterate(raw_name_a), transliterate(raw_name_b)
    name_missing_a, name_missing_b = is_missing(raw_name_a), is_missing(raw_name_b)

    junk_a, junk_b = is_junk_address(raw_address_a), is_junk_address(raw_address_b)
    address_missing_a, address_missing_b = is_missing(raw_address_a), is_missing(raw_address_b)
    cleaned_norm_a = normalize_address(clean_address_junk(raw_address_a)) if raw_address_a else raw_address_a
    cleaned_norm_b = normalize_address(clean_address_junk(raw_address_b)) if raw_address_b else raw_address_b

    unit_a, unit_b = extract_unit_number(raw_address_a), extract_unit_number(raw_address_b)
    house_a, house_b = extract_house_number(raw_address_a), extract_house_number(raw_address_b)

    state = _address_state(address_missing_a, address_missing_b, cleaned_norm_a, cleaned_norm_b)

    values = []
    values += sims(alias_a, alias_b)
    values += [
        _prefix_similarity(translit_a, translit_b),
        _suffix_similarity(translit_a, translit_b),
        float(abs(len(a['name'].split()) - len(b['name'].split()))),
        float(name_missing_a), float(name_missing_b),
        float(name_missing_a or name_missing_b), float(name_missing_a and name_missing_b),
        float(junk_a), float(junk_b),
    ]
    values += sims(cleaned_norm_a or '', cleaned_norm_b or '')
    values += [
        float(state == 'missing'), float(state == 'matching'), float(state == 'conflicting'),
    ]
    values += list(_role_agreement(unit_a, unit_b))
    values += list(_role_agreement(house_a, house_b))
    return values
