"""Phase 2 checks: new field-aware evidence, additive only.

Records are built the same way `infer.py`'s `jobs()` builds them --
`{**common.prepare(r), 'raw_name': ..., 'raw_address': ...}` -- so these
tests exercise `pairwise_features` against the exact record shape the frozen
pipeline already passes around.
"""
import common
from point22_pairwise_features import (
    FEATURE_NAMES, extract_house_number, extract_unit_number, pairwise_features,
)


def record(entity_id, name, address, country='US'):
    r = {'entity_id': entity_id, 'business_name': name, 'business_address': address, 'country': country}
    return {**common.prepare(r), 'raw_name': name, 'raw_address': address}


def test_feature_vector_length_matches_declared_names():
    a = record('S1-1', 'Balaji Consultants Private Limited', '12 MG Road, Mumbai', 'India')
    b = record('S2-1', 'बालाजी कंसल्टेंट्स प्राइवेट लिमिटेड', '12 MG Road, Mumbai', 'India')
    values = pairwise_features(a, b)
    assert len(values) == len(FEATURE_NAMES) == len(set(FEATURE_NAMES))


def test_identical_alias_names_score_high_even_across_script():
    a = record('S1-1', 'White Power Pvt Ltd', '1 Main St', 'US')
    b = record('S2-1', 'হোয়াইট পাওয়ার প্রাইভেট লিমিটেড', '1 Main St', 'US')
    values = dict(zip(FEATURE_NAMES, pairwise_features(a, b)))
    assert values['name_alias_token_set_ratio'] > 0.7


def test_unrelated_names_score_low_on_alias_similarity():
    a = record('S1-1', 'Zephyr Holdings', '1 Main St', 'US')
    b = record('S2-1', 'Quokka Bakery', '1 Main St', 'US')
    values = dict(zip(FEATURE_NAMES, pairwise_features(a, b)))
    assert values['name_alias_ratio'] < 0.5


def test_shared_prefix_and_suffix_are_rewarded():
    a = record('S1-1', 'Alphacorp International', '1 Main St', 'US')
    b = record('S2-1', 'Alphacorp Global', '1 Main St', 'US')
    values = dict(zip(FEATURE_NAMES, pairwise_features(a, b)))
    assert values['name_prefix_similarity'] > 0
    c = record('S2-2', 'Something Totally Different', '1 Main St', 'US')
    other = dict(zip(FEATURE_NAMES, pairwise_features(a, c)))
    assert values['name_prefix_similarity'] > other['name_prefix_similarity']


def test_name_missingness_flags():
    a = record('S1-1', '', '1 Main St', 'US')
    b = record('S2-1', 'Acme Corp', '1 Main St', 'US')
    values = dict(zip(FEATURE_NAMES, pairwise_features(a, b)))
    assert values['name_a_missing'] == 1.0
    assert values['name_b_missing'] == 0.0
    assert values['name_either_missing'] == 1.0
    assert values['name_both_missing'] == 0.0


def test_address_junk_flags_and_junk_cleaned_similarity_survive_null_bazar():
    a = record('S1-1', 'Acme Traders', 'Null Bazar, Mandvi, Mumbai', 'India')
    b = record('S2-1', 'Acme Traders', 'Null Bazar, Mandvi, Mumbai', 'India')
    values = dict(zip(FEATURE_NAMES, pairwise_features(a, b)))
    # Whitelisted locality name; not real junk, but the raw NULL-token detector
    # still flags it (see test_point22_preprocessing for the same distinction).
    assert values['address_a_junk'] == 1.0
    assert values['address_junk_cleaned_exact_match'] == 1.0
    assert values['address_state_matching'] == 1.0


def test_address_junk_noise_does_not_block_a_true_match():
    a = record('S1-1', 'Acme Corp', '135 Lee Avenue, Marietta, OH', 'US')
    b = record('S2-1', 'Acme Corp', 'NULL, MARIETTA, OH, 135 LEE AVENUE', 'US')
    values = dict(zip(FEATURE_NAMES, pairwise_features(a, b)))
    assert values['address_b_junk'] == 1.0
    assert values['address_junk_cleaned_token_set_ratio'] > 0.8
    assert values['address_state_matching'] == 1.0


def test_address_state_is_missing_not_conflicting_when_one_side_has_no_address():
    a = record('S1-1', 'Acme Corp', '135 Lee Avenue, Marietta, OH', 'US')
    b = record('S2-1', 'Acme Corp', '', 'US')
    values = dict(zip(FEATURE_NAMES, pairwise_features(a, b)))
    assert values['address_state_missing'] == 1.0
    assert values['address_state_conflicting'] == 0.0


def test_address_state_is_conflicting_when_both_present_but_different():
    a = record('S1-1', 'Acme Corp', '135 Lee Avenue, Marietta, OH', 'US')
    b = record('S2-1', 'Acme Corp', '87 Park Street, Kolkata', 'India')
    values = dict(zip(FEATURE_NAMES, pairwise_features(a, b)))
    assert values['address_state_conflicting'] == 1.0
    assert values['address_state_missing'] == 0.0
    assert values['address_state_matching'] == 0.0


def test_unit_number_extraction():
    assert extract_unit_number('123 Main St, Apt 4B, Springfield') == '4B'
    assert extract_unit_number('123 Main St, Suite 200') == '200'
    assert extract_unit_number('123 Main St') is None


def test_house_number_excludes_unit_number():
    assert extract_house_number('123 Main St, Apt 4B') == '123'
    assert extract_house_number('Apt 4B, 123 Main St') == '123'
    assert extract_house_number('No numbers here') is None


def test_unit_number_agreement_and_conflict():
    a = record('S1-1', 'Acme Corp', '123 Main St, Apt 4B', 'US')
    b = record('S2-1', 'Acme Corp', '123 Main St, Apt 4B', 'US')
    c = record('S2-2', 'Acme Corp', '123 Main St, Apt 9Z', 'US')
    match = dict(zip(FEATURE_NAMES, pairwise_features(a, b)))
    conflict = dict(zip(FEATURE_NAMES, pairwise_features(a, c)))
    assert match['unit_number_agreement'] == 1.0 and match['unit_number_conflict'] == 0.0
    assert conflict['unit_number_agreement'] == 0.0 and conflict['unit_number_conflict'] == 1.0


def test_house_number_agreement_and_conflict():
    a = record('S1-1', 'Acme Corp', '123 Main St', 'US')
    b = record('S2-1', 'Acme Corp', '123 Main St', 'US')
    c = record('S2-2', 'Acme Corp', '456 Main St', 'US')
    match = dict(zip(FEATURE_NAMES, pairwise_features(a, b)))
    conflict = dict(zip(FEATURE_NAMES, pairwise_features(a, c)))
    assert match['house_number_agreement'] == 1.0
    assert conflict['house_number_conflict'] == 1.0
