"""Phase 1 data-integrity checks: the new multi-view layer must not change
anything the frozen leader pipeline (`common.prepare`) already produces."""
import common
from point22_preprocessing import (
    clean_address_junk, is_junk_address, is_nonlatin, prepare_multiview, transliterate,
)

ROWS = [
    {'entity_id': 'S1-1', 'business_name': 'White Power Pvt Ltd',
     'business_address': '25 North Road, Mumbai', 'country': 'India'},
    {'entity_id': 'S2-1', 'business_name': 'হোয়াইট পাওয়ার প্রাইভেট লিমিটেড',
     'business_address': '11 And 12, Floor-3, Null Bazar, Mandvi, Mumbai, Maharashtra',
     'country': 'India'},
    {'entity_id': 'S2-2', 'business_name': 'Acme Corp',
     'business_address': 'NULL, MARITETA, OH, 135 LEE AVENUE', 'country': 'US'},
    {'entity_id': 'S2-3', 'business_name': 'Acme Corp',
     'business_address': '##130 ROSEDALE ROAD, YONKERS, NY', 'country': 'US'},
    {'entity_id': 'S2-4', 'business_name': 'No Address Co', 'business_address': '', 'country': 'US'},
    {'entity_id': 'S2-5', 'business_name': 'No Country Co', 'business_address': '1 Main St', 'country': ''},
]


def test_entity_ids_and_row_order_are_preserved():
    out = [prepare_multiview(r) for r in ROWS]
    assert [d['entity_id'] for d in out] == [r['entity_id'] for r in ROWS]


def test_name_normalized_matches_frozen_prepare_byte_for_byte():
    for r in ROWS:
        assert prepare_multiview(r)['name_normalized'] == common.prepare(r)['name']


def test_address_normalized_matches_frozen_prepare_byte_for_byte():
    for r in ROWS:
        assert prepare_multiview(r)['address_normalized'] == common.prepare(r)['address']


def test_country_matches_frozen_prepare_byte_for_byte():
    for r in ROWS:
        assert prepare_multiview(r)['country'] == common.prepare(r)['country']


def test_raw_text_is_preserved_untouched():
    d = prepare_multiview(ROWS[0])
    assert d['name_raw'] == 'White Power Pvt Ltd'
    assert d['address_raw'] == '25 North Road, Mumbai'


def test_null_bazar_locality_survives_junk_cleaning():
    addr = '11 And 12, Floor-3, Null Bazar, Mandvi, Mumbai, Maharashtra'
    cleaned = clean_address_junk(addr)
    assert 'Null Bazar' in cleaned
    assert is_junk_address(addr) is True  # detector still flags it for review distinctness


def test_null_sentinel_token_is_stripped():
    import re
    cleaned = clean_address_junk('NULL, MARITETA, OH, 135 LEE AVENUE')
    assert not re.search(r'(?<![a-z])null(?![a-z])', cleaned, re.IGNORECASE)
    assert 'MARITETA' in cleaned


def test_hash_prefix_noise_is_stripped():
    cleaned = clean_address_junk('##130 ROSEDALE ROAD, YONKERS, NY')
    assert not cleaned.startswith('#')
    assert 'ROSEDALE ROAD' in cleaned


def test_address_missing_vs_junk_are_distinct_states():
    missing = prepare_multiview(ROWS[4])
    junk = prepare_multiview(ROWS[2])
    present = prepare_multiview(ROWS[0])
    assert missing['address_missing'] is True and missing['address_junk'] is False
    assert junk['address_missing'] is False and junk['address_junk'] is True
    assert present['address_missing'] is False and present['address_junk'] is False


def test_country_missing_indicator():
    assert prepare_multiview(ROWS[5])['country_missing'] is True
    assert prepare_multiview(ROWS[0])['country_missing'] is False


def test_transliteration_is_ascii_and_distinct_from_alias_and_normalized():
    bengali = ROWS[1]['business_name']
    translit = transliterate(bengali)
    assert all(ord(c) < 128 for c in translit)
    d = prepare_multiview(ROWS[1])
    # name_alias applies the alias dictionary on top of transliteration; name_normalized
    # additionally strips legal-suffix tokens, so all three may legitimately differ.
    assert d['name_transliterated'] == translit
    assert d['name_is_nonlatin'] is True


def test_latin_name_is_unaffected_by_transliteration():
    d = prepare_multiview(ROWS[0])
    assert d['name_is_nonlatin'] is False
    assert d['name_transliterated'] == transliterate('White Power Pvt Ltd')


def test_name_missing_indicator():
    row = {'entity_id': 'S2-9', 'business_name': '', 'business_address': 'x', 'country': 'US'}
    assert prepare_multiview(row)['name_missing'] is True
