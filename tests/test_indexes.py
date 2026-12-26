import csv
import json

import pytest
import tantivy

from prepare_indexes import build_index, main


@pytest.fixture
def dataset(tmp_path):
    data = tmp_path / 'data'
    (data / 'test').mkdir(parents=True)
    for source in (1, 2, 3):
        with (data / 'test' / f'test_source{source}.tsv').open('w') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(['entity_id', 'business_name', 'business_address', 'country'])
            writer.writerow([f'S{source}-1', 'Café Trading Ltd', '25 North Road', 'US'])
    return data


def test_indexes_preserve_frozen_schema_normalization_and_raw_text(dataset, tmp_path):
    output = tmp_path / 'indexes'
    main(['--data', str(dataset), '--indexes', str(output)])
    for name, count in [('partners', 2), ('references', 1)]:
        index = tantivy.Index.open(str(output / name))
        searcher = index.searcher()
        assert searcher.num_docs == count
        query = tantivy.Query.term_query(index.schema, 'entity_id', 'S2-1' if count == 2 else 'S1-1')
        result = searcher.search(query, 1)
        doc = searcher.doc(result.hits[0][1]).to_dict()
        assert doc['name'] == ['cafe trading']
        assert doc['address'] == ['25 n rd']
        assert doc['country'] == ['us']
        assert json.loads(bytes(doc['raw'][0])) == ['Café Trading Ltd', '25 North Road']
    original = (output / 'partners/complete.json').read_bytes()
    main(['--data', str(dataset), '--indexes', str(output)])
    assert (output / 'partners/complete.json').read_bytes() == original


def test_changed_inputs_reject_existing_index(dataset, tmp_path):
    path = tmp_path / 'partners'
    build_index(dataset, (2, 3), path)
    source = dataset / 'test/test_source2.tsv'
    source.write_text(source.read_text().replace('Café', 'Changed'))
    with pytest.raises(ValueError, match='mismatch'):
        build_index(dataset, (2, 3), path)


def test_partial_index_is_preserved(dataset, tmp_path):
    path = tmp_path / 'partners'
    path.mkdir()
    sentinel = path / 'partial'
    sentinel.write_text('keep')
    with pytest.raises(ValueError, match='Partial index'):
        build_index(dataset, (2, 3), path)
    assert sentinel.read_text() == 'keep'
