"""Build the two frozen-schema indexes from supplied test TSVs, without labels."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import tantivy
from common import grams, prepare, rows


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def input_signature(data, sources):
    from run import ASSETS
    inputs = {f'test_source{s}.tsv': digest(data / 'test' / f'test_source{s}.tsv')
              for s in sources}
    return {'input_sha256': inputs, 'aliases_sha256': digest(ASSETS / 'aliases_200k.json')}


def prepare_destination(path, signature):
    marker = path / 'complete.json'
    if marker.exists():
        info = json.loads(marker.read_text())
        if info.get('signature') != signature:
            raise ValueError(f'Index input or alias mismatch: {path}. Use a fresh directory.')
        print(f'Existing matching index: {path}', flush=True)
        return False
    if path.exists() and any(path.iterdir()):
        raise ValueError(f'Partial index: {path}. Use a fresh directory.')
    path.mkdir(parents=True, exist_ok=True)
    return True


def create_index(path):
    builder = tantivy.SchemaBuilder()
    for field in ('entity_id', 'country'):
        builder.add_text_field(field, stored=True, tokenizer_name='raw', index_option='basic')
    for field in ('name', 'address'):
        builder.add_text_field(field, stored=True, tokenizer_name='ws', index_option='freq')
    builder.add_text_field('grams', tokenizer_name='ws', index_option='freq')
    builder.add_bytes_field('raw', stored=True)
    index = tantivy.Index(builder.build(), path=str(path))
    analyzer = tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.whitespace()).build()
    index.register_tokenizer('ws', analyzer)
    return index


def make_document(record):
    normalized = prepare(record)
    normalized['grams'] = grams(normalized['name'])
    document = tantivy.Document(**normalized)
    raw = [record['business_name'], record['business_address']]
    document.add_bytes('raw', json.dumps(raw, ensure_ascii=False).encode())
    return document


def source_records(data, sources):
    for source in sources:
        yield from rows(data / 'test' / f'test_source{source}.tsv')


def write_documents(writer, records):
    count = 0
    for record in records:
        writer.add_document(make_document(record))
        count += 1
        if count % 250000 == 0:
            print(f'Indexed {count:,} records', flush=True)
    writer.commit()
    writer.wait_merging_threads()
    return count


def build_index(data, sources, path):
    signature = input_signature(data, sources)
    if not prepare_destination(path, signature):
        return
    started = time.monotonic()
    index = create_index(path)
    writer = index.writer(heap_size=512_000_000, num_threads=1)
    count = write_documents(writer, source_records(data, sources))
    info = {'documents': count, 'split': 'test', 'raw_text_stored': True,
            'signature': signature, 'seconds': time.monotonic() - started}
    temporary = path / 'complete.json.tmp'
    temporary.write_text(json.dumps(info, indent=2) + '\n')
    temporary.replace(path / 'complete.json')
    print(f'Completed {path}: {count:,} documents', flush=True)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Dataset folder containing test/')
    parser.add_argument('--indexes', type=Path, required=True, help='Output folder for both indexes')
    args = parser.parse_args(arguments)
    data, indexes = args.data.resolve(), args.indexes.resolve()
    # Validate all files before starting either expensive index build.
    input_signature(data, (1, 2, 3))
    build_index(data, (2, 3), indexes / 'partners')
    build_index(data, (1,), indexes / 'references')
