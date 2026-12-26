"""Streaming, bounded-memory local search index; never uses external data."""
import argparse
import json
import time
from pathlib import Path
import tantivy
from common import rows,prepare,grams

def open_index(path):
    index=tantivy.Index.open(str(path))
    index.register_tokenizer('ws',tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.whitespace()).build())
    return index

def build(data, split, path, limit=0):
    path=Path(path)
    if (path/'complete.json').exists():
        print('Index already complete:',path,flush=True);return
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f'Incomplete index at {path}; use a new index directory or remove the incomplete directory explicitly.')
    path.mkdir(parents=True,exist_ok=True)
    b=tantivy.SchemaBuilder()
    for field in ['entity_id','country']:
        b.add_text_field(field,stored=True,tokenizer_name='raw',index_option='basic')
    for field in ['name','address']:
        b.add_text_field(field,stored=True,tokenizer_name='ws',index_option='freq')
    b.add_text_field('grams',tokenizer_name='ws',index_option='freq')
    index=tantivy.Index(b.build(),path=str(path))
    index.register_tokenizer('ws',tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.whitespace()).build())
    writer=index.writer(heap_size=512_000_000,num_threads=1)
    start=time.time();n=0
    for source in [2,3]:
        for r in rows(Path(data)/split/f'{split}_source{source}.tsv'):
            d=prepare(r);d['grams']=grams(d['name'])
            writer.add_document(tantivy.Document(**d));n+=1
            if n%100000==0:print(json.dumps({'indexed':n,'seconds':round(time.time()-start,1)}),flush=True)
            if limit and n>=limit:break
        if limit and n>=limit:break
    writer.commit();writer.wait_merging_threads()
    (path/'complete.json').write_text(json.dumps({'documents':n,'split':split,'limit':limit,'seconds':time.time()-start},indent=2))
    print('Finished index',n,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--split',choices=['train','test'],required=True);p.add_argument('--index',required=True);p.add_argument('--limit',type=int,default=0)
    a=p.parse_args();build(a.data,a.split,a.index,a.limit)
