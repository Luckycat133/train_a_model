"""Explicit catalogue/ingest/seal operations. This CLI never starts training."""
import argparse,json
from pathlib import Path
from .store import CorpusStore
from .sources import ingest_tree,catalogue_entries,revision

def main():
 p=argparse.ArgumentParser();p.add_argument('--db',required=True);sub=p.add_subparsers(dest='command',required=True)
 q=sub.add_parser('ingest');q.add_argument('--kind',choices=['poetry','niutrans','kanripo'],required=True);q.add_argument('--root',required=True);q.add_argument('--status',choices=['review','approved','rejected'],default='review')
 q.add_argument('--paragraphs',action='store_true',help='Kanripo: retain full originals; clean and quarantine per paragraph')
 q.add_argument('--kanripo-page-aware',action='store_true',help='Opt in to page-aware-v2 preparation; requires --kind kanripo --paragraphs')
 q.add_argument('--kanripo-quarantine-headings',action='store_true',help='Retain standalone Org headings outside the training text. Requires --kind kanripo --paragraphs')
 q=sub.add_parser('catalogue');q.add_argument('--root',required=True)
 q=sub.add_parser('search');q.add_argument('query');q.add_argument('--limit',type=int,default=10)
 q=sub.add_parser('snapshot');q.add_argument('--out',required=True)
 q=sub.add_parser('merge');q.add_argument('--incoming',required=True)
 sub.add_parser('audit')
 sub.add_parser('quality')
 sub.add_parser('index')
 sub.add_parser('stats')
 a=p.parse_args()
 if a.command=='ingest' and a.kanripo_quarantine_headings and (a.kind!='kanripo' or not a.paragraphs):
  p.error('heading quarantine requires --kind kanripo --paragraphs')
 if a.command=='ingest' and a.kanripo_page_aware and (a.kind!='kanripo' or not a.paragraphs):
  p.error('page-aware mode requires Kanripo paragraph ingestion (--kind kanripo --paragraphs)')
 if a.command in ('merge','audit','quality','index'):
  from .merge import merge_database,audit_database,build_exact_index
  if a.command=='merge':out=merge_database(a.db,a.incoming)
  elif a.command=='audit':out=audit_database(a.db)
  elif a.command=='quality':
   from .quality import audit_quality
   out=audit_quality(a.db)
  else:out=build_exact_index(a.db,progress_every=0)
  print(json.dumps(out,ensure_ascii=False,indent=2));return
 Path(a.db).parent.mkdir(parents=True,exist_ok=True)
 with CorpusStore(a.db) as store:
  if a.command=='ingest':out=ingest_tree(store,a.kind,a.root,a.status,paragraphs=a.paragraphs,kanripo_page_aware=a.kanripo_page_aware,kanripo_quarantine_headings=a.kanripo_quarantine_headings)
  elif a.command=='catalogue':
   rev=revision(a.root);sources={s['source_id'] for s in store.list_sources()};n=0
   for entry in catalogue_entries(a.root):
    sid='catalogue:'+entry['id']+'@'+rev
    if sid not in sources:store.add_source(sid,url=entry['url'],revision=rev,license_name='CC-BY-SA-4.0',metadata={**entry,'kind':'catalogue_entry','text_acquired':False,'revision_kind':'catalogue_revision'})
    n+=1
   out={'catalogue_entries':n,'revision':rev}
  elif a.command=='search':out=store.search(a.query,a.limit)
  elif a.command=='snapshot':
   from .snapshot import export_snapshot
   with store.transaction():out=export_snapshot(store,a.out)
  else:out=store.stats()
  print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
