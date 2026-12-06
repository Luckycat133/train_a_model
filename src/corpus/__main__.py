"""Explicit catalogue/ingest/seal operations. This CLI never starts training."""
import argparse,json
from pathlib import Path
from .store import CorpusStore
from .sources import ingest_tree,catalogue_entries,revision

def main():
 p=argparse.ArgumentParser();p.add_argument('--db',required=True);sub=p.add_subparsers(dest='command',required=True)
 q=sub.add_parser('ingest');q.add_argument('--kind',choices=['poetry','niutrans','kanripo'],required=True);q.add_argument('--root',required=True);q.add_argument('--status',choices=['review','approved','rejected'],default='review')
 q.add_argument('--paragraphs',action='store_true',help='Kanripo: retain full originals; clean and quarantine per paragraph')
 q=sub.add_parser('catalogue');q.add_argument('--root',required=True)
 q=sub.add_parser('search');q.add_argument('query');q.add_argument('--limit',type=int,default=10)
 q=sub.add_parser('snapshot');q.add_argument('--out',required=True)
 sub.add_parser('stats')
 a=p.parse_args();Path(a.db).parent.mkdir(parents=True,exist_ok=True)
 with CorpusStore(a.db) as store:
  if a.command=='ingest':out=ingest_tree(store,a.kind,a.root,a.status,paragraphs=a.paragraphs)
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
