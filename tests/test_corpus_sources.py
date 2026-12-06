import json,tempfile,unittest
from pathlib import Path
from src.corpus.sources import poetry_records,kanripo_records,catalogue_entries,work_id
class SourcesTest(unittest.TestCase):
 def test_poetry_lists_nested_original_fields(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'四书五经';p.mkdir();(p/'mengzi.json').write_text(json.dumps([{'chapter':'一','paragraphs':['民為貴。'],'translation':'modern translation'},{'chapter':'二','paragraphs':['社稷次之。']}]))
   r=list(poetry_records(d));self.assertEqual(len(r),2);self.assertEqual(r[0]['work_id'],r[1]['work_id']);self.assertEqual(r[0]['original_text'],'民為貴。');self.assertNotIn('modern',r[0]['original_text'])
 def test_nested_paragraph_objects(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'蒙学';p.mkdir();(p/'qianjiashi.json').write_text(json.dumps({'content':[{'chapter':'雨','paragraphs':[{'subchapter':'一','paragraphs':['落日放船好。']},{'subchapter':'二','paragraphs':['雨來沾席上。']}]}]}))
   r=list(poetry_records(d));self.assertEqual(len(r),2);self.assertEqual(r[1]['original_text'],'雨來沾席上。')
 def test_tune_name_does_not_merge_distinct_poems(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'宋词';p.mkdir();(p/'ci.json').write_text(json.dumps([{'author':'甲','rhythmic':'如夢令','paragraphs':['紅雨綠雲。']},{'author':'甲','rhythmic':'如夢令','paragraphs':['昨夜雨疏。']}]))
   r=list(poetry_records(d));self.assertNotEqual(r[0]['work_id'],r[1]['work_id'])
 def test_kanripo_original_and_unresolved_gaiji(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'KR1a0001_001.txt';raw='# -*- mode: mandoku-view -*-\n#+TITLE: 周易\n<pb:one>¶\n** 乾\n元亨利貞。&KR001;'
   p.write_text(raw);r=list(kanripo_records(d))[0];self.assertEqual(r['original_text'],raw);self.assertNotIn('pb:',r['prepared_text']);self.assertIn('unresolved_gaiji',r['flags']);self.assertIn('元亨利貞',r['prepared_text'])
 def test_symlink_not_read(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'全唐诗';p.mkdir();outside=Path(d)/'sensitive';outside.write_text('[{"paragraphs":["private"]}]');(p/'poet.json').symlink_to(outside)
   self.assertEqual(list(poetry_records(d)),[])
 def test_canonical_work_shared_across_script(self):
  self.assertEqual(work_id(book='論語'),work_id(book='论语'))
if __name__=='__main__':unittest.main()


def test_paragraph_quarantine_preserves_parent_and_book_identity(tmp_path):
    from src.corpus.sources import _ingest_paragraphs
    from src.corpus.store import CorpusStore
    body='天地玄黃\n\nbad &KR123;\n\n宇宙洪荒'
    record={'record_id':'book_001.txt','work_id':'book','original_text':'#+TITLE: book\n'+body,'prepared_text':body,'metadata':{'book':'book'}}
    with CorpusStore(tmp_path/'paragraph.sqlite3') as store:
        store.add_source('s',url='https://example.org',revision='fixed',license_name='MIT',status='approved')
        assert _ingest_paragraphs(store,'s',record)==4
        rows=list(store.iter_documents());admitted=list(store.iter_documents(admitted_only=True))
        assert {r['clean_text'] for r in admitted}=={'天地玄黃','宇宙洪荒'}
        assert {r['work_id'] for r in rows}=={'book'}
        parent=next(r for r in rows if r['flags']==['provenance_only'])
        assert parent['original_text']==record['original_text']
        for row in rows:
            if row==parent:continue
            assert row['metadata']['parent_doc_id']==parent['doc_id']
            start,end=row['metadata']['prepared_offsets']
            assert row['original_text']==body[start:end]
        assert any('unresolved_gaiji' in r['flags'] for r in rows)


def test_untracked_text_cannot_be_attributed_to_a_pinned_git_revision(tmp_path):
    import subprocess
    import pytest
    from src.corpus.sources import ingest_tree
    from src.corpus.store import CorpusStore
    root=tmp_path/'KR2a0001';root.mkdir()
    def git(*args):
        return subprocess.run(['git',*args],cwd=root,check=True,capture_output=True)
    git('init')
    (root/'KR2a0001_001.txt').write_text('#+TITLE: 史記\n天地玄黃',encoding='utf-8')
    git('add','KR2a0001_001.txt')
    git('-c','user.name=Corpus Test','-c','user.email=corpus@example.invalid','commit','-m','fixture')
    (root/'KR2a0001_002.txt').write_text('#+TITLE: 史記\n冒名新文',encoding='utf-8')
    db=tmp_path/'data.sqlite3'
    with pytest.raises(ValueError,match='not tracked'):
        with CorpusStore(db) as store:
            ingest_tree(store,'kanripo',root,'approved',paragraphs=True)
    with CorpusStore(db) as store:
        assert store.stats()['total_documents']==0
