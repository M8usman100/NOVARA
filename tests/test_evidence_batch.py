import tempfile, unittest
from pathlib import Path
from novara_evidence import EvidenceRecord, SQLiteEvidenceStore

class EvidenceBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store=SQLiteEvidenceStore(Path(self.tmp.name)/"batch.sqlite3")
    def record(self,eid,uri):
        return EvidenceRecord(evidence_id=eid,query_id="q",source_id="fixture",source_type="test",
            source_uri=uri,retrieved_at="2026-12-20T10:00:00Z",title=eid,text="body")
    def test_batch_appends_all_records(self):
        ids=self.store.add_records([self.record("a","https://a.example"),self.record("b","https://b.example")])
        self.assertEqual(ids,["a","b"]); self.assertEqual(self.store.count(),2)
    def test_duplicate_id_rolls_back_entire_batch(self):
        with self.assertRaises(ValueError):
            self.store.add_records([self.record("same","https://a.example"),self.record("same","https://b.example")])
        self.assertEqual(self.store.count(),0)
    def test_invalid_late_record_prevents_all_writes(self):
        with self.assertRaises(ValueError):
            self.store.add_records([self.record("ok","https://a.example"),self.record("bad","file:///etc/passwd")])
        self.assertEqual(self.store.count(),0)
    def test_add_record_uses_batch_path(self):
        self.assertEqual(self.store.add_record(self.record("one","https://one.example")),"one")
        self.assertEqual(self.store.count(),1)
if __name__=="__main__": unittest.main()
