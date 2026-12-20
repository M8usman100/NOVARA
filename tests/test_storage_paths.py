import tempfile
import unittest
from pathlib import Path

from novara_evidence import SQLiteEvidenceStore
from novara_storage import SQLiteExperienceStore


class SQLitePathTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def test_evidence_store_creates_missing_parent_directories(self):
        path = Path(self.tempdir.name) / "data" / "nested" / "evidence.sqlite3"
        store = SQLiteEvidenceStore(path)
        self.assertTrue(path.is_file())
        self.assertEqual(store.count(), 0)

    def test_experience_store_creates_missing_parent_directories(self):
        path = Path(self.tempdir.name) / "data" / "nested" / "experience.sqlite3"
        store = SQLiteExperienceStore(path)
        self.assertTrue(path.is_file())
        self.assertEqual(store.count(), 0)

    def test_experience_store_rejects_memory_database(self):
        with self.assertRaises(ValueError):
            SQLiteExperienceStore(":memory:")

    def test_experience_store_rejects_boolean_timeout(self):
        path = Path(self.tempdir.name) / "experience.sqlite3"
        with self.assertRaises(TypeError):
            SQLiteExperienceStore(path, timeout=True)


if __name__ == "__main__":
    unittest.main()
