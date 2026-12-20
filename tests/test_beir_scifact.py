import hashlib, json, tempfile, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError
from benchmarks.beir_scifact import ARCHIVE_MD5, _download_url, load_archive, run

class FakeDownloadResponse:
    def __init__(self, payload): self.payload, self.position = payload, 0
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self, size=-1):
        if size < 0: size = len(self.payload)
        chunk = self.payload[self.position:self.position + size]
        self.position += len(chunk)
        return chunk

class SciFactBenchmarkTests(unittest.TestCase):
    def make_archive(self, path):
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("scifact/corpus.jsonl", json.dumps({"_id":"d1","title":"Causal","text":"Causal graph"})+"\n"+json.dumps({"_id":"d2","title":"Bayes","text":"Bayesian network"})+"\n")
            z.writestr("scifact/queries.jsonl", json.dumps({"_id":"q1","text":"causal graph"})+"\n")
            z.writestr("scifact/qrels/test.tsv", "query-id\tcorpus-id\tscore\nq1\td1\t1\n")
        return hashlib.md5(path.read_bytes()).hexdigest()

    def test_checksum_rejects_unpinned_archive(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"fake.zip"
            self.make_archive(path)
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_archive(path, expected_md5=ARCHIVE_MD5)

    def test_download_retries_transient_network_failure(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/"fixture.zip"
            self.make_archive(source)
            data=source.read_bytes()
            digest=hashlib.sha256(data).hexdigest()
            target=Path(d)/"cache"/"fixture.zip"
            import benchmarks.beir_scifact as module
            with patch("benchmarks.beir_scifact.urllib.request.urlopen",
                       side_effect=[URLError("timeout"),FakeDownloadResponse(data)]) as call, \
                 patch("benchmarks.beir_scifact.time.sleep"):
                self.assertEqual(_download_url("https://example.org/fixture.zip",target,expected_sha256=digest),target)
            self.assertEqual(call.call_count,2)
            self.assertEqual(target.read_bytes(),data)

    def test_loader_and_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"fixture.zip"
            digest=self.make_archive(path)
            import benchmarks.beir_scifact as module
            with patch.object(module, "ARCHIVE_MD5", digest):
                corpus, queries, qrels, got=load_archive(path, expected_md5=digest)
                self.assertEqual((len(corpus), len(queries), got), (2, 1, digest))
                result=run(path, expected_md5=digest)
                self.assertEqual(result["evaluated_queries"], 1)
                self.assertEqual(result["nDCG@10"], 1.0)
                self.assertEqual(result["MRR@10"], 1.0)
                self.assertEqual(result["Recall@100"], 1.0)

if __name__ == "__main__":
    unittest.main()
