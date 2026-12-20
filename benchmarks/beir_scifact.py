"""Reproducible BM25 evaluation on the pinned BEIR SciFact test split."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, io, json, time, urllib.error, urllib.request, zipfile
from pathlib import Path
from novara_search import Document, SearchIndex
from benchmarks.ir_eval import evaluate

CORPUS_REVISION = "dfb5d0e7aa6f2ace386740fdf81d6908a454a636"
QRELS_REVISION = "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"
CORPUS_URL = f"https://huggingface.co/datasets/BeIR/scifact/resolve/{CORPUS_REVISION}/corpus.jsonl.gz"
QUERIES_URL = f"https://huggingface.co/datasets/BeIR/scifact/resolve/{CORPUS_REVISION}/queries.jsonl.gz"
QRELS_URL = f"https://huggingface.co/datasets/BeIR/scifact-qrels/resolve/{QRELS_REVISION}/test.tsv"
CORPUS_SHA256 = "2f4a2a264485e5b5b95ae9cd5534817447757423991a4767d6da811539c0853e"
QUERIES_SHA256 = "c29574b9cb8fdf043df8494f689de15f4604ac4b585eb34bda9b6a389aa6c4d3"
QRELS_SHA256 = "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c"
QRELS_SIZE = 5389
ARCHIVE_MD5 = "5f7d1de60b170fc8027bb7898e2efca1"
MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
_DEFAULT_CHECKSUM = object()

def _download_url(url: str, path: Path, *, expected_sha256: str | None = None,
                  expected_size: int | None = None, max_bytes: int = MAX_ARCHIVE_BYTES) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    def valid(candidate: Path) -> bool:
        if not candidate.exists() or candidate.stat().st_size > max_bytes: return False
        if expected_size is not None and candidate.stat().st_size != expected_size: return False
        if expected_sha256 is not None:
            return hashlib.sha256(candidate.read_bytes()).hexdigest() == expected_sha256
        return True
    if valid(path): return path
    if path.exists(): path.unlink()
    request = urllib.request.Request(url, headers={"User-Agent": "NOVARA-IR-benchmark/1.0"})
    temp = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        total = 0
        try:
            with urllib.request.urlopen(request, timeout=60) as response, temp.open("wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk: break
                    total += len(chunk)
                    if total > max_bytes: raise ValueError("Dataset file exceeds safety size limit.")
                    out.write(chunk)
            if expected_size is not None and total != expected_size:
                raise ValueError("Downloaded dataset file has an unexpected size.")
            if expected_sha256 is not None and hashlib.sha256(temp.read_bytes()).hexdigest() != expected_sha256:
                raise ValueError("Downloaded dataset file failed its pinned SHA-256 checksum.")
            temp.replace(path)
            return path
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f"Dataset download failed (HTTP {exc.code}).") from exc
            time.sleep(2 ** attempt)
        except urllib.error.URLError as exc:
            if attempt == 2:
                raise RuntimeError("Dataset download timed out or failed after 3 attempts.") from exc
            time.sleep(2 ** attempt)
        finally:
            if temp.exists(): temp.unlink()
    raise RuntimeError("Dataset download failed after 3 attempts.")

def _read_gzip(path: Path) -> bytes:
    chunks, total = [], 0
    with gzip.open(path, "rb") as source:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk: break
            total += len(chunk)
            if total > MAX_ARCHIVE_BYTES: raise ValueError("Uncompressed dataset file exceeds safety size limit.")
            chunks.append(chunk)
    return b"".join(chunks)

def _download(path: Path) -> tuple[Path, dict]:
    """Fetch immutable Hugging Face BEIR files and build the standard BEIR ZIP layout."""
    cache = path.parent
    corpus_gz = _download_url(CORPUS_URL, cache / f"corpus-{CORPUS_REVISION}.jsonl.gz", expected_sha256=CORPUS_SHA256)
    queries_gz = _download_url(QUERIES_URL, cache / f"queries-{CORPUS_REVISION}.jsonl.gz", expected_sha256=QUERIES_SHA256)
    qrels_tsv = _download_url(QRELS_URL, cache / f"test-{QRELS_REVISION}.tsv", expected_sha256=QRELS_SHA256, expected_size=QRELS_SIZE, max_bytes=1_000_000)
    qrels_bytes = qrels_tsv.read_bytes()
    qrels_bytes = qrels_bytes.lstrip(b"\xef\xbb\xbf\r\n \t")
    if not qrels_bytes.startswith(b"query-id\tcorpus-id\tscore"):
        raise ValueError(f"Pinned SciFact qrels file has an unexpected header: {qrels_bytes[:80]!r}")
    corpus_bytes, queries_bytes = _read_gzip(corpus_gz), _read_gzip(queries_gz)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("scifact/corpus.jsonl", corpus_bytes)
            archive.writestr("scifact/queries.jsonl", queries_bytes)
            archive.writestr("scifact/qrels/test.tsv", qrels_bytes)
        temp.replace(path)
    finally:
        if temp.exists(): temp.unlink()
    provenance = {
        "dataset": "BEIR/SciFact",
        "corpus_revision": CORPUS_REVISION,
        "queries_revision": CORPUS_REVISION,
        "qrels_revision": QRELS_REVISION,
        "corpus_sha256": CORPUS_SHA256,
        "queries_sha256": QUERIES_SHA256,
        "qrels_sha256": QRELS_SHA256,
        "qrels_size_bytes": QRELS_SIZE,
    }
    return path, provenance

def _member(zf: zipfile.ZipFile, suffix: str) -> str:
    matches = [name for name in zf.namelist() if name.endswith(suffix)]
    if len(matches) != 1: raise ValueError(f"Expected exactly one archive member ending in {suffix!r}.")
    return matches[0]

def load_archive(path: str | Path, split: str = "test", *, expected_md5=_DEFAULT_CHECKSUM):
    if expected_md5 is _DEFAULT_CHECKSUM: expected_md5 = ARCHIVE_MD5
    path = Path(path)
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if expected_md5 is not None and digest != expected_md5:
        raise ValueError(f"SciFact archive checksum mismatch: expected {expected_md5}, got {digest}")
    with zipfile.ZipFile(path) as zf:
        if sum(item.file_size for item in zf.infolist()) > MAX_ARCHIVE_BYTES:
            raise ValueError("Uncompressed SciFact archive exceeds safety size limit.")
        corpus_name, queries_name = _member(zf, "corpus.jsonl"), _member(zf, "queries.jsonl")
        qrels_name = _member(zf, f"qrels/{split}.tsv")
        corpus, seen_docs = [], set()
        with zf.open(corpus_name) as raw:
            for line in io.TextIOWrapper(raw, encoding="utf-8"):
                if not line.strip(): continue
                row = json.loads(line); doc_id = str(row["_id"])
                if not doc_id or doc_id in seen_docs: raise ValueError(f"Duplicate/empty document ID: {doc_id!r}")
                seen_docs.add(doc_id); corpus.append(Document(doc_id, row.get("title") or "", row.get("text") or ""))
        queries, seen_queries = {}, set()
        with zf.open(queries_name) as raw:
            for line in io.TextIOWrapper(raw, encoding="utf-8"):
                if not line.strip(): continue
                row = json.loads(line); query_id = str(row["_id"])
                if not query_id or query_id in seen_queries: raise ValueError(f"Duplicate/empty query ID: {query_id!r}")
                seen_queries.add(query_id); queries[query_id] = row["text"]
        qrels = {}
        with zf.open(qrels_name) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"), delimiter="\t")
            if not reader.fieldnames or not {"query-id", "corpus-id", "score"}.issubset(reader.fieldnames):
                raise ValueError("SciFact qrels TSV has an unexpected header.")
            for row in reader:
                qid, did, grade = str(row["query-id"]), str(row["corpus-id"]), int(row["score"])
                if grade < 0: raise ValueError("Negative relevance grade in qrels.")
                if did in qrels.setdefault(qid, {}): raise ValueError(f"Duplicate qrel: {qid}/{did}")
                qrels[qid][did] = grade
    return corpus, queries, qrels, digest

def run(archive: str | Path, split: str = "test", *,
        expected_md5=_DEFAULT_CHECKSUM, source_metadata: dict | None = None) -> dict:
    corpus, queries, qrels, digest = load_archive(archive, split, expected_md5=expected_md5)
    index = SearchIndex()
    for document in corpus: index.add_document(document)
    at10, at100 = evaluate(index, queries, qrels, k=10), evaluate(index, queries, qrels, k=100)
    result = {
        "dataset": "BEIR/SciFact", "archive_md5": digest, "split": split,
        "retrieval": "NOVARA BM25 (k1=1.2, b=0.75)",
        "corpus_documents": len(corpus), "queries_loaded": len(queries),
        "qrels_loaded": sum(len(v) for v in qrels.values()),
        "evaluated_queries": at10["query_count"],
        "nDCG@10": at10["ndcg_at_k"], "MRR@10": at10["mrr_at_k"],
        "Recall@100": at100["recall_at_k"],
    }
    if source_metadata is not None: result["source_metadata"] = source_metadata
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", help="Use the official BEIR SciFact ZIP and verify its MD5.")
    parser.add_argument("--cache-dir", default=".cache/beir")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.archive:
        result = run(args.archive, args.split, expected_md5=ARCHIVE_MD5)
    else:
        if args.split != "test": raise ValueError("Pinned Hugging Face mirror currently provides the test qrels split.")
        archive, provenance = _download(Path(args.cache_dir) / "scifact-hf.zip")
        result = run(archive, args.split, expected_md5=None, source_metadata=provenance)
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    print(rendered)
    if args.output:
        target = Path(args.output); target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered + "\n", encoding="utf-8")
if __name__ == "__main__": main()
