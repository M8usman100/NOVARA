"""Reproducible BM25 evaluation on the official BEIR SciFact test split."""
from __future__ import annotations
import argparse, csv, hashlib, io, json, time, urllib.error, urllib.request, zipfile
from pathlib import Path
from novara_search import Document, SearchIndex
from benchmarks.ir_eval import evaluate
DATASET_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
ARCHIVE_MD5 = "5f7d1de60b170fc8027bb7898e2efca1"
MAX_ARCHIVE_BYTES = 100 * 1024 * 1024

def _download(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.stat().st_size <= MAX_ARCHIVE_BYTES and hashlib.md5(path.read_bytes()).hexdigest() == ARCHIVE_MD5:
            return path
        path.unlink()
    request = urllib.request.Request(DATASET_URL, headers={"User-Agent": "NOVARA-IR-benchmark/1.0"})
    temp = path.with_suffix(path.suffix + ".part")
    for attempt in range(3):
        total = 0
        try:
            with urllib.request.urlopen(request, timeout=60) as response, temp.open("wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk: break
                    total += len(chunk)
                    if total > MAX_ARCHIVE_BYTES: raise ValueError("SciFact archive exceeds safety size limit.")
                    out.write(chunk)
            if hashlib.md5(temp.read_bytes()).hexdigest() != ARCHIVE_MD5:
                raise ValueError("Downloaded SciFact archive failed its pinned checksum.")
            temp.replace(path)
            return path
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f"SciFact download failed (HTTP {exc.code}).") from exc
            time.sleep(2 ** attempt)
        except urllib.error.URLError as exc:
            if attempt == 2:
                raise RuntimeError("SciFact download timed out or failed after 3 attempts.") from exc
            time.sleep(2 ** attempt)
        finally:
            if temp.exists(): temp.unlink()
    raise RuntimeError("SciFact download failed after 3 attempts.")

def _member(zf: zipfile.ZipFile, suffix: str) -> str:
    matches = [name for name in zf.namelist() if name.endswith(suffix)]
    if len(matches) != 1: raise ValueError(f"Expected exactly one archive member ending in {suffix!r}.")
    return matches[0]

def load_archive(path: str | Path, split: str = "test"):
    path = Path(path)
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if digest != ARCHIVE_MD5: raise ValueError(f"SciFact archive checksum mismatch: expected {ARCHIVE_MD5}, got {digest}")
    with zipfile.ZipFile(path) as zf:
        if sum(item.file_size for item in zf.infolist()) > MAX_ARCHIVE_BYTES: raise ValueError("Uncompressed SciFact archive exceeds safety size limit.")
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

def run(archive: str | Path, split: str = "test") -> dict:
    corpus, queries, qrels, digest = load_archive(archive, split)
    index = SearchIndex()
    for document in corpus: index.add_document(document)
    at10, at100 = evaluate(index, queries, qrels, k=10), evaluate(index, queries, qrels, k=100)
    return {"dataset":"BEIR/SciFact","archive_md5":digest,"split":split,
            "retrieval":"NOVARA BM25 (k1=1.2, b=0.75)","corpus_documents":len(corpus),
            "queries_loaded":len(queries),"qrels_loaded":sum(len(v) for v in qrels.values()),
            "evaluated_queries":at10["query_count"],"nDCG@10":at10["ndcg_at_k"],
            "MRR@10":at10["mrr_at_k"],"Recall@100":at100["recall_at_k"]}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive"); parser.add_argument("--cache-dir",default=".cache/beir")
    parser.add_argument("--split",default="test"); parser.add_argument("--output")
    args=parser.parse_args()
    archive=Path(args.archive) if args.archive else _download(Path(args.cache_dir)/"scifact.zip")
    result=run(archive,args.split); rendered=json.dumps(result,indent=2,sort_keys=True,allow_nan=False)
    print(rendered)
    if args.output:
        target=Path(args.output); target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(rendered+"\n",encoding="utf-8")
if __name__ == "__main__": main()
