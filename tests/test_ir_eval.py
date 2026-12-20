import tempfile
import unittest
from pathlib import Path

from benchmarks.ir_eval import evaluate, load_corpus, load_queries, load_qrels
from novara_search import SearchIndex


class InformationRetrievalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.root = Path(self.tempdir.name)

    def write(self, name, content):
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_metrics_match_hand_calculated_ranking(self):
        index = SearchIndex()
        index.add_document(__import__("novara_search").Document("d1", "apple", "fruit"))
        index.add_document(__import__("novara_search").Document("d2", "apple", "apple apple"))
        index.add_document(__import__("novara_search").Document("d3", "banana", "fruit"))
        metrics = evaluate(
            index,
            {"q1": "apple"},
            {"q1": {"d1": 1, "d2": 2, "d3": 0}},
            k=2,
        )
        # BM25 ranks the two apple documents; both are relevant.
        self.assertEqual(metrics["query_count"], 1)
        self.assertEqual(metrics["mrr_at_k"], 1.0)
        self.assertEqual(metrics["recall_at_k"], 1.0)
        self.assertGreater(metrics["ndcg_at_k"], 0.0)
        self.assertLessEqual(metrics["ndcg_at_k"], 1.0)

    def test_qrels_for_missing_documents_remain_in_recall_denominator(self):
        index = SearchIndex()
        index.add_document(__import__("novara_search").Document("d1", "apple", "fruit"))
        metrics = evaluate(
            index,
            {"q1": "apple"},
            {"q1": {"d1": 1, "missing": 1}},
            k=10,
        )
        self.assertEqual(metrics["recall_at_k"], 0.5)

    def test_tsv_loaders_validate_ids_and_relevance(self):
        corpus = self.write(
            "corpus.tsv",
            "doc_id\ttitle\ttext\nd1\tTitle\tText\n",
        )
        queries = self.write("queries.tsv", "query_id\tquery\nq1\tsearch\n")
        qrels = self.write("qrels.tsv", "query_id\tdoc_id\trelevance\nq1\td1\t2\n")
        self.assertEqual(load_corpus(corpus)[0].id, "d1")
        self.assertEqual(load_queries(queries), {"q1": "search"})
        self.assertEqual(load_qrels(qrels), {"q1": {"d1": 2}})
        bad = self.write("bad-qrels.tsv", "query_id\tdoc_id\trelevance\nq1\td1\t-1\n")
        with self.assertRaises(ValueError):
            load_qrels(bad)

    def test_empty_relevance_set_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(SearchIndex(), {"q1": "x"}, {"q1": {"d1": 0}})


if __name__ == "__main__":
    unittest.main()
