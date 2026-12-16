import math
import unittest

from novara_search import Document, SearchIndex
from novara_search.index import tokenize


class TokenizationTests(unittest.TestCase):
    def test_casefolds_and_preserves_unicode_words(self):
        self.assertEqual(tokenize("NOVARA Café 你好"), ("novara", "café", "你好"))

    def test_normalizes_canonically_equivalent_unicode(self):
        self.assertEqual(tokenize("café"), tokenize("cafe\u0301"))

    def test_preserves_non_composable_combining_marks(self):
        self.assertEqual(tokenize("a\\u0338"), ("a\\u0338",))

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            tokenize(None)


class SearchIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = SearchIndex()
        self.index.add_document(Document("a", "Red apple", "Fresh fruit"))
        self.index.add_document(Document("b", "Blue car", "Fast vehicle"))
        self.index.add_document(Document("c", "Apple orchard", "Apple fruit harvest"))

    def test_ranks_relevant_documents_and_explains_score(self):
        results = self.index.search("apple fruit")
        self.assertEqual([item.document.id for item in results], ["c", "a"])
        for result in results:
            self.assertAlmostEqual(
                result.score, sum(value for _, value in result.term_scores)
            )
            self.assertGreater(result.score, 0)

    def test_unmatched_and_empty_queries_return_no_results(self):
        self.assertEqual(self.index.search("spaceship"), [])
        self.assertEqual(self.index.search("  !!! "), [])

    def test_query_term_repetition_does_not_inflate_score(self):
        once = self.index.search("apple")
        repeated = self.index.search("apple apple apple")
        self.assertEqual(once, repeated)

    def test_document_length_normalization(self):
        index = SearchIndex()
        index.add_document(Document("short", "", "rareterm"))
        index.add_document(Document("long", "", "rareterm " + " filler" * 100))
        results = index.search("rareterm")
        self.assertEqual(results[0].document.id, "short")

    def test_ties_preserve_insertion_order(self):
        index = SearchIndex()
        index.add_document(Document("first", "", "same token"))
        index.add_document(Document("second", "", "same token"))
        self.assertEqual(
            [r.document.id for r in index.search("same")],
            ["first", "second"],
        )

    def test_add_and_remove_update_document_frequency(self):
        self.assertEqual(self.index.document_count, 3)
        self.assertTrue(self.index.remove_document("c"))
        self.assertFalse(self.index.remove_document("missing"))
        self.assertEqual(self.index.document_count, 2)
        self.assertEqual([r.document.id for r in self.index.search("apple")], ["a"])

    def test_metadata_is_snapshotted_on_insert(self):
        metadata = {"source": "original"}
        index = SearchIndex()
        index.add_document(Document("snapshot", "", "alpha", metadata))
        metadata["source"] = "mutated"
        result = index.search("alpha")[0]
        self.assertEqual(result.document.metadata["source"], "original")
        with self.assertRaises(TypeError):
            result.document.metadata["source"] = "changed"

    def test_remove_and_reinsert_moves_document_to_end_of_ties(self):
        index = SearchIndex()
        index.add_document(Document("a", "", "same"))
        index.add_document(Document("b", "", "same"))
        index.remove_document("a")
        index.add_document(Document("a", "", "same"))
        self.assertEqual([r.document.id for r in index.search("same")], ["b", "a"])

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            self.index.add_document(Document("a", "", "replacement"))

    def test_invalid_documents_are_rejected(self):
        with self.assertRaises(TypeError):
            self.index.add_document("not a document")
        with self.assertRaises(ValueError):
            self.index.add_document(Document(" ", "", ""))

    def test_invalid_parameters_are_rejected(self):
        for kwargs in ({"k1": 0}, {"b": -0.1}, {"b": 1.1},
                       {"k1": math.inf}, {"k1": True}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError)):
                    SearchIndex(**kwargs)

    def test_invalid_limits_are_rejected(self):
        for limit in (0, -1):
            with self.assertRaises(ValueError):
                self.index.search("apple", limit=limit)
        with self.assertRaises(TypeError):
            self.index.search("apple", limit=True)


if __name__ == "__main__":
    unittest.main()
