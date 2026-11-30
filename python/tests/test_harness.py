"""Unit tests for the Python harness helpers.

Tokenizer cases mirror crates/common/src/tokenizer.rs so both sides stay in
step; metric cases are small enough to check by hand. Run from python/ with:
    .venv/bin/python -m unittest discover tests
"""

import math
import unittest

import numpy as np

from baseline import top_k
from evaluate import apply_ranking_rules, holm, paired_randomization_test, ranked_ids
from ferrum.metrics import ndcg_at_k, recall_at_k
from ferrum.tokenizer import tokenize


class TokenizerTest(unittest.TestCase):
    """Same cases as the Rust tokenizer tests."""

    def test_spec_example(self) -> None:
        self.assertEqual(
            tokenize("BRCA1-mutations in 5′ UTR (n=12)"),
            ["brca1", "mutations", "in", "5", "utr", "n", "12"],
        )

    def test_empty_and_separators(self) -> None:
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("  -- ,, () "), [])

    def test_greek_and_underscore(self) -> None:
        self.assertEqual(tokenize("TNF-α and IL-1β"), ["tnf", "α", "and", "il", "1β"])
        self.assertEqual(tokenize("ΑΒΓ"), ["αβγ"])
        self.assertEqual(tokenize("snake_case don't"), ["snake", "case", "don", "t"])


class MetricsTest(unittest.TestCase):
    """Hand-computed recall@k and nDCG@k values."""

    def test_recall(self) -> None:
        self.assertEqual(recall_at_k(["a", "x", "b"], {"a": 1, "b": 1, "c": 1}, 2), 1 / 3)
        self.assertEqual(recall_at_k(["a"], {}, 10), 0.0)

    def test_ndcg(self) -> None:
        self.assertEqual(ndcg_at_k(["a", "b"], {"a": 1, "b": 1}, 10), 1.0)
        expected = (1 / math.log2(3)) / 1.0
        self.assertAlmostEqual(ndcg_at_k(["x", "a"], {"a": 1}, 10), expected)
        self.assertEqual(ndcg_at_k(["x"], {"a": 1}, 10), 0.0)


class SignificanceTest(unittest.TestCase):
    """Paired randomization test sanity checks."""

    def test_identical_systems_are_not_significant(self) -> None:
        scores = np.linspace(0, 1, 50)
        self.assertEqual(paired_randomization_test(scores, scores), 1.0)

    def test_consistent_gain_is_significant(self) -> None:
        baseline = np.linspace(0, 0.8, 50)
        self.assertLess(paired_randomization_test(baseline, baseline + 0.1), 0.001)

    def test_seeded_result_is_reproducible(self) -> None:
        a = np.array([0.1, 0.5, 0.3, 0.9, 0.2])
        b = np.array([0.2, 0.4, 0.35, 0.8, 0.3])
        self.assertEqual(paired_randomization_test(a, b), paired_randomization_test(a, b))


class ComparisonRulesTest(unittest.TestCase):
    """Ranking rules used for the library comparison."""

    def test_drops_identical_and_nonpositive(self) -> None:
        hits = [
            {"doc_id": "q1", "score": 9.0},
            {"doc_id": "a", "score": 2.0},
            {"doc_id": "b", "score": 0.0},
            {"doc_id": "c", "score": -1.0},
        ]
        scores, identical, nonpositive = apply_ranking_rules("q1", hits)
        self.assertEqual((scores, identical, nonpositive), ({"a": 2.0}, 1, 2))

    def test_ties_break_by_doc_id_descending_like_trec_eval(self) -> None:
        self.assertEqual(ranked_ids({"a": 1.0, "b": 1.0, "z": 2.0}), ["z", "b", "a"])

    def test_holm(self) -> None:
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


class TopKTest(unittest.TestCase):
    """Baseline top-k must order exactly like the Rust top_k."""

    def test_ties_and_positive_only(self) -> None:
        scores = np.array([1.0, 3.0, 1.0, 3.0, 0.0, -1.0])
        self.assertEqual(top_k(scores, 3).tolist(), [1, 3, 0])
        self.assertEqual(top_k(scores, 10).tolist(), [1, 3, 0, 2])


if __name__ == "__main__":
    unittest.main()
