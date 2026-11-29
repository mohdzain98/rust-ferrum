"""Unit tests for the Python harness helpers.

Tokenizer cases mirror crates/common/src/tokenizer.rs so both sides stay in
step; metric cases are small enough to check by hand. Run from python/ with:
    .venv/bin/python -m unittest discover tests
"""

import math
import unittest

import numpy as np

from baseline import top_k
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


class TopKTest(unittest.TestCase):
    """Baseline top-k must order exactly like the Rust top_k."""

    def test_ties_and_positive_only(self) -> None:
        scores = np.array([1.0, 3.0, 1.0, 3.0, 0.0, -1.0])
        self.assertEqual(top_k(scores, 3).tolist(), [1, 3, 0])
        self.assertEqual(top_k(scores, 10).tolist(), [1, 3, 0, 2])


if __name__ == "__main__":
    unittest.main()
