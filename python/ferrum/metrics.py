"""Ranking metrics used to score every system with the same code.

recall@k and nDCG@k follow the BEIR / pytrec_eval definitions: linear gain
from qrels relevance, 1/log2(rank + 1) discount, ideal order from qrels.
evaluate.py cross-checks these against pytrec_eval on real runs.
"""

import math


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    """Fraction of relevant documents (relevance > 0) found in the top k.

    Returns 0.0 when the query has no relevant documents.
    """
    positives = {doc for doc, rel in relevant.items() if rel > 0}
    if not positives:
        return 0.0
    found = sum(1 for doc in ranked[:k] if doc in positives)
    return found / len(positives)


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int) -> float:
    """Normalised discounted cumulative gain of the top k.

    Returns 0.0 when the query has no relevant documents.
    """
    dcg = sum(
        max(relevant.get(doc, 0), 0) / math.log2(rank + 2) for rank, doc in enumerate(ranked[:k])
    )
    ideal_gains = sorted((rel for rel in relevant.values() if rel > 0), reverse=True)[:k]
    idcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal_gains))
    return dcg / idcg if idcg > 0 else 0.0
