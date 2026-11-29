# bm25-proximity

**Question:** does a bonus for query words that occur close together improve BM25 on SciFact?

**Answer: no.** The α chosen on train gives +0.0006 nDCG@10 on test (p = 0.69), and only changes 10 of 300 queries. Larger α values make results significantly worse. Median latency rises 2.2×.

## Method

```text
bonus(q, d) = Σ over pairs of distinct query words a, b with gap(a, b) ≤ window:
              max(0, min(idf(a), idf(b))) / gap(a, b)²
score(q, d) = bm25(q, d) + α · bonus(q, d)
```

- `gap` = the smallest distance in tokens between any occurrence of `a` and any occurrence of `b` (adjacent = 1).
- `1/gap²` and `window = 5` follow Rasolofo & Savoy (2003). The min-IDF weight keeps common word pairs ("of the") from counting much.
- Only the BM25 top 100 are re-scored, so the bonus can reorder but not add documents.
- Code: `crates/bm25/src/proximity.rs`; positions stored in `crates/bm25/src/index.rs`.

Protocol, fixed before looking at test:
1. Sweep α ∈ {0.05, 0.1, 0.2, 0.5, 1, 2} on the **train** split (809 queries), window 5.
2. Take the α with the best train nDCG@10.
3. Run that α once on the **test** split (300 queries).
4. Paired randomization test (sign flip, 10,000 permutations, seed 0) against `rust-bm25` on the same queries.

Commands:
```sh
make run NAME=bm25-proximity/train SPLIT=train ALPHAS="0.05 0.1 0.2 0.5 1 2"
make run NAME=bm25-proximity/test  SPLIT=test  ALPHAS="0.05"
```

Setup: BEIR SciFact; Apple M1, 8 cores, 17.2 GB; rustc 1.100.1; release build; one run per system. Runs `20261129T111723Z` (train) and `20261129T111740Z` (test), both on commit `6ea14ca` with a clean tree (`env.json`). An earlier run on uncommitted code gave identical quality numbers.

## Step 1: tuning on train (809 queries)

| α | nDCG@10 | Δ vs BM25 | p | wins / losses / ties | recall@10 |
|---|---------|-----------|---|----------------------|-----------|
| — (BM25) | 0.6584 | | | | 0.7837 |
| 0.05 | 0.6597 | +0.0013 | 0.27 | 12 / 14 / 783 | 0.7837 |
| 0.1 | 0.6591 | +0.0006 | 0.67 | 23 / 24 / 762 | 0.7820 |
| 0.2 | 0.6589 | +0.0005 | 0.81 | 40 / 40 / 729 | 0.7795 |
| 0.5 | 0.6524 | −0.0060 | 0.075 | 56 / 81 / 672 | 0.7742 |
| 1 | 0.6443 | −0.0141 | 0.003 | 70 / 120 / 619 | 0.7655 |
| 2 | 0.6218 | −0.0366 | 0.0001 | 72 / 159 / 578 | 0.7468 |

Best on train: α = 0.05. No α is significantly better than BM25. From α = 0.5 up, the larger the bonus, the worse the ranking.

## Step 2: reported on test (300 queries)

| System | recall@10 | nDCG@10 | p50 latency | p95 latency | Index build |
|--------|-----------|---------|-------------|-------------|-------------|
| rust-bm25 | 0.7740 | 0.6519 | 44.2 µs | 171.7 µs | 130.0 ms |
| rust-bm25-prox-a0.05 | 0.7740 | 0.6525 | 97.0 µs | 213.4 µs | 126.9 ms |
| py-rank-bm25 | 0.7740 | 0.6519 | 10,248.5 µs | 20,082.2 µs | 429.7 ms |

nDCG@10 difference +0.0006, p = 0.69, 6 wins / 4 losses / 290 ties. Recall@10 identical.

## Costs

- **Latency:** p50 2.2× slower than plain BM25 (97.0 vs 44.2 µs), from re-scoring 100 candidates with a binary search per query word per candidate. The plain-BM25 p95 of 171.7 µs in this run is an outlier: the other five plain-BM25 runs today had p95 64.7–70.3 µs. Against those, the proximity p95 (203–217 µs in every run) is about 3× slower. These are single runs. The criterion benchmark (`make bench`, repeated with confidence intervals) gives a mean of 108.9 µs per query with the twist against 40.3 µs without, 2.7× slower. See `crates/bm25/README.md`.
- **Memory:** 1,167,874 positions × 4 bytes = 4.7 MB, plus one offset per posting.
- **Index build:** 127–144 ms across today's runs, against 134–138 ms before positions were stored. The difference is within run-to-run noise.

## Why it failed (hypotheses, not tested yet)

1. **Not length-normalised.** A long abstract has more occurrences, so more chances for some pair to be close. The bonus therefore leans towards long documents, which BM25's `b` deliberately corrects for. This would explain why large α hurts.
2. **SciFact's hard cases are vocabulary mismatch.** A claim and its supporting abstract often use different words. Proximity can only reorder documents BM25 already found, and the 290 ties show that for most queries the top 10 barely moves.
3. **Claims are full sentences.** Many query words are common in biomedical text, so close pairs often happen by chance.

## Next experiments that could rescue or kill it

- Saturate and normalise the bonus as BM25TP does: `(k1 + 1)·acc / (K + acc)` with the same document-length factor `K` as BM25. This directly tests hypothesis 1.
- Count only pairs that are adjacent in the query (phrase-like), not all pairs.
- Tune `window` (2, 3, 10) on train as well as α.
- Try a dataset with short keyword queries (e.g. BEIR NFCorpus or TREC-COVID titles), where phrases matter more.

## Prior work

- Rasolofo & Savoy (2003), *Term proximity scoring for keyword-based retrieval systems*: the BM25TP model this follows.
- Büttcher, Clarke & Lushman (2006), *Term proximity scoring for ad-hoc retrieval on very large text collections*.
- Tao & Zhai (2007), *An exploration of proximity measures in information retrieval*: found minimum-distance measures work best, but with modest gains.
