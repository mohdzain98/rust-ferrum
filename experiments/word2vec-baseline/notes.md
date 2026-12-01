# word2vec baseline: our Rust skip-gram vs gensim on text8

**Question:** with the same settings, single thread, does our from-scratch skip-gram with negative sampling give the same word-similarity and analogy scores as gensim, and how does its training time compare?

**Plan:** [docs/projects/02-word2vec.md](../../docs/projects/02-word2vec.md), M6. Raw data in this folder: `results.csv` (one row per system and seed), `summary.csv` (mean, min, max over seeds), `runs.json` (all scores and training metadata), `env.json`.

## Setup

- **Corpus:** text8, 17,005,207 words, cut into 10,000-word sentences (gensim's `Text8Corpus`; ours does the same).
- **Settings (both):**
  - skip-gram, negative sampling with 5 negatives, count^0.75;
  - dim 100, window 5 (dynamic), min_count 5, sample 1e-3;
  - alpha 0.025 → 0.0001, 5 epochs.
  - Vocabulary: 71,290 words for both.
- **Seeds:** 1, 2, 3 for each system.
  - Our frozen evaluation loss was off (`--eval-pairs 0`), so the timed work matches gensim's.
  - gensim ran with `PYTHONHASHSEED=0`, because its vector initialisation uses Python's `hash()`.
- **Threads:**
  - ours: 1 thread.
  - gensim 4.4.0: `workers=1`. That's one training thread plus a thread that feeds it batches.
- **Evaluation** (`python/evaluate_vectors.py`, the same code for both):
  - **Similarity:** Spearman ρ between human scores and cosine similarity, on the pairs whose two words both have vectors.
    - WordSim-353: 351 of 353 pairs.
    - SimLex-999: 992 of 999.
    - Rare Words: only 951 of 2,014.
  - **Analogies:** Google analogies, gensim `evaluate_word_analogies`; 17,827 of 19,544 questions answerable.
- **Machine:** Apple M1, 16 GiB; rustc 1.100.1; Python 3.11.5, gensim 4.4.0, scipy 1.17.1. Runs were sequential, one at a time.
- **Provenance:** commit `69e5a24` plus the uncommitted harness (`word2vec_gensim.py`, `evaluate_vectors.py`, `run_word2vec.py`), committed with these notes. The Rust code was unchanged.

## Results

Mean over 3 seeds (min–max):

| | ours | gensim |
|---|---|---|
| WordSim-353 ρ | 0.680 (0.673–0.694) | 0.683 (0.679–0.687) |
| SimLex-999 ρ | 0.311 (0.307–0.317) | 0.310 (0.304–0.313) |
| Rare Words ρ (951 covered pairs) | 0.386 (0.383–0.390) | 0.383 (0.376–0.389) |
| Analogies, all | 0.280 (0.277–0.284) | 0.282 (0.282–0.284) |
| Analogies, semantic (7,416) | **0.214** (0.208–0.219) | **0.226** (0.223–0.228) |
| Analogies, syntactic (10,411) | 0.327 (0.323–0.331) | 0.323 (0.322–0.323) |
| Training time, s | **289.1** (283.7–296.9) | 323.2 (312.8–329.2) |
| Words/s (raw words × epochs / s) | 294K | 263K |

Vocabulary building: ours 1.2 s, gensim 2.6 s.

## Findings

**Quality: the same on similarity, and nearly the same on analogies.**
- On WordSim-353, SimLex-999, Rare Words and overall analogy accuracy, the seed ranges of the two systems overlap. The differences between the means (≤ 0.003 ρ, 0.002 accuracy) are smaller than the spread between seeds of either system.
- **One consistent gap: semantic analogies** (capitals, currencies, family terms…). gensim scored higher on all 3 seeds: 0.226 vs 0.214, which is about 85 more correct answers out of 7,416. The ranges don't overlap.
  - On syntactic analogies ours is slightly higher (0.327 vs 0.323), and the ranges touch at 0.323.
  - **Cause unknown.** Candidates, none tested:
    - **pair roles:** gensim uses the context word's input vector to predict the center word, ours the reverse;
    - **sigmoid:** gensim uses a 1,000-entry lookup table, ours the exact value;
    - **random streams:** different random streams for subsampling, window draws and negatives.
  - Three seeds per system is little evidence. A test: rerun ours with the pair roles swapped and see whether the semantic gap closes.

**Speed: ours trains 1.12× faster on one core** (289 s vs 323 s mean). The ranges don't overlap: ours' slowest seed, 296.9 s, is faster than gensim's fastest, 312.8 s.
- gensim's loop is compiled C (Cython plus BLAS `sdot` and `saxpy`). ours is plain Rust with a 4-way dot product.
- gensim's feeder thread may use some of a second core; CPU time was not measured.
- **Run-to-run spread:** about ±2% for ours and ±3% for gensim.

## Checks along the way (M2–M5)

- **Vocabulary:** equals gensim's on text8 (71,290 words), with the same counts and subsampling probabilities.
- **The training step:** matches a hand computation and a finite-difference gradient (unit tests).
- **Loss:** the frozen evaluation loss falls every epoch (2.531 → 2.329, seed 1). The online loss rises after epoch 2, because the model adapts to the current article while the learning rate is high (see the plan, Checks §3).
- **Vectors file:** gensim loads our file and returns the same neighbours and similarities to 4 decimals.

## Issues

1. **The semantic-analogy gap** (0.011) is not explained.
2. **Rare Words coverage is 47%** (951 of 2,014 pairs): word2vec has no vector for unseen words. That's what the n-gram twist (M7) addresses.
3. **Timing is wall-clock only.** CPU time and memory were not recorded.
