# word2vec twist: character n-grams for unseen words (the fastText idea)

**Question:** if a word never appears in training, can vectors built from its character n-grams still score its similarity to other words, clearly better than a trivial fallback? And what does that cost on words that *were* seen?

**Plan:** [docs/projects/02-word2vec.md](../../docs/projects/02-word2vec.md), "Twist" and M7. Raw data in this folder: `results.csv` (one row per system and seed), `summary.csv` (mean, min, max over seeds), `runs.json` (all scores and training metadata), `env.json`.

## Idea and prior work

- **Idea:** a word's vector is the average of its own row and the rows of its character n-grams (3–6 characters of `<word>`, hashed into 2M buckets). An unseen word has no row of its own, but it has n-grams, so it still gets a vector.
- **Prior work:** Bojanowski et al. 2017 (fastText), reproduced here by gensim's `FastText`, our reference.
- **Weaknesses expected before running:**
  - shared spelling is not shared meaning;
  - about 2M × 100 extra parameters and slower training;
  - possibly worse scores on frequent words.
- **What would disprove it:** n-gram vectors for held-out words not clearly above the trivial fallback (every unknown word gets the mean vector).

## Setup

- **Corpus:** `text8.heldout.txt`, which is text8 with **132 held-out words** removed: 16,835,276 words, vocabulary 71,158.
  - The held-out words are 10% of the WordSim-353 and SimLex-999 words that occur at least 5 times in text8, drawn with seed 13.
  - They occur in **67 WordSim-353 pairs** and **228 SimLex-999 pairs**.
- **Systems** (all skip-gram, negative sampling 5, dim 100, window 5, min_count 5, sample 1e-3, 5 epochs, single thread):

  | System | What it is |
  |---|---|
  | ours | our plain word2vec: no vector for an unseen word |
  | ours+mean | the same vectors; every unknown word gets the mean vector (the trivial fallback) |
  | gensim, gensim+mean | gensim 4.4.0 `Word2Vec`, plain and with the same fallback |
  | **ours-subword** | our n-gram model (`--subwords`, n = 3–6, 2M buckets) |
  | gensim-fasttext | gensim 4.4.0 `FastText`, same n-gram settings, `workers=1` |

- **Vectors for unseen words:** the n-gram systems saved vectors for every word of the three similarity sets missing from the vocabulary, built from n-grams only.
  - Analogy answers are limited to the trained vocabulary.
  - The `+mean` rows use the same vector files as their plain system; only the evaluation differs.
- **Seeds:** 1, 2, 3 for every system.
- **Evaluation** (`python/evaluate_vectors.py`):
  - Spearman ρ, on these pair sets:
    - **held-out pairs:** a pair with a held-out word;
    - **seen pairs:** a pair with no held-out word;
    - all pairs.
  - 95% bootstrap intervals for the held-out pairs (1,000 resamples, seed 0, over pairs, per run).
  - Google analogies.
- **Machine:** Apple M1, 16 GiB; rustc 1.100.1, Python 3.11.5, gensim 4.4.0. Runs were sequential.
  - Ours seed 1 (307 s) overlapped with a test build on other cores; seeds 2 and 3 took 283 and 293 s.
- **Provenance:**
  - Training ran on commit `ce2ff33` plus the uncommitted M7 code (subword model, `SkipGram` trait, CLI flags, harness changes), committed with these notes.
  - Scores were recomputed with `--reuse` after a fix to `summary.csv` writing; no training was repeated.

## Results

Mean over 3 seeds (min–max).

**Held-out words**, the twist's test:

| | WordSim-353 held-out ρ (67 pairs) | SimLex-999 held-out ρ (228 pairs) |
|---|---|---|
| ours, gensim (plain) | no vectors: 0 pairs scored | no vectors: 0 pairs scored |
| ours+mean (fallback) | −0.091 (−0.103 to −0.069) | 0.018 (0.001–0.030) |
| gensim+mean (fallback) | −0.128 (−0.139 to −0.122) | 0.026 (0.010–0.039) |
| **ours-subword** | **0.383** (0.375–0.388) | **0.316** (0.304–0.323) |
| gensim-fasttext | 0.404 (0.390–0.413) | 0.322 (0.318–0.324) |

Bootstrap 95% intervals, per run:
- **ours-subword:** WordSim 0.15–0.59 and SimLex 0.19–0.44.
- **ours+mean:** WordSim −0.33–0.17 and SimLex −0.14–0.16.

**Seen words, all pairs and analogies**, the cost:

| | WordSim-353 seen ρ | SimLex-999 seen ρ | Rare Words ρ (pairs scored) | Analogies: all / semantic / syntactic | Train s |
|---|---|---|---|---|---|
| ours | 0.687 | 0.271 | 0.388 (939 of 2,014) | 0.275 / 0.218 / 0.319 | 294 |
| gensim | 0.688 | 0.275 | 0.379 (939) | 0.280 / 0.221 / 0.324 | 316 |
| ours+mean | 0.686 | 0.270 | 0.276 (all 2,014) | same as ours | 294 |
| **ours-subword** | **0.638** | **0.248** | **0.405** (all 2,014) | **0.436 / 0.139 / 0.664** | 470 |
| gensim-fasttext | 0.625 | 0.247 | 0.401 (all 2,014) | 0.432 / 0.140 / 0.658 | 573 |

## Findings

**The twist works on unseen words: the disproof test did not disprove it.**
- On held-out words, n-gram vectors reach ρ **0.38** (WordSim-353) and **0.32** (SimLex-999).
- The trivial fallback gets −0.09 and 0.02.
- On SimLex-999, every subword run's 95% interval lies above every fallback run's interval.
- On WordSim-353 (only 67 pairs) the intervals **overlap slightly**: the subword lower bounds are 0.15–0.18, and the fallback upper bounds 0.12–0.17. These are separate intervals, not a paired test.
- **Rare Words:** n-grams score all 2,014 pairs at ρ 0.405. Plain word2vec scores only its 939 covered pairs (0.388), or 0.276 on all pairs with the fallback.

**It costs quality on seen words, as expected.**
- **WordSim-353 seen pairs:** −0.049 (0.638 vs 0.687); gensim FastText −0.063.
- **SimLex-999 seen pairs:** −0.023.
- **Analogies split sharply:**
  - syntactic analogies **double** (0.319 → 0.664: *quick : quickly*, *walk : walked* share endings);
  - semantic analogies **fall** (0.218 → 0.139: *Athens : Greece* has nothing to do with spelling).
  - This matches the pattern reported by Bojanowski et al.
- **Training:** 1.6× slower than plain word2vec, and about 840 MB of memory (2.07M rows × 100 × f32; measured once in an earlier 1M-token test).

**Ours vs gensim FastText:**
- **Quality:** close.
  - SimLex held-out and seen, Rare Words, and the analogies all overlap or differ by < 0.01.
  - **WordSim-353 held-out is lower for ours: 0.383 vs 0.404**, and the seed ranges don't overlap (0.375–0.388 vs 0.390–0.413). That's 67 pairs, so it's weak evidence.
  - **Possible cause (not tested):** gensim divides the training sum by the number of n-grams, ours by n-grams + 1 (plan, M7 decisions).
- **Speed:** ours trains **1.22× faster** (470 s vs 573 s); the ranges don't overlap.

**Side note on the M6 gap:** on this corpus, plain ours and plain gensim have overlapping semantic-analogy ranges (0.217–0.220 vs 0.217–0.225). In M6 on full text8, ours was 0.011 lower on all three seeds. So that gap does not repeat here, which makes it less likely to be systematic.

## Issues

1. **Small held-out sample:** 67 and 228 pairs, from one draw of 132 held-out words (seed 13). The intervals are wide. A different held-out draw could move the numbers.
2. **The intervals are per run, not paired.** A paired bootstrap of subword − fallback on the same pairs would be the proper test.
3. **Memory** was measured once (842 MB peak RSS on a 1M-token run), not per run here.
4. **Only the vectors are saved, not the models.** Vectors for new unseen words need the 2M n-gram rows, so getting one today means retraining. `train --save-model` is the next step (owner request).
