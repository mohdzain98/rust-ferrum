# Project 2: `word2vec` implementation plan

**Status:** ✅ done (2026-12-01). Same quality as gensim on text8 and 1.12× faster training; character n-grams give held-out words useful vectors (ρ 0.38 / 0.32 vs −0.09 / 0.02 for a mean-vector fallback), at a cost on seen words. Results: [baseline](../../experiments/word2vec-baseline/notes.md), [n-grams](../../experiments/word2vec-ngrams/notes.md), [crate README](../../crates/word2vec/README.md).
**Crates:** `crates/word2vec` (new), `crates/common` · **Harness:** `python/`
**Done when (CLAUDE.md):** a word-similarity score and the training time are reported, including tests on unseen words.

## Who writes what

Claude writes all code, Rust and Python, with comments for someone learning Rust. The owner reads it, asks questions and tries changes. See `CLAUDE.md`.

## The idea

Words that appear near the same words get similar vectors. **Skip-gram** trains two vectors per word:

- an *input* vector $v_w$, the embedding we keep;
- an *output* vector $u_c$, used only during training.

For a center word $w$ and a context word $c$ seen within the window, the model should give a high $\sigma(u_c \cdot v_w)$. For $k$ random "negative" words $n_i$, drawn from the unigram distribution raised to the power 0.75, it should give a low one. The loss for one pair is:

```math
L = -\log \sigma(u_c \cdot v_w) - \sum_{i=1}^{k} \log \sigma(-u_{n_i} \cdot v_w)
```

Stochastic gradient descent updates $v_w$, $u_c$ and every $u_{n_i}$ after each pair. In Python terms, it's the loop inside `gensim.models.Word2Vec(sg=1, negative=5)`, written out by hand.

## Details copied from the reference (word2vec.c / gensim), so results are comparable

| Piece | Rule |
|---|---|
| Vocabulary | words with count ≥ `min_count` (5), sorted by count descending |
| Subsampling | keep word $w$ with probability $\left(\sqrt{f(w)/(s\,T)} + 1\right) \cdot s\,T / f(w)$, where $s = 10^{-3}$ and $T$ is the total word count (gensim's formula) |
| Dynamic window | for each center word, draw $b \in [0, 5)$ and use window $5 - b$, so near words count more |
| Negatives | $k = 5$, from a table built with count$^{0.75}$; a draw equal to the true context is skipped |
| Learning rate | linear decay from 0.025 to 0.0001 over all words of all epochs |
| Init | input vectors uniform in $[-0.5, 0.5) / \text{dim}$; output vectors zero |
| Size | dim 100, 5 epochs |
| Sigmoid | exact. A target with \|u·v\| ≥ 6 is **skipped**, as in gensim (`word2vec_inner.pyx`, `MAX_EXP`); word2vec.c clamps σ to 0 or 1 instead. Checked in gensim 4.4.0 source on 2026-12-01 |
| Learning-rate updates | once per 10,000-word sentence, from the raw words already processed (gensim's word-based `_get_next_alpha`) |
| Pair roles | ours: the center word's input vector predicts the context word, as in the paper. gensim's skip-gram loop uses the context word's input vector to predict the center. Over an epoch the same pairs occur both ways |

**Randomness:** our own small generator, with a fixed seed. It's word2vec.c's linear congruential step `r = r * 25214903917 + 11`, or SplitMix64. No `rand` crate: writing it is part of "Learn: randomness". Our vectors will not equal gensim's bit for bit (different random streams and update order), so the check is on **quality and behaviour, not exact values**.

**Threads:** single thread first, deterministic for a fixed seed. Multi-threaded "Hogwild" training (threads update shared vectors without locks) needs `unsafe` or atomics. It's out of scope; `rayon` is planned for HNSW.

## Data

| Use | Choice | Why |
|---|---|---|
| Training corpus | **text8**: the first 10^8 characters of cleaned English Wikipedia, about 17M words, already lowercase a–z | The standard word2vec benchmark corpus; trains in minutes single-threaded; gensim and word2vec.c results on it are widely published |
| Similarity test | **WordSim-353** (Spearman ρ) and **SimLex-999** | Standard; WordSim-353 ships inside gensim's test data |
| Analogy test (extra) | Google analogies `questions-words.txt` (accuracy) | Ships with gensim |
| Unseen-word test (twist) | **Stanford Rare Words (RW)**, plus a held-out split: about 10% of the WordSim/SimLex words are removed from the training corpus | RW is built for rare words; held-out words are truly unseen |

- `python/prepare_data.py` downloads and checksums everything into `data/word2vec/` (git-ignored), with a `manifest.json` as for BEIR.
- The tokenizer is `simple-v1` (`docs/formats.md` §1). On text8 it should be the identity; a parity check confirms it.

## Reference baseline

- **gensim** `Word2Vec` with the same settings: `sg=1, vector_size=100, window=5, negative=5, min_count=5, sample=1e-3, epochs=5, workers=1, seed=1`.
  - It is used as the reference only, per CLAUDE.md; nothing is reimplemented from it.
  - It's a new harness dependency, pinned in `python/requirements.txt`.
- **Rust dependencies:** none new. `clap`, `serde` and `serde_json` are already used. No `ndarray`: vectors are one flat `Vec<f32>` with slices, which is the "Learn: slices" part.

## Checks

1. **Unit tests:**
   - vocabulary counts and order;
   - the subsampling probability;
   - the negative-sampling table's distribution on a toy corpus;
   - the learning-rate schedule;
   - **one SGD step checked against a hand-computed gradient**;
   - save → load is identical.
2. **Gradient check:** numeric (finite differences) against the analytic gradient on a tiny model.
3. **Loss falls:** two losses are logged per epoch.
   - **Online loss:** each pair is scored just before its own update. On text8 (seed 1) it fell and then *rose* (2.171, 2.111, 2.119, 2.143, 2.192).
   - **Frozen evaluation loss:** 100K fixed pairs with fixed negatives, scored without updates after each epoch. It fell every epoch (2.531, 2.443, 2.403, 2.362, 2.329). This is the loss to judge training by.
   - **Why they differ (supported by the data, not proven):** the online loss stays below the frozen one, and the gap shrinks as the learning rate decays (0.36 → 0.14). A high learning rate lets the model adapt to the current article, which lowers the online loss without making the whole model better.
   - The |f| ≥ 6 skips were ruled out as a cause: wrong-side skips are 0.001% of targets and 0.0004 of the loss.
4. **Against gensim**, both trained with 3 seeds:
   - WordSim-353 and SimLex-999 Spearman ρ;
   - analogy accuracy;
   - training time (words per second, single thread);
   - nearest neighbours for a fixed list of words, compared by overlap.
5. **Same scorer:** both sides save vectors in the word2vec **text format**, and one Python script scores both (`python/evaluate_vectors.py`).

## Twist: character n-grams for unseen words (fastText)

- **Idea:** a word's vector is the sum of vectors for its character n-grams (3–6, with `<` and `>` marking the word's start and end) plus the word's own vector. An unseen word still has n-grams, so it still gets a vector.
- **Prior work:** Bojanowski et al. 2017 (fastText), reproduced as gensim `FastText`, which is used as its reference.
- **Weaknesses to test:**
  - shared spelling is not shared meaning (`cart` vs `carton`);
  - many more parameters (n-gram buckets, about 2M × dim) and slower training;
  - it may *lower* similarity scores on frequent words.
- **Experiment that could disprove it:** on held-out words removed from training, report ρ for:
  - (a) word2vec, where unseen words have no vector, so coverage is reported;
  - (b) n-grams with unseen words built from their n-grams;
  - (c) gensim FastText.

  If (b) is not clearly above a trivial fallback (unseen word = average vector), the twist fails. Also report whether the score on *seen* words drops.

### M7 implementation decisions (2026-12-01)

- **Averaging:** a word's input vector is (word row + n-gram rows) / (1 + n-grams), as in original fastText. gensim 4.4.0 divides the training sum by the number of n-grams only; on export it divides by n-grams + 1.
- **The gradient** is added in full to every row, as in fastText and gensim.
- **Hash:** FNV-1a on UTF-8 bytes, mod 2,000,000 buckets. text8 is ASCII, so gensim's signed-byte detail does not apply.
- **Memory:** about 840 MB (2.07M input rows × 100 × f32).
- **One training loop:** a `SkipGram` trait; plain word2vec results were checked to be unchanged after the refactor.
- **Unseen words:** `--extra-words` saves n-gram-only vectors for every word of the similarity sets missing from the vocabulary, after the vocabulary rows. Analogy answers are restricted to vocabulary rows.
- **The bar to clear:** plain systems are also scored with every unknown word set to the mean vector (`+mean` rows).
- **Held-out pairs:** 67 WordSim-353 pairs and 228 SimLex-999 pairs contain a held-out word. ρ on 67 pairs is only accurate to about ±0.1, so 95% bootstrap intervals (1,000 resamples, seed 0) are reported.

## Milestones

| | Milestone | Status |
|---|---|---|
| M0 | Plan approved; formats added to `docs/formats.md` (vector file, training log, eval output) | ✅ |
| M1 | Data: text8 and evaluation sets downloaded with checksums; held-out word list fixed with a seed | ✅ |
| M2 | Crate scaffold `crates/word2vec` (`ferrum-ir-word2vec`, binary `word2vec`); vocabulary and subsampling, with tests | ✅ vocabulary equals gensim's (71,290 words) |
| M3 | RNG, negative-sampling table, dynamic window, training pairs, with tests | ✅ |
| M4 | Skip-gram with negative sampling: SGD step, gradient check, loss logging | ✅ frozen loss falls every epoch; online loss does not (Checks §3) |
| M5 | Save/load (text format), nearest neighbours, CLI `train`, `neighbors` | ✅ gensim reads our files, same neighbours |
| M6 | gensim baseline and `evaluate_vectors.py`; text8 runs, 3 seeds each; `experiments/word2vec-baseline/` | ✅ |
| M7 | Twist: character n-grams; unseen-word experiment; `experiments/word2vec-ngrams/` | ✅ twist works on held-out words; costs on seen words |
| M7b | Owner request: `train --save-model` and `vectors --model` for new words; integration tests in `tests/` | ✅ |
| M8 | Write-up, crate README, ✅ in `ROADMAP.md` | ✅ |

## Rust concepts this project teaches

| Concept | Where |
|---|---|
| Slices `&[f32]`, `&mut [f32]`, `chunks_exact` | a flat embedding matrix; one row per word |
| Borrowing two rows at once (`split_at_mut`) | updating $v_w$ and $u_c$ in the same step |
| Numeric loops, `f32` vs `f64` | dot products, sigmoid, gradients |
| A hand-written RNG struct with `&mut self` | negative sampling, subsampling, window draws |
| `BufReader`/`BufWriter`, iterators over a 100 MB file | streaming the corpus |
