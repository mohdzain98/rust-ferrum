# word2vec (package `ferrum-ir-word2vec`)

Skip-gram word2vec with negative sampling, written from scratch, plus character n-grams for unseen words (the fastText idea). Plan: [docs/projects/02-word2vec.md](../../docs/projects/02-word2vec.md).

**Outcome:** on text8 with a single thread, our word2vec matches gensim's quality (WordSim-353 ρ 0.680 vs 0.683) and trains 1.12× faster. The n-gram twist gives words never seen in training useful vectors: ρ 0.38 and 0.32 on held-out words, against −0.09 and 0.02 for a mean-vector fallback. The cost is quality on seen words and semantic analogies. Evidence: [baseline](../../experiments/word2vec-baseline/notes.md), [n-grams](../../experiments/word2vec-ngrams/notes.md).

## Goal

Learn word vectors from the words around each word, check them against gensim on the same corpus and settings, then give vectors to unseen words through their character n-grams.

## How to run

```sh
# data: text8, WordSim-353, SimLex-999, Rare Words, analogies, held-out words → data/word2vec/
cd python && .venv/bin/python prepare_word2vec.py && cd ..

# vocabulary size and subsampling probabilities
cargo run --release -p ferrum-ir-word2vec -- vocab --corpus data/word2vec/text8.txt

# train (about 5 min on text8, one core); save vectors, metadata and the whole model
cargo run --release -p ferrum-ir-word2vec -- train --corpus data/word2vec/text8.txt \
    --out data/word2vec/vectors/mine.txt --save-model data/word2vec/vectors/mine.bin

# the n-gram twist (about 8 min, about 840 MB of memory)
cargo run --release -p ferrum-ir-word2vec -- train --corpus data/word2vec/text8.txt --subwords \
    --out data/word2vec/vectors/sub.txt --save-model data/word2vec/vectors/sub.bin

# nearest words and analogies
cargo run --release -p ferrum-ir-word2vec -- neighbors --vectors data/word2vec/vectors/mine.txt \
    --word france computer --analogy man king woman

# vectors for new words from a saved subword model, without retraining
cargo run --release -p ferrum-ir-word2vec -- vectors --model data/word2vec/vectors/sub.bin \
    --words new_words.txt --out data/word2vec/vectors/with_new.txt

# full experiments against gensim (3 seeds each)
python/.venv/bin/python python/run_word2vec.py                                   # baseline
python/.venv/bin/python python/run_word2vec.py --name word2vec-ngrams --corpus heldout \
    --systems ours gensim ours-subword gensim-fasttext                          # twist
```

`cargo run -p ferrum-ir-word2vec -- --help` lists every flag. File formats (vectors, metadata, model file): [docs/formats.md](../../docs/formats.md) §8.

## Code tour

Read in this order:
1. `src/vocab.rs`: word counts, ids and subsampling (`HashMap` with borrowed keys, `entry`, sorting with tie-breaks).
2. `src/rng.rs`: our own random number generator, SplitMix64 (`&mut self`, wrapping arithmetic, `u128`).
3. `src/negative.rs`: drawing negative words ∝ count^0.75 (cumulative table, `partition_point`).
4. `src/pairs.rs`: subsampling, the dynamic window, training pairs (closures, `impl FnMut`).
5. `src/model.rs`: the two matrices and one SGD step (flat `Vec<f32>` rows, borrowing two fields at once, `as_chunks` for SIMD).
6. `src/train.rs`: epochs and learning-rate decay, the frozen evaluation loss, and the `SkipGram` trait shared by both models.
7. `src/subword.rs`: the twist, character n-grams hashed into 2M rows (`char_indices`, `split_at_mut`, CSR layout).
8. `src/embeddings.rs`: save/load word2vec text format, cosine neighbours, analogies (error enum with `From`, partial sort).
9. `src/model_file.rs`: the binary model file (enum with data, `to_le_bytes`, const generics).
10. `src/main.rs`: the CLI.
11. `tests/gensim_reference.rs` and `tests/cli.rs`: how we know it's right.

## Tests

`cargo test -p ferrum-ir-word2vec`: 38 unit tests, plus 13 integration tests.

| What | How |
|---|---|
| The SGD step | Equals a hand computation, and the update equals −lr × a finite-difference gradient |
| Against gensim 4.4.0 | Vocabulary, subsampling probabilities (1e-9), negative-sampling probabilities (1e-8) and n-gram hashes are identical (`tests/gensim_reference.rs`) |
| Determinism | The same seed gives byte-identical vector files |
| Files | Vector files round-trip f32 exactly. A saved model gives byte-identical vectors, including for unseen words. Corrupt files are rejected |
| CLI | Every command end to end on a small two-topic corpus (`tests/cli.rs`) |

## Results

text8 (17M words), dim 100, window 5, 5 negatives, 5 epochs, single thread, Apple M1. Mean over 3 seeds.

**Baseline, ours vs gensim** ([notes](../../experiments/word2vec-baseline/notes.md)):

| | ours | gensim 4.4.0 |
|---|---|---|
| WordSim-353 ρ | 0.680 (0.673–0.694) | 0.683 (0.679–0.687) |
| SimLex-999 ρ | 0.311 | 0.310 |
| Rare Words ρ (951 covered pairs) | 0.386 | 0.383 |
| Analogies: all / semantic / syntactic | 0.280 / 0.214 / 0.327 | 0.282 / 0.226 / 0.323 |
| Training time | **289 s** (284–297) | 323 s (313–329) |

**Twist: character n-grams** ([notes](../../experiments/word2vec-ngrams/notes.md)). 132 test words were removed from training:

| | Held-out WordSim-353 ρ (67 pairs) | Held-out SimLex-999 ρ (228 pairs) | Seen WordSim-353 ρ | Analogies semantic / syntactic | Train s |
|---|---|---|---|---|---|
| ours, plain | no vectors | no vectors | 0.687 | 0.218 / 0.319 | 294 |
| ours + mean-vector fallback | −0.091 | 0.018 | 0.686 | same | 294 |
| **ours-subword** | **0.383** | **0.316** | 0.638 | 0.139 / **0.664** | 470 |
| gensim FastText | 0.404 | 0.322 | 0.625 | 0.140 / 0.658 | 573 |

## What failed or surprised

- **The online training loss rose after epoch 2** (2.111 → 2.192), even though the model improved. It scores each pair just before its own update, so it rewards adapting to the current article while the learning rate is high. A frozen loss on 100K fixed pairs fell every epoch (2.531 → 2.329). Skips at |f| ≥ 6 were ruled out as the cause (0.001% of targets).
- **Semantic analogies were 0.011 lower than gensim on full text8**, on all 3 seeds. The gap did not repeat on the held-out corpus, so it is probably not systematic. Unexplained.
- **The n-gram twist halves semantic analogy accuracy** (0.218 → 0.139) and lowers seen-word similarity (−0.05 on WordSim-353), while syntactic analogies double. Spelling is not meaning.
- **On held-out WordSim-353, ours-subword is lower than gensim FastText** (0.383 vs 0.404; only 67 pairs). A possible cause: gensim divides the training sum by the number of n-grams, ours by n-grams + 1.
- **Two of my test designs were wrong at first:**
  - alternating topic blocks put two topics next to each other on every repeat;
  - n-gram hash *order* differs from gensim, although the values match.

## What was learned

- **Copying the reference's rules is required to compare.** gensim skips |f| ≥ 6 (word2vec.c clamps instead); its learning rate decays per 10,000 raw words; FastText averages differently in training and export. Each was checked in the gensim source.
- **Which loss you watch matters:** an online loss and a frozen loss can move in opposite directions.
- **No allocation in the hot loop:** about 375M training steps per epoch reuse two scratch buffers.
- **Borrowing:**
  - two fields of one struct can be borrowed mutably at once;
  - one value can't be borrowed mutably twice. The random generator needed a second, derived stream.
  - `split_at_mut` makes two mutable halves of one buffer.
- **Traits:** one generic loop (`train_model<M: SkipGram>`) trains both models with no runtime cost.
- **Data layout:** flat matrices and CSR lists instead of `Vec<Vec<_>>` (71K small allocations become one).
- **Determinism makes debugging possible:** every run with the same seed gives identical losses and files.
