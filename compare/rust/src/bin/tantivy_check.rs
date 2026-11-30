//! Checks Tantivy's BM25 scores on a dataset (docs/projects/01b-bm25-comparison.md, section 9).
//!
//! For every query it compares Tantivy's own top 100 with two recomputations of
//! the Lucene formula in f32, Tantivy-style (`idf · (1 + k1) · tf / (tf + norm)`):
//! - **quantized**: document length rounded through Tantivy's public fieldnorm
//!   functions, scored exhaustively over every matching document;
//! - **exact**: the true document length (what bm25s and other libraries use).
//!
//! If Tantivy equals "quantized" and "exact" equals bm25s, every difference
//! between Tantivy and bm25s is explained by fieldnorm quantization.
//! Output: one CSV row per query; the Python harness joins it with the bm25s run.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use clap::Parser;
use ferrum_ir_compare::tantivy_engine::{B, K1, TantivyIndex};
use ferrum_ir_compare::{AppResult, Texts};
use tantivy::fieldnorm::FieldNormReader;

#[derive(Parser)]
#[command(name = "tantivy-check")]
struct Args {
    /// Token file of the corpus.
    #[arg(long)]
    corpus: PathBuf,
    /// Token file of the queries.
    #[arg(long)]
    queries: PathBuf,
    /// CSV to write, one row per query.
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 100)]
    k: usize,
}

/// Collection statistics needed to recompute scores.
struct Stats<'a> {
    /// `tf[d][term]` = occurrences of `term` in document `d`.
    tf: Vec<HashMap<&'a str, u32>>,
    df: HashMap<&'a str, u64>,
    exact_len: Vec<u32>,
    quantized_len: Vec<u32>,
    num_docs: u64,
    /// Tantivy's average: exact token total / number of docs, in f32.
    avg_len: f32,
}

impl<'a> Stats<'a> {
    fn new(docs: &'a Texts) -> Self {
        let mut tf = Vec::with_capacity(docs.tokens.len());
        let mut df: HashMap<&str, u64> = HashMap::new();
        let mut total: u64 = 0;
        for tokens in &docs.tokens {
            let mut counts: HashMap<&str, u32> = HashMap::new();
            for token in tokens {
                *counts.entry(token.as_str()).or_insert(0) += 1;
            }
            for term in counts.keys() {
                *df.entry(term).or_insert(0) += 1;
            }
            total += tokens.len() as u64;
            tf.push(counts);
        }
        let exact_len: Vec<u32> = docs.tokens.iter().map(|t| t.len() as u32).collect();
        let quantized_len = exact_len
            .iter()
            .map(|&len| FieldNormReader::id_to_fieldnorm(FieldNormReader::fieldnorm_to_id(len)))
            .collect();
        let num_docs = docs.tokens.len() as u64;
        Stats {
            tf,
            df,
            exact_len,
            quantized_len,
            num_docs,
            avg_len: total as f32 / num_docs as f32,
        }
    }

    /// Tantivy's scoring formula in f32 for one document, repeated query words counted each time.
    fn score(&self, query: &[String], doc: usize, quantized: bool) -> f32 {
        let len = if quantized {
            self.quantized_len[doc]
        } else {
            self.exact_len[doc]
        } as f32;
        let (k1, b) = (K1 as f32, B as f32);
        let norm = k1 * (1.0 - b + b * len / self.avg_len);
        let mut score = 0.0_f32;
        for token in query {
            let Some(&tf) = self.tf[doc].get(token.as_str()) else {
                continue;
            };
            let df = self.df[token.as_str()];
            let x = ((self.num_docs - df) as f32 + 0.5) / (df as f32 + 0.5);
            let weight = (1.0 + x).ln() * (1.0 + k1);
            let tf = tf as f32;
            score += weight * (tf / (tf + norm));
        }
        score
    }

    /// Exhaustive top `k` over every document containing a query word.
    fn top_k(
        &self,
        query: &[String],
        ids: &[String],
        k: usize,
        quantized: bool,
    ) -> Vec<(usize, f32)> {
        let mut scored: Vec<(usize, f32)> = (0..self.tf.len())
            .filter(|&d| query.iter().any(|t| self.tf[d].contains_key(t.as_str())))
            .map(|d| (d, self.score(query, d, quantized)))
            .collect();
        sort_trec(&mut scored, ids);
        scored.truncate(k);
        scored
    }
}

/// trec_eval order, as in python/evaluate.py: score descending, then doc ID descending.
fn sort_trec(hits: &mut [(usize, f32)], ids: &[String]) {
    hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| ids[b.0].cmp(&ids[a.0])));
}

fn ids_of(hits: &[(usize, f32)], ids: &[String], n: usize) -> String {
    hits.iter()
        .take(n)
        .map(|&(d, _)| ids[d].as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

fn main() -> AppResult {
    let args = Args::parse();
    let docs = Texts::load(&args.corpus)?;
    let queries = Texts::load(&args.queries)?;
    let stats = Stats::new(&docs);
    let position: HashMap<&str, usize> = docs
        .ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();
    let index = TantivyIndex::build(&docs)?;

    let mut out = BufWriter::new(File::create(&args.out)?);
    writeln!(
        out,
        "query_id,tantivy_top10,quantized_top10,exact_top10,max_abs_tantivy_vs_quantized,top{k}_identical_to_exhaustive,top{k}_same_set_as_exhaustive,max_cutoff_gap",
        k = args.k
    )?;
    let (mut identical, mut same_set, mut worst) = (0usize, 0usize, 0.0_f32);
    for (query_id, tokens) in queries.ids.iter().zip(&queries.tokens) {
        let mut tantivy: Vec<(usize, f32)> = index
            .search_ids(tokens, args.k)?
            .into_iter()
            .map(|(id, score)| (position[id.as_str()], score as f32))
            .collect();
        sort_trec(&mut tantivy, &docs.ids);
        let max_diff = tantivy
            .iter()
            .map(|&(d, s)| (s - stats.score(tokens, d, true)).abs())
            .fold(0.0_f32, f32::max);
        worst = worst.max(max_diff);
        // One extra hit so the score just below the cutoff is known.
        let mut exhaustive = stats.top_k(tokens, &docs.ids, args.k + 1, true);
        let below_cutoff = (exhaustive.len() > args.k).then(|| exhaustive[args.k].1);
        exhaustive.truncate(args.k);
        let exact = stats.top_k(tokens, &docs.ids, 10, false);
        let list_same = tantivy
            .iter()
            .map(|h| h.0)
            .eq(exhaustive.iter().map(|h| h.0));
        let mut a: Vec<usize> = tantivy.iter().map(|h| h.0).collect();
        let mut b: Vec<usize> = exhaustive.iter().map(|h| h.0).collect();
        a.sort_unstable();
        b.sort_unstable();
        // When the sets differ: how far is each differing document's quantized score
        // from the cutoff (the lower of the 100th and 101st exhaustive scores)?
        let cutoff = exhaustive
            .last()
            .map(|h| h.1)
            .into_iter()
            .chain(below_cutoff)
            .fold(f32::INFINITY, f32::min);
        let max_cutoff_gap = a
            .iter()
            .filter(|d| !b.contains(d))
            .chain(b.iter().filter(|d| !a.contains(d)))
            .map(|&d| (stats.score(tokens, d, true) - cutoff).abs())
            .fold(0.0_f32, f32::max);
        identical += usize::from(list_same);
        same_set += usize::from(a == b);
        writeln!(
            out,
            "{query_id},{},{},{},{max_diff},{list_same},{},{max_cutoff_gap}",
            ids_of(&tantivy, &docs.ids, 10),
            ids_of(&exhaustive, &docs.ids, 10),
            ids_of(&exact, &docs.ids, 10),
            a == b
        )?;
    }
    out.flush()?;
    eprintln!(
        "{} queries: top {k} identical to exhaustive {identical}, same set {same_set}; max |tantivy - quantized recompute| = {worst:e}",
        queries.ids.len(),
        k = args.k
    );
    Ok(())
}
