//! Tantivy index built from pre-tokenized documents, for the comparison.
//!
//! Settings (docs/projects/01b-bm25-comparison.md, section 9):
//! - text field indexed with term frequencies only (no positions);
//! - doc ID in a separate `STRING | STORED` field, read back per hit;
//! - in RAM, one writer thread, 1 GiB writer memory, `NoMergePolicy`, one
//!   commit, then an explicit merge into a single segment (timed with the build);
//! - queries are a `BooleanQuery` of `Should` `TermQuery`s, one per query token,
//!   bypassing the query parser;
//! - default Cargo features and the default single-thread search executor.

use tantivy::collector::TopDocs;
use tantivy::indexer::NoMergePolicy;
use tantivy::query::{BooleanQuery, Occur, Query, TermQuery};
use tantivy::schema::{
    Field, IndexRecordOption, STORED, STRING, Schema, TextFieldIndexing, TextOptions, Value,
};
use tantivy::tokenizer::{PreTokenizedString, Token};
use tantivy::{DocAddress, Index, IndexReader, ReloadPolicy, Searcher, TantivyDocument, Term};

use crate::{AppResult, Texts};

/// Writer memory budget, set explicitly (one thread gets all of it).
pub const WRITER_MEMORY_BYTES: usize = 1 << 30;
/// Tantivy's hard-coded BM25 parameters (`src/query/bm25.rs`).
pub const K1: f64 = 1.2;
pub const B: f64 = 0.75;
/// Cargo features in use: the crate defaults, unchanged.
pub const FEATURES: &str =
    "default (mmap, stopwords, lz4-compression, columnar-zstd-compression, stemmer)";

/// A searchable single-segment Tantivy index plus what was recorded while building it.
pub struct TantivyIndex {
    pub index: Index,
    // Kept alive: the searcher reads segments through it.
    _reader: IndexReader,
    pub searcher: Searcher,
    pub body: Field,
    pub id: Field,
    pub segments_after_commit: usize,
    pub segments_searched: usize,
}

/// Our tokens as Tantivy `Token`s. Offsets point into the space-joined text.
fn pre_tokenized(tokens: &[String], joined: &str) -> PreTokenizedString {
    let mut offset = 0;
    let tokens = tokens
        .iter()
        .enumerate()
        .map(|(position, text)| {
            let token = Token {
                offset_from: offset,
                offset_to: offset + text.len(),
                position,
                text: text.clone(),
                position_length: 1,
            };
            offset += text.len() + 1; // one space between tokens
            token
        })
        .collect();
    PreTokenizedString {
        text: joined.to_string(),
        tokens,
    }
}

impl TantivyIndex {
    /// Builds the index; the caller times this whole call, merge included.
    pub fn build(docs: &Texts) -> AppResult<Self> {
        let mut schema = Schema::builder();
        let indexing = TextFieldIndexing::default().set_index_option(IndexRecordOption::WithFreqs);
        let body = schema.add_text_field(
            "body",
            TextOptions::default().set_indexing_options(indexing),
        );
        let id = schema.add_text_field("id", STRING | STORED);
        let index = Index::create_in_ram(schema.build());

        let mut writer =
            index.writer_with_num_threads::<TantivyDocument>(1, WRITER_MEMORY_BYTES)?;
        writer.set_merge_policy(Box::new(NoMergePolicy));
        for ((doc_id, tokens), joined) in docs.ids.iter().zip(&docs.tokens).zip(&docs.joined) {
            let mut doc = TantivyDocument::default();
            doc.add_text(id, doc_id);
            doc.add_pre_tokenized_text(body, pre_tokenized(tokens, joined));
            writer.add_document(doc)?;
        }
        writer.commit()?;
        let segments = index.searchable_segment_ids()?;
        let segments_after_commit = segments.len();
        if segments.len() > 1 {
            writer.merge(&segments).wait()?;
        }
        writer.wait_merging_threads()?;

        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        reader.reload()?;
        let searcher = reader.searcher();
        let segments_searched = searcher.segment_readers().len();
        Ok(TantivyIndex {
            index,
            _reader: reader,
            searcher,
            body,
            id,
            segments_after_commit,
            segments_searched,
        })
    }

    /// OR of one `TermQuery` per query token (repeats kept as separate clauses).
    pub fn query(&self, tokens: &[String]) -> BooleanQuery {
        let clauses: Vec<(Occur, Box<dyn Query>)> = tokens
            .iter()
            .map(|token| {
                let term = Term::from_field_text(self.body, token);
                let query: Box<dyn Query> =
                    Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs));
                (Occur::Should, query)
            })
            .collect();
        BooleanQuery::new(clauses)
    }

    /// Top `k` hits (score, internal address), Tantivy's own block-max WAND top-k.
    pub fn top_k(&self, tokens: &[String], k: usize) -> AppResult<Vec<(f32, DocAddress)>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let collector = TopDocs::with_limit(k).order_by_score();
        Ok(self.searcher.search(&self.query(tokens), &collector)?)
    }

    /// Top `k` as (string doc ID, score), reading each ID from the doc store.
    /// This is what the adapter times: Tantivy's real cost to return IDs.
    pub fn search_ids(&self, tokens: &[String], k: usize) -> AppResult<Vec<(String, f64)>> {
        let mut hits = Vec::new();
        for (score, address) in self.top_k(tokens, k)? {
            let doc: TantivyDocument = self.searcher.doc(address)?;
            let id = doc
                .get_first(self.id)
                .and_then(|value| value.as_str())
                .ok_or("stored id missing")?
                .to_string();
            hits.push((id, f64::from(score)));
        }
        Ok(hits)
    }
}
