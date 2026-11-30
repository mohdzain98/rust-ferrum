// Benchmark adapter for the npm BM25 libraries in the comparison.
//
// Same command line, timing protocol and file formats as the Rust, Python and
// Go adapters: docs/formats.md, section 7. Node runs JavaScript on one thread;
// no worker threads are used (fast-bm25's parallel API is avoided).
//
// Matched mode: every library gets our simple-v1 tokens joined by single spaces
// and, where it allows, a tokenizer that splits on single spaces.

import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { parseArgs } from "node:util";

const require = createRequire(import.meta.url);
const UNKNOWN_WORD = "zzqqxxnotaword";
const OVERHEAD_CALLS = 200;
const splitSpaces = (text) => text.split(" ").filter((t) => t.length > 0);

const LIBRARIES = {
  "fast-bm25": {
    package: "fast-bm25",
    notes: ["no tokenizer hook: own cleaning keeps only a-z0-9/CJK/Hangul, so non-ASCII tokens change", "minLength set to 1", "float32 scores; Lucene IDF"],
    async build(docs, k1, b) {
      const { BM25 } = await import("fast-bm25");
      return new BM25(docs.map((body) => ({ body })), { k1, b, minLength: 1 });
    },
    search: (index, query, k) => index.search(query, k).map((h) => [h.index, h.score]),
  },
  okapibm25: {
    package: "okapibm25",
    notes: ["custom tokenizer (split on spaces); Lucene IDF"],
    async build(docs, k1, b) {
      const { createIndex } = require("okapibm25");
      const index = createIndex(docs, { tokenizer: splitSpaces });
      return { index, k1, b };
    },
    search: ({ index, k1, b }, query, k) =>
      index.search(splitSpaces(query), { limit: k, k1, b }).map((h) => [h.index, h.score]),
  },
  "wink-bm25-text-search": {
    package: "wink-bm25-text-search",
    notes: ["prep task = split on spaces; BM25F with one field; frequencies rounded (toFixed 4)"],
    async build(docs, k1, b) {
      const winkBm25 = require("wink-bm25-text-search");
      const engine = winkBm25();
      engine.defineConfig({ fldWeights: { body: 1 }, bm25Params: { k1, b, k: 1 } });
      engine.definePrepTasks([splitSpaces]);
      docs.forEach((body, i) => engine.addDoc({ body }, i));
      engine.consolidate();
      return engine;
    },
    search: (engine, query, k) => engine.search(query, k).map(([id, score]) => [Number(id), score]),
  },
  minisearch: {
    package: "minisearch",
    notes: ["BM25+ (d = 0.5) cannot be switched off", "final score multiplied by the number of distinct query words matched (MiniSearch `quality`)", "tokenize = split on spaces, processTerm = identity"],
    async build(docs, k1, b) {
      const MiniSearch = require("minisearch");
      const bm25 = { k: k1, b, d: 0.5 };
      const index = new MiniSearch({
        fields: ["body"],
        tokenize: splitSpaces,
        processTerm: (term) => term,
        searchOptions: { bm25, combineWith: "OR", prefix: false, fuzzy: false },
      });
      index.addAll(docs.map((body, id) => ({ id, body })));
      return index;
    },
    search: (index, query, k) => index.search(query).slice(0, k).map((h) => [h.id, h.score]),
  },
  lunr: {
    package: "lunr",
    notes: ["pipelines emptied (no trimmer, stopwords, stemmer); tokenizer separator = space", "IDF ln(1 + |x|); query built with optional terms"],
    async build(docs, k1, b) {
      const lunr = require("lunr");
      lunr.tokenizer.separator = / +/;
      const index = lunr(function () {
        this.ref("id");
        this.field("body");
        this.pipeline.reset();
        this.searchPipeline.reset();
        this.k1(k1);
        this.b(b);
        docs.forEach((body, id) => this.add({ id: String(id), body }));
      });
      return { index, lunr };
    },
    search: ({ index, lunr }, query, k) =>
      index
        .query((q) => {
          for (const term of splitSpaces(query)) {
            q.term(term, { usePipeline: false, wildcard: lunr.Query.wildcard.NONE, presence: lunr.Query.presence.OPTIONAL });
          }
        })
        .slice(0, k)
        .map((h) => [Number(h.ref), h.score]),
  },
  orama: {
    package: "@orama/orama",
    notes: ["score UNVERIFIED (adapter fixed 2026-11-30 to return unique tokens)", "tf stored as 1/(unique words), so repeated words carry no weight", "BM25+-like (d = 0.5 inside the fraction) cannot be switched off", "prefix matching: a query word also matches longer words starting with it (exact:true would require every query word, i.e. AND)", "score x1.5 compounding per extra matched query word", "custom tokenizer = split on spaces"],
    async build(docs, k1, b) {
      const { create, insertMultiple, search } = await import("@orama/orama");
      const db = await create({
        schema: { body: "string" },
        components: {
          // Orama's own tokenizer returns each word once per text, and its index relies on it:
          // every returned token adds 1 to the word's document count. So return unique tokens.
          tokenizer: { language: "english", normalizationCache: new Map(), tokenize: (text) => [...new Set(splitSpaces(text))] },
        },
      });
      await insertMultiple(db, docs.map((body, i) => ({ id: String(i), body })), 1000);
      return { db, search, relevance: { k: k1, b, d: 0.5 } };
    },
    search: async ({ db, search, relevance }, query, k) => {
      const result = await search(db, { term: query, properties: ["body"], limit: k, relevance });
      return result.hits.map((h) => [Number(h.id), h.score]);
    },
  },
};

function loadTokens(path) {
  const ids = [];
  const joined = [];
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (line.trim() === "") continue;
    const row = JSON.parse(line);
    ids.push(row.id);
    joined.push(row.tokens.join(" "));
  }
  return { ids, joined };
}

const median = (values) => {
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? (s[mid - 1] + s[mid]) / 2 : s[mid];
};
const now = () => process.hrtime.bigint();
const elapsedUs = (start) => Number(now() - start) / 1e3;

async function main() {
  const { values: args } = parseArgs({
    options: {
      library: { type: "string" },
      mode: { type: "string" },
      corpus: { type: "string" },
      queries: { type: "string" },
      out: { type: "string" },
      k: { type: "string", default: "100" },
      k1: { type: "string" },
      b: { type: "string" },
      "timed-passes": { type: "string", default: "5" },
      "build-repeats": { type: "string", default: "3" },
      "memory-run": { type: "boolean", default: false },
      "load-only": { type: "boolean", default: false },
    },
  });
  const lib = LIBRARIES[args.library];
  if (!lib || !args.corpus || !args.queries || !args.out) {
    console.error(`error: need --library (${Object.keys(LIBRARIES).join(", ")}) --corpus --queries --out`);
    process.exit(2);
  }
  if (args.mode !== "matched") {
    console.error("error: only matched mode is implemented (stage 1)");
    process.exit(2);
  }
  const k = Number(args.k);
  const k1 = args.k1 === undefined ? 1.5 : Number(args.k1);
  const b = args.b === undefined ? 0.75 : Number(args.b);

  // Import the library before loading, so load-only mode includes its cost.
  await lib.build(["warm import a", "warm import b", "warm import c"], k1, b);
  const docs = loadTokens(args.corpus);
  const queries = loadTokens(args.queries);
  if (args["load-only"]) return;

  const repeats = args["memory-run"] ? 1 : Math.max(Number(args["build-repeats"]), 1);
  const buildMs = [];
  let index = null;
  for (let r = 0; r < repeats; r++) {
    index = null; // drop the previous index before building the next
    const start = now();
    try {
      index = await lib.build(docs.joined, k1, b);
    } catch (err) {
      console.error(`library error: ${err}`);
      process.exit(3);
    }
    buildMs.push(elapsedUs(start) / 1e3);
  }

  if (args["memory-run"]) {
    for (const q of queries.joined) await lib.search(index, q, k);
    return;
  }
  for (const q of queries.joined) await lib.search(index, q, k); // warm-up (JIT)

  const latencies = queries.joined.map(() => []);
  const last = new Array(queries.joined.length);
  const passTotalMs = [];
  for (let p = 0; p < Math.max(Number(args["timed-passes"]), 1); p++) {
    const passStart = now();
    for (let q = 0; q < queries.joined.length; q++) {
      const start = now();
      const hits = await lib.search(index, queries.joined[q], k);
      latencies[q].push(elapsedUs(start));
      last[q] = hits;
    }
    passTotalMs.push(elapsedUs(passStart) / 1e3);
  }
  const probe = [];
  for (let i = 0; i < OVERHEAD_CALLS; i++) {
    const start = now();
    await lib.search(index, UNKNOWN_WORD, k);
    probe.push(elapsedUs(start));
  }

  const lines = last.map((hits, q) =>
    JSON.stringify({
      query_id: queries.ids[q],
      latency_us: median(latencies[q]),
      latency_runs_us: latencies[q],
      hits: hits.map(([doc, score], i) => ({ doc_id: docs.ids[doc], rank: i + 1, score })),
    }),
  );
  writeFileSync(args.out, lines.join("\n") + "\n");
  // Read package.json from disk: some packages do not export it.
  const version = JSON.parse(readFileSync(new URL(`./node_modules/${lib.package}/package.json`, import.meta.url), "utf8")).version;
  const meta = {
    system: args.library,
    library: lib.package,
    library_version: version,
    runtime: `node ${process.version}`,
    mode: args.mode,
    params: { k1, b, k },
    tokenizer: "simple-v1",
    num_docs: docs.ids.length,
    num_queries: queries.ids.length,
    index_build_ms: median(buildMs),
    index_build_runs_ms: buildMs,
    timed_passes: passTotalMs.length,
    pass_total_ms: passTotalMs,
    overhead_us: median(probe),
    notes: lib.notes,
  };
  writeFileSync(args.out.replace(/\.jsonl$/, ".meta.json"), JSON.stringify(meta, null, 2) + "\n");
}

main().catch((err) => {
  console.error(`error: ${err?.stack ?? err}`);
  process.exit(1);
});
