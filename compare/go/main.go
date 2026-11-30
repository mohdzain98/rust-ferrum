// Benchmark adapter for the Go BM25 library in the comparison (lenaxia/bm25-golang).
//
// Same command line, timing protocol and file formats as the Rust, Python and
// Node adapters: docs/formats.md, section 7. Run with GOMAXPROCS=1.
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"time"

	"lenaxia/bm25_golang/bm25"
)

const (
	unknownWord   = "zzqqxxnotaword"
	overheadCalls = 200
	libraryCommit = "9cf7324 (no tags)"
)

type tokenRow struct {
	ID     string   `json:"id"`
	Tokens []string `json:"tokens"`
}

type runHit struct {
	DocID string  `json:"doc_id"`
	Rank  int     `json:"rank"`
	Score float64 `json:"score"`
}

type runLine struct {
	QueryID       string    `json:"query_id"`
	LatencyUs     float64   `json:"latency_us"`
	LatencyRunsUs []float64 `json:"latency_runs_us"`
	Hits          []runHit  `json:"hits"`
}

type hit struct {
	doc   int
	score float64
}

func loadTokens(path string) ([]string, [][]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	var ids []string
	var tokens [][]string
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 1<<20), 64<<20) // long documents
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var row tokenRow
		if err := json.Unmarshal([]byte(line), &row); err != nil {
			return nil, nil, err
		}
		ids = append(ids, row.ID)
		tokens = append(tokens, row.Tokens)
	}
	return ids, tokens, scanner.Err()
}

// spaceTokenizer recovers our tokens from the space-joined text.
func spaceTokenizer(s string) []string { return strings.Split(s, " ") }

// search returns the top k (document position, score), best first.
// GetScores scores every document; selecting the top k is part of the timed work.
func search(model *bm25.BM25Okapi, query []string, k int) []hit {
	scores, err := model.GetScores(query)
	if err != nil { // e.g. an empty query
		return nil
	}
	order := make([]int, len(scores))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return scores[order[a]] > scores[order[b]] })
	if k > len(order) {
		k = len(order)
	}
	hits := make([]hit, k)
	for i := 0; i < k; i++ {
		hits[i] = hit{order[i], scores[order[i]]}
	}
	return hits
}

func median(values []float64) float64 {
	sorted := append([]float64(nil), values...)
	sort.Float64s(sorted)
	mid := len(sorted) / 2
	if len(sorted)%2 == 0 {
		return (sorted[mid-1] + sorted[mid]) / 2
	}
	return sorted[mid]
}

func ms(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e6 }
func us(d time.Duration) float64 { return float64(d.Nanoseconds()) / 1e3 }

func run() (int, error) {
	library := flag.String("library", "", "library to run (bm25-golang)")
	mode := flag.String("mode", "", "matched or defaults")
	corpus := flag.String("corpus", "", "token file of the corpus")
	queries := flag.String("queries", "", "token file of the queries")
	out := flag.String("out", "", "run file to write")
	k := flag.Int("k", 100, "hits per query")
	k1 := flag.Float64("k1", 1.5, "BM25 k1")
	b := flag.Float64("b", 0.75, "BM25 b")
	timedPasses := flag.Int("timed-passes", 5, "timed passes over the queries")
	buildRepeats := flag.Int("build-repeats", 3, "index builds")
	memoryRun := flag.Bool("memory-run", false, "1 build + 1 pass, no output")
	loadOnly := flag.Bool("load-only", false, "load inputs and exit")
	flag.Parse()
	if *library != "bm25-golang" || *corpus == "" || *queries == "" || *out == "" {
		flag.Usage()
		return 2, errors.New("need --library bm25-golang --corpus --queries --out")
	}
	if *mode != "matched" {
		return 2, errors.New("only matched mode is implemented (stage 1)")
	}

	docIDs, docs, err := loadTokens(*corpus)
	if err != nil {
		return 1, err
	}
	queryIDs, queryTokens, err := loadTokens(*queries)
	if err != nil {
		return 1, err
	}
	joined := make([]string, len(docs))
	for i, tokens := range docs {
		joined[i] = strings.Join(tokens, " ")
	}
	if *loadOnly {
		return 0, nil
	}

	repeats := *buildRepeats
	if *memoryRun || repeats < 1 {
		repeats = 1
	}
	var model *bm25.BM25Okapi
	var buildMs []float64
	for i := 0; i < repeats; i++ {
		model = nil
		runtime.GC() // free the previous index before building the next
		started := time.Now()
		m, err := bm25.NewBM25Okapi(joined, spaceTokenizer, *k1, *b, nil)
		if err != nil {
			return 3, fmt.Errorf("library refused input: %w", err)
		}
		buildMs = append(buildMs, ms(time.Since(started)))
		model = m
	}

	if *memoryRun {
		for _, q := range queryTokens {
			search(model, q, *k)
		}
		return 0, nil
	}
	for _, q := range queryTokens { // warm-up
		search(model, q, *k)
	}
	passes := *timedPasses
	if passes < 1 {
		passes = 1
	}
	latencies := make([][]float64, len(queryTokens))
	last := make([][]hit, len(queryTokens))
	var passTotalMs []float64
	for p := 0; p < passes; p++ {
		passStarted := time.Now()
		for q, tokens := range queryTokens {
			started := time.Now()
			hits := search(model, tokens, *k)
			latencies[q] = append(latencies[q], us(time.Since(started)))
			last[q] = hits
		}
		passTotalMs = append(passTotalMs, ms(time.Since(passStarted)))
	}
	var probe []float64
	for i := 0; i < overheadCalls; i++ {
		started := time.Now()
		search(model, []string{unknownWord}, *k)
		probe = append(probe, us(time.Since(started)))
	}

	f, err := os.Create(*out)
	if err != nil {
		return 1, err
	}
	w := bufio.NewWriter(f)
	enc := json.NewEncoder(w)
	for q, hits := range last {
		line := runLine{QueryID: queryIDs[q], LatencyUs: median(latencies[q]), LatencyRunsUs: latencies[q], Hits: []runHit{}}
		for i, h := range hits {
			line.Hits = append(line.Hits, runHit{docIDs[h.doc], i + 1, h.score})
		}
		if err := enc.Encode(line); err != nil {
			return 1, err
		}
	}
	if err := w.Flush(); err != nil {
		return 1, err
	}
	f.Close()

	meta := map[string]any{
		"system": "bm25-golang", "library": "lenaxia/bm25-golang", "library_version": libraryCommit,
		"runtime": runtime.Version(), "mode": *mode,
		"params":    map[string]any{"k1": *k1, "b": *b, "k": *k},
		"tokenizer": "simple-v1", "num_docs": len(docs), "num_queries": len(queryTokens),
		"index_build_ms": median(buildMs), "index_build_runs_ms": buildMs,
		"timed_passes": passes, "pass_total_ms": passTotalMs, "overhead_us": median(probe),
		"notes": []string{
			"IDF from total occurrences, not document frequency; no epsilon floor",
			"words with occurrences >= number of documents are skipped",
			"GetScores re-tokenizes every document per query word; top k via sort in adapter",
		},
	}
	metaPath := strings.TrimSuffix(*out, filepath.Ext(*out)) + ".meta.json"
	data, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return 1, err
	}
	return 0, os.WriteFile(metaPath, append(data, '\n'), 0o644)
}

func main() {
	code, err := run()
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		if code == 0 {
			code = 1
		}
	}
	os.Exit(code)
}
