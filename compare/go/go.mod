module rust-ferrum/compare-go

go 1.27

require lenaxia/bm25_golang v0.0.0

// Vendored at commit 9cf7324; see third_party/bm25-golang/VENDORED.md.
replace lenaxia/bm25_golang => ./third_party/bm25-golang
