#pragma once

#include <cstddef>
#include <cstdint>

// Expert read-ahead for mmap'd MoE weights (decode from a model larger than RAM).
// Instead of letting the expert matmuls page-fault the selected experts in 16 KB at a time,
// a pool of reader threads pread()s the missing parts of each selected expert in 1 MB chunks
// into the page cache that the mapping shares, then touches every page so the matmul threads
// find them mapped. Reads never change results.
//
// LLAMA_EXPERT_PREFETCH          on by default (=0 turns it off)
// LLAMA_EXPERT_PREFETCH_THREADS  reader threads (default 8; with -t 9 +3% over 16)
// LLAMA_EXPERT_PREFETCH_TOUCH    map the pages from the reader threads (default 1)
// LLAMA_EXPERT_PREFETCH_SAMPLE   check only the first and last page of a chunk for residency (default 1; 0: all)
// LLAMA_EXPERT_PREFETCH_AHEAD    also guess the next layer's experts with its router: 0 off,
//                                1 always (writing 9-12% slower: wrong guesses evict useful pages),
//                                2 prompt batches only (default: prompts +16%); guesses wait behind needed reads
// LLAMA_EXPERT_PREFETCH_K        experts guessed for the next layer (default 4; 6 and 8 were slower)
// LLAMA_EXPERT_PREFETCH_ROWS    read the Engram table rows with the reader threads (default 1; 0: madvise)
// LLAMA_EXPERT_TOP_P=p           lossy, DeepSeek-V4.1, writing only, default 0.7 (=0 off; see build_moe_ffn)

struct ggml_context;
struct ggml_cgraph;
struct ggml_tensor;

// add an op to gf that queues reads of the experts in ids ([n_used, n_tokens] I32) of the three expert tensors;
// guess = a next-layer guess, read only when no needed read is waiting
void llama_prefetch_build(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * ids,
        ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down, bool guess = false);

// register a file mapping: [addr, addr + size) maps file descriptor fd from offset 0
void llama_prefetch_register_mapping(const void * addr, size_t size, int fd);
void llama_prefetch_clear_mappings();
// drops one mapping (the model that owns it is being freed)
void llama_prefetch_unregister_mapping(const void * addr);

// queue a read of [ptr, ptr + len); returns immediately
void llama_prefetch_range(const void * ptr, size_t len, bool guess = false);

// read the pages of rows[0..n_rows) of a table at base (row i at base + i*stride, row_bytes long) with the reader
// threads, ahead of a gather (e.g. DeepSeek-V4.1's 103 GB Engram table); wait: return once they are in memory.
// false: not handled (prefetch off, or the table is not in a registered mapping)
bool llama_prefetch_rows_read(const void * base, size_t stride, size_t row_bytes, const int32_t * rows, size_t n_rows, bool wait);

bool llama_prefetch_enabled();
bool llama_prefetch_ahead(int n_tokens);
int  llama_prefetch_k(int def);

// counters, printed at exit when enabled
void llama_prefetch_print_stats();
