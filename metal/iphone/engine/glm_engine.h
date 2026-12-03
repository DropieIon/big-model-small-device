// Streaming inference engine: GLM-5.3-Flash (glm_engine.cpp) and Qwen3.5/3.8
// dense hybrids (qwen35.cpp). Weights stay on flash and are read one attention
// head (and one routed expert / MLP slice) at a time.
//
// Per layer the engine reads, in order:
//   L{l}.common          norms, mHC mixers, low-rank A-projections, MoE router
//   L{l}.h0 .. h63       one group per attention head (KDA or MLA), prefetched
//                        `prefetch_depth` heads ahead so I/O overlaps compute
//   L{l}.mlp | L{l}.shared + L{l}.e{k}   dense FFN, or shared + routed experts
// so peak RAM is a few hundred MB regardless of the 300B+ parameter count.
#pragma once
#include <cstdlib>
#include <cstdio>
#include "model_file.h"
#include "tokenizer.h"

#include <functional>
#include <memory>
#include <random>
#include <set>
#include <unordered_set>
#include <string>
#include <vector>

namespace glm {

// Which full-attention kernel this CPU runs (book 8.7): 0 shared, 1 tiled (NEON), 2 SME.
int attention_kernel();


struct EngineOptions {
    int io_threads = 6;
    int prefetch_depth = 8;   // heads/experts kept in flight
    bool no_cache = false;    // bypass the OS page cache (F_NOCACHE)
    int max_context = 0;      // >0 overrides the model file's context limit
    int prefill_chunk = 2048; // long prompts are read in pieces of this many tokens
    // Read-ahead across layers and passes (bytes of streamed weights kept in flight
    // ahead of the compute). 0 = only the per-layer prefetch of `prefetch_depth`.
    size_t readahead_bytes = (size_t)256 << 20;
    bool pin_mmap = false;    // pin as read-only file mappings instead of heap copies
    bool low_qos_io = false;  // I/O threads on efficiency cores (ModelFile::set_low_qos_io)
};

enum class Arch { Glm5Next, Qwen35 };

// "L3.e17", "mtp.e5": a routed MoE expert (read only when the router picks it).
inline bool is_routed_expert(const std::string& n) {
    const size_t p = n.rfind(".e");
    return p != std::string::npos && p + 2 < n.size() && n[p + 2] >= '0' && n[p + 2] <= '9';
}

struct Config {
    Arch arch = Arch::Glm5Next;
    int hidden = 0, n_layers = 0, vocab = 0;
    // Chat formatting; "{msg}" is replaced by the user text.
    std::string chat_first, chat_next;
    // Qwen3.5/3.8: Gated DeltaNet + gated GQA, dense MLP
    int gdn_k_heads = 0, gdn_v_heads = 0, gdn_dk = 0, gdn_dv = 0;
    int q_heads = 0, kv_heads = 0, head_dim = 0, rot_dim = 0;
    float rope_theta = 1e7f;
    int mlp_slices = 1;
    bool qwen_moe = false;  // Qwen3.5/3.6 MoE: softmax top-k experts + gated shared expert
    bool littlebit = false;  // book 17.36: Qwen3 with LittleBit linears (all layers GQA, no gate)
    std::vector<bool> is_kda, is_moe;
    // KDA
    int lin_heads = 0, lin_dim = 0, conv_k = 0;
    float gate_lower_bound = -5.f;
    // MLA
    int heads = 0, q_lora = 0, kv_lora = 0, qk_dim = 0, v_dim = 0;
    // MoE
    int n_experts = 0, top_k = 0, moe_inter = 0, inter = 0;
    float routed_scale = 1.f;
    bool norm_topk = true;
    float swiglu_limit = 0;
    // mHC
    int hc = 1, hc_iters = 1;
    float hc_eps = 1e-6f;
    float eps = 1e-5f;
    int max_context = 2048;
    int lm_chunk_rows = 0, lm_chunks = 0;
    std::vector<int> eos;
};

struct SampleParams {
    float temperature = 0.7f;
    float top_p = 0.9f;
};

class Engine {
   public:
    explicit Engine(const std::string& path, EngineOptions opt = {});

    // Run tokens through the model (batched prefill when tokens.size() > 1)
    // and return logits of the last one.
    const std::vector<float>& forward(const std::vector<int>& tokens);
    int sample(const std::vector<float>& logits, const SampleParams& sp);
    void reset();
    // Snapshot of the conversation state (recurrent states, KV caches, position),
    // e.g. to skip re-reading a long system prompt. Tied to this model file.
    void save_state(const std::string& path) const;
    bool load_state(const std::string& path);  // false if missing / from another model

    int position() const { return pos_; }
    const Config& config() const { return cfg_; }
    Tokenizer& tokenizer() { return tok_; }
    ModelFile& file() { return *file_; }
    bool is_eos(int id) const;

    // ---- decoding with speculation -------------------------------------
    // After forward(prompt), call decode_step() repeatedly. Each call returns
    // 1 to draft_len+1 new tokens that are NOT yet fed to the model (they are
    // fed by the next call), so a stop token is never added to the context.
    // With an MTP head (Qwen3.5/3.8) the step verifies draft_len MTP guesses in
    // the same pass: output is identical to plain decoding, only faster when
    // guesses match.
    std::vector<int> decode_step(const SampleParams& sp);
    void set_stop_tokens(std::vector<int> ids) { stop_ids_ = std::move(ids); }
    bool has_mtp() const { return has_mtp_; }
    bool speculative = true;
    int draft_len = 1;         // max tokens MTP guesses per step (chained); 0 = no speculation
    // Adaptive draft length: stop chaining once the MTP's confidence that every guess
    // so far is right (product of its top-token probabilities) drops below this.
    float draft_cut = 0.3f;
    // Draft over a frequent-token subset of the vocabulary (FR-Spec): the first
    // `draft_chunks` lm_head chunks (low ids = frequent BPE merges) plus the last one
    // (special tokens). 0 = full vocabulary. Verification always uses the full head.
    int draft_chunks = 0;
    // Book 17.34: guess over the whole vocabulary while recent tokens fall outside those
    // chunks (other languages: Romanian 13% of tokens, English and code ~0%): at least this
    // many of the last 256 tokens seen (prompt and reply). Guesses only change speed, never
    // the output. 0 = off. GLM_DRAFT_WIDEN overrides.
    int draft_widen = 0;
    // Book 17.40: guess over an explicit frequency-ranked token list instead (FR-Spec proper):
    // their lm_head rows are copied once into one matrix; the special-token chunk is always
    // added. Overrides draft_chunks while set; widening (above) counts tokens outside it.
    // Empty list: off. Guesses only change speed, never the output.
    void set_draft_vocab(const std::vector<int>& ids);
    int draft_vocab_size() const { return (int)draft_vocab_.size(); }
    // Book 17.41: tokens met in the conversation (prompt, tool results, the reply) that the list
    // lacks join it, up to this many rows (~1.2 KB each): agents write tool syntax ("parameter")
    // and copy URLs and names the ranked list lacks. Only those still outside count for widening.
    // note_context() adds text the engine never read itself (a restored cached prompt).
    // 0 = off. GLM_DRAFT_EXTRA overrides. Guesses only change speed, never the output.
    int draft_extra_max = 8192;
    void note_context(const int* ids, int n);
    int draft_extra_size() const { return draft_vocab_.empty() ? 0 : (int)draft_vocab_.size() - draft_base_; }
    // Book 17.34: verify only the prefix of the guesses with the most expected tokens per
    // measured cost (EVICT). Same output. GLM_DRAFT_EVICT=0/1 overrides.
    bool draft_evict = false;
    // Book 17.38: EVICT may also verify none of the guesses (a plain one-token pass) when even
    // the first is not worth its cost; one-token passes are re-timed every 32 steps. Same
    // output. GLM_DRAFT_ZERO=0/1 overrides.
    bool draft_evict_zero = false;
    long evict_cut_ = 0;  // guesses dropped before verifying
    long widened_ = 0;    // guesses made over the whole vocabulary by draft_widen
    // Book 17.38 (measurement): verify passes cycle through 1..verify_sweep tokens (guesses
    // cut to fit; same output), so pass_ms / pass_n give this device's cost of verifying
    // each count. Use with draft_len >= verify_sweep - 1 and draft_cut 0. 0 = off.
    int verify_sweep = 0;
    static constexpr int kPassSlots = 17;  // pass sizes 1..16 tokens
    double pass_ms[kPassSlots] = {};       // total time of all passes of each size, ms
    long pass_n[kPassSlots] = {};          // number of passes of each size
    long pass_tok[kPassSlots] = {};        // tokens those passes produced
    double draft_total_ms = 0;             // total guessing time, ms
    long draft_total_n = 0;                // guesses made
    // Research (book 17.20): read a long prompt layer by layer over up to this many chunks
    // at once, so experts not in memory are read once per group instead of once per chunk.
    // Same output. 0/1 = off (chunk by chunk). GLM_PREFILL_GROUP overrides.
    int prefill_group = 0;
    // Book 17.28: prompt attention (pieces of >= 64 tokens) on the GPU when gpu::enabled.
    // Rounding-level differences from the CPU kernels. GLM_GPU_ATTN=1 / 0 overrides.
    bool gpu_prompt_attention = false;
    // Book 17.27/17.32: a second copy of the full-attention keys, transposed per 16
    // positions for the SME score kernel (bit-identical; +50% KV memory). Set before the
    // first pass. GLM_KT_CACHE=1 turns it on in the tools.
    bool transposed_keys = getenv("GLM_KT_CACHE") && getenv("GLM_KT_CACHE")[0] == '1';
    bool mtp_prenorm = false;  // feed MTP the pre-final-norm hidden state (default: normed, as vLLM)
    struct SpecStats { int passes = 0, drafted = 0, accepted = 0, tokens = 0; } spec_stats;
    // Wall time per stage (seconds, including time blocked on flash inside the stage).
    struct Timing {
        double attn = 0, gdn_state = 0, gdn_proj = 0 /* in-memory heads only */, gdn_layer = 0, gqa = 0, mlp = 0, head = 0, draft = 0, rollback = 0;
        // inside mlp, MoE only (book 17.11): routing (router matmul, top-k), waiting for
        // expert weights (Stream::next: flash for misses), the math of the experts already
        // in memory plus the shared expert (one batch), the math of experts read from
        // flash (one at a time as they arrive), and the rest (inputs, adding the results).
        double moe_route = 0, moe_wait = 0, moe_resident = 0, moe_streamed = 0;
        double moe_bytes_resident = 0, moe_bytes_streamed = 0;  // weight bytes multiplied
    } timing;  // inside attn: gqa (full-attention layers), gdn_layer (linear-attention layers, gdn_state inside it)
    // Testing: override MTP drafts; called with the index of the token being guessed.
    std::function<int(int)> draft_hook;

    // ---- pinning ----------------------------------------------------------
    // Keeps groups resident in RAM (most valuable first) up to `budget` bytes;
    // the rest keeps streaming from flash. Returns bytes pinned.
    // `progress(done_bytes, total_bytes)` is called after each pinned group.
    // With `map_budget` > 0 and EngineOptions::pin_mmap, groups are pinned as file
    // mappings up to map_budget instead, outside the app's memory footprint, and `budget`
    // (the footprint) holds the KV cache and the adaptive MoE expert cache.
    // Calling it again pins more, keeping what is pinned; returns all bytes pinned.
    size_t pin(size_t budget, const std::function<void(size_t, size_t)>& progress = {}, size_t map_budget = 0);
    // Raise the budgets later (e.g. once iOS has freed memory); no-op if not larger.
    size_t pin_more(size_t budget, size_t map_budget = 0);
    size_t pin_budget() const { return pin_budget_; }
    // Part of pin_budget() not yet holding anything (the MoE expert cache and the KV
    // cache fill it as the chat goes on): still to be allocated, so not free memory.
    size_t unused_budget() const;
    // Memory warning: evict least used cached experts (heap) down to `keep` bytes.
    void shrink_expert_cache(size_t keep);
    size_t heap_expert_bytes() const { return ec_bytes_; }
    size_t map_budget() const { return map_budget_; }
    // The pin budget also covers the attention KV cache: as a conversation grows,
    // the least valuable pinned groups are released (they stream from flash again).
    size_t pinned_bytes() const { return file_->pinned_bytes(); }
    size_t kv_bytes(int tokens) const;  // KV cache (incl. MTP head) for `tokens` positions
    // Prompt text for a user turn (first turn includes the system/BOS prefix).
    std::string chat_prompt(const std::string& msg, bool first) const;

    // ---- MoE expert cache ---------------------------------------------------
    // Routed experts are not pinned statically: the pin budget left after the fixed
    // pins holds the most frequently used experts (decayed counts), and each layer
    // predicts the next layer's experts from the current hidden state and reads them
    // ahead while attention runs.
    bool expert_cache = true;
    bool expert_predict = true;
    // Predict only experts whose router logit is within this margin of the best one.
    float expert_predict_margin = 1.f;
    // Fast mode (lossy, opt-in; book 17.16): while writing, an expert that is not in memory
    // and whose router weight is below this for every token in the pass is skipped instead
    // of read from flash. 0 = off (exact). 0.08 read 17% fewer bytes, 95% same top-1.
    float skip_weak_experts = 0.f;
    // Book 17.34: the MTP layer (guesses only, so the output is unchanged) skips an expert
    // that is not in memory when its router weight is below this. 0 = off; the app 0.1.
    float mtp_skip_weak = 0.f;
    // Book 17.38 (lossy, opt-in): while writing (T <= 8), a token's routed expert whose
    // (renormalized top-k) weight is below this is left out for that token, in memory or not:
    // fewer experts computed. 0 = off (exact). GLM_TOPK_MIN overrides.
    float expert_min_weight = 0.f;
    // Book 17.38 (lossy, opt-in): while writing, a token keeps its strongest experts until
    // their weights sum to at least this (top-p routing); the rest are left out. 0 = off.
    // GLM_TOPK_P overrides.
    float expert_top_p = 0.f;
    // Book 17.39 (lossy, research): a router with empty experts (rows past n_experts). Their scores
    // get expert_zero_bias added (a dial: below 0 fewer slots go empty, above 0 more); with
    // expert_zero_prompt off they are left out while reading a prompt (T > 8), as top-p is.
    // GLM_ZERO_BIAS=b / GLM_ZERO_PROMPT=0|1 override. No effect on a file with ordinary routers.
    float expert_zero_bias = 0.f;
    bool expert_zero_prompt = true;
    // expert_zero_count (GLM_ZERO_COUNT=1): the empty experts among a token's top K only set how many
    // real experts it runs (K - j): the strongest K - j real ones, with the full model's weights
    // (no weight goes to the empty ones). Off: an empty expert's slot and weight are both lost.
    bool expert_zero_count = false;
    bool zero_count_on() const;
    void zero_scores(float* s, int E, int Er, bool prompt) const;
    // Book 17.34: a prompt read layer by layer feeds the drafter its last this many tokens
    // (not only its last 2,048-token piece). 0 = the last piece.
    int mtp_prompt = 0;
    // Book 17.34: the MTP layer attends over only its last this many cached positions (0 = all).
    int mtp_window = 0;
    struct MoEStats {
        uint64_t lookups = 0, cached = 0, predicted = 0, predicted_used = 0;
        // Research (book 17.16): experts not in memory when routed while writing (T <= 8), and of those the ones
        // skipped by fast mode (skip_weak_experts / GLM_SKIP_MISS). Bytes are the experts' 4-bit sizes.
        uint64_t missed = 0, skipped = 0;
        uint64_t mtp_skipped = 0;  // book 17.34: MTP experts not in memory, skipped (guesses only)
        uint64_t pairs = 0, pairs_cut = 0;  // book 17.38/39: (token, expert) pairs while writing, left out (top-p or empty experts)
        double missed_bytes = 0, skipped_bytes = 0;
    } moe_stats;
    // Research (glmcli --route-dump): after each MoE layer l, appends
    //   int32 l, T, D, K, E;  int16 experts[T][K] (layer l, best first);
    //   fp16 x[T][D] (residual after layer l);  fp16 guess[T][E] (predict_experts' router
    //   logits for layer l+1, zeros on the last layer)
    // for training a better expert predictor offline. Null: off.
    std::FILE* route_dump = nullptr;
    size_t expert_cache_bytes() const { return ec_bytes_ + ec_map_bytes_; }
    // Expert use counts across sessions: saved at the end of one, loaded before pin() in
    // the next so the expert cache starts with the experts this user's chats use most.
    void save_expert_stats(const std::string& path) const;
    bool load_expert_stats(const std::string& path);

    // Optional progress callback: (layer, n_layers).
    std::function<void(int, int)> on_layer;
    // Research (book 17.38): each layer's output hidden states [T x hidden] of a main-model
    // pass (token by token path, not the layer-major prompt path), e.g. to train or test drafters.
    std::function<void(int layer, const float* x, int T)> on_hidden;
    // Research (forward-only model edits, tools/glmedit.cpp). Empty: off (the default model).
    //   router_bias [n_layers x n_experts]: added to each main MoE layer's router logits before
    //     the softmax and top-k, so it changes both which experts run and their weights.
    //   steer [n_layers x hidden]: added to every token's residual after layer l.
    // Both apply on the token path and the layer-major prompt path; the MTP drafter is left
    // alone (it only guesses, so the text is that of the edited model).
    std::vector<float> router_bias, steer;
    // Research: each main MoE layer's picks [T][K] (best first), both paths.
    std::function<void(int layer, const int* experts, int T, int K)> on_route;
    // Research: run tokens and return the logits of every position [T x vocab] (token path,
    // one pass; keep T small, the buffer is T x vocab floats).
    const std::vector<float>& forward_all(const std::vector<int>& tokens);
    void add_router_bias(const std::string& prefix, float* logits, int T, int E) const;  // prefix "L{l}."
    void add_steer(int l, float* x, int T) const;

   private:
    void attn_kda(int l, const Loaded& common, const float* X, int T, float* out);
    void attn_mla(int l, const Loaded& common, const float* X, int T, float* out);
    void ffn(int l, const Loaded& common, const float* X, int T, float* out);
    void mlp(const Loaded& g, const float* X, int n, float* out);
    // mHC: computes collapsed input and (post, comb) for the merge.
    void hc_pre(const Loaded& common, const char* which, const float* Hs, int T, float* x, float* post, float* comb);
    void hc_post(float* Hs, int T, const float* post, const float* comb, const float* y);

    // Qwen3.5/3.8 path (engine/qwen35.cpp)
    void forward_qwen(const std::vector<int>& tokens, int nlogits);
    void forward_lb(const std::vector<int>& tokens, int nlogits);  // book 17.36
    void lb_linear(const Loaded& g, const std::string& name, const float* X, int T, float* Y);
    // Several LittleBit linears of the same input, both paths each, in 2 + 2 parallel sections.
    void lb_linears(const Loaded& g, const std::vector<std::string>& names, const float* X, int T, const std::vector<float*>& Ys);
    void attn_gdn(int l, const Loaded& common, const float* X, int T, float* out);
    void attn_gdn_pieces(int l, const Loaded& common, const float* X, const std::vector<std::pair<int, int>>& pieces,
                         float* out);
    // prefix "L3." or "mtp."; cache rows [0, base) exist; RoPE positions rope0 + t
    // Book 17.27: the keys again, block-transposed for the SME score kernel: for each 16
    // positions and KV head, [head_dim][16] fp16 (key p at ((p/16 * kv_heads + j) * hd + i) * 16
    // + p%16). Rebuilt from the cache from the first position a pass writes (`n` = rows valid).
    struct KtCache { std::vector<uint16_t> d; int n = 0; };
    void attn_gqa(const std::string& prefix, const Loaded& common, const float* X, int T, float* out,
                  std::vector<uint16_t>& cache, int base, int rope0, KtCache* kt = nullptr);
    void mlp_sliced(const std::string& prefix, const float* X, int T, float* out);
    // Qwen MoE FFN: router + shared-gate tensors in `common`, experts in "<prefix>e<k>", shared in "<prefix>shared"
    void moe_qwen(const std::string& prefix, const Loaded& common, const float* X, int T, float* out);
    // Layer-major prompt reading (research, book 17.20): `pieces` = (offset, tokens) slices
    // of X/out, each handled exactly as moe_qwen would handle it alone, but every expert
    // is read once for all pieces.
    void moe_qwen_pieces(const std::string& prefix, const Loaded& common, const float* X,
                         const std::vector<std::pair<int, int>>& pieces, float* out);
    // forward_qwen over consecutive chunks of `chunk` tokens, layer by layer (all chunks
    // through layer l before layer l + 1): the same per-chunk math, experts read once.
    void forward_qwen_layers(const std::vector<int>& tokens, int chunk, int nlogits);
    // logits for `n` rows of h into logits_all_ (last row also in logits_); optional final norm
    void lm_head(const float* h, int n = 1, bool final_norm = true);
    // One MTP step over pairs (H[t], next_tokens[t]); returns the argmax guess for the
    // token after the last pair, and (optionally) the MTP's final normed hidden row.
    // `p_out` gets the drafter's probability for its guess.
    int mtp_draft(const float* H, const std::vector<int>& next_tokens, int rope0, float* h_out = nullptr,
                  float* p_out = nullptr);
    // Argmax (and its softmax probability) of the lm_head restricted to the draft vocabulary.
    int draft_head(const float* h, float* p_out);
    // draft_len chained guesses (MTP fed its own output); speculative MTP cache rows are dropped.
    std::vector<int> make_drafts(const float* H, const std::vector<int>& next_tokens, int rope0);
    // After a verify pass that started at p0, keep only its first `keep` tokens.
    void rollback_keep(int p0, int keep);
    bool is_stop(int id) const;
    void forward_impl(const std::vector<int>& tokens, int nlogits);
    int sample_row(const float* logits, const SampleParams& sp);

    std::vector<float> logits_all_;      // [nlogits x vocab] of the last forward
    std::vector<float> hidden_, hidden_raw_;  // [T x D] final hidden (normed / pre-norm) of last forward
    std::vector<int> last_tokens_;
    int pending_ = -1;                   // sampled-not-fed token
    std::vector<int> drafts_;            // MTP's guesses for the tokens after it
    uint8_t widen_ring_[256] = {};       // book 17.34: recent tokens outside the draft chunks
    int widen_pos_ = 0, widen_count_ = 0;
    std::vector<float> draft_sure_;      // book 17.34: drafter's confidence in guesses 1..j
    static constexpr int kStepSlots = 9;  // pass sizes 1..8 tokens measured
    double step_ms_[kStepSlots] = {}, draft_ms_ = 0;  // measured pass time by token count, time per guess
    long step_n_[kStepSlots] = {}, evict_tick_ = 0, sweep_i_ = 0;
    void note_tokens(const int* ids, int n);
    std::vector<int> draft_vocab_;           // token id of each row of draft_vocab_w_
    int draft_base_ = 0;                     // rows from set_draft_vocab; the rest from note_context
    std::vector<uint8_t> draft_vocab_w_, in_draft_vocab_;
    Mat draft_vocab_mat_;
    std::vector<int> stop_ids_;
    bool has_mtp_ = false;
    std::vector<uint16_t> mtp_cache_;  // fp16, like kv_cache_
    int mtp_count_ = 0;
    // Rollback support for a verify pass of ckpt_n_ + 1 tokens: per GDN layer the
    // recurrent state at the start of the pass, the delta-rule inputs (k, v, beta,
    // decay) of its first ckpt_n_ tokens for replay, and the conv state after each.
    int ckpt_n_ = 0;
    std::vector<std::vector<float>> ckpt_kda_, ckpt_conv_, replay_;
    void embed_row(int id, float* out);  // any dtype (BF16 / Q8 / Q4 / Q1)
    std::vector<std::vector<uint16_t>> kv_cache_;  // [layer] ctx x kv_heads x (K|V) x head_dim, fp16
    // Book 17.33: per layer, the 16 linear-attention heads' b and a rows (2 + 2 each, bf16) as
    // one 64-row matrix, so a prompt piece reads its input once for them instead of 32 times.
    std::vector<std::vector<uint8_t>> gdn_ba_;
    std::vector<KtCache> kt_cache_;  // [layer], when kt_cache_on() (book 17.27)
    KtCache mtp_kt_;
public:
    bool kt_cache_on() const { return transposed_keys; }
private:
    // Pinned groups in pin order, and the budget they share with the KV cache.
    std::vector<std::string> pin_plan_;
    size_t pin_budget_ = 0;
    void make_room(int tokens);  // release pins so pinned + KV(tokens) fits pin_budget_
    // Read-ahead plan: announce this pass's (and the next pass's) streamed groups.
    void begin_pass();
    std::vector<std::string> pass_groups() const;
    int pass_seq_ = 0;
    // Expert cache (see expert_cache): decayed use counts, cached set ordered by count.
    void expert_used(const std::string& name, const LoadedPtr& g);
    void expert_evict_one();
    std::unordered_map<std::string, double> ec_freq_;
    std::set<std::pair<double, std::string>> ec_cached_;
    double ec_inc_ = 1;
    size_t ec_bytes_ = 0;
    std::unordered_set<std::string> ec_mapped_;  // experts pinned as mappings at load (not evicted)
    size_t ec_map_bytes_ = 0;
    size_t map_budget_ = 0;
    size_t budget_bytes() const;  // pinned bytes that count against pin_budget_
    std::vector<std::string> hinted_;  // experts predicted for the coming layer
    std::vector<int16_t> dump_routes_;  // route_dump: this layer's experts [T][K]
    std::vector<float> dump_guess_;     // route_dump: predict_experts' logits [T][E]
    void dump_layer(int l, const float* x, int T);
    void predict_experts(int l, const Loaded& next_common, const float* x, int T);  // for layer l
    // Book 17.34: the same for a named layer ("L3." or "mtp.").
    void predict_experts_p(const std::string& layer, const Loaded& next_common, const float* x, int T);

    Config cfg_;
    std::unique_ptr<ModelFile> file_;
    EngineOptions opt_;
    Tokenizer tok_;
    int pos_ = 0;
    std::vector<float> logits_;
    std::mt19937 rng_{1234};

    // Recurrent state
    std::vector<std::vector<float>> kda_state_;  // [layer] heads x dk x dv
    std::vector<std::vector<float>> conv_state_; // [layer] heads x 3 x dim x (K-1)
    std::vector<std::vector<float>> mla_cache_;  // [layer] ctx x kv_lora (normed latent)
};

}  // namespace glm
