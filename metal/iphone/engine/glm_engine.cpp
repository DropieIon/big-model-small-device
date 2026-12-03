#include "glm_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace glm {

static std::string L(int l, const char* s) { return "L" + std::to_string(l) + "." + s; }
static std::string LH(int l, int h) { return "L" + std::to_string(l) + ".h" + std::to_string(h); }
static std::string LE(int l, int e) { return "L" + std::to_string(l) + ".e" + std::to_string(e); }

Engine::Engine(const std::string& path, EngineOptions opt) : opt_(opt) {
    file_ = std::make_unique<ModelFile>(path, opt.io_threads, opt.no_cache);
    file_->set_low_qos_io(opt.low_qos_io);
    file_->set_pin_mmap(opt.pin_mmap);
    const Json& j = file_->config();
    Config& c = cfg_;
    c.hidden = j["hidden_size"].i();
    c.n_layers = j["num_layers"].i();
    c.vocab = j["vocab_size"].i();
    c.eps = (float)j["rms_norm_eps"].num;
    c.max_context = opt.max_context > 0 ? opt.max_context : j["max_context"].i();
    c.lm_chunk_rows = j["lm_chunk_rows"].i();
    c.lm_chunks = j["lm_chunks"].i();
    for (auto& e : j["eos"].arr) c.eos.push_back(e.i());
    c.chat_first = j.find("chat_first") ? j["chat_first"].str
                                        : "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{msg}<|assistant|><think>";
    c.chat_next = j.find("chat_next") ? j["chat_next"].str : "<|user|>{msg}<|assistant|><think>";

    LoadedPtr tk = file_->load("tokenizer");
    Mat blob = tk->mat("blob");
    tok_.load(blob.data, blob.cols);

    if (j.find("arch") && j["arch"].str == "qwen35") {
        c.arch = Arch::Qwen35;
        for (auto& k : j["layer_kinds"].arr) c.is_kda.push_back(k.str == "gdn");  // is_kda = linear-attention layer
        c.is_moe.assign(c.n_layers, false);
        c.gdn_k_heads = j["gdn_k_heads"].i();
        c.gdn_v_heads = j["gdn_v_heads"].i();
        c.gdn_dk = j["gdn_dk"].i();
        c.gdn_dv = j["gdn_dv"].i();
        c.conv_k = j["conv_kernel"].i();
        c.q_heads = j["q_heads"].i();
        c.kv_heads = j["kv_heads"].i();
        c.head_dim = j["head_dim"].i();
        c.rot_dim = j["rot_dim"].i();
        c.rope_theta = (float)j["rope_theta"].num;
        c.inter = j["intermediate"].i();
        c.mlp_slices = j.num_or("mlp_slices", 1);
        c.littlebit = j.find("littlebit") && j["littlebit"].b;
        if (auto* m = j.find("moe"); m && m->b) {
            c.qwen_moe = true;
            c.n_experts = j["n_experts"].i();
            c.top_k = j["top_k"].i();
            // Research (tools/glmedit.cpp): experts per token. Lossy, off by default.
            if (const char* e = getenv("GLM_TOPK"); e && atoi(e) > 0) c.top_k = std::min(atoi(e), c.n_experts);
            c.moe_inter = j["moe_intermediate"].i();
        }
        has_mtp_ = file_->has_group("mtp.common");
        file_->set_readahead(opt.readahead_bytes);  // the plan is built by the Qwen path
        reset();
        return;
    }

    for (auto& k : j["layer_kinds"].arr) c.is_kda.push_back(k.str == "kda");
    for (auto& k : j["mlp_kinds"].arr) c.is_moe.push_back(k.str == "moe");
    c.lin_heads = j["lin_heads"].i();
    c.lin_dim = j["lin_head_dim"].i();
    c.conv_k = j["conv_kernel"].i();
    c.gate_lower_bound = (float)j.num_or("gate_lower_bound", NAN);
    c.heads = j["heads"].i();
    c.q_lora = j["q_lora_rank"].i();
    c.kv_lora = j["kv_lora_rank"].i();
    c.qk_dim = j["qk_head_dim"].i();
    c.v_dim = j["v_head_dim"].i();
    c.n_experts = j["n_experts"].i();
    c.top_k = j["top_k"].i();
    c.moe_inter = j["moe_intermediate"].i();
    c.inter = j["intermediate"].i();
    c.routed_scale = (float)j["routed_scaling_factor"].num;
    c.norm_topk = j["norm_topk_prob"].b;
    c.swiglu_limit = (float)j.num_or("swiglu_limit", 0);
    c.hc = j["hc_mult"].i();
    c.hc_iters = j["hc_sinkhorn_iters"].i();
    c.hc_eps = (float)j["hc_eps"].num;
    reset();
}

// ------------------------------------------------------------------ state snapshots
static uint64_t fnv1a(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}

// v2: KV caches stored as fp16 (older snapshots are rejected and simply rebuilt).
static constexpr uint64_t kStateMagic = 0x32544154534d4c47ull;

void Engine::save_state(const std::string& path) const {
    std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + tmp);
    const uint64_t magic = kStateMagic, id = fnv1a(file_->config().dump());
    const int64_t pos = pos_;
    fwrite(&magic, 8, 1, f); fwrite(&id, 8, 1, f); fwrite(&pos, 8, 1, f);
    auto put = [&](const auto& vv) {
        uint64_t n = vv.size();
        fwrite(&n, 8, 1, f);
        for (auto& v : vv) {
            uint64_t k = v.size();
            const size_t es = sizeof(v[0]);
            fwrite(&k, 8, 1, f);
            if (k && fwrite(v.data(), es, k, f) != k) { fclose(f); throw std::runtime_error("state write failed"); }
        }
    };
    put(kda_state_); put(conv_state_); put(mla_cache_); put(kv_cache_);
    // Trailer: the MTP head's own KV cache.
    const int64_t mc = mtp_count_;
    const uint64_t mk = mtp_cache_.size();
    fwrite(&mc, 8, 1, f); fwrite(&mk, 8, 1, f);
    if (mk && fwrite(mtp_cache_.data(), 2, mk, f) != mk) { fclose(f); throw std::runtime_error("state write failed"); }
    fclose(f);
    rename(tmp.c_str(), path.c_str());
}

bool Engine::load_state(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    uint64_t magic = 0, id = 0;
    int64_t pos = 0;
    bool ok = fread(&magic, 8, 1, f) == 1 && fread(&id, 8, 1, f) == 1 && fread(&pos, 8, 1, f) == 1 &&
              magic == kStateMagic && id == fnv1a(file_->config().dump());
    auto get = [&](auto& vv) {
        uint64_t n = 0;
        ok = ok && fread(&n, 8, 1, f) == 1 && n == (uint64_t)cfg_.n_layers;
        vv.resize(ok ? n : 0);
        for (auto& v : vv) {
            uint64_t k = 0;
            if (!(ok = fread(&k, 8, 1, f) == 1 && k < (1ull << 32))) break;
            v.resize(k);
            if (k && !(ok = fread(v.data(), sizeof(v[0]), k, f) == k)) break;
        }
    };
    std::vector<std::vector<float>> vecs[3];
    std::vector<std::vector<uint16_t>> kv;
    for (auto& vv : vecs) get(vv);
    get(kv);
    int64_t mc = 0;
    uint64_t mk = 0;
    std::vector<uint16_t> mcache;
    if (ok && fread(&mc, 8, 1, f) == 1 && fread(&mk, 8, 1, f) == 1 && mk < (1ull << 32)) {
        mcache.resize(mk);
        if (mk && fread(mcache.data(), 2, mk, f) != mk) { mcache.clear(); mc = 0; }
    } else {
        mc = 0;
    }
    if (ok) make_room(pos);
    fclose(f);
    if (!ok) return false;
    mtp_cache_ = std::move(mcache);
    mtp_count_ = (int)mc;
    pending_ = -1;
    drafts_.clear();
    kda_state_ = std::move(vecs[0]);
    conv_state_ = std::move(vecs[1]);
    mla_cache_ = std::move(vecs[2]);
    kv_cache_ = std::move(kv);
    kt_cache_.assign(cfg_.n_layers, {});
    mtp_kt_ = {};
    pos_ = (int)pos;
    return true;
}

std::string Engine::chat_prompt(const std::string& msg, bool first) const {
    std::string t = first ? cfg_.chat_first : cfg_.chat_next;
    size_t p = t.find("{msg}");
    if (p != std::string::npos) t.replace(p, 5, msg);
    return t;
}

void Engine::reset() {
    const Config& c = cfg_;
    pos_ = 0;
    kda_state_.assign(c.n_layers, {});
    conv_state_.assign(c.n_layers, {});
    mla_cache_.assign(c.n_layers, {});
    kv_cache_.assign(c.n_layers, {});
    kt_cache_.assign(c.n_layers, {});
    mtp_kt_ = {};
    pending_ = -1;
    drafts_.clear();
    mtp_cache_.clear();
    mtp_count_ = 0;
    if (c.arch == Arch::Qwen35) {
        ckpt_kda_.assign(c.n_layers, {});
        ckpt_conv_.assign(c.n_layers, {});
        replay_.assign(c.n_layers, {});
        for (int l = 0; l < c.n_layers; l++)
            if (c.is_kda[l]) {
                kda_state_[l].assign((size_t)c.gdn_v_heads * c.gdn_dk * c.gdn_dv, 0.f);
                const int channels = 2 * c.gdn_k_heads * c.gdn_dk + c.gdn_v_heads * c.gdn_dv;
                conv_state_[l].assign((size_t)channels * (c.conv_k - 1), 0.f);
                if (has_mtp_) ckpt_kda_[l].assign(kda_state_[l].size(), 0.f);  // rollback start state
            }
        return;
    }
    for (int l = 0; l < c.n_layers; l++) {
        if (c.is_kda[l]) {
            kda_state_[l].assign((size_t)c.lin_heads * c.lin_dim * c.lin_dim, 0.f);
            conv_state_[l].assign((size_t)c.lin_heads * 3 * c.lin_dim * (c.conv_k - 1), 0.f);
        }
    }
}

bool Engine::is_eos(int id) const { return std::find(cfg_.eos.begin(), cfg_.eos.end(), id) != cfg_.eos.end(); }

bool Engine::is_stop(int id) const {
    return is_eos(id) || std::find(stop_ids_.begin(), stop_ids_.end(), id) != stop_ids_.end();
}

int Engine::sample_row(const float* logits, const SampleParams& sp) {
    return sample(std::vector<float>(logits, logits + cfg_.vocab), sp);
}

void Engine::rollback_keep(int p0, int keep) {
    const Config& c = cfg_;
    const int dk = c.gdn_dk, dv = c.gdn_dv, VH = c.gdn_v_heads, stride = dk + dv + 2;
    // Book 17.34: every layer's heads in one parallel section (they were one section per
    // layer); each head replays its tokens in order with the same operations as before.
    static const bool one_section = !(getenv("GLM_ROLLBACK_ONE") && getenv("GLM_ROLLBACK_ONE")[0] == '0');
    std::vector<int> gl;
    for (int l = 0; l < c.n_layers; l++) {
        if (!c.is_kda[l]) {
            kv_cache_[l].resize((size_t)(p0 + keep) * c.kv_heads * 2 * c.head_dim);
            continue;
        }
        // Recurrent state: back to the start of the pass, then replay the kept tokens with
        // exactly the operations attn_gdn used, so the result is bit-identical.
        kda_state_[l].swap(ckpt_kda_[l]);
        gl.push_back(l);
        const size_t cs = conv_state_[l].size();
        std::memcpy(conv_state_[l].data(), ckpt_conv_[l].data() + (size_t)(keep - 1) * cs, cs * 4);
    }
    auto replay = [&](int l, int h) {  // heads are independent; tokens stay in order
        float* S = kda_state_[l].data() + (size_t)h * dk * dv;
        for (int t = 0; t < keep; t++) {
            const float* rp = &replay_[l][((size_t)t * VH + h) * stride];
            gdn_step(S, rp, rp + dk, nullptr, rp[dk + dv], rp[dk + dv + 1], dk, dv, nullptr);
        }
    };
    if (one_section) parallel_for((int)gl.size() * VH, [&](int i) { replay(gl[i / VH], i % VH); });
    else
        for (int l : gl) parallel_for(VH, [&](int h) { replay(l, h); });
    pos_ = p0 + keep;
}

// Book 17.34: counts, over the last 256 tokens, those outside the draft chunks (not the
// special tokens in the last chunk).
void Engine::note_tokens(const int* ids, int n) {
    const int lo = draft_chunks * cfg_.lm_chunk_rows, hi = (cfg_.lm_chunks - 1) * cfg_.lm_chunk_rows;
    for (int i = 0; i < n; i++) {
        const uint8_t out = !draft_vocab_.empty()
                                ? (ids[i] >= 0 && ids[i] < (int)in_draft_vocab_.size() && !in_draft_vocab_[ids[i]])
                                : draft_chunks > 0 && ids[i] >= lo && ids[i] < hi;
        widen_count_ += out - widen_ring_[widen_pos_];
        widen_ring_[widen_pos_] = out;
        widen_pos_ = (widen_pos_ + 1) & 255;
    }
    note_context(ids, n);
}

// Book 17.41: appends the lm_head rows of tokens outside the list, chunk by chunk, into the
// capacity reserved by set_draft_vocab.
void Engine::note_context(const int* ids, int n) {
    if (draft_vocab_.empty()) return;
    static const int env = getenv("GLM_DRAFT_EXTRA") ? atoi(getenv("GLM_DRAFT_EXTRA")) : -1;
    const int room = draft_base_ + (env >= 0 ? std::min(env, draft_extra_max) : draft_extra_max) - (int)draft_vocab_.size();
    if (room <= 0) return;
    std::vector<int> add;
    for (int i = 0; i < n && (int)add.size() < room; i++)
        if (ids[i] >= 0 && ids[i] < (int)in_draft_vocab_.size() && !in_draft_vocab_[ids[i]]) {
            in_draft_vocab_[ids[i]] = 1;
            add.push_back(ids[i]);
        }
    if (add.empty()) return;
    std::sort(add.begin(), add.end());
    const int R = cfg_.lm_chunk_rows;
    const size_t rb = row_bytes(draft_vocab_mat_.dt, draft_vocab_mat_.cols);
    LoadedPtr g;
    int gc = -1;
    for (int id : add) {
        if (id / R != gc) {
            gc = id / R;
            const std::string name = "lm_head.c" + std::to_string(gc);
            g = file_->pinned_ptr(name);
            if (!g) g = file_->load(name);
        }
        const size_t k = draft_vocab_.size();
        draft_vocab_.push_back(id);
        draft_vocab_w_.resize((k + 1) * rb);  // within the reserved capacity
        std::memcpy(&draft_vocab_w_[k * rb], g->mat("w").row(id - gc * R), rb);
    }
    draft_vocab_mat_.rows = (int)draft_vocab_.size();
    draft_vocab_mat_.data = draft_vocab_w_.data();  // moves only if draft_extra_max grew after the list
}

void Engine::set_draft_vocab(const std::vector<int>& ids) {
    const Config& c = cfg_;
    draft_vocab_.clear();
    draft_vocab_w_.clear();
    in_draft_vocab_.assign(c.vocab, 0);
    draft_vocab_mat_ = Mat{};
    if (ids.empty()) { in_draft_vocab_.clear(); return; }
    const int R = c.lm_chunk_rows;
    for (int id : ids)
        if (id >= 0 && id < c.vocab && !in_draft_vocab_[id]) { in_draft_vocab_[id] = 1; draft_vocab_.push_back(id); }
    for (int id = (c.lm_chunks - 1) * R; id < c.vocab; id++)  // special tokens: end of turn, think tags
        if (!in_draft_vocab_[id]) { in_draft_vocab_[id] = 1; draft_vocab_.push_back(id); }
    std::vector<LoadedPtr> chunk(c.lm_chunks);
    Mat w0;
    size_t rb = 0;
    for (size_t k = 0; k < draft_vocab_.size(); k++) {
        const int id = draft_vocab_[k], ci = id / R;
        if (!chunk[ci]) chunk[ci] = file_->load("lm_head.c" + std::to_string(ci));
        const Mat w = chunk[ci]->mat("w");
        if (k == 0) {
            w0 = w;
            rb = row_bytes(w.dt, w.cols);
            draft_vocab_w_.reserve((draft_vocab_.size() + std::max(0, draft_extra_max)) * rb);  // book 17.41
            draft_vocab_w_.resize(draft_vocab_.size() * rb);
        }
        if (w.dt != w0.dt || w.cols != w0.cols) throw std::runtime_error("draft vocab: lm_head chunks differ in type");
        std::memcpy(&draft_vocab_w_[k * rb], w.row(id - ci * R), rb);
    }
    draft_base_ = (int)draft_vocab_.size();
    draft_vocab_mat_ = Mat{w0.dt, (int)draft_vocab_.size(), w0.cols, draft_vocab_w_.data()};
}

std::vector<int> Engine::make_drafts(const float* H, const std::vector<int>& next, int rope0) {
    std::vector<int> d;
    if (draft_len <= 0) return d;
    note_tokens(next.data(), (int)next.size());
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> h(cfg_.hidden);
    float p = 1;
    int x = mtp_draft(H, next, rope0, h.data(), &p);
    double sure = p;  // drafter's confidence that every guess so far is right
    draft_sure_.assign(1, (float)p);
    const int keep = mtp_count_;  // rows for real (main-model) hidden states
    d.push_back(x);
    // Chain: feed the MTP its own hidden state and guess, one position further each time,
    // while the chain is still likely to be accepted.
    for (int i = 1; i < draft_len && !is_stop(x) && sure >= draft_cut; i++) {
        x = mtp_draft(h.data(), {x}, rope0 + (int)next.size() - 1 + i, h.data(), &p);
        sure *= p;
        draft_sure_.push_back((float)sure);
        d.push_back(x);
    }
    if (mtp_count_ > keep) {  // chained rows were guesses; the verify pass replaces them
        mtp_cache_.resize((size_t)keep * cfg_.kv_heads * 2 * cfg_.head_dim);
        mtp_count_ = keep;
    }
    if (draft_hook)
        for (size_t i = 0; i < d.size(); i++) d[i] = draft_hook(spec_stats.tokens + (int)i);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    timing.draft += dt;
    draft_total_ms += dt * 1e3;
    draft_total_n += (long)d.size();
    if (!d.empty()) draft_ms_ = draft_ms_ > 0 ? 0.9 * draft_ms_ + 0.1 * dt * 1e3 / d.size() : dt * 1e3 / d.size();
    return d;
}

std::vector<int> Engine::decode_step(const SampleParams& sp) {
    const int V = cfg_.vocab;
    const bool spec = speculative && has_mtp_ && draft_len > 0;
    const std::vector<float>& HS = mtp_prenorm ? hidden_raw_ : hidden_;

    if (pending_ < 0) {  // first step after a prompt: sample from the prompt's logits
        int x = sample(logits_, sp);
        spec_stats.tokens++;
        pending_ = x;
        drafts_.clear();
        if (spec && !is_stop(x)) {
            // Fill the MTP cache over the prompt chunk: pairs (h_p, x_{p+1}).
            std::vector<int> next(last_tokens_.begin() + 1, last_tokens_.end());
            next.push_back(x);
            drafts_ = make_drafts(HS.data(), next, pos_ - (int)last_tokens_.size());
        }
        return {x};
    }
    if (!spec || drafts_.empty()) {  // plain decoding
        forward_impl({pending_}, 1);
        int x = sample(logits_, sp);
        spec_stats.tokens++;
        spec_stats.passes++;
        pending_ = x;
        drafts_.clear();
        if (spec && !is_stop(x)) drafts_ = make_drafts(HS.data(), {x}, pos_ - 1);
        return {x};
    }
    // Verify [pending, d1..dk] in one pass. Row t of the logits is the true
    // distribution after token t, so we sample row 0, and while the sample equals
    // the next guess keep going; the first mismatch (or row k) ends the step.
    // Book 17.34: verify only the prefix of the guesses with the most expected tokens per
    // cost (EVICT, arXiv 2605.00342): expected = 1 + the drafter's confidence in each kept
    // prefix, cost = this device's measured time for a pass of that many tokens + the
    // guessing already spent. Every 16th step verifies all, to keep the costs fresh.
    // Fewer tokens verified only changes speed, never the output.
    static const int evict_env = getenv("GLM_DRAFT_EVICT") ? atoi(getenv("GLM_DRAFT_EVICT")) : -1;
    static const int zero_env = getenv("GLM_DRAFT_ZERO") ? atoi(getenv("GLM_DRAFT_ZERO")) : -1;
    const bool zero = zero_env >= 0 ? zero_env > 0 : draft_evict_zero;
    if ((evict_env >= 0 ? evict_env > 0 : draft_evict) && drafts_.size() >= (zero ? 1u : 2u) &&
        (int)drafts_.size() + 1 < kStepSlots && draft_sure_.size() == drafts_.size() && ++evict_tick_ % 16 != 0) {
        const int k0 = (int)drafts_.size();
        bool known = true;
        for (int T = 2; T <= k0 + 1; T++) known = known && step_n_[T] >= 3;
        if (zero && (step_n_[1] < 3 || evict_tick_ % 32 == 8)) {  // (re)time a one-token pass
            drafts_.clear();
            draft_sure_.clear();
            evict_cut_ += k0;
        } else if (known) {
            // zero guesses: one token for a one-token pass (the guessing is already spent)
            double best = zero ? 1.0 / (step_ms_[1] + draft_ms_ * k0) : -1, e = 1;
            int bk = zero ? 0 : k0;
            for (int kv = 1; kv <= k0; kv++) {
                e += draft_sure_[kv - 1];
                const double v = e / (step_ms_[kv + 1] + draft_ms_ * k0);
                if (v > best) { best = v; bk = kv; }
            }
            drafts_.resize(bk);
            draft_sure_.resize(bk);
            evict_cut_ += k0 - bk;
        }
    }
    if (verify_sweep > 0) {  // book 17.38: measurement only, the output is unchanged
        const int T = 1 + (int)(sweep_i_++ % std::min(verify_sweep, kPassSlots - 1));
        if ((int)drafts_.size() > T - 1) {
            drafts_.resize(T - 1);
            if (draft_sure_.size() > drafts_.size()) draft_sure_.resize(drafts_.size());
        }
    }
    const int p0 = pos_, k = (int)drafts_.size();
    std::vector<int> toks{pending_};
    toks.insert(toks.end(), drafts_.begin(), drafts_.end());
    ckpt_n_ = k;
    const auto tvp0 = std::chrono::steady_clock::now();
    forward_impl(toks, k + 1);
    const double tvp = std::chrono::duration<double>(std::chrono::steady_clock::now() - tvp0).count();
    if (k + 1 < kStepSlots) {  // book 17.34: this device's cost of a pass of k+1 tokens, recent passes weigh most
        step_ms_[k + 1] = step_n_[k + 1] ? 0.9 * step_ms_[k + 1] + 0.1 * tvp * 1e3 : tvp * 1e3;
        step_n_[k + 1]++;
    }
    if (k + 1 < kPassSlots) {
        pass_ms[k + 1] += tvp * 1e3;
        pass_n[k + 1]++;
    }
    ckpt_n_ = 0;
    spec_stats.passes++;
    spec_stats.drafted += k;
    std::vector<float> H(HS.begin(), HS.end());
    std::vector<int> out;
    int a = 0;  // accepted guesses
    for (;;) {
        const int y = sample_row(&logits_all_[(size_t)a * V], sp);
        out.push_back(y);
        if (a < k && y == drafts_[a] && !is_stop(y)) { a++; continue; }
        break;
    }
    spec_stats.accepted += a;
    spec_stats.tokens += (int)out.size();
    if (k + 1 < kPassSlots) pass_tok[k + 1] += (long)out.size();
    if (a < k) {  // keep pending + accepted guesses
        const auto t0 = std::chrono::steady_clock::now();
        rollback_keep(p0, a + 1);
        timing.rollback += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    pending_ = out.back();
    drafts_.clear();
    if (!is_stop(pending_)) drafts_ = make_drafts(H.data(), out, p0);  // pairs (h_t, y_t), t = 0..a
    return out;
}

size_t Engine::pin(size_t budget, const std::function<void(size_t, size_t)>& progress, size_t map_budget) {
    // Most valuable first: lm_head (read twice per step with MTP), the MTP head,
    // then attention heads, then MLP slices / experts. All are read every token.
    struct Item { int pri; double freq; std::string name; };
    std::vector<Item> order;
    for (auto& kv : file_->groups()) {
        const std::string& n = kv.first;
        if (n == "tokenizer" || n == "embed") continue;
        int pri = 5;
        if (n.rfind("lm_head", 0) == 0 || n == "final") pri = 0;
        else if (n.rfind("mtp.", 0) == 0) pri = 1;
        else if (n.find(".common") != std::string::npos) pri = 2;
        // Attention heads and MoE shared experts are read for every token; routed
        // experts ("L3.e17") only when the router picks them (8 of 256 per layer).
        else if (n.find(".h") != std::string::npos || n.find(".shared") != std::string::npos) pri = 3;
        order.push_back({pri, 0, n});
    }
    // MoE: routed experts are not pinned for good; they start as the initial contents
    // of the expert cache (see expert_used), which then follows actual use. Most used
    // first, by the counts of earlier sessions when they were loaded (load_expert_stats).
    const bool moe_cache = cfg_.qwen_moe && expert_cache;
    if (moe_cache)
        for (auto& o : order)
            if (is_routed_expert(o.name)) {
                o.pri = 6;
                auto f = ec_freq_.find(o.name);
                o.freq = f == ec_freq_.end() ? 0 : f->second;
            }
    std::sort(order.begin(), order.end(), [](const Item& a, const Item& b) {
        return a.pri != b.pri ? a.pri < b.pri : a.freq != b.freq ? a.freq > b.freq : a.name < b.name;
    });
    // With a mapped budget (and pin_mmap), the pins are file mappings up to map_budget.
    // They are outside the app's memory footprint, so `budget` (the footprint) is left to
    // the KV cache and the adaptive expert cache. Otherwise everything shares `budget`.
    const bool mapped = map_budget > 0 && file_->pin_mmap();
    const size_t cap = mapped ? map_budget : budget;
    const size_t kv_now = mapped ? 0 : kv_bytes(pos_);
    // Called again later with a bigger budget (pin_more), groups already pinned stay.
    size_t total = mapped ? file_->mapped_bytes() : file_->pinned_bytes(), todo = 0;
    std::vector<std::string> plan;
    for (auto& o : order) {
        if (file_->pinned(o.name)) { plan.push_back(o.name); continue; }
        const size_t sz = file_->group(o.name).size;
        if (total + kv_now + sz > cap) continue;
        plan.push_back(o.name);
        total += sz;
        todo += sz;
    }
    size_t done = 0;
    pin_plan_.clear();
    for (auto& n : plan) {
        const bool was = file_->pinned(n);
        if (!was) {
            file_->pin(n);
            done += file_->group(n).size;
            if (progress) progress(done, todo);
        }
        if (moe_cache && is_routed_expert(n)) {
            if (was) continue;  // already in the cache (or a mapped expert)
            if (mapped && file_->mapped(n)) {
                ec_mapped_.insert(n);
                ec_map_bytes_ += file_->group(n).size;
            } else {
                ec_cached_.insert({ec_freq_[n], n});
                ec_bytes_ += file_->group(n).size;
            }
        } else {
            pin_plan_.push_back(n);
        }
    }
    pin_budget_ = budget;
    map_budget_ = mapped ? map_budget : 0;
    return file_->pinned_bytes();
}

size_t Engine::budget_bytes() const {
    // With a mapped budget, the pins it holds are outside the footprint `pin_budget_` is about.
    return file_->pinned_bytes() - (map_budget_ ? file_->mapped_bytes() : 0);
}

size_t Engine::unused_budget() const {
    const size_t used = budget_bytes() + kv_bytes(pos_);
    return pin_budget_ > used ? pin_budget_ - used : 0;
}

void Engine::shrink_expert_cache(size_t keep) {
    while (ec_bytes_ > keep && !ec_cached_.empty()) expert_evict_one();
}

size_t Engine::pin_more(size_t budget, size_t map_budget) {
    if (budget <= pin_budget_ && map_budget <= map_budget_) return file_->pinned_bytes();
    return pin(std::max(budget, pin_budget_), {}, std::max(map_budget, map_budget_));
}

void Engine::save_expert_stats(const std::string& path) const {
    if (ec_freq_.empty()) return;
    const std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "w");
    if (!f) return;
    for (auto& kv : ec_freq_) fprintf(f, "%s %.6g\n", kv.first.c_str(), kv.second / ec_inc_);
    fclose(f);
    rename(tmp.c_str(), path.c_str());
}

bool Engine::load_expert_stats(const std::string& path) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) return false;
    char name[128];
    double v, top = 0;
    std::vector<std::pair<std::string, double>> rows;
    while (fscanf(f, "%127s %lf", name, &v) == 2)
        if (file_->has_group(name) && is_routed_expert(name)) {
            rows.push_back({name, v});
            top = std::max(top, v);
        }
    fclose(f);
    // A prior, not history: scaled so the most used expert counts as half of one use now.
    // It decides which experts fill the cache at load; any expert actually used in this
    // session outranks all of them. Loaded at full weight, the old counts kept the cache
    // stuck on earlier topics (Mac, 4.3 GB: hit rate 61% -> 47% on a new prompt).
    for (auto& r : rows) ec_freq_[r.first] = top > 0 ? 0.5 * r.second / top * ec_inc_ : 0;
    return true;
}

size_t Engine::kv_bytes(int tokens) const {
    const Config& c = cfg_;
    if (c.arch != Arch::Qwen35) return 0;
    int full = 0;
    for (bool b : c.is_kda) full += !b;
    full += has_mtp_ ? 1 : 0;
    // with the transposed key copy (book 17.27), 3 rows per position instead of 2
    return (size_t)tokens * full * c.kv_heads * (kt_cache_on() ? 3 : 2) * c.head_dim * sizeof(uint16_t);
}

void Engine::make_room(int tokens) {
    if (pin_budget_ == 0) return;
    const size_t need = kv_bytes(tokens);
    // Release the least valuable pins first: cached experts (least used first), then
    // the fixed pins from the end of the plan (it is ordered most valuable first).
    while (!ec_cached_.empty() && budget_bytes() + need > pin_budget_) expert_evict_one();
    while (!pin_plan_.empty() && budget_bytes() + need > pin_budget_) {
        if (file_->mapped(pin_plan_.back())) break;  // the rest are mappings too
        file_->unpin(pin_plan_.back());
        pin_plan_.pop_back();
    }
}

// ------------------------------------------------------------------ mHC
void Engine::hc_pre(const Loaded& g, const char* which, const float* Hs, int T, float* x, float* post, float* comb) {
    const int n = cfg_.hc, D = cfg_.hidden, M = (2 + n) * n;
    std::string w = which;
    Mat fn = g.mat(w + "_fn");
    const float* base = g.f32(w + "_base");
    const float* scale = g.f32(w + "_scale");
    std::vector<float> flat((size_t)T * n * D), mix((size_t)T * M);
    std::memcpy(flat.data(), Hs, flat.size() * 4);
    for (int t = 0; t < T; t++) rmsnorm(flat.data() + (size_t)t * n * D, nullptr, n * D, cfg_.eps);
    matmul(fn, flat.data(), T, mix.data());
    for (int t = 0; t < T; t++) {
        const float* m = mix.data() + (size_t)t * M;
        float pre[16];
        float* po = post + t * n;
        float* cb = comb + (size_t)t * n * n;
        for (int i = 0; i < n; i++) {
            pre[i] = sigmoidf_(m[i] * scale[0] + base[i]) + cfg_.hc_eps;
            po[i] = 2.f * sigmoidf_(m[n + i] * scale[1] + base[n + i]);
        }
        for (int r = 0; r < n; r++) {  // row softmax
            float mx = -INFINITY;
            for (int k = 0; k < n; k++) {
                cb[r * n + k] = m[2 * n + r * n + k] * scale[2] + base[2 * n + r * n + k];
                mx = std::max(mx, cb[r * n + k]);
            }
            float s = 0;
            for (int k = 0; k < n; k++) s += (cb[r * n + k] = std::exp(cb[r * n + k] - mx));
            for (int k = 0; k < n; k++) cb[r * n + k] = cb[r * n + k] / s + cfg_.hc_eps;
        }
        auto colnorm = [&] {
            for (int k = 0; k < n; k++) {
                float s = 0;
                for (int r = 0; r < n; r++) s += cb[r * n + k];
                for (int r = 0; r < n; r++) cb[r * n + k] /= s + cfg_.hc_eps;
            }
        };
        auto rownorm = [&] {
            for (int r = 0; r < n; r++) {
                float s = 0;
                for (int k = 0; k < n; k++) s += cb[r * n + k];
                for (int k = 0; k < n; k++) cb[r * n + k] /= s + cfg_.hc_eps;
            }
        };
        colnorm();
        for (int it = 0; it < cfg_.hc_iters - 1; it++) { rownorm(); colnorm(); }
        float* xt = x + (size_t)t * D;
        std::fill(xt, xt + D, 0.f);
        for (int i = 0; i < n; i++) axpy(pre[i], Hs + ((size_t)t * n + i) * D, xt, D);
    }
}

void Engine::hc_post(float* Hs, int T, const float* post, const float* comb, const float* y) {
    const int n = cfg_.hc, D = cfg_.hidden;
    std::vector<float> res((size_t)n * D);
    for (int t = 0; t < T; t++) {
        float* H = Hs + (size_t)t * n * D;
        std::memcpy(res.data(), H, res.size() * 4);
        const float* cb = comb + (size_t)t * n * n;
        for (int i = 0; i < n; i++) {
            float* o = H + (size_t)i * D;
            const float p = post[t * n + i];
            const float* yt = y + (size_t)t * D;
            for (int d = 0; d < D; d++) o[d] = p * yt[d];
            for (int j = 0; j < n; j++) axpy(cb[j * n + i], res.data() + (size_t)j * D, o, D);
        }
    }
}

// ------------------------------------------------------------------ KDA (linear attention)
void Engine::attn_kda(int l, const Loaded& common, const float* X, int T, float* out) {
    const Config& c = cfg_;
    const int D = c.hidden, dk = c.lin_dim, H = c.lin_heads, K = c.conv_k;
    std::vector<float> fa((size_t)T * dk), ga((size_t)T * dk), beta((size_t)T * H);
    matmul(common.mat("f_a"), X, T, fa.data());
    matmul(common.mat("g_a"), X, T, ga.data());
    matmul(common.mat("b"), X, T, beta.data());
    for (auto& b : beta) b = sigmoidf_(b);
    const float* o_norm = common.f32("o_norm");

    std::vector<std::string> names;
    for (int h = 0; h < H; h++) names.push_back(LH(l, h));
    Stream st(*file_, names, opt_.prefetch_depth);

    std::vector<float> q((size_t)T * dk), k((size_t)T * dk), v((size_t)T * dk), g((size_t)T * dk), gate((size_t)T * dk),
        o((size_t)T * dk), xin((size_t)(T + K - 1) * dk), kv(dk);
    const float qscale = 1.f / std::sqrt((float)dk);
    for (int h = 0; h < H; h++) {
        LoadedPtr hg = st.next();
        matmul(hg->mat("q"), X, T, q.data());
        matmul(hg->mat("k"), X, T, k.data());
        matmul(hg->mat("v"), X, T, v.data());
        // Depthwise causal conv (kernel K) + SiLU, with K-1 cached inputs per channel.
        float* cs = conv_state_[l].data() + (size_t)h * 3 * dk * (K - 1);
        const char* cn[3] = {"conv_q", "conv_k", "conv_v"};
        float* bufs[3] = {q.data(), k.data(), v.data()};
        for (int s = 0; s < 3; s++) {
            const float* w = hg->f32(cn[s]);  // [dk x K]
            float* state = cs + (size_t)s * dk * (K - 1);
            float* y = bufs[s];
            for (int ch = 0; ch < dk; ch++) {
                float* hist = xin.data();  // K-1 past inputs then T new ones
                for (int j = 0; j < K - 1; j++) hist[j] = state[ch * (K - 1) + j];
                for (int t = 0; t < T; t++) hist[K - 1 + t] = y[(size_t)t * dk + ch];
                for (int t = 0; t < T; t++) {
                    float a = 0;
                    for (int j = 0; j < K; j++) a += w[ch * K + j] * hist[t + j];
                    y[(size_t)t * dk + ch] = siluf_(a);
                }
                for (int j = 0; j < K - 1; j++) state[ch * (K - 1) + j] = hist[T + j];
            }
        }
        // Forget gate g (per key channel) and output gate.
        matmul(hg->mat("f_b"), fa.data(), T, g.data());
        matmul(hg->mat("g_b"), ga.data(), T, gate.data());
        const float* dt_bias = hg->f32("dt_bias");
        const float A = std::exp(hg->f32("A_log")[0]);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < dk; i++) {
                float x = g[(size_t)t * dk + i] + dt_bias[i];
                float gi;
                if (!std::isnan(c.gate_lower_bound)) gi = c.gate_lower_bound * sigmoidf_(A * x);
                else gi = -A * (x > 20.f ? x : std::log1p(std::exp(x)));
                g[(size_t)t * dk + i] = std::exp(gi);  // decay multiplier
            }
        // Delta-rule recurrence: S <- diag(g) S ; S += k (beta (v - S^T k))^T ; o = S^T q
        float* S = kda_state_[l].data() + (size_t)h * dk * dk;  // [dk (key) x dk (value)]
        for (int t = 0; t < T; t++) {
            float* qt = q.data() + (size_t)t * dk;
            float* kt = k.data() + (size_t)t * dk;
            const float* vt = v.data() + (size_t)t * dk;
            const float* gt = g.data() + (size_t)t * dk;
            float qn = 1.f / std::sqrt(dot_f32(qt, qt, dk) + 1e-6f), kn = 1.f / std::sqrt(dot_f32(kt, kt, dk) + 1e-6f);
            for (int i = 0; i < dk; i++) { qt[i] *= qn * qscale; kt[i] *= kn; }
            std::fill(kv.begin(), kv.end(), 0.f);
            for (int i = 0; i < dk; i++) {
                float* row = S + (size_t)i * dk;
                const float gi = gt[i];
                for (int j = 0; j < dk; j++) row[j] *= gi;
                axpy(kt[i], row, kv.data(), dk);
            }
            const float bt = beta[(size_t)t * H + h];
            for (int j = 0; j < dk; j++) kv[j] = (vt[j] - kv[j]) * bt;  // delta
            float* ot = o.data() + (size_t)t * dk;
            std::fill(ot, ot + dk, 0.f);
            for (int i = 0; i < dk; i++) {
                float* row = S + (size_t)i * dk;
                axpy(kt[i], kv.data(), row, dk);
                axpy(qt[i], row, ot, dk);
            }
            rmsnorm(ot, o_norm, dk, c.eps);
            for (int j = 0; j < dk; j++) ot[j] *= sigmoidf_(gate[(size_t)t * dk + j]);
        }
        matmul(hg->mat("o"), o.data(), T, out, /*accumulate=*/true);
    }
    (void)D;
}

// ------------------------------------------------------------------ MLA (NoPE, absorbed)
void Engine::attn_mla(int l, const Loaded& common, const float* X, int T, float* out) {
    const Config& c = cfg_;
    const int R = c.kv_lora;
    std::vector<float> qa((size_t)T * c.q_lora), lat((size_t)T * R);
    matmul(common.mat("q_a"), X, T, qa.data());
    for (int t = 0; t < T; t++) rmsnorm(qa.data() + (size_t)t * c.q_lora, common.f32("q_a_ln"), c.q_lora, c.eps);
    matmul(common.mat("kv_a"), X, T, lat.data());
    for (int t = 0; t < T; t++) rmsnorm(lat.data() + (size_t)t * R, common.f32("kv_a_ln"), R, c.eps);
    auto& cache = mla_cache_[l];
    cache.insert(cache.end(), lat.begin(), lat.end());  // cache now covers [0, pos_+T)

    std::vector<std::string> names;
    for (int h = 0; h < c.heads; h++) names.push_back(LH(l, h));
    Stream st(*file_, names, opt_.prefetch_depth);

    const float scale = 1.f / std::sqrt((float)c.qk_dim);
    std::vector<float> qh((size_t)T * c.qk_dim), qt((size_t)T * R), ctx((size_t)T * R), vh((size_t)T * c.v_dim);
    for (int h = 0; h < c.heads; h++) {
        LoadedPtr hg = st.next();
        matmul(hg->mat("q_b"), qa.data(), T, qh.data());
        matmul(hg->mat("k_bT"), qh.data(), T, qt.data());  // absorb W_k into the query
        parallel_for(T, [&](int t) {
            const int n = pos_ + t + 1;
            std::vector<float> s(n);
            const float* q = qt.data() + (size_t)t * R;
            float mx = -INFINITY;
            for (int j = 0; j < n; j++) mx = std::max(mx, s[j] = dot_f32(q, cache.data() + (size_t)j * R, R) * scale);
            float sum = 0;
            for (int j = 0; j < n; j++) sum += (s[j] = std::exp(s[j] - mx));
            float* cx = ctx.data() + (size_t)t * R;
            std::fill(cx, cx + R, 0.f);
            for (int j = 0; j < n; j++) axpy(s[j] / sum, cache.data() + (size_t)j * R, cx, R);
        });
        matmul(hg->mat("v_b"), ctx.data(), T, vh.data());
        matmul(hg->mat("o"), vh.data(), T, out, true);
    }
}

// ------------------------------------------------------------------ FFN
void Engine::mlp(const Loaded& g, const float* X, int n, float* out) {
    Mat gate = g.mat("gate"), up = g.mat("up"), down = g.mat("down");
    const int I = gate.rows;
    std::vector<float> a((size_t)n * I), b((size_t)n * I);
    {
        const Mat W[2] = {gate, up};
        float* const Y[2] = {a.data(), b.data()};
        matmul_n(W, Y, 2, X, n);
    }
    const float lim = cfg_.swiglu_limit;
    for (size_t i = 0; i < a.size(); i++) {
        float gv = a[i], uv = b[i];
        if (lim > 0) { gv = std::min(gv, lim); uv = std::clamp(uv, -lim, lim); }
        a[i] = siluf_(gv) * uv;
    }
    matmul(down, a.data(), n, out);
}

void Engine::ffn(int l, const Loaded& common, const float* X, int T, float* out) {
    const Config& c = cfg_;
    const int D = c.hidden;
    if (!c.is_moe[l]) {
        LoadedPtr g = file_->load(L(l, "mlp"));
        mlp(*g, X, T, out);
        return;
    }
    // Router: sigmoid scores, bias-corrected top-k, renormalised.
    const int E = c.n_experts;
    std::vector<float> logits((size_t)T * E);
    matmul(common.mat("router"), X, T, logits.data());
    const float* bias = common.f32("router_bias");
    std::vector<std::vector<std::pair<int, float>>> per_expert(E);  // expert -> (token, weight)
    std::vector<int> idx(E);
    for (int t = 0; t < T; t++) {
        float* s = logits.data() + (size_t)t * E;
        for (int e = 0; e < E; e++) s[e] = sigmoidf_(s[e]);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + c.top_k, idx.end(),
                          [&](int a, int b) { return s[a] + bias[a] > s[b] + bias[b]; });
        float sum = 0;
        for (int k = 0; k < c.top_k; k++) sum += s[idx[k]];
        for (int k = 0; k < c.top_k; k++) {
            float w = s[idx[k]];
            if (c.norm_topk) w /= sum + 1e-20f;
            per_expert[idx[k]].push_back({t, w * c.routed_scale});
        }
    }
    std::vector<std::string> names{L(l, "shared")};
    std::vector<int> order;
    for (int e = 0; e < E; e++)
        if (!per_expert[e].empty()) { names.push_back(LE(l, e)); order.push_back(e); }
    Stream st(*file_, names, opt_.prefetch_depth);

    mlp(*st.next(), X, T, out);  // shared expert
    std::vector<float> xs, ys;
    for (int e : order) {
        LoadedPtr g = st.next();
        auto& toks = per_expert[e];
        const int n = (int)toks.size();
        xs.resize((size_t)n * D);
        ys.resize((size_t)n * D);
        for (int i = 0; i < n; i++) std::memcpy(&xs[(size_t)i * D], X + (size_t)toks[i].first * D, D * 4);
        mlp(*g, xs.data(), n, ys.data());
        for (int i = 0; i < n; i++) axpy(toks[i].second, &ys[(size_t)i * D], out + (size_t)toks[i].first * D, D);
    }
}

// ------------------------------------------------------------------ forward
const std::vector<float>& Engine::forward(const std::vector<int>& tokens) {
    pending_ = -1;  // new input supersedes any unfed sampled token
    note_context(tokens.data(), (int)tokens.size());  // book 17.41
    drafts_.clear();
    // Long prompts go in pieces: activation buffers scale with the tokens per pass
    // (the MLP intermediate alone is T x 17408 floats). The MTP head is only fed
    // the last piece, which costs draft quality, never correctness.
    static const int env_chunk = getenv("GLM_PREFILL_CHUNK") ? atoi(getenv("GLM_PREFILL_CHUNK")) : 0;  // tests
    const int chunk_opt = env_chunk > 0 ? env_chunk : opt_.prefill_chunk;
    const size_t chunk = chunk_opt > 0 ? (size_t)chunk_opt : tokens.size();
    static const int env_group = getenv("GLM_PREFILL_GROUP") ? atoi(getenv("GLM_PREFILL_GROUP")) : -1;
    const int group = env_group >= 0 ? env_group : prefill_group;
    // Book 17.34: the drafter may see the prompt's last mtp_prompt tokens across pieces (each
    // piece leaves only its own hidden states). Guesses only, so the text is the same.
    static const int mtp_prompt_env = getenv("GLM_MTP_PROMPT") ? atoi(getenv("GLM_MTP_PROMPT")) : -1;
    const int W = has_mtp_ ? (mtp_prompt_env >= 0 ? mtp_prompt_env : mtp_prompt) : 0;
    std::vector<float> acc_raw, acc_norm;
    std::vector<int> acc_tok;
    auto keep_tail = [&] {
        if (W <= 0 || hidden_raw_.size() != last_tokens_.size() * (size_t)cfg_.hidden || hidden_.size() != hidden_raw_.size()) return;
        acc_raw.insert(acc_raw.end(), hidden_raw_.begin(), hidden_raw_.end());
        acc_norm.insert(acc_norm.end(), hidden_.begin(), hidden_.end());
        acc_tok.insert(acc_tok.end(), last_tokens_.begin(), last_tokens_.end());
        if (acc_tok.size() > (size_t)W) {
            const size_t drop = acc_tok.size() - W;
            acc_tok.erase(acc_tok.begin(), acc_tok.begin() + drop);
            acc_raw.erase(acc_raw.begin(), acc_raw.begin() + drop * cfg_.hidden);
            acc_norm.erase(acc_norm.begin(), acc_norm.begin() + drop * cfg_.hidden);
        }
    };
    size_t i0 = 0;
    if (group > 1 && chunk > 8 && cfg_.arch == Arch::Qwen35 && cfg_.qwen_moe) {
        // Groups of whole chunks, layer by layer. A last chunk of <= 8 tokens goes alone
        // below: moe_qwen treats so few tokens as writing (fast mode may skip experts).
        const size_t full = tokens.size() / chunk * chunk;
        const size_t rest = tokens.size() - full;
        const size_t lm_end = rest > 8 ? tokens.size() : full;
        while (lm_end - i0 > chunk) {
            const size_t n = std::min(chunk * (size_t)group, lm_end - i0);
            forward_qwen_layers(std::vector<int>(tokens.begin() + i0, tokens.begin() + i0 + n), (int)chunk, 1);
            keep_tail();
            i0 += n;
        }
    }
    for (size_t i = i0; i < tokens.size(); i += chunk) {
        const size_t n = std::min(chunk, tokens.size() - i);
        forward_impl(std::vector<int>(tokens.begin() + i, tokens.begin() + i + n), 1);
        keep_tail();
    }
    if (W > 0 && acc_tok.size() > last_tokens_.size()) {
        hidden_raw_.swap(acc_raw);
        hidden_.swap(acc_norm);
        last_tokens_.swap(acc_tok);
    }
    return logits_;
}

const std::vector<float>& Engine::forward_all(const std::vector<int>& tokens) {
    pending_ = -1;
    drafts_.clear();
    forward_impl(tokens, (int)tokens.size());
    return logits_all_;
}

void Engine::forward_impl(const std::vector<int>& tokens, int nlogits) {
    const Config& c = cfg_;
    const int T = (int)tokens.size(), D = c.hidden, n = c.hc;
    if (T == 0) throw std::runtime_error("forward: no tokens");
    if (pos_ + T > c.max_context)
        throw std::runtime_error("context limit reached (" + std::to_string(c.max_context) + " tokens)");
    make_room(pos_ + T);
    if (c.arch == Arch::Qwen35) {
        forward_qwen(tokens, nlogits);
        return;
    }

    // Embeddings -> hc_mult identical residual streams.
    std::vector<float> erow(D);
    std::vector<float> Hs((size_t)T * n * D), x((size_t)T * D), y((size_t)T * D);
    std::vector<float> post((size_t)T * n), comb((size_t)T * n * n);
    for (int t = 0; t < T; t++) {
        embed_row(tokens[t], erow.data());
        for (int i = 0; i < n; i++) std::memcpy(&Hs[((size_t)t * n + i) * D], erow.data(), (size_t)D * 4);
    }

    std::shared_future<LoadedPtr> next_common = file_->prefetch(L(0, "common"));
    for (int l = 0; l < c.n_layers; l++) {
        LoadedPtr common = next_common.get();
        if (l + 1 < c.n_layers) next_common = file_->prefetch(L(l + 1, "common"));
        if (on_layer) on_layer(l, c.n_layers);

        hc_pre(*common, "hc_attn", Hs.data(), T, x.data(), post.data(), comb.data());
        for (int t = 0; t < T; t++) rmsnorm(&x[(size_t)t * D], common->f32("input_ln"), D, c.eps);
        std::fill(y.begin(), y.end(), 0.f);
        if (c.is_kda[l]) attn_kda(l, *common, x.data(), T, y.data());
        else attn_mla(l, *common, x.data(), T, y.data());
        hc_post(Hs.data(), T, post.data(), comb.data(), y.data());

        hc_pre(*common, "hc_ffn", Hs.data(), T, x.data(), post.data(), comb.data());
        for (int t = 0; t < T; t++) rmsnorm(&x[(size_t)t * D], common->f32("post_ln"), D, c.eps);
        std::fill(y.begin(), y.end(), 0.f);
        ffn(l, *common, x.data(), T, y.data());
        hc_post(Hs.data(), T, post.data(), comb.data(), y.data());
    }
    pos_ += T;

    // Head: mean over streams, final norm, lm_head streamed in row chunks.
    std::vector<float> h(D, 0.f);
    for (int i = 0; i < n; i++) axpy(1.f / n, &Hs[((size_t)(T - 1) * n + i) * D], h.data(), D);
    lm_head(h.data());
}

void Engine::embed_row(int id, float* out) {
    const GroupInfo& eg = file_->group("embed");
    const TensorInfo& et = eg.tensors.at("w");
    if (id < 0 || id >= et.rows) throw std::runtime_error("token id out of range");
    const size_t rb = row_bytes(et.dt, et.cols);
    std::vector<uint8_t> raw(rb);
    file_->read_at(eg.off + et.rel_off + (uint64_t)id * rb, raw.data(), rb);
    dequantize_row(et.dt, raw.data(), out, et.cols);
}

// lm_head streamed in row chunks for `n` hidden rows (optionally final-normed first).
void Engine::lm_head(const float* hin, int n, bool final_norm) {
    const Config& c = cfg_;
    const int D = c.hidden, V = c.vocab;
    std::vector<float> h(hin, hin + (size_t)n * D);
    if (final_norm) {
        LoadedPtr fin = file_->load("final");
        for (int t = 0; t < n; t++) rmsnorm(&h[(size_t)t * D], fin->f32("norm"), D, c.eps);
    }
    logits_all_.assign((size_t)n * V, 0.f);
    std::vector<std::string> names;
    for (int i = 0; i < c.lm_chunks; i++) names.push_back("lm_head.c" + std::to_string(i));
    // Book 17.32: every chunk in memory (the usual case): one parallel section for all of
    // them instead of one per chunk; the same kernel per row, so the same logits.
    static const bool batched = !(getenv("GLM_HEAD_BATCH") && getenv("GLM_HEAD_BATCH")[0] == '0');
    std::vector<LoadedPtr> gs;
    for (int i = 0; batched && i < c.lm_chunks; i++) {
        LoadedPtr g = file_->pinned_ptr(names[i]);
        if (!g) { gs.clear(); break; }
        gs.push_back(std::move(g));
    }
    if (!gs.empty()) {
        std::vector<std::vector<float>> tmps(gs.size());
        std::vector<MatJob> jobs;
        for (size_t i = 0; i < gs.size(); i++) {
            Mat w = gs[i]->mat("w");
            tmps[i].resize((size_t)n * w.rows);
            jobs.push_back({w, h.data(), n, tmps[i].data()});
        }
        matmul_jobs(jobs.data(), (int)jobs.size());
        for (size_t i = 0; i < gs.size(); i++)
            for (int t = 0; t < n; t++)
                std::memcpy(&logits_all_[(size_t)t * V + i * c.lm_chunk_rows], &tmps[i][(size_t)t * jobs[i].W.rows],
                            (size_t)jobs[i].W.rows * 4);
        logits_.assign(logits_all_.end() - V, logits_all_.end());
        return;
    }
    Stream st(*file_, names, 4);
    std::vector<float> tmp;
    for (int i = 0; i < c.lm_chunks; i++) {
        LoadedPtr g = st.next();
        Mat w = g->mat("w");
        tmp.resize((size_t)n * w.rows);
        matmul(w, h.data(), n, tmp.data());
        for (int t = 0; t < n; t++)
            std::memcpy(&logits_all_[(size_t)t * V + (size_t)i * c.lm_chunk_rows], &tmp[(size_t)t * w.rows], (size_t)w.rows * 4);
    }
    logits_.assign(logits_all_.end() - V, logits_all_.end());
}

int Engine::sample(const std::vector<float>& logits, const SampleParams& sp) {
    const int V = (int)logits.size();
    if (sp.temperature <= 0) return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    const int K = std::min(V, 256);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    std::vector<double> p(K);
    double mx = logits[idx[0]], sum = 0;
    for (int i = 0; i < K; i++) sum += (p[i] = std::exp((logits[idx[i]] - mx) / sp.temperature));
    double cum = 0;
    int cut = K;
    for (int i = 0; i < K; i++) {
        cum += p[i] / sum;
        if (cum >= sp.top_p) { cut = i + 1; break; }
    }
    std::discrete_distribution<int> d(p.begin(), p.begin() + cut);
    return idx[d(rng_)];
}

}  // namespace glm
