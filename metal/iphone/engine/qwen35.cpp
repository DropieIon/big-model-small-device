// Qwen3.5 / Qwen3.8 dense hybrid (e.g. Qwen3.8-27B):
//   3 of every 4 layers: Gated DeltaNet linear attention, streamed one key head
//                        (its q/k rows + the value heads it serves) at a time
//   every 4th layer:     gated GQA with partial RoPE, streamed one KV head
//                        (+ its query heads) at a time
//   every layer:         dense SwiGLU MLP, streamed in `mlp_slices` slices
// All RMSNorm weights are stored with Qwen's "+1" already folded in by glmconvert.
#include "glm_engine.h"
#include "gpu.h"

#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <cstdio>
#include <cstdlib>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__APPLE__) && defined(__aarch64__) && __has_include(<arm_sme.h>)
#define GLM_SME 1  // the SME attention kernels (book 8.x); used only when the CPU has SME2
#include <arm_sme.h>
#include <sys/sysctl.h>
#endif

namespace glm {

namespace {
using Clock = std::chrono::steady_clock;
struct Timer {  // adds the scope's wall time to `acc`
    double& acc;
    Clock::time_point t0 = Clock::now();
    explicit Timer(double& a) : acc(a) {}
    ~Timer() { acc += std::chrono::duration<double>(Clock::now() - t0).count(); }
};
}  // namespace

static std::string Lq(int l, const std::string& s) { return "L" + std::to_string(l) + "." + s; }

static inline float softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }

void Engine::attn_gdn(int l, const Loaded& common, const float* X, int T, float* out) {
    attn_gdn_pieces(l, common, X, {{0, T}}, out);
}

// The linear-attention layer over consecutive pieces of a prompt (offset, tokens), each as
// one attn_gdn call would do it, in order. Book 17.32: when every head is in memory and the
// GPU is on, piece p+1's projections and piece p-1's output projection run on the GPU while
// the CPU runs piece p's recurrence (the same jobs and kernels: same results).
void Engine::attn_gdn_pieces(int l, const Loaded& common, const float* X, const std::vector<std::pair<int, int>>& pieces,
                             float* out) {
    const Config& c = cfg_;
    const int D = c.hidden;
    const int dk = c.gdn_dk, dv = c.gdn_dv, KH = c.gdn_k_heads, VH = c.gdn_v_heads, r = VH / KH, K = c.conv_k;
    const float* norm_w = common.f32("norm");
    std::vector<std::string> names;
    for (int j = 0; j < KH; j++) names.push_back(Lq(l, "h" + std::to_string(j)));

    const float qscale = 1.f / std::sqrt((float)dk);
    float* cstate = conv_state_[l].data();
    const int rstride = dk + dv + 2;
    if (ckpt_n_ > 0) {  // rollback support for a speculative verify pass
        ckpt_conv_[l].resize((size_t)ckpt_n_ * conv_state_[l].size());
        replay_[l].resize((size_t)ckpt_n_ * VH * rstride);
        std::memcpy(ckpt_kda_[l].data(), kda_state_[l].data(), kda_state_[l].size() * 4);
    }
    // Per-piece buffers [KH][T x width]; heads touch disjoint state, so they can run in parallel.
    struct Buf {
        int T = 0;
        size_t nq = 0, nv = 0, nr = 0;
        gpu::fvec q, k, v, z, b, a, o;  // GPU in place (17.32)
        gpu::fvec ba;                    // every head's b and a, one job (17.33)
        PendingJobs proj, oproj;
    };
    auto make = [&](Buf& B, int T) {
        B.T = T;
        B.nq = (size_t)T * dk; B.nv = (size_t)T * r * dv; B.nr = (size_t)T * r;
        B.q.resize(KH * B.nq); B.k.resize(KH * B.nq); B.v.resize(KH * B.nv); B.z.resize(KH * B.nv);
        B.b.resize(KH * B.nr); B.a.resize(KH * B.nr); B.o.resize(KH * B.nv);
    };
    auto drop_inputs = [](Buf& B) {  // all but o, once the recurrence is done
        gpu::fvec().swap(B.q); gpu::fvec().swap(B.k); gpu::fvec().swap(B.v); gpu::fvec().swap(B.z);
        gpu::fvec().swap(B.b); gpu::fvec().swap(B.a);
    };

    // Causal depthwise conv + SiLU over `n` channels whose global index starts at ch0.
    auto conv = [&](const Buf& B, float* y, int n, const float* w, int ch0, float* hist) {
        const int T = B.T;
        for (int ch = 0; ch < n; ch++) {
            float* st8 = cstate + (size_t)(ch0 + ch) * (K - 1);
            for (int i = 0; i < K - 1; i++) hist[i] = st8[i];
            for (int t = 0; t < T; t++) hist[K - 1 + t] = y[(size_t)t * n + ch];
            for (int t = 0; t < T; t++) {
                float s = 0;
                for (int i = 0; i < K; i++) s += w[ch * K + i] * hist[t + i];
                y[(size_t)t * n + ch] = siluf_(s);
            }
            for (int i = 0; i < K - 1; i++) st8[i] = hist[T + i];
            for (int tt = 0; tt < ckpt_n_ && tt < T; tt++) {  // conv state right after token tt
                float* ck = ckpt_conv_[l].data() + (size_t)tt * conv_state_[l].size() + (size_t)(ch0 + ch) * (K - 1);
                for (int i = 0; i < K - 1; i++) ck[i] = hist[tt + 1 + i];
            }
        }
    };
    // Conv + delta-rule recurrence + gated norm for key head j (its projections already in the buffers).
    // In two steps (book 17.29): prep(j) convolves and normalizes key head j's q, k, v for all
    // tokens; value(j, vi) then runs value head vi of it over the tokens. The same operations
    // in the same order per value head as one loop doing both: same results, but 32
    // independent value heads balance the cores better than 16 key heads.
    auto prep = [&](Buf& B, int j, const Loaded& g) {
        const int T = B.T;
        float *qj = &B.q[j * B.nq], *kj = &B.k[j * B.nq], *vj = &B.v[j * B.nv];
        std::vector<float> hist(T + K);
        conv(B, qj, dk, g.f32("conv_q"), j * dk, hist.data());
        conv(B, kj, dk, g.f32("conv_k"), KH * dk + j * dk, hist.data());
        conv(B, vj, r * dv, g.f32("conv_v"), 2 * KH * dk + j * r * dv, hist.data());
        for (int t = 0; t < T; t++) {
            float* qt = &qj[(size_t)t * dk];
            float* kt = &kj[(size_t)t * dk];
            const float qn = 1.f / std::sqrt(dot_f32(qt, qt, dk) + 1e-6f);
            const float kn = 1.f / std::sqrt(dot_f32(kt, kt, dk) + 1e-6f);
            for (int i = 0; i < dk; i++) { qt[i] *= qn * qscale; kt[i] *= kn; }
        }
    };
    auto value = [&](Buf& B, int j, int vi, const Loaded& g) {
        const int T = B.T;
        const float *qj = &B.q[j * B.nq], *kj = &B.k[j * B.nq], *vj = &B.v[j * B.nv], *zj = &B.z[j * B.nv],
                    *bj = &B.b[j * B.nr], *aj = &B.a[j * B.nr];
        float* oj = &B.o[j * B.nv];
        const float* dt_bias = g.f32("dt_bias");
        const float* A_log = g.f32("A_log");
        float* S = kda_state_[l].data() + (size_t)(j * r + vi) * dk * dv;  // [dk x dv]
        for (int t = 0; t < T; t++) {
            const float* qt = &qj[(size_t)t * dk];
            const float* kt = &kj[(size_t)t * dk];
            const float beta = sigmoidf_(bj[(size_t)t * r + vi]);
            const float decay = std::exp(-std::exp(A_log[vi]) * softplus(aj[(size_t)t * r + vi] + dt_bias[vi]));
            const float* vt = &vj[((size_t)t * r + vi) * dv];
            float* ot = &oj[((size_t)t * r + vi) * dv];
            gdn_step(S, kt, vt, qt, beta, decay, dk, dv, ot);
            if (t < ckpt_n_) {  // delta-rule inputs, replayed by rollback_keep
                float* rp = &replay_[l][((size_t)t * VH + j * r + vi) * rstride];
                std::memcpy(rp, kt, (size_t)dk * 4);
                std::memcpy(rp + dk, vt, (size_t)dv * 4);
                rp[dk + dv] = beta;
                rp[dk + dv + 1] = decay;
            }
            rmsnorm(ot, norm_w, dv, c.eps);
            const float* zt = &zj[((size_t)t * r + vi) * dv];
            for (int jj = 0; jj < dv; jj++) ot[jj] *= siluf_(zt[jj]);
        }
    };
    auto head = [&](Buf& B, int j, const Loaded& g) {
        prep(B, j, g);
        for (int vi = 0; vi < r; vi++) value(B, j, vi, g);
    };
    auto bufs = [&](Buf& B, int j, float** Y) {
        Y[0] = &B.q[j * B.nq]; Y[1] = &B.k[j * B.nq]; Y[2] = &B.v[j * B.nv]; Y[3] = &B.z[j * B.nv];
        Y[4] = &B.b[j * B.nr]; Y[5] = &B.a[j * B.nr];
    };
    static const char* kProj[6] = {"q", "k", "v", "z", "b", "a"};
    const int P = (int)pieces.size();

    std::vector<LoadedPtr> gs;  // all heads, if every one is pinned
    for (auto& n : names) {
        LoadedPtr g = file_->pinned_ptr(n);
        if (!g) { gs.clear(); break; }
        gs.push_back(std::move(g));
    }
    if (!gs.empty()) {
        // Every head is in memory: all projections in one job, all heads' recurrences in
        // parallel, then the output projections summed in head order (as below).
        std::vector<Mat> W, Wo;
        for (int j = 0; j < KH; j++) {
            for (int m = 0; m < 6; m++) W.push_back(gs[j]->mat(kProj[m]));
            Wo.push_back(gs[j]->mat("o"));
        }
        // Book 17.33: every head's b and a (r rows each, stored together) as one matrix, for the
        // GPU route: one job reads the piece's input once instead of 2 * KH times. Each row's
        // product is the same; the outputs are copied back to the heads' b / a buffers.
        static const bool ba_env = !(getenv("GLM_GDN_BA") && getenv("GLM_GDN_BA")[0] == '0');
        Mat Wba{};
        if (ba_env && gpu::enabled) {
            bool ok = true;
            for (int j = 0; j < KH && ok; j++) {
                const Mat bm = gs[j]->mat("b"), am = gs[j]->mat("a");
                ok = bm.dt == am.dt && bm.rows == r && am.rows == r && bm.cols == am.cols && bm.cols == W[0].cols &&
                     am.data == bm.data + (size_t)r * row_bytes(bm.dt, bm.cols) && bm.dt == gs[0]->mat("b").dt;
            }
            if (ok) {
                const Mat b0 = gs[0]->mat("b");
                const size_t rb = row_bytes(b0.dt, b0.cols), per = (size_t)2 * r * rb;
                if ((int)gdn_ba_.size() < c.n_layers) gdn_ba_.resize(c.n_layers);
                std::vector<uint8_t>& cache = gdn_ba_[l];
                if (cache.size() != per * KH) {
                    cache.resize(per * KH);
                    for (int j = 0; j < KH; j++) std::memcpy(&cache[per * j], gs[j]->mat("b").data, per);
                }
                Wba = Mat{b0.dt, 2 * r * KH, b0.cols, cache.data()};
            }
        }
        auto ba_split = [&](Buf& B, const gpu::fvec& Yba) {  // [T][KH][b r | a r] -> heads' b, a
            const int w = 2 * r * KH;
            for (int t = 0; t < B.T; t++)
                for (int j = 0; j < KH; j++)
                    for (int i = 0; i < r; i++) {
                        B.b[j * B.nr + (size_t)t * r + i] = Yba[(size_t)t * w + j * 2 * r + i];
                        B.a[j * B.nr + (size_t)t * r + i] = Yba[(size_t)t * w + j * 2 * r + r + i];
                    }
        };
        auto use_ba = [&](int T) { return Wba.data && T >= gpu::min_tokens; };
        auto state = [&](Buf& B) {
            Timer tm(timing.gdn_state);
            // By key head (16 tasks, one section) for writing's few tokens: 5.9 -> 4.5 ms of state
            // a step on the Mac (book 17.33); by value head (32 tasks after a prep section) for a
            // prompt's pieces (17.29). The same operations either way. GLM_GDN_BY_KEY=1 / 0 forces.
            static const int env_by_key = getenv("GLM_GDN_BY_KEY") ? atoi(getenv("GLM_GDN_BY_KEY")) : -1;
            const bool by_key = env_by_key >= 0 ? env_by_key == 1 : B.T < 64;
            if (by_key) parallel_for(KH, [&](int j) { head(B, j, *gs[j]); });
            else {
                parallel_for(KH, [&](int j) { prep(B, j, *gs[j]); });
                parallel_for(KH * r, [&](int jv) { value(B, jv / r, jv % r, *gs[jv / r]); });
            }
        };
        static const bool pipeline = !(getenv("GLM_GDN_PIPELINE") && getenv("GLM_GDN_PIPELINE")[0] == '0');
        if (!pipeline || !gpu::enabled || P < 2 || ckpt_n_ > 0) {
            for (int p = 0; p < P; p++) {
                Buf B;
                make(B, pieces[p].second);
                const float* Xp = X + (size_t)pieces[p].first * D;
                std::vector<float*> Y(6 * KH);
                std::vector<const float*> Xo;
                for (int j = 0; j < KH; j++) {
                    bufs(B, j, &Y[6 * j]);
                    Xo.push_back(&B.o[j * B.nv]);
                }
                {
                    Timer tp(timing.gdn_proj);
                    if (use_ba(B.T)) {
                        std::vector<Mat> W4;
                        std::vector<float*> Y4;
                        for (int k = 0; k < 6 * KH; k++)
                            if (k % 6 < 4) { W4.push_back(W[k]); Y4.push_back(Y[k]); }
                        gpu::fvec Yba((size_t)B.T * Wba.rows);
                        W4.push_back(Wba);
                        Y4.push_back(Yba.data());
                        matmul_n(W4.data(), Y4.data(), (int)W4.size(), Xp, B.T);
                        ba_split(B, Yba);
                    } else
                        matmul_n(W.data(), Y.data(), 6 * KH, Xp, B.T);
                }
                state(B);
                Timer tp(timing.gdn_proj);
                matmul_acc_seq(Wo.data(), Xo.data(), KH, B.T, out + (size_t)pieces[p].first * D);
            }
            return;
        }
        std::vector<Buf> B(P);
        auto start_proj = [&](int p) {
            Timer tp(timing.gdn_proj);
            make(B[p], pieces[p].second);
            const float* Xp = X + (size_t)pieces[p].first * D;
            std::vector<MatJob> jobs;
            const bool ba = use_ba(B[p].T);
            for (int j = 0; j < KH; j++) {
                float* Y[6];
                bufs(B[p], j, Y);
                for (int m = 0; m < (ba ? 4 : 6); m++) jobs.push_back({W[6 * j + m], Xp, B[p].T, Y[m]});
            }
            if (ba) {
                B[p].ba.resize((size_t)B[p].T * Wba.rows);
                jobs.push_back({Wba, Xp, B[p].T, B[p].ba.data()});
            }
            matmul_jobs_start(jobs.data(), (int)jobs.size(), B[p].proj);
        };
        auto start_out = [&](int p) {
            Timer tp(timing.gdn_proj);
            std::vector<MatJob> jobs;
            float* Yp = out + (size_t)pieces[p].first * D;
            for (int j = 0; j < KH; j++) jobs.push_back({Wo[j], &B[p].o[j * B[p].nv], B[p].T, Yp});
            matmul_jobs_start(jobs.data(), (int)jobs.size(), B[p].oproj, /*accumulate=*/true);
        };
        auto finish = [&](PendingJobs& pj) {
            Timer tp(timing.gdn_proj);
            matmul_jobs_finish(pj);
        };
        start_proj(0);
        for (int p = 0; p < P; p++) {
            if (p + 1 < P) start_proj(p + 1);
            finish(B[p].proj);
            if (!B[p].ba.empty()) {
                ba_split(B[p], B[p].ba);
                gpu::fvec().swap(B[p].ba);
            }
            state(B[p]);
            drop_inputs(B[p]);
            start_out(p);
            if (p > 0) {
                finish(B[p - 1].oproj);
                gpu::fvec().swap(B[p - 1].o);
            }
        }
        finish(B[P - 1].oproj);
        return;
    }
    for (int p = 0; p < P; p++) {
        Buf B;
        make(B, pieces[p].second);
        const float* Xp = X + (size_t)pieces[p].first * D;
        float* outp = out + (size_t)pieces[p].first * D;
        Stream st(*file_, names, opt_.prefetch_depth);
        for (int j = 0; j < KH; j++) {
            LoadedPtr g = st.next();
            {
                Mat W[6];
                float* Y[6];
                for (int m = 0; m < 6; m++) W[m] = g->mat(kProj[m]);
                bufs(B, j, Y);
                matmul_n(W, Y, 6, Xp, B.T);
            }
            {
                Timer tm(timing.gdn_state);
                head(B, j, *g);
            }
            matmul(g->mat("o"), &B.o[j * B.nv], B.T, outp, /*accumulate=*/true);
        }
    }
}

static void attend_shared(const float* q, const float* gate, const uint16_t* cache, int j, int KVH, int hd, int T,
                          int G, int base, float scale, float* o, const uint16_t* kt = nullptr);
static int kt_rows();  // positions per transposed key block the SME kernel reads (0: none)

// ---- Research only (GLM_ATTN_VARIANT, book 8.x): lossy attention variants, to measure how
// much each changes the output. Unset = exact (the shipped path).
//   online:C   flash-decoding style: chunks of C positions, each with its own max and sum,
//              merged by rescaling (also stands in for GPU kernels' different rounding)
//   kv8 / kv4  keys and values rounded to 8-bit (per row) / 4-bit (per 32) when stored
//   quest:B    sparse: per query, only the 16-token pages with the highest score bound,
//              up to B positions (Quest), plus the newest page
//   stream:S:W attention sinks + window (StreamingLLM): the first S and the last W positions,
//              while writing only. GLM_STREAM_LAYERS / GLM_STREAM_HEADS (comma lists of layer
//              and KV-head numbers) limit it to some of them, as DuoAttention does (book 17.23)
struct AttnVariant { int kind = 0, arg = 0, arg2 = 0; };  // 0 exact, 1 online, 2 kv8, 3 kv4, 4 quest, 5 stream
static AttnVariant attn_variant() {
    static AttnVariant v = [] {
        AttnVariant r;
        const char* e = getenv("GLM_ATTN_VARIANT");
        if (!e) return r;
        std::string s = e;
        if (s.rfind("online:", 0) == 0) r = {1, atoi(s.c_str() + 7)};
        else if (s == "kv8") r = {2, 0};
        else if (s == "kv4") r = {3, 0};
        else if (s.rfind("quest:", 0) == 0) r = {4, atoi(s.c_str() + 6)};
        else if (s.rfind("stream:", 0) == 0) {
            r = {5, atoi(s.c_str() + 7), 0};
            const size_t c = s.find(':', 7);
            if (c != std::string::npos) r.arg2 = atoi(s.c_str() + c + 1);
        }
        fprintf(stderr, "attention variant %s\n", e);
        return r;
    }();
    return v;
}

static void round_kv(float* x, int n, int bits) {  // quantize to `bits` and back, in groups
    const int grp = bits == 8 ? n : 32, qmax = bits == 8 ? 127 : 7;
    for (int g0 = 0; g0 < n; g0 += grp) {
        float amax = 0;
        for (int i = g0; i < g0 + grp; i++) amax = std::max(amax, std::fabs(x[i]));
        const float d = amax / qmax;
        for (int i = g0; i < g0 + grp; i++) x[i] = d > 0 ? std::round(x[i] / d) * d : 0.f;
    }
}

// One query against positions [0, n) of KV head j, by the research variant.
// Quest page summaries of KV head j: per 16-token page, elementwise max and min of the keys.
static void quest_pages(const uint16_t* cache, int j, int KVH, int hd, int n, std::vector<float>& kmax,
                        std::vector<float>& kmin) {
    const int P = 16, np = (n + P - 1) / P;
    kmax.assign((size_t)np * hd, -INFINITY); kmin.assign((size_t)np * hd, INFINITY);
    for (int p = 0; p < n; p++) {
        const uint16_t* k = cache + (((size_t)p * KVH + j) * 2) * hd;
        float* mx = &kmax[(size_t)(p / P) * hd]; float* mn = &kmin[(size_t)(p / P) * hd];
        for (int d = 0; d < hd; d++) { const float x = fp16_to_f32(k[d]); mx[d] = std::max(mx[d], x); mn[d] = std::min(mn[d], x); }
    }
}

static void attend_variant(const AttnVariant& av, const float* qh, const float* gh, const uint16_t* cache, int j,
                           int KVH, int hd, int n, float scale, float* oh, const std::vector<float>* kmax = nullptr,
                           const std::vector<float>* kmin = nullptr) {
    auto row = [&](int p, int kv) { return cache + (((size_t)p * KVH + j) * 2 + kv) * hd; };
    std::fill(oh, oh + hd, 0.f);
    std::vector<int> pos;
    if (av.kind == 4 && kmax && n > av.arg) {
        const int P = 16, np = (n + P - 1) / P;
        std::vector<std::pair<float, int>> bound(np);
        for (int pg = 0; pg < np; pg++) {
            const float* mx = &(*kmax)[(size_t)pg * hd]; const float* mn = &(*kmin)[(size_t)pg * hd];
            float b = 0;
            for (int d = 0; d < hd; d++) b += std::max(qh[d] * mx[d], qh[d] * mn[d]);
            bound[pg] = {pg == np - 1 ? INFINITY : b, pg};
        }
        std::sort(bound.begin(), bound.end(), [](auto& a, auto& b) { return a.first > b.first; });
        std::vector<int> pages;
        for (int i = 0; i < np && (int)pages.size() * P < av.arg; i++) pages.push_back(bound[i].second);
        std::sort(pages.begin(), pages.end());
        for (int pg : pages) for (int p = pg * P; p < std::min(n, pg * P + P); p++) pos.push_back(p);
    } else if (av.kind == 5 && n > av.arg + av.arg2) {  // sinks + window
        for (int p = 0; p < av.arg; p++) pos.push_back(p);
        for (int p = n - av.arg2; p < n; p++) pos.push_back(p);
    } else {
        pos.resize(n); std::iota(pos.begin(), pos.end(), 0);
    }
    const int m = (int)pos.size();
    std::vector<float> s(m);
    for (int i = 0; i < m; i++) s[i] = dot_f32_f16(qh, row(pos[i], 0), hd) * scale;
    if (av.kind == 1) {  // online softmax over chunks, merged with rescaling
        const int C = std::max(1, av.arg);
        float M = -INFINITY, L = 0;
        std::vector<float> oc(hd);
        for (int c0 = 0; c0 < m; c0 += C) {
            const int c1 = std::min(m, c0 + C);
            float mc = -INFINITY, lc = 0;
            for (int i = c0; i < c1; i++) mc = std::max(mc, s[i]);
            std::fill(oc.begin(), oc.end(), 0.f);
            for (int i = c0; i < c1; i++) { const float w = std::exp(s[i] - mc); lc += w; axpy_f16(w, row(pos[i], 1), oc.data(), hd); }
            const float Mn = std::max(M, mc), a = std::exp(M - Mn), b = std::exp(mc - Mn);
            for (int d = 0; d < hd; d++) oh[d] = oh[d] * a + oc[d] * b;
            L = L * a + lc * b; M = Mn;
        }
        for (int d = 0; d < hd; d++) oh[d] /= L;
    } else {
        float mx = -INFINITY;
        for (int i = 0; i < m; i++) mx = std::max(mx, s[i]);
        float sum = 0;
        for (int i = 0; i < m; i++) sum += (s[i] = std::exp(s[i] - mx));
        for (int i = 0; i < m; i++) axpy_f16(s[i] / sum, row(pos[i], 1), oh, hd);
    }
    for (int d = 0; d < hd; d++) oh[d] *= sigmoidf_(gh[d]);
}

// y[0..16) += a * x[0..16): axpy_f16's NEON body, inlined (called once per position and query).
static inline void axpy16(float a, const uint16_t* x, float* y) {
#if defined(__ARM_NEON)
    const float32x4_t va = vdupq_n_f32(a);
    for (int i = 0; i < 16; i += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(x + i));
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vcvt_f32_f16(vget_low_f16(h))));
        vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), va, vcvt_high_f32_f16(h)));
    }
#else
    axpy_f16(a, x, y, 16);
#endif
}


void Engine::attn_gqa(const std::string& prefix, const Loaded& common, const float* X, int T, float* out,
                      std::vector<uint16_t>& cache, int base, int rope0, KtCache* kt) {
    const Config& c = cfg_;
    const int hd = c.head_dim, KVH = c.kv_heads, G = c.q_heads / c.kv_heads, R = c.rot_dim, half = R / 2;
    const float* qn_w = common.f32("q_norm");
    const float* kn_w = common.f32("k_norm");
    const int ctx = base + T;
    // Reserve the whole context once: untouched pages cost nothing, and growing by
    // reallocation would briefly need twice the cache.
    if (cache.capacity() < (size_t)ctx * KVH * 2 * hd)
        cache.reserve((size_t)std::max(ctx, c.max_context + 8) * KVH * 2 * hd);
    cache.resize((size_t)ctx * KVH * 2 * hd);
    if (kt) {  // rows from `base` on are (re)written by this pass
        if ((int)kt_rows() != 16 || hd % 16) kt = nullptr;
        else {
            kt->n = std::min(kt->n, base);
            const size_t need = (size_t)(ctx + 15) / 16 * KVH * hd * 16;
            if (kt->d.capacity() < need) kt->d.reserve((size_t)(std::max(ctx, c.max_context + 8) + 15) / 16 * KVH * hd * 16);
            kt->d.resize(need);
        }
    }

    std::vector<float> inv_freq(half);
    for (int i = 0; i < half; i++) inv_freq[i] = std::pow(c.rope_theta, -2.f * i / R);
    auto rope = [&](float* x, int pos) {
        for (int i = 0; i < half; i++) {
            const float ang = pos * inv_freq[i], cs = std::cos(ang), sn = std::sin(ang);
            const float x1 = x[i], x2 = x[i + half];
            x[i] = x1 * cs - x2 * sn;
            x[i + half] = x2 * cs + x1 * sn;
        }
    };

    std::vector<std::string> names;
    for (int j = 0; j < KVH; j++) names.push_back(prefix + "h" + std::to_string(j));
    Stream st(*file_, names, opt_.prefetch_depth);

    gpu::fvec q((size_t)T * G * hd), gate((size_t)T * G * hd), k((size_t)T * hd), v((size_t)T * hd),
        o((size_t)T * G * hd);  // GPU in place (17.32)
    const float scale = 1.f / std::sqrt((float)hd);
    for (int j = 0; j < KVH; j++) {
        LoadedPtr g = st.next();
        {
            const Mat W[4] = {g->mat("q"), g->mat("gate"), g->mat("k"), g->mat("v")};
            float* const Y[4] = {q.data(), gate.data(), k.data(), v.data()};
            matmul_n(W, Y, 4, X, T);
        }
        auto token = [&](int t) {
            float* kt = &k[(size_t)t * hd];
            rmsnorm(kt, kn_w, hd, c.eps);
            rope(kt, rope0 + t);
            uint16_t* slot = &cache[(((size_t)(base + t) * KVH + j) * 2) * hd];
            if (const int kvb = attn_variant().kind == 2 ? 8 : attn_variant().kind == 3 ? 4 : 0) {  // research
                round_kv(kt, hd, kvb);
                round_kv(&v[(size_t)t * hd], hd, kvb);
            }
            to_fp16(kt, slot, hd);
            to_fp16(&v[(size_t)t * hd], slot + hd, hd);
            for (int h = 0; h < G; h++) {
                float* qh = &q[((size_t)t * G + h) * hd];
                rmsnorm(qh, qn_w, hd, c.eps);
                rope(qh, rope0 + t);
            }
        };
        // Tokens are independent (each its own rows and cache slot): a prompt's on all cores
        // (book 17.32), a writing pass's few in a row.
        if (T >= 64) parallel_for((T + 31) / 32, [&](int b) { for (int t = b * 32; t < std::min(T, b * 32 + 32); t++) token(t); });
        else for (int t = 0; t < T; t++) token(t);
        if (kt)  // transposed copy of this head's new keys
            for (int p = kt->n; p < ctx; p++) {
                const uint16_t* kr = &cache[(((size_t)p * KVH + j) * 2) * hd];
                uint16_t* d = &kt->d[((size_t)(p / 16) * KVH + j) * hd * 16 + p % 16];
                for (int i = 0; i < hd; i++) d[(size_t)i * 16] = kr[i];
            }
        // stream: only for the listed layers / KV heads (all if unset)
        static const std::vector<int> stream_layers = [] {
            std::vector<int> v; const char* e = getenv("GLM_STREAM_LAYERS");
            for (const char* p = e; p && *p;) { v.push_back(atoi(p)); p = strchr(p, ','); if (p) p++; }
            return v;
        }();
        static const std::vector<int> stream_heads = [] {
            std::vector<int> v; const char* e = getenv("GLM_STREAM_HEADS");
            for (const char* p = e; p && *p;) { v.push_back(atoi(p)); p = strchr(p, ','); if (p) p++; }
            return v;
        }();
        auto streamed = [&](int head) {
            const int layer = prefix[0] == 'L' ? atoi(prefix.c_str() + 1) : -1;
            const bool lok = stream_layers.empty() || std::find(stream_layers.begin(), stream_layers.end(), layer) != stream_layers.end();
            const bool hok = stream_heads.empty() || std::find(stream_heads.begin(), stream_heads.end(), head) != stream_heads.end();
            return layer >= 0 && lok && hok;
        };
        if (const AttnVariant av = attn_variant(); av.kind == 1 || (av.kind == 4 && T <= 16) || (av.kind == 5 && T <= 16 && streamed(j))) {  // research
            std::vector<float> kmax, kmin;  // Quest: while writing only; the prompt is read exactly
            if (av.kind == 4) quest_pages(cache.data(), j, KVH, hd, ctx, kmax, kmin);
            parallel_for(T * G, [&](int idx) {
                const int t = idx / G;
                attend_variant(av, &q[(size_t)idx * hd], &gate[(size_t)idx * hd], cache.data(), j, KVH, hd, base + t + 1,
                               scale, &o[(size_t)idx * hd], av.kind == 4 ? &kmax : nullptr, av.kind == 4 ? &kmin : nullptr);
            });
            matmul(g->mat("o"), o.data(), T, out, true);
            continue;
        }
        static const int env_gpu_attn = getenv("GLM_GPU_ATTN") ? atoi(getenv("GLM_GPU_ATTN")) : -1;
        static const int gpu_attn_min = getenv("GLM_GPU_ATTN_MIN") ? atoi(getenv("GLM_GPU_ATTN_MIN")) : 64;  // tests
        if ((env_gpu_attn >= 0 ? env_gpu_attn == 1 : gpu_prompt_attention) && gpu::enabled && T >= gpu_attn_min &&
            gpu::attention(q.data(), T, G, cache.data(), KVH, j, hd, base, scale, o.data())) {
            parallel_for(T * G, [&](int qi) {  // gate, as attend_shared does
                float* oh = &o[(size_t)qi * hd];
                const float* gh = &gate[(size_t)qi * hd];
                for (int d = 0; d < hd; d++) oh[d] *= sigmoidf_(gh[d]);
            });
            matmul(g->mat("o"), o.data(), T, out, true);
            continue;
        }
        static const bool old_path = getenv("GLM_ATTN_OLD") != nullptr;  // research: time the per-query loop
        // Book 17.34: the MTP layer (guesses only, so the text is unchanged) attends over its
        // last mtp_window cached positions: its cache grows with every prompt (mtp_prompt rows)
        // and reply of a chat, and each guess attends over all of it.
        static const int mtp_window_env = getenv("GLM_MTP_WINDOW") ? atoi(getenv("GLM_MTP_WINDOW")) : -1;
        const int mtp_win = prefix == "mtp." ? (mtp_window_env >= 0 ? mtp_window_env : mtp_window) : 0;
        if (hd % 16 == 0 && !old_path && mtp_win > 0 && base > mtp_win) {
            const int off = (base - mtp_win) / 16 * 16;
            const uint16_t* wc = cache.data() + (size_t)off * KVH * 2 * hd;
            for (int t0 = 0; t0 < T; t0 += 16) {
                const size_t at = (size_t)t0 * G * hd;
                attend_shared(q.data() + at, gate.data() + at, wc, j, KVH, hd, std::min(16, T - t0), G, base - off + t0, scale,
                              o.data() + at, nullptr);
            }
            matmul(g->mat("o"), o.data(), T, out, true);
            continue;
        }
        if (hd % 16 == 0 && !old_path) {
            // Pieces of 16 tokens (a prompt being read is many pieces; a writing pass is one).
            for (int t0 = 0; t0 < T; t0 += 16) {
                const size_t at = (size_t)t0 * G * hd;
                attend_shared(q.data() + at, gate.data() + at, cache.data(), j, KVH, hd, std::min(16, T - t0), G,
                              base + t0, scale, o.data() + at, kt ? kt->d.data() : nullptr);
            }
            matmul(g->mat("o"), o.data(), T, out, true);
            continue;
        }
        parallel_for(T * G, [&](int idx) {
            const int t = idx / G, h = idx % G, n = base + t + 1;
            const float* qh = &q[((size_t)t * G + h) * hd];
            std::vector<float> s(n);
            float mx = -INFINITY;
            for (int p = 0; p < n; p++)
                mx = std::max(mx, s[p] = dot_f32_f16(qh, &cache[(((size_t)p * KVH + j) * 2) * hd], hd) * scale);
            float sum = 0;
            for (int p = 0; p < n; p++) sum += (s[p] = std::exp(s[p] - mx));
            float* oh = &o[((size_t)t * G + h) * hd];
            std::fill(oh, oh + hd, 0.f);
            for (int p = 0; p < n; p++) axpy_f16(s[p] / sum, &cache[(((size_t)p * KVH + j) * 2 + 1) * hd], oh, hd);
            const float* gh = &gate[((size_t)t * G + h) * hd];
            for (int d = 0; d < hd; d++) oh[d] *= sigmoidf_(gh[d]);
        });
        matmul(g->mat("o"), o.data(), T, out, true);
    }
    if (kt) kt->n = ctx;
}

// Attention of T*G queries (T tokens x G heads) against one KV head, reading each key and
// value row once for all of them instead of once per query: the long-context cost while
// writing (book 8.x). Bit-identical to the per-query loop in attn_gqa: each score is the
// same dot_f32_f16, the softmax runs per query in the same order, and each output element
// gets the same fused multiply-adds in position order; only the order between different
// elements changes. Three kernels do the score and value stages (GLM_ATTN_KERNEL picks one
// for timing; the default is the fastest the CPU has):
//   shared  one dot / axpy per (query, position): the first version
//   tiled   NEON register tiles: 4 queries x 3 keys per score pass, 8 queries x 16 dims of
//           output held in registers across all positions (book 8.x)
//   sme     the SME matrix unit (A18 / M4 and later): outer products into ZA tiles
enum class AttnKernel { shared, tiled, sme };
// Threads for the SME score and value stages (book 17.33): 4 by default, GLM_ATTN_PARTS=2 the
// old split (scores by halves of the positions, values by halves of the query tiles).
static int attn_parts() {
    static const int n = getenv("GLM_ATTN_PARTS") ? std::max(1, atoi(getenv("GLM_ATTN_PARTS"))) : 4;
    return n;
}
static bool cpu_has_sme2();
static AttnKernel attn_kernel() {
    static const AttnKernel k = [] {
        const char* e = getenv("GLM_ATTN_KERNEL");
        const std::string s = e ? e : "";
        if (s == "shared") return AttnKernel::shared;
        if (s == "tiled" || !cpu_has_sme2()) return AttnKernel::tiled;
        return AttnKernel::sme;
    }();
    return k;
}

#if defined(__ARM_NEON)
// 4 queries x 3 keys: twelve dot_f32_f16 at once. Each dot keeps its own two 4-lane
// accumulators fed in the same order, so every result is bit-identical; a loaded query
// vector serves 3 keys and a converted key vector 4 queries.
static inline void dots4x3(const float* q, int hd, const uint16_t* const k[3], float out[4][3]) {
    float32x4_t a[4][3][2];
    for (auto& x : a) for (auto& y : x) y[0] = y[1] = vdupq_n_f32(0);
    for (int i = 0; i < hd; i += 8) {
        float32x4_t kl[3], kh[3];
        for (int c = 0; c < 3; c++) {
            const float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(k[c] + i));
            kl[c] = vcvt_f32_f16(vget_low_f16(h));
            kh[c] = vcvt_high_f32_f16(h);
        }
        for (int r = 0; r < 4; r++) {
            const float32x4_t ql = vld1q_f32(q + (size_t)r * hd + i), qh = vld1q_f32(q + (size_t)r * hd + i + 4);
            for (int c = 0; c < 3; c++) {
                a[r][c][0] = vfmaq_f32(a[r][c][0], ql, kl[c]);
                a[r][c][1] = vfmaq_f32(a[r][c][1], qh, kh[c]);
            }
        }
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 3; c++) out[r][c] = vaddvq_f32(vaddq_f32(a[r][c][0], a[r][c][1]));
}
#endif

#if GLM_SME
static bool cpu_has_sme2() {
    int v = 0;
    size_t n = sizeof v;
    return sysctlbyname("hw.optional.arm.FEAT_SME2", &v, &n, nullptr, 0) == 0 && v == 1;
}

// Values on the SME unit: o[qi][d] = sum over p in order of W[p][qi] * v[p][d]. FMOPA does
// one fused multiply-add per tile element per position, the same chain as axpy16, and a
// row predicate skips the queries a position is hidden from (as the loops do).
// W: [N][NQ]; o: [NQ][hd]; needs hd % (4 * vector length) == 0.
__arm_new("za") __arm_locally_streaming __attribute__((target("sme2")))
static void values_sme_range(const float* W, const uint16_t* cache, int j, int KVH, int hd, int NQ, int qa, int qb,
                             int N, int base, int G, float* o, int da = 0, int db = -1) {
    const int VL = (int)svcntw();
    const svbool_t all = svptrue_b32();
    const svuint32_t lane = svindex_u32(0, 1);
    for (int q0 = qa; q0 < qb; q0 += VL) {
        const svbool_t rows = svwhilelt_b32(q0, qb);
        for (int d0 = da; d0 < (db < 0 ? hd : db); d0 += 4 * VL) {
            svzero_za();
            for (int p = 0; p < N; p++) {
                svbool_t pr = rows;  // causal: token t (queries t*G..) sees positions <= base + t
                if (p >= base) pr = svand_b_z(all, rows, svcmpge_n_u32(all, lane, (uint32_t)std::max(0, (p - base) * G - q0)));
                const svfloat32_t w = svld1_f32(rows, W + (size_t)p * NQ + q0);
                const uint16_t* vr = cache + (((size_t)p * KVH + j) * 2 + 1) * hd + d0;
                // 16 halves widened into 32-bit lanes, then converted exactly to float
                const svfloat32_t v0 = svcvt_f32_f16_x(all, svreinterpret_f16_u32(svld1uh_u32(all, vr)));
                const svfloat32_t v1 = svcvt_f32_f16_x(all, svreinterpret_f16_u32(svld1uh_u32(all, vr + VL)));
                const svfloat32_t v2 = svcvt_f32_f16_x(all, svreinterpret_f16_u32(svld1uh_u32(all, vr + 2 * VL)));
                const svfloat32_t v3 = svcvt_f32_f16_x(all, svreinterpret_f16_u32(svld1uh_u32(all, vr + 3 * VL)));
                svmopa_za32_f32_m(0, pr, all, w, v0);
                svmopa_za32_f32_m(1, pr, all, w, v1);
                svmopa_za32_f32_m(2, pr, all, w, v2);
                svmopa_za32_f32_m(3, pr, all, w, v3);
            }
            for (int r = 0; r < VL && q0 + r < qb; r++) {
                float* orow = o + (size_t)(q0 + r) * hd + d0;
                svst1_hor_za32(0, r, all, orow);
                svst1_hor_za32(1, r, all, orow + VL);
                svst1_hor_za32(2, r, all, orow + 2 * VL);
                svst1_hor_za32(3, r, all, orow + 3 * VL);
            }
        }
    }
}

// Scores on the SME unit. dot_f32_f16 sums element i into lane i % 8 (two 4-lane
// accumulators), then adds the lanes as ((l0+l4)+(l1+l5)) + ((l2+l6)+(l3+l7)). Here each
// of those 8 lane sums is its own outer-product chain over i = L, L+8, ... (8 partial
// tiles, 4 at a time), combined at the end in the same order: bit-identical. The keys
// are turned into columns by writing 16 rows into a ZA tile and reading it vertically.
// Q: queries transposed, [hd][NQp] (NQp = NQ rounded up to the vector length).
// S: [NQ][N] scores (times scale); hidden (query, position) pairs are left untouched.
__arm_new("za") __arm_locally_streaming __attribute__((target("sme2")))
static void scores_sme_range(const float* Qt, int NQp, const uint16_t* cache, int j, int KVH, int hd, int NQ, int N,
                             int pa, int pb, int base, int G, float scale, float* S, float* Kt /* [hd][VL] */,
                             float* part /* [8][VL][VL] */, const uint16_t* ktc /* KtCache::d or null */) {
    const int VL = (int)svcntw();
    const svbool_t all = svptrue_b32();
    for (int p0 = pa; p0 < pb; p0 += VL) {
        const int np = std::min(VL, pb - p0);
        const svbool_t cols = svwhilelt_b32(0, np);
        // transpose this block of keys (fp16 -> fp32) into Kt[i][key] through tile 0, unless
        // the transposed copy has it (book 17.27: then each column is one load, same values)
        const uint16_t* kblk = ktc ? ktc + ((size_t)(p0 / VL) * KVH + j) * hd * VL : nullptr;
        for (int i0 = 0; i0 < hd && !kblk; i0 += VL) {
            for (int r = 0; r < VL; r++) {
                const int p = p0 + std::min(r, np - 1);
                const uint16_t* kr = cache + (((size_t)p * KVH + j) * 2) * hd + i0;
                svwrite_hor_za32_f32_m(0, r, all, svcvt_f32_f16_x(all, svreinterpret_f16_u32(svld1uh_u32(all, kr))));
            }
            for (int c = 0; c < VL; c++) svst1_ver_za32(0, c, all, Kt + (size_t)(i0 + c) * VL);
        }
        for (int q0 = 0; q0 < NQ; q0 += VL) {
            const svbool_t rows = svwhilelt_b32(q0, NQ);
            for (int half = 0; half < 2; half++) {  // lane sums L = 4*half .. 4*half+3
                svzero_za();
                for (int i = 0; i < hd; i += 8)
                    for (int t = 0; t < 4; t++) {
                        const int ii = i + 4 * half + t;
                        const svfloat32_t a = svld1_f32(rows, Qt + (size_t)ii * NQp + q0);
                        const svfloat32_t b = kblk ? svcvt_f32_f16_x(all, svreinterpret_f16_u32(svld1uh_u32(cols, kblk + (size_t)ii * VL)))
                                                   : svld1_f32(cols, Kt + (size_t)ii * VL);
                        switch (t) {
                            case 0: svmopa_za32_f32_m(0, rows, cols, a, b); break;
                            case 1: svmopa_za32_f32_m(1, rows, cols, a, b); break;
                            case 2: svmopa_za32_f32_m(2, rows, cols, a, b); break;
                            default: svmopa_za32_f32_m(3, rows, cols, a, b); break;
                        }
                    }
                for (int r = 0; r < VL; r++) {
                    float* pr = part + ((size_t)(4 * half) * VL + r) * VL;
                    svst1_hor_za32(0, r, all, pr);
                    svst1_hor_za32(1, r, all, pr + (size_t)VL * VL);
                    svst1_hor_za32(2, r, all, pr + (size_t)2 * VL * VL);
                    svst1_hor_za32(3, r, all, pr + (size_t)3 * VL * VL);
                }
            }
            // lane L of a0 is part L, lane L of a1 is part 4+L: vaddq gives l + (l+4),
            // vaddvq then ((x0+x1)+(x2+x3))
            for (int r = 0; r < VL && q0 + r < NQ; r++) {
                const int qi = q0 + r;
                const float* P[8];
                for (int L = 0; L < 8; L++) P[L] = part + ((size_t)L * VL + r) * VL;
                const svfloat32_t x0 = svadd_f32_x(all, svld1_f32(all, P[0]), svld1_f32(all, P[4]));
                const svfloat32_t x1 = svadd_f32_x(all, svld1_f32(all, P[1]), svld1_f32(all, P[5]));
                const svfloat32_t x2 = svadd_f32_x(all, svld1_f32(all, P[2]), svld1_f32(all, P[6]));
                const svfloat32_t x3 = svadd_f32_x(all, svld1_f32(all, P[3]), svld1_f32(all, P[7]));
                const svfloat32_t sum = svadd_f32_x(all, svadd_f32_x(all, x0, x1), svadd_f32_x(all, x2, x3));
                svbool_t vis = cols;  // causal: query qi sees positions p <= base + qi / G
                const int last = base + qi / G - p0;
                if (last < np) vis = svwhilelt_b32(0, std::max(0, last + 1));
                svst1_f32(vis, S + (size_t)qi * N + p0, svmul_n_f32_x(all, sum, scale));
            }
        }
    }
}
__arm_locally_streaming __attribute__((target("sme2"))) static int sme_vl_floats() { return (int)svcntw(); }
static int kt_rows() {
    static const int n = attn_kernel() == AttnKernel::sme ? sme_vl_floats() : 0;
    return n;
}
#else
static bool cpu_has_sme2() { return false; }
static int kt_rows() { return 0; }
#endif

int attention_kernel() { return (int)attn_kernel(); }

static void attend_shared(const float* q, const float* gate, const uint16_t* cache, int j, int KVH, int hd, int T,
                          int G, int base, float scale, float* o, const uint16_t* ktc) {
    const int NQ = T * G, N = base + T;
    const AttnKernel kern = attn_kernel();
    std::vector<float> S((size_t)NQ * N);
    auto row = [&](int p, int kv) { return cache + (((size_t)p * KVH + j) * 2 + kv) * hd; };
    auto first_q = [&](int p) { return p >= base ? (p - base) * G : 0; };  // causal: token t sees p <= base+t
    // 1) scores
    constexpr int PB = 64;
    bool scored = false;
#if GLM_SME
    if (kern == AttnKernel::sme) {
        static const int VL = [] { return sme_vl_floats(); }();
        const int NQp = (NQ + VL - 1) / VL * VL;
        std::vector<float> Qt((size_t)hd * NQp, 0.f);
        for (int qi = 0; qi < NQ; qi++)
            for (int i = 0; i < hd; i++) Qt[(size_t)i * NQp + qi] = q[(size_t)qi * hd + i];
        // two threads, each with its own half of the positions (one SME unit per cluster)
        // Book 17.33: 4 threads (2 per SME unit) score 17% faster than 2; GLM_ATTN_PARTS=2 as before
        const int nb = (N + VL - 1) / VL, parts = std::min(attn_parts(), nb);
        parallel_for(parts, [&](int t) {
            const int b0 = nb * t / parts, b1 = nb * (t + 1) / parts;
            std::vector<float> Kt((size_t)hd * VL), part((size_t)8 * VL * VL);
            const int pa = b0 * VL, pb = std::min(N, b1 * VL);
            // scores_sme works on positions [pa, pb) by viewing S and the cache from pa
            scores_sme_range(Qt.data(), NQp, cache, j, KVH, hd, NQ, N, pa, pb, base, G, scale, S.data(), Kt.data(), part.data(),
                             ktc && VL == kt_rows() ? ktc : nullptr);
        });
        scored = true;
    }
#endif
#if defined(__ARM_NEON)
    if (!scored && kern == AttnKernel::tiled) {
        parallel_for((N + PB - 1) / PB, [&](int b) {
            const int p0 = b * PB, p1 = std::min(N, p0 + PB);
            if (NQ < 4) {  // too few queries for a tile
                for (int p = p0; p < p1; p++)
                    for (int qi = first_q(p); qi < NQ; qi++)
                        S[(size_t)qi * N + p] = dot_f32_f16(q + (size_t)qi * hd, row(p, 0), hd) * scale;
                return;
            }
            for (int q0 = 0; q0 < NQ; q0 += 4) {
                const int qb = std::min(q0, NQ - 4);  // the last tile may overlap the one before: same values
                const float* qs = q + (size_t)qb * hd;
                for (int p = p0; p < p1; p += 3) {
                    const uint16_t* k[3];
                    for (int c = 0; c < 3; c++) k[c] = row(std::min(p + c, p1 - 1), 0);
                    float d[4][3];
                    dots4x3(qs, hd, k, d);
                    for (int r = 0; r < 4; r++)
                        for (int c = 0; c < 3 && p + c < p1; c++)
                            if (qb + r >= first_q(p + c)) S[(size_t)(qb + r) * N + p + c] = d[r][c] * scale;
                }
            }
        });
        scored = true;
    }
#endif
    if (!scored)
        parallel_for((N + PB - 1) / PB, [&](int b) {
            const int p1 = std::min(N, (b + 1) * PB);
            for (int p = b * PB; p < p1; p++) {
                const uint16_t* kr = row(p, 0);
                for (int qi = first_q(p); qi < NQ; qi++) S[(size_t)qi * N + p] = dot_f32_f16(q + (size_t)qi * hd, kr, hd) * scale;
            }
        });
    // 2) softmax per query, then the weights the old loop passed to axpy_f16 (s / sum)
    parallel_for(NQ, [&](int qi) {
        const int n = base + qi / G + 1;
        float* s = &S[(size_t)qi * N];
        float mx = -INFINITY;
        for (int p = 0; p < n; p++) mx = std::max(mx, s[p]);
        float sum = 0;
        for (int p = 0; p < n; p++) sum += (s[p] = std::exp(s[p] - mx));
        for (int p = 0; p < n; p++) s[p] = s[p] / sum;
    });
    // 3) outputs
    constexpr int DC = 16;  // a multiple of axpy_f16's 8 lanes: same per-element ops
    bool done = false;
    if (kern != AttnKernel::shared) {
        // weights transposed to [p][qi]: the value kernels read all queries' weights for a position at once
        std::vector<float> W((size_t)N * NQ, 0.f);
        parallel_for((N + PB - 1) / PB, [&](int b) {
            for (int p = b * PB; p < std::min(N, b * PB + PB); p++)
                for (int qi = first_q(p); qi < NQ; qi++) W[(size_t)p * NQ + qi] = S[(size_t)qi * N + p];
        });
#if GLM_SME
        static const int VL = sme_vl_floats();
        if (kern == AttnKernel::sme && hd % (4 * VL) == 0) {
            // split the queries' tiles between two threads
            const int nq = (NQ + VL - 1) / VL;
            const int vparts = attn_parts();
            if (vparts != 2) {  // (query tile, block of 4*VL dims) tasks, each its own outputs: same values
                const int nd = hd / (4 * VL), ntask = nq * nd, per = (ntask + vparts - 1) / vparts;
                parallel_for((ntask + per - 1) / per, [&](int t) {
                    for (int x = t * per; x < std::min(ntask, (t + 1) * per); x++) {
                        const int qt = x / nd, dd = x % nd;
                        values_sme_range(W.data(), cache, j, KVH, hd, NQ, qt * VL, std::min(NQ, (qt + 1) * VL), N, base, G, o,
                                         dd * 4 * VL, (dd + 1) * 4 * VL);
                    }
                });
            } else if (nq >= 2) {
                const int half = (nq + 1) / 2 * VL;
                parallel_for(2, [&](int t) {
                    const int qa = t ? half : 0, qb = t ? NQ : std::min(NQ, half);
                    values_sme_range(W.data(), cache, j, KVH, hd, NQ, qa, qb, N, base, G, o);
                });
            } else {
                values_sme_range(W.data(), cache, j, KVH, hd, NQ, 0, NQ, N, base, G, o);
            }
            done = true;
        }
#endif
#if defined(__ARM_NEON)
        if (!done) {
            const int ng = (NQ + 7) / 8;
            parallel_for((hd / DC) * ng, [&](int job) {
                const int d0 = (job % (hd / DC)) * DC, q0 = (job / (hd / DC)) * 8, nq = std::min(8, NQ - q0);
                float32x4_t acc[8][4];
                for (auto& a : acc) for (auto& x : a) x = vdupq_n_f32(0);
                int p = 0;  // positions every query of the group sees, then the last few (causal)
                if (nq == 8)
                    for (; p < N && first_q(p) <= q0; p++) {
                        const uint16_t* vr = row(p, 1) + d0;
                        const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(vr)), h1 = vreinterpretq_f16_u16(vld1q_u16(vr + 8));
                        const float32x4_t v[4] = {vcvt_f32_f16(vget_low_f16(h0)), vcvt_high_f32_f16(h0),
                                                  vcvt_f32_f16(vget_low_f16(h1)), vcvt_high_f32_f16(h1)};
                        const float32x4_t w0 = vld1q_f32(&W[(size_t)p * NQ + q0]), w1 = vld1q_f32(&W[(size_t)p * NQ + q0 + 4]);
                        for (int x = 0; x < 4; x++) {
                            acc[0][x] = vfmaq_laneq_f32(acc[0][x], v[x], w0, 0);
                            acc[1][x] = vfmaq_laneq_f32(acc[1][x], v[x], w0, 1);
                            acc[2][x] = vfmaq_laneq_f32(acc[2][x], v[x], w0, 2);
                            acc[3][x] = vfmaq_laneq_f32(acc[3][x], v[x], w0, 3);
                            acc[4][x] = vfmaq_laneq_f32(acc[4][x], v[x], w1, 0);
                            acc[5][x] = vfmaq_laneq_f32(acc[5][x], v[x], w1, 1);
                            acc[6][x] = vfmaq_laneq_f32(acc[6][x], v[x], w1, 2);
                            acc[7][x] = vfmaq_laneq_f32(acc[7][x], v[x], w1, 3);
                        }
                    }
                for (; p < N; p++) {
                    const uint16_t* vr = row(p, 1) + d0;
                    const float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(vr)), h1 = vreinterpretq_f16_u16(vld1q_u16(vr + 8));
                    const float32x4_t v[4] = {vcvt_f32_f16(vget_low_f16(h0)), vcvt_high_f32_f16(h0),
                                              vcvt_f32_f16(vget_low_f16(h1)), vcvt_high_f32_f16(h1)};
                    for (int qq = std::max(0, first_q(p) - q0); qq < nq; qq++) {
                        const float32x4_t w = vdupq_n_f32(W[(size_t)p * NQ + q0 + qq]);
                        for (int x = 0; x < 4; x++) acc[qq][x] = vfmaq_f32(acc[qq][x], w, v[x]);
                    }
                }
                for (int qq = 0; qq < nq; qq++)
                    for (int x = 0; x < 4; x++) vst1q_f32(o + (size_t)(q0 + qq) * hd + d0 + 4 * x, acc[qq][x]);
            });
            done = true;
        }
#endif
    }
    if (!done)
        parallel_for(hd / DC, [&](int c) {
            const int d0 = c * DC;
            for (int qi = 0; qi < NQ; qi++) std::fill(o + (size_t)qi * hd + d0, o + (size_t)qi * hd + d0 + DC, 0.f);
            for (int p = 0; p < N; p++) {
                const uint16_t* vr = row(p, 1) + d0;
                for (int qi = first_q(p); qi < NQ; qi++) axpy16(S[(size_t)qi * N + p], vr, o + (size_t)qi * hd + d0);
            }
        });
    // gate
    parallel_for(NQ, [&](int qi) {
        float* oh = o + (size_t)qi * hd;
        const float* gh = gate + (size_t)qi * hd;
        for (int d = 0; d < hd; d++) oh[d] *= sigmoidf_(gh[d]);
    });
}

void Engine::mlp_sliced(const std::string& prefix, const float* X, int T, float* out) {
    const Config& c = cfg_;
    std::vector<std::string> names;
    for (int s = 0; s < c.mlp_slices; s++) names.push_back(prefix + "m" + std::to_string(s));
    Stream st(*file_, names, 3);
    std::vector<float> a, b;
    for (int s = 0; s < c.mlp_slices; s++) {
        LoadedPtr g = st.next();
        Mat gate = g->mat("gate"), up = g->mat("up"), down = g->mat("down");
        const int I = gate.rows;
        a.resize((size_t)T * I);
        b.resize((size_t)T * I);
        {
            const Mat W[2] = {gate, up};
            float* const Y[2] = {a.data(), b.data()};
            matmul_n(W, Y, 2, X, T);
        }
        for (size_t i = 0; i < a.size(); i++) a[i] = siluf_(a[i]) * b[i];
        matmul(down, a.data(), T, out, true);
    }
}

// Research, lossy (book 17.16). GLM_COLD_BITS=3 or 2 simulates keeping a 3- or 2-bit copy of
// the experts read from flash: each Q4 block of 32 weights is requantized in place to
// 2^bits symmetric levels with its own fp16 scale (Q4_0 style), and still stored as Q4 so
// the kernels run unchanged. Requantizing from 4 bits, with no per-block minimum, makes
// this a pessimistic stand-in for real 3-/2-bit formats. Off by default.
static int cold_bits() {
    static const int b = getenv("GLM_COLD_BITS") ? atoi(getenv("GLM_COLD_BITS")) : 0;
    return (b == 2 || b == 3) ? b : 0;
}
static void requant_cold(const Loaded& L) {
    const int half = 1 << (cold_bits() - 1);  // levels -half .. half-1
    for (const char* t : {"gate", "up", "down"}) {
        Mat m = L.mat(t);
        if (m.dt != DType::Q4_0) continue;
        BlockQ4* b = (BlockQ4*)m.data;
        const size_t nb = (size_t)m.rows * m.cols / QK;
        for (size_t i = 0; i < nb; i++) {
            const float d = fp16_to_f32(b[i].d);
            float v[QK], amax = 0, mx = 0;
            for (int j = 0; j < QK / 2; j++) {
                v[j] = d * ((b[i].qs[j] & 15) - 8);
                v[j + QK / 2] = d * ((b[i].qs[j] >> 4) - 8);
            }
            for (int j = 0; j < QK; j++)
                if (std::fabs(v[j]) > amax) { amax = std::fabs(v[j]); mx = v[j]; }
            const float nd = mx / -half;
            const uint16_t hd = f32_to_fp16(nd);
            const float id = nd != 0 ? 1.f / fp16_to_f32(hd) : 0.f;
            uint8_t q[QK];
            for (int j = 0; j < QK; j++) q[j] = (uint8_t)(std::clamp((int)std::lround(v[j] * id), -half, half - 1) + 8);
            b[i].d = hd;
            for (int j = 0; j < QK / 2; j++) b[i].qs[j] = (uint8_t)(q[j] | (q[j + QK / 2] << 4));
        }
    }
}

void Engine::zero_scores(float* s, int E, int Er, bool prompt) const {
    static const float env_b = getenv("GLM_ZERO_BIAS") ? (float)atof(getenv("GLM_ZERO_BIAS")) : NAN;
    static const int env_p = getenv("GLM_ZERO_PROMPT") ? atoi(getenv("GLM_ZERO_PROMPT")) : -1;
    const float b = std::isnan(env_b) ? expert_zero_bias : env_b;
    const bool leave_out = prompt && !(env_p >= 0 ? env_p > 0 : expert_zero_prompt);
    for (int e = Er; e < E; e++) s[e] = leave_out ? -INFINITY : s[e] + b;
}

void Engine::add_router_bias(const std::string& prefix, float* logits, int T, int E) const {
    // Research: router temperature (GLM_ROUTER_TEMP; <1 sharper, >1 flatter expert weights).
    static const float temp = getenv("GLM_ROUTER_TEMP") ? (float)atof(getenv("GLM_ROUTER_TEMP")) : 1.f;
    if (temp > 0 && temp != 1.f && prefix.size() > 1 && prefix[0] == 'L')
        for (size_t i = 0; i < (size_t)T * E; i++) logits[i] /= temp;
    if (router_bias.empty() || prefix.size() < 2 || prefix[0] != 'L') return;
    const int l = std::atoi(prefix.c_str() + 1), n = std::min(E, cfg_.n_experts);
    if ((size_t)(l + 1) * cfg_.n_experts > router_bias.size()) return;
    const float* b = &router_bias[(size_t)l * cfg_.n_experts];
    for (int t = 0; t < T; t++)
        for (int e = 0; e < n; e++) logits[(size_t)t * E + e] += b[e];
}

void Engine::add_steer(int l, float* x, int T) const {
    const int D = cfg_.hidden;
    if (steer.empty() || (size_t)(l + 1) * D > steer.size()) return;
    for (int t = 0; t < T; t++) axpy(1.f, &steer[(size_t)l * D], x + (size_t)t * D, D);
}

bool Engine::zero_count_on() const {
    static const int env = getenv("GLM_ZERO_COUNT") ? atoi(getenv("GLM_ZERO_COUNT")) : -1;
    return env >= 0 ? env > 0 : expert_zero_count;
}

void Engine::moe_qwen(const std::string& prefix, const Loaded& common, const float* X, int T, float* out) {
    const Config& c = cfg_;
    const int D = c.hidden, E = common.mat("router").rows, K = c.top_k;  // E: the MTP layer may have more (17.38)
    // Book 17.39: a main layer's router may have more rows than there are experts; those are
    // empty experts (no output). A token's weights are its top K's over all K picks, as before.
    const int Er = prefix == "mtp." ? E : std::min(E, c.n_experts);
    std::vector<float> logits((size_t)T * E), sg(T);
    Clock::time_point tr0 = Clock::now();
    auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    {
        const Mat W[2] = {common.mat("router"), common.mat("shared_gate")};
        float* const Y[2] = {logits.data(), sg.data()};
        matmul_n(W, Y, 2, X, T);
    }
    if (prefix != "mtp.") add_router_bias(prefix, logits.data(), T, E);
    std::vector<int> picks;
    if (on_route && prefix != "mtp.") picks.resize((size_t)T * K);
    std::vector<std::vector<std::pair<int, float>>> per_expert(E);  // expert -> (token, weight)
    std::vector<int> idx(E);
    for (int t = 0; t < T; t++) {
        float* s = &logits[(size_t)t * E];
        if (Er < E) zero_scores(s, E, Er, T > 8);
        float mx = *std::max_element(s, s + E), sum = 0;
        for (int e = 0; e < E; e++) sum += (s[e] = std::exp(s[e] - mx));  // softmax (scale cancels below)
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return s[a] > s[b]; });
        int nz = 0;  // empty experts among the top K (book 17.39)
        if (Er < E) for (int k = 0; k < K; k++) nz += idx[k] >= Er;
        const bool count_only = nz > 0 && zero_count_on();
        if (count_only) {  // the strongest K - nz real experts, weighted as in the full model
            std::iota(idx.begin(), idx.begin() + Er, 0);
            std::partial_sort(idx.begin(), idx.begin() + K, idx.begin() + Er, [&](int a, int b) { return s[a] > s[b]; });
        }
        float top = 0;
        for (int k = 0; k < K; k++) top += s[idx[k]];
        // Book 17.38 (lossy, off by default): adaptive top-k while writing, the main model only
        // (the MTP layer's guesses are unchanged). Weights are not renormalized (17.16: worse).
        static const float env_min = getenv("GLM_TOPK_MIN") ? (float)atof(getenv("GLM_TOPK_MIN")) : -1.f;
        static const float env_p = getenv("GLM_TOPK_P") ? (float)atof(getenv("GLM_TOPK_P")) : -1.f;
        const float min_w = env_min >= 0 ? env_min : expert_min_weight, top_p = env_p >= 0 ? env_p : expert_top_p;
        const bool cut = T <= 8 && prefix != "mtp." && (min_w > 0 || top_p > 0);
        const bool counted = cut || (T <= 8 && Er < E);
        float cum = 0;
        for (int k = 0; k < K; k++) {
            const float w = s[idx[k]] / top;
            if (counted) moe_stats.pairs++;
            if (count_only ? k >= K - nz : idx[k] >= Er) {  // an empty expert
                if (counted) moe_stats.pairs_cut++;
                continue;
            }
            if (cut && k > 0 && ((min_w > 0 && w < min_w) || (top_p > 0 && cum >= top_p))) {
                moe_stats.pairs_cut++;
                continue;
            }
            cum += w;
            per_expert[idx[k]].push_back({t, w});  // renormalized top-k
        }
        if (!picks.empty()) for (int k = 0; k < K; k++) picks[(size_t)t * K + k] = idx[k];
        if (route_dump && prefix != "mtp.") {
            if (t == 0) dump_routes_.assign((size_t)T * K, 0);
            for (int k = 0; k < K; k++) dump_routes_[(size_t)t * K + k] = (int16_t)idx[k];
        }
    }
    if (!picks.empty()) on_route(std::atoi(prefix.c_str() + 1), picks.data(), T, K);
    // Fast mode, lossy (book 17.16): during writing (T <= 8), an expert that is not in memory
    // and whose router weight is below skip_w for every token is skipped instead of read
    // from flash. skip_weak_experts (app setting) or, for research, GLM_SKIP_MISS=w[:renorm]
    // (":renorm" rescales each token's remaining weights to sum to 1). Off by default.
    static const float env_skip_w = getenv("GLM_SKIP_MISS") ? (float)atof(getenv("GLM_SKIP_MISS")) : 0.f;
    const float skip_w = skip_weak_experts > 0 ? skip_weak_experts : env_skip_w;
    static const bool skip_renorm = getenv("GLM_SKIP_MISS") && strstr(getenv("GLM_SKIP_MISS"), "renorm");
    {
        std::vector<float> kept(skip_renorm ? T : 0, 0.f);
        for (int e = 0; e < E; e++) {
            if (per_expert[e].empty()) continue;
            const std::string n = prefix + "e" + std::to_string(e);
            if (T > 8 || file_->pinned(n)) continue;  // counted while writing only
            const double nb = (double)file_->group(n).size;
            // Book 17.34: the MTP layer only guesses, and guesses only change speed: an
            // expert of it that is not in memory is skipped instead of read from flash.
            // Those whose router weight is below mtp_skip_weak (the app: 0.1; 0.2 made the
            // guesses worse). GLM_MTP_CACHED=w overrides (1 = all).
            static const float mtp_env = getenv("GLM_MTP_CACHED") ? (float)atof(getenv("GLM_MTP_CACHED")) : -1.f;
            const float mtp_w = mtp_env >= 0 ? mtp_env : mtp_skip_weak;
            if (mtp_w > 0 && prefix == "mtp.") {
                float mw = 0;
                for (const auto& tw : per_expert[e]) mw = std::max(mw, tw.second);
                if (mtp_w >= 1 || mw < mtp_w) {
                    moe_stats.mtp_skipped++;
                    per_expert[e].clear();
                    continue;
                }
            }
            moe_stats.missed++;
            moe_stats.missed_bytes += nb;
            if (skip_w <= 0) continue;
            float mw = 0;
            for (const auto& tw : per_expert[e]) mw = std::max(mw, tw.second);
            if (mw >= skip_w) continue;
            moe_stats.skipped++;
            moe_stats.skipped_bytes += nb;
            per_expert[e].clear();
        }
        if (skip_renorm && skip_w > 0 && T <= 8) {
            for (int e = 0; e < E; e++)
                for (const auto& tw : per_expert[e]) kept[tw.first] += tw.second;
            for (int e = 0; e < E; e++)
                for (auto& tw : per_expert[e]) tw.second /= kept[tw.first];
        }
    }
    // Experts already in memory come first and run together with the shared expert in two
    // parallel jobs (gate/up, then down) instead of two per expert; the ones read from
    // flash follow one by one as they arrive. Results are added in expert order as before.
    std::vector<int> order, streamed;
    for (int e = 0; e < E; e++) {
        if (per_expert[e].empty()) continue;
        const std::string n = prefix + "e" + std::to_string(e);
        moe_stats.lookups++;
        if (file_->pinned(n)) { moe_stats.cached++; order.push_back(e); }
        else {
            if (std::find(hinted_.begin(), hinted_.end(), n) != hinted_.end()) moe_stats.predicted_used++;
            streamed.push_back(e);
        }
    }
    const size_t nres = order.size();
    order.insert(order.end(), streamed.begin(), streamed.end());
    timing.moe_route += since(tr0);
    std::vector<std::string> names{prefix + "shared"};
    for (int e : order) names.push_back(prefix + "e" + std::to_string(e));
    Stream st(*file_, names, opt_.prefetch_depth);

    const size_t ne = order.size() + 1;  // slot 0: shared expert
    std::vector<std::vector<float>> xs(ne), ys(ne), ga(ne), up(ne);
    std::vector<int> nt(ne);
    std::vector<LoadedPtr> gs(ne);
    nt[0] = T;
    for (size_t i = 1; i < ne; i++) {
        const auto& toks = per_expert[order[i - 1]];
        nt[i] = (int)toks.size();
        xs[i].resize((size_t)nt[i] * D);
        for (int t = 0; t < nt[i]; t++) std::memcpy(&xs[i][(size_t)t * D], X + (size_t)toks[t].first * D, (size_t)D * 4);
    }
    auto input = [&](size_t i) { return i == 0 ? X : xs[i].data(); };
    const float lim = c.swiglu_limit;
    // gate/up for experts [i0, i1) in one job, SwiGLU, then down in one job.
    auto run = [&](size_t i0, size_t i1) {
        std::vector<MatJob> jobs;
        for (size_t i = i0; i < i1; i++) {
            Mat gm = gs[i]->mat("gate"), um = gs[i]->mat("up");
            ga[i].resize((size_t)nt[i] * gm.rows);
            up[i].resize((size_t)nt[i] * um.rows);
            jobs.push_back({gm, input(i), nt[i], ga[i].data()});
            jobs.push_back({um, input(i), nt[i], up[i].data()});
        }
        matmul_jobs(jobs.data(), (int)jobs.size());
        jobs.clear();
        for (size_t i = i0; i < i1; i++) {
            auto &a = ga[i], &b = up[i];
            for (size_t x = 0; x < a.size(); x++) {
                float gv = a[x], uv = b[x];
                if (lim > 0) { gv = std::min(gv, lim); uv = std::clamp(uv, -lim, lim); }
                a[x] = siluf_(gv) * uv;
            }
            ys[i].resize((size_t)nt[i] * D);
            jobs.push_back({gs[i]->mat("down"), a.data(), nt[i], ys[i].data()});
        }
        matmul_jobs(jobs.data(), (int)jobs.size());
        for (size_t i = i0; i < i1; i++) { gs[i].reset(); std::vector<float>().swap(ga[i]); std::vector<float>().swap(up[i]); }
    };
    for (size_t i = 0; i <= nres; i++) {
        const Clock::time_point tw = Clock::now();
        gs[i] = st.next();
        timing.moe_wait += since(tw);
        timing.moe_bytes_resident += (double)gs[i]->size();
        if (i > 0 && expert_cache) expert_used(names[i], gs[i]);
    }
    {
        const Clock::time_point tm = Clock::now();
        run(0, nres + 1);
        timing.moe_resident += since(tm);
    }
    if (ne > nres + 1) {
        // Experts read from flash: one parallel section for all of them (book 17.13). Each
        // task waits for its own expert's read and multiplies it, so an expert that arrives
        // early isn't held up by one before it, and the threads don't go idle between
        // experts. Every expert's result has its own slot and the results are added in
        // expert order below, as before, so the output is the same.
        const size_t n0 = nres + 1, ns = ne - n0;
        std::vector<std::shared_future<LoadedPtr>> futs(ns);
        for (size_t k = 0; k < ns; k++) futs[k] = st.next_future();
        if (gpu::enabled && T >= gpu::min_tokens) {
            // Reading a prompt on the GPU: experts in groups of 16 as they arrive, each group's
            // gate/up and then down in one command buffer, instead of 2 per expert (book
            // 17.19). The same kernel per matmul and the same sums below: same output.
            constexpr size_t kGroup = 16;
            double wsum = 0;
            const Clock::time_point tm = Clock::now();
            for (size_t g0 = n0; g0 < ne; g0 += kGroup) {
                const size_t g1 = std::min(ne, g0 + kGroup);
                for (size_t i = g0; i < g1; i++) {
                    const Clock::time_point tw = Clock::now();
                    gs[i] = futs[i - n0].get();
                    wsum += since(tw);
                    if (cold_bits()) requant_cold(*gs[i]);
                    timing.moe_bytes_streamed += (double)gs[i]->size();
                    if (expert_cache) expert_used(names[i], gs[i]);  // in expert order, as below
                }
                run(g0, g1);
            }
            timing.moe_wait += wsum;
            file_->stats.wait_ns += (uint64_t)(wsum * 1e9);
            timing.moe_streamed += since(tm) - wsum;
        } else {
            std::vector<double> waited(ns, 0.0);
            const Clock::time_point tm = Clock::now();
            parallel_for((int)ns, [&](int k) {
                const size_t i = n0 + k;
                const Clock::time_point tw = Clock::now();
                gs[i] = futs[k].get();
                waited[k] = since(tw);
                if (cold_bits()) requant_cold(*gs[i]);
                Mat gm = gs[i]->mat("gate"), um = gs[i]->mat("up");
                ga[i].resize((size_t)nt[i] * gm.rows);
                up[i].resize((size_t)nt[i] * um.rows);
                MatJob two[2] = {{gm, input(i), nt[i], ga[i].data()}, {um, input(i), nt[i], up[i].data()}};
                matmul_jobs(two, 2);
                auto &a = ga[i], &b = up[i];
                for (size_t x = 0; x < a.size(); x++) {
                    float gv = a[x], uv = b[x];
                    if (lim > 0) { gv = std::min(gv, lim); uv = std::clamp(uv, -lim, lim); }
                    a[x] = siluf_(gv) * uv;
                }
                ys[i].resize((size_t)nt[i] * D);
                MatJob dj{gs[i]->mat("down"), a.data(), nt[i], ys[i].data()};
                matmul_jobs(&dj, 1);
            });
            // The critical path's waiting: the longest any task waited for its read.
            const double wmax = *std::max_element(waited.begin(), waited.end());
            timing.moe_wait += wmax;
            file_->stats.wait_ns += (uint64_t)(wmax * 1e9);
            timing.moe_streamed += since(tm) - wmax;
            for (size_t i = n0; i < ne; i++) {  // cache bookkeeping in expert order, as before
                timing.moe_bytes_streamed += (double)gs[i]->size();
                if (expert_cache) expert_used(names[i], gs[i]);
                gs[i].reset();
                std::vector<float>().swap(ga[i]);
                std::vector<float>().swap(up[i]);
            }
        }
    }
    for (int t = 0; t < T; t++) axpy(sigmoidf_(sg[t]), &ys[0][(size_t)t * D], out + (size_t)t * D, D);
    std::vector<size_t> slot(E, 0);
    for (size_t i = 1; i < ne; i++) slot[order[i - 1]] = i;
    for (int e = 0; e < E; e++) {
        if (per_expert[e].empty()) continue;
        const auto& toks = per_expert[e];
        const auto& y = ys[slot[e]];
        for (size_t t = 0; t < toks.size(); t++) axpy(toks[t].second, &y[t * D], out + (size_t)toks[t].first * D, D);
    }
    if (!hinted_.empty()) {  // predictions for this layer that the router did not pick
        file_->unhint(hinted_);
        hinted_.clear();
    }
}

// rmsnorm of T rows, a prompt's on all cores (each row the same steps: same results; book 17.32).
static void rms_rows(float* h, const float* w, int T, int D, float eps) {
    if (T < 128) {
        for (int t = 0; t < T; t++) rmsnorm(&h[(size_t)t * D], w, D, eps);
        return;
    }
    parallel_for((T + 63) / 64, [&](int b) {
        for (int t = b * 64; t < std::min(T, b * 64 + 64); t++) rmsnorm(&h[(size_t)t * D], w, D, eps);
    });
}

void Engine::forward_qwen(const std::vector<int>& tokens, int nlogits) {
    if (cfg_.littlebit) return forward_lb(tokens, nlogits);
    const Config& c = cfg_;
    const int T = (int)tokens.size(), D = c.hidden;
    std::vector<float> x((size_t)T * D), h((size_t)T * D), y((size_t)T * D);
    begin_pass();
    if (c.qwen_moe) {
        // Age expert use counts: each pass weighs 10% more than the one before, so a count
        // loses half its weight in ~7 passes. Replaying recorded routes (book 17.9), this
        // kept 4-17 points more of the needed experts in memory than the old 0.5% per pass
        // (half-life ~140 passes), which was slow to follow a change of topic.
        static const double fade = getenv("GLM_EXPERT_FADE") ? atof(getenv("GLM_EXPERT_FADE")) : 1.1;  // research: A/B
        ec_inc_ *= fade;
        if (ec_inc_ > 1e12) {
            for (auto& kv : ec_freq_) kv.second /= ec_inc_;
            std::set<std::pair<double, std::string>> re;
            for (auto& e : ec_cached_) re.insert({ec_freq_[e.second], e.second});
            ec_cached_.swap(re);
            ec_inc_ = 1;
        }
    }
    for (int t = 0; t < T; t++) embed_row(tokens[t], &x[(size_t)t * D]);
    std::shared_future<LoadedPtr> next_common = file_->prefetch(Lq(0, "common"));
    for (int l = 0; l < c.n_layers; l++) {
        LoadedPtr common = file_->wait(next_common);
        if (l + 1 < c.n_layers) next_common = file_->prefetch(Lq(l + 1, "common"));
        if (on_layer) on_layer(l, c.n_layers);

        h = x;
        rms_rows(h.data(), common->f32("input_ln"), T, D, c.eps);
        std::fill(y.begin(), y.end(), 0.f);
        const std::string prefix = "L" + std::to_string(l) + ".";
        {
            Timer tm(timing.attn);
            if (c.is_kda[l]) {
                Timer tl(timing.gdn_layer);
                attn_gdn(l, *common, h.data(), T, y.data());
            }
            else {
                Timer tg(timing.gqa);
                attn_gqa(prefix, *common, h.data(), T, y.data(), kv_cache_[l], pos_, pos_, kt_cache_on() ? &kt_cache_[l] : nullptr);
            }
        }
        for (size_t i = 0; i < x.size(); i++) x[i] += y[i];

        h = x;
        for (int t = 0; t < T; t++) rmsnorm(&h[(size_t)t * D], common->f32("post_ln"), D, c.eps);
        std::fill(y.begin(), y.end(), 0.f);
        {
            Timer tm(timing.mlp);
            if (c.qwen_moe) moe_qwen(prefix, *common, h.data(), T, y.data());
            else mlp_sliced(prefix, h.data(), T, y.data());
        }
        for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
        add_steer(l, x.data(), T);
        // Guess the next layer's experts now, so they are read while its attention runs.
        if (c.qwen_moe && expert_predict && l + 1 < c.n_layers) predict_experts(l + 1, *file_->wait(next_common), x.data(), T);
        if (route_dump && c.qwen_moe) dump_layer(l, x.data(), T);
        if (on_hidden) on_hidden(l, x.data(), T);
    }
    pos_ += T;
    // Keep the final hidden states (raw and normed) for the MTP drafter.
    hidden_raw_ = x;
    hidden_ = x;
    Timer tm(timing.head);
    LoadedPtr fin = file_->load("final");
    for (int t = 0; t < T; t++) rmsnorm(&hidden_[(size_t)t * D], fin->f32("norm"), D, c.eps);
    last_tokens_ = tokens;
    nlogits = std::min(nlogits, T);
    lm_head(&hidden_[(size_t)(T - nlogits) * D], nlogits, /*final_norm=*/false);
}

// ------------------------------------------------------------------ book 17.36: Qwen3 with LittleBit linears
// One LittleBit linear: Y = u1 * (sign(U) @ (vu * (sign(V) @ (v2 * X)))) for the main pair and,
// if present, the residual pair ("<name>R.*"), added.
void Engine::lb_linear(const Loaded& g, const std::string& name, const float* X, int T, float* Y) {
    bool first = true;
    for (const std::string o : {name, name + "R"}) {
        if (!g.has(o + ".U")) continue;
        const Mat U = g.mat(o + ".U"), V = g.mat(o + ".V");
        const float *u1 = g.f32(o + ".u1"), *vu = g.f32(o + ".vu"), *v2 = g.f32(o + ".v2");
        const int out = g.mat(o + ".u1").cols, rank = U.cols, in = V.cols;  // U, V rows may be padded to 16
        std::vector<float> a((size_t)T * in), h((size_t)T * rank), y((size_t)T * out);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < in; i++) a[(size_t)t * in + i] = X[(size_t)t * in + i] * v2[i];
        if (V.dt == DType::BIN1T) binmat_t(V, a.data(), T, h.data(), rank);
        else binmat(V, a.data(), T, h.data());
        for (int t = 0; t < T; t++)
            for (int i = 0; i < rank; i++) h[(size_t)t * rank + i] *= vu[i];
        if (U.dt == DType::BIN1T) binmat_t(U, h.data(), T, y.data(), out);
        else binmat(U, h.data(), T, y.data());
        for (int t = 0; t < T; t++)
            for (int i = 0; i < out; i++) {
                const float v = y[(size_t)t * out + i] * u1[i];
                Y[(size_t)t * out + i] = first ? v : Y[(size_t)t * out + i] + v;
            }
        first = false;
    }
}

void Engine::lb_linears(const Loaded& g, const std::vector<std::string>& names, const float* X, int T,
                        const std::vector<float*>& Ys) {
    struct J { int out; size_t yi; Mat U, V; const float *u1, *vu, *v2; std::vector<float> a, h, y; };
    std::vector<J> js;
    for (size_t n = 0; n < names.size(); n++)
        for (const std::string o : {names[n], names[n] + "R"}) {
            if (!g.has(o + ".U")) continue;
            J j{g.mat(o + ".u1").cols, n, g.mat(o + ".U"), g.mat(o + ".V"), g.f32(o + ".u1"), g.f32(o + ".vu"), g.f32(o + ".v2"), {}, {}, {}};
            j.a.resize((size_t)T * j.V.cols);
            j.h.resize((size_t)T * j.U.cols);
            j.y.resize((size_t)T * j.out);
            js.push_back(std::move(j));
        }
    if (js.empty() || js[0].U.dt != DType::BIN1T) {  // the fp32 kernel: one by one
        for (size_t n = 0; n < names.size(); n++) lb_linear(g, names[n], X, T, Ys[n]);
        return;
    }
    const int nj = (int)js.size();
    parallel_for(nj * T, [&](int i) {
        J& j = js[i / T];
        const int t = i % T, in = j.V.cols;
        for (int c = 0; c < in; c++) j.a[(size_t)t * in + c] = X[(size_t)t * in + c] * j.v2[c];
    });
    std::vector<BinJob> b(nj);
    for (int k = 0; k < nj; k++) b[k] = {js[k].V, js[k].a.data(), T, js[k].h.data(), js[k].U.cols};
    binmat_t_jobs(b.data(), nj);
    for (auto& j : js)
        for (int t = 0; t < T; t++)
            for (int r = 0; r < j.U.cols; r++) j.h[(size_t)t * j.U.cols + r] *= j.vu[r];
    for (int k = 0; k < nj; k++) b[k] = {js[k].U, js[k].h.data(), T, js[k].y.data(), js[k].out};
    binmat_t_jobs(b.data(), nj);
    parallel_for((int)names.size(), [&](int n) {
        bool first = true;
        for (auto& j : js) {
            if ((int)j.yi != n) continue;
            float* Y = Ys[n];
            for (size_t i = 0; i < (size_t)T * j.out; i++) {
                const float v = j.y[i] * j.u1[i % j.out];
                Y[i] = first ? v : Y[i] + v;
            }
            first = false;
        }
    });
}

void Engine::forward_lb(const std::vector<int>& tokens, int nlogits) {
    const Config& c = cfg_;
    const int T = (int)tokens.size(), D = c.hidden, hd = c.head_dim, KVH = c.kv_heads, QH = c.q_heads, G = QH / KVH;
    const int QD = QH * hd, KD = KVH * hd, I = c.inter, half = c.rot_dim / 2, base = pos_, ctx = pos_ + T;
    std::vector<float> x((size_t)T * D), h((size_t)T * D), y((size_t)T * D);
    std::vector<float> q((size_t)T * QD), k((size_t)T * KD), v((size_t)T * KD), att((size_t)T * QD);
    std::vector<float> gt((size_t)T * I), up((size_t)T * I);
    std::vector<float> qj((size_t)T * G * hd), oj((size_t)T * G * hd), inf((size_t)T * G * hd, INFINITY);  // sigmoid(inf) = 1: no gate
    std::vector<float> inv_freq(half);
    for (int i = 0; i < half; i++) inv_freq[i] = std::pow(c.rope_theta, -2.f * i / c.rot_dim);
    auto rope = [&](float* r, int pos) {
        for (int i = 0; i < half; i++) {
            const float ang = pos * inv_freq[i], cs = std::cos(ang), sn = std::sin(ang);
            const float x1 = r[i], x2 = r[i + half];
            r[i] = x1 * cs - x2 * sn;
            r[i + half] = x2 * cs + x1 * sn;
        }
    };
    const float scale = 1.f / std::sqrt((float)hd);
    for (int t = 0; t < T; t++) embed_row(tokens[t], &x[(size_t)t * D]);
    for (int l = 0; l < c.n_layers; l++) {
        if (on_layer) on_layer(l, c.n_layers);
        LoadedPtr g = file_->load("L" + std::to_string(l) + ".lb");
        auto& cache = kv_cache_[l];
        if (cache.capacity() < (size_t)ctx * KVH * 2 * hd) cache.reserve((size_t)std::max(ctx, c.max_context + 8) * KVH * 2 * hd);
        cache.resize((size_t)ctx * KVH * 2 * hd);
        {
            Timer tm(timing.gqa);
            h = x;
            for (int t = 0; t < T; t++) rmsnorm(&h[(size_t)t * D], g->f32("input_ln"), D, c.eps);
            lb_linears(*g, {"q", "k", "v"}, h.data(), T, {q.data(), k.data(), v.data()});
            const float *qn = g->f32("q_norm"), *kn = g->f32("k_norm");
            for (int t = 0; t < T; t++) {
                for (int hh = 0; hh < QH; hh++) {
                    float* r = &q[(size_t)t * QD + hh * hd];
                    rmsnorm(r, qn, hd, c.eps);
                    rope(r, base + t);
                }
                for (int j = 0; j < KVH; j++) {
                    float* kr = &k[(size_t)t * KD + j * hd];
                    rmsnorm(kr, kn, hd, c.eps);
                    rope(kr, base + t);
                    uint16_t* slot = &cache[(((size_t)(base + t) * KVH + j) * 2) * hd];
                    to_fp16(kr, slot, hd);
                    to_fp16(&v[(size_t)t * KD + j * hd], slot + hd, hd);
                }
            }
            for (int j = 0; j < KVH; j++) {  // this KV head's G query heads, as attend_shared wants them
                for (int t = 0; t < T; t++)
                    std::memcpy(&qj[(size_t)t * G * hd], &q[(size_t)t * QD + j * G * hd], (size_t)G * hd * 4);
                for (int t0 = 0; t0 < T; t0 += 16) {
                    const size_t at = (size_t)t0 * G * hd;
                    attend_shared(qj.data() + at, inf.data() + at, cache.data(), j, KVH, hd, std::min(16, T - t0), G, base + t0,
                                  scale, oj.data() + at, nullptr);
                }
                for (int t = 0; t < T; t++)
                    std::memcpy(&att[(size_t)t * QD + j * G * hd], &oj[(size_t)t * G * hd], (size_t)G * hd * 4);
            }
            lb_linears(*g, {"o"}, att.data(), T, {y.data()});
            for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
        }
        {
            Timer tm(timing.mlp);
            h = x;
            for (int t = 0; t < T; t++) rmsnorm(&h[(size_t)t * D], g->f32("post_ln"), D, c.eps);
            lb_linears(*g, {"gate", "up"}, h.data(), T, {gt.data(), up.data()});
            for (size_t i = 0; i < gt.size(); i++) gt[i] = gt[i] * sigmoidf_(gt[i]) * up[i];
            lb_linears(*g, {"down"}, gt.data(), T, {y.data()});
            for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
        }
    }
    pos_ += T;
    hidden_raw_ = x;
    hidden_ = x;
    Timer tm(timing.head);
    LoadedPtr fin = file_->load("final");
    for (int t = 0; t < T; t++) rmsnorm(&hidden_[(size_t)t * D], fin->f32("norm"), D, c.eps);
    last_tokens_ = tokens;
    nlogits = std::min(nlogits, T);
    lm_head(&hidden_[(size_t)(T - nlogits) * D], nlogits, /*final_norm=*/false);
}

// ------------------------------------------------------------------ layer-major prompt reading
// Research (book 17.20). Reading a long prompt chunk by chunk reads every expert that is
// not in memory once per chunk. Here all chunks of a group go through layer l before
// layer l + 1. Each chunk's attention runs exactly as in its own pass (the linear-attention
// state and the KV cache advance chunk by chunk, in order), and moe_qwen_pieces does each
// chunk's MoE exactly as moe_qwen would, but reads each expert once for all of them.
void Engine::forward_qwen_layers(const std::vector<int>& tokens, int chunk, int nlogits) {
    const Config& c = cfg_;
    const int T = (int)tokens.size(), D = c.hidden;
    if (pos_ + T > c.max_context)
        throw std::runtime_error("context limit reached (" + std::to_string(c.max_context) + " tokens)");
    std::vector<std::pair<int, int>> pieces;  // (offset, tokens)
    for (int o = 0; o < T; o += chunk) pieces.push_back({o, std::min(chunk, T - o)});
    for (auto& pc : pieces) {
        make_room(pos_ + pc.first + pc.second);  // as each chunk's own pass would
        if (c.qwen_moe) {  // expert use counts age once per chunk, as before (cache only)
            static const double fade = getenv("GLM_EXPERT_FADE") ? atof(getenv("GLM_EXPERT_FADE")) : 1.1;
            ec_inc_ *= fade;
            if (ec_inc_ > 1e12) {
                for (auto& kv : ec_freq_) kv.second /= ec_inc_;
                std::set<std::pair<double, std::string>> re;
                for (auto& e : ec_cached_) re.insert({ec_freq_[e.second], e.second});
                ec_cached_.swap(re);
                ec_inc_ = 1;
            }
        }
    }
    begin_pass();
    gpu::fvec x((size_t)T * D), h((size_t)T * D), y((size_t)T * D);  // GPU in place (17.32)
    for (int t = 0; t < T; t++) embed_row(tokens[t], &x[(size_t)t * D]);
    std::shared_future<LoadedPtr> next_common = file_->prefetch(Lq(0, "common"));
    for (int l = 0; l < c.n_layers; l++) {
        LoadedPtr common = file_->wait(next_common);
        if (l + 1 < c.n_layers) next_common = file_->prefetch(Lq(l + 1, "common"));
        if (on_layer) on_layer(l, c.n_layers);
        const std::string prefix = "L" + std::to_string(l) + ".";
        h = x;
        rms_rows(h.data(), common->f32("input_ln"), T, D, c.eps);
        std::fill(y.begin(), y.end(), 0.f);
        if (c.is_kda[l]) {  // all pieces in one call (book 17.32), in order
            Timer tm(timing.attn);
            Timer tl(timing.gdn_layer);
            attn_gdn_pieces(l, *common, h.data(), pieces, y.data());
        } else for (auto& pc : pieces) {
            const size_t o = (size_t)pc.first * D;
            Timer tm(timing.attn);
            {
                Timer tg(timing.gqa);
                attn_gqa(prefix, *common, &h[o], pc.second, &y[o], kv_cache_[l], pos_ + pc.first, pos_ + pc.first,
                         kt_cache_on() ? &kt_cache_[l] : nullptr);
            }
        }
        for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
        h = x;
        rms_rows(h.data(), common->f32("post_ln"), T, D, c.eps);
        std::fill(y.begin(), y.end(), 0.f);
        {
            Timer tm(timing.mlp);
            moe_qwen_pieces(prefix, *common, h.data(), pieces, y.data());
        }
        for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
        add_steer(l, x.data(), T);
        if (expert_predict && l + 1 < c.n_layers) {  // guesses for the next layer (reads only)
            const auto& pc = pieces.back();
            predict_experts(l + 1, *file_->wait(next_common), &x[(size_t)pc.first * D], pc.second);
        }
    }
    pos_ += T;
    // As after the last chunk's own pass: its hidden states feed the MTP drafter.
    // Book 17.34: the drafter may see more than the last piece (it was only the last piece:
    // 138 tokens of an 8,330-token prompt): the last mtp_prompt tokens, whose hidden states
    // are all still in x. Guesses only, so the text is the same.
    static const int mtp_prompt_env = getenv("GLM_MTP_PROMPT") ? atoi(getenv("GLM_MTP_PROMPT")) : -1;
    const int mtp_prompt_n = mtp_prompt_env >= 0 ? mtp_prompt_env : mtp_prompt;
    const auto& last = pieces.back();
    const int first = mtp_prompt_n > last.second ? std::max(0, T - mtp_prompt_n) : last.first;
    const int TL = T - first;
    hidden_raw_.assign(x.begin() + (size_t)first * D, x.end());
    hidden_ = hidden_raw_;
    Timer tm(timing.head);
    LoadedPtr fin = file_->load("final");
    for (int t = 0; t < TL; t++) rmsnorm(&hidden_[(size_t)t * D], fin->f32("norm"), D, c.eps);
    last_tokens_.assign(tokens.begin() + first, tokens.end());
    nlogits = std::min(nlogits, TL);
    lm_head(&hidden_[(size_t)(TL - nlogits) * D], nlogits, /*final_norm=*/false);
}

void Engine::moe_qwen_pieces(const std::string& prefix, const Loaded& common, const float* X,
                             const std::vector<std::pair<int, int>>& pieces, float* out) {
    const Config& c = cfg_;
    const int D = c.hidden, E = common.mat("router").rows, K = c.top_k, P = (int)pieces.size();
    const int Er = prefix == "mtp." ? E : std::min(E, c.n_experts);  // rows >= Er: empty experts (17.39)
    Clock::time_point tr0 = Clock::now();
    auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    // Routing, per piece, exactly as moe_qwen (router and shared gate over that piece's rows).
    std::vector<std::vector<std::vector<std::pair<int, float>>>> per(P, std::vector<std::vector<std::pair<int, float>>>(E));
    std::vector<std::vector<float>> sg(P);
    for (int p = 0; p < P; p++) {
        const int T = pieces[p].second;
        const float* Xp = X + (size_t)pieces[p].first * D;
        gpu::fvec logits((size_t)T * E);
        sg[p].resize(T);
        const Mat W[2] = {common.mat("router"), common.mat("shared_gate")};
        float* const Y[2] = {logits.data(), sg[p].data()};
        matmul_n(W, Y, 2, Xp, T);
        if (prefix != "mtp.") add_router_bias(prefix, logits.data(), T, E);
        // Each token's top K on all cores (the same steps per token), then the lists in
        // token order, as before (book 17.32).
        std::vector<int> topi((size_t)T * K);
        std::vector<float> topw((size_t)T * K);
        constexpr int kTok = 64;
        parallel_for((T + kTok - 1) / kTok, [&](int b) {
            std::vector<int> ix(E);
            for (int t = b * kTok; t < std::min(T, (b + 1) * kTok); t++) {
                float* s = &logits[(size_t)t * E];
                if (Er < E) zero_scores(s, E, Er, true);
                float mx = *std::max_element(s, s + E), sum = 0;
                for (int e = 0; e < E; e++) sum += (s[e] = std::exp(s[e] - mx));
                std::iota(ix.begin(), ix.end(), 0);
                std::partial_sort(ix.begin(), ix.begin() + K, ix.end(), [&](int a, int c) { return s[a] > s[c]; });
                int nz = 0;  // as moe_qwen (book 17.39)
                if (Er < E) for (int k = 0; k < K; k++) nz += ix[k] >= Er;
                const bool count_only = nz > 0 && zero_count_on();
                if (count_only) {
                    std::iota(ix.begin(), ix.begin() + Er, 0);
                    std::partial_sort(ix.begin(), ix.begin() + K, ix.begin() + Er, [&](int a, int c) { return s[a] > s[c]; });
                }
                float top = 0;
                for (int k = 0; k < K; k++) top += s[ix[k]];
                for (int k = 0; k < K; k++) {
                    topi[(size_t)t * K + k] = count_only && k >= K - nz ? E : ix[k];  // E: an empty slot
                    topw[(size_t)t * K + k] = s[ix[k]] / top;
                }
            }
        });
        for (int t = 0; t < T; t++)
            for (int k = 0; k < K; k++)
                if (topi[(size_t)t * K + k] < Er) per[p][topi[(size_t)t * K + k]].push_back({t, topw[(size_t)t * K + k]});
        if (on_route && prefix != "mtp.") on_route(std::atoi(prefix.c_str() + 1), topi.data(), T, K);
    }
    // Experts used by any piece, in ascending order; each read once.
    std::vector<int> used;
    for (int e = 0; e < E; e++) {
        bool any = false;
        for (int p = 0; p < P && !any; p++) any = !per[p][e].empty();
        if (!any) continue;
        used.push_back(e);
        const std::string n = prefix + "e" + std::to_string(e);
        moe_stats.lookups++;
        if (file_->pinned(n)) moe_stats.cached++;
        else if (std::find(hinted_.begin(), hinted_.end(), n) != hinted_.end()) moe_stats.predicted_used++;
    }
    timing.moe_route += since(tr0);
    std::vector<std::string> names{prefix + "shared"};
    for (int e : used) names.push_back(prefix + "e" + std::to_string(e));
    Stream st(*file_, names, opt_.prefetch_depth);
    // Book 17.33: one job per expert for all pieces (its tokens by global row, pieces in order)
    // instead of one per (expert, piece): about P times fewer, fuller GPU dispatches. Each row's
    // product depends only on its own input and each row still gets its experts in the same
    // order: the same output. px[P] is the whole prompt as one piece. GLM_MOE_MERGE=0: as before.
    static const bool merge_env = !(getenv("GLM_MOE_MERGE") && getenv("GLM_MOE_MERGE")[0] == '0');
    const bool merge = merge_env && P > 1;
    std::vector<std::pair<int, int>> px = pieces;
    px.push_back({0, pieces.back().first + pieces.back().second});
    std::vector<std::vector<std::pair<int, float>>> mt;
    // Only pieces that already went to the GPU (>= min_tokens rows for this expert) are merged;
    // smaller ones stay separate CPU jobs, so every row is computed where it was before.
    auto merged_piece = [&](int p, int e) { return !gpu::enabled || (int)per[p][e].size() >= gpu::min_tokens; };
    if (merge) {
        mt.resize(E);
        for (int e : used)
            for (int p = 0; p < P; p++)
                if (merged_piece(p, e))
                    for (const auto& tw : per[p][e]) mt[e].push_back({pieces[p].first + tw.first, tw.second});
        sg.emplace_back();
        for (int p = 0; p < P; p++) sg.back().insert(sg.back().end(), sg[p].begin(), sg[p].end());
    }
    const float lim = c.swiglu_limit;
    // One (expert, piece) job list: gate/up, SwiGLU, down. `toks` null = the shared expert
    // (all of the piece's rows, as moe_qwen's slot 0).
    struct Job { LoadedPtr g; int p; const std::vector<std::pair<int, float>>* toks; gpu::fvec x, ga, up, y; int nt; };
    // Book 17.32: the gathers and SwiGLU run per job on all cores (each job's own buffers,
    // the same operations per element: same results); serial when GLM_PROMPT_SERIAL=1.
    static const bool serial = getenv("GLM_PROMPT_SERIAL") && getenv("GLM_PROMPT_SERIAL")[0] == '1';
    auto each = [&](int n, auto&& f) {
        if (serial || n < 2) for (int i = 0; i < n; i++) f(i);
        else parallel_for(n, [&](int i) { f(i); });
    };
    // Book 17.33: gate and up are stored back to back (same type and shape), so they are one
    // matrix of twice the rows: one job writing [gate | up] per token instead of two (half the
    // dispatches, fuller tiles; each row the same product). SwiGLU reads the two halves.
    // GLM_MOE_FUSE=0: two jobs as before.
    static const bool fuse_env = !(getenv("GLM_MOE_FUSE") && getenv("GLM_MOE_FUSE")[0] == '0');
    auto fused = [&](const Job& j, Mat* f) {
        const Mat gm = j.g->mat("gate"), um = j.g->mat("up");
        if (!fuse_env || gm.dt != um.dt || gm.rows != um.rows || gm.cols != um.cols ||
            um.data != gm.data + (size_t)gm.rows * row_bytes(gm.dt, gm.cols))
            return false;
        if (f) *f = Mat{gm.dt, gm.rows * 2, gm.cols, gm.data};
        return true;
    };
    auto alloc_gu = [&](Job& j) {
        const int ff = j.g->mat("gate").rows;
        j.ga.resize((size_t)j.nt * ff);
        j.up.resize((size_t)j.nt * ff * (fused(j, nullptr) ? 2 : 1));  // fused: [gate | up] per token
    };
    auto push_gu = [&](std::vector<MatJob>& mj, Job& j, const float* in) {
        Mat f;
        if (fused(j, &f)) mj.push_back({f, in, j.nt, j.up.data()});
        else {
            mj.push_back({j.g->mat("gate"), in, j.nt, j.ga.data()});
            mj.push_back({j.g->mat("up"), in, j.nt, j.up.data()});
        }
    };
    auto swiglu = [&](Job& j) {
        if (fused(j, nullptr)) {
            const size_t ff = j.ga.size() / j.nt;
            for (int t = 0; t < j.nt; t++)
                for (size_t i = 0; i < ff; i++) {
                    float gv = j.up[(size_t)t * 2 * ff + i], uv = j.up[(size_t)t * 2 * ff + ff + i];
                    if (lim > 0) { gv = std::min(gv, lim); uv = std::clamp(uv, -lim, lim); }
                    j.ga[(size_t)t * ff + i] = siluf_(gv) * uv;
                }
            return;
        }
        for (size_t i = 0; i < j.ga.size(); i++) {
            float gv = j.ga[i], uv = j.up[i];
            if (lim > 0) { gv = std::min(gv, lim); uv = std::clamp(uv, -lim, lim); }
            j.ga[i] = siluf_(gv) * uv;
        }
    };
    auto compute = [&](std::vector<Job>& jobs) {
        std::vector<MatJob> mj;
        for (auto& j : jobs) {  // allocations stay serial (the pool's order)
            if (j.toks) j.x.resize((size_t)j.nt * D);
            alloc_gu(j);
            j.y.resize((size_t)j.nt * D);
        }
        each((int)jobs.size(), [&](int k) {
            Job& j = jobs[k];
            if (!j.toks) return;
            const float* Xp = X + (size_t)px[j.p].first * D;
            for (int t = 0; t < j.nt; t++) std::memcpy(&j.x[(size_t)t * D], Xp + (size_t)(*j.toks)[t].first * D, (size_t)D * 4);
        });
        for (auto& j : jobs) push_gu(mj, j, j.toks ? j.x.data() : X + (size_t)px[j.p].first * D);
        matmul_jobs(mj.data(), (int)mj.size());
        mj.clear();
        each((int)jobs.size(), [&](int k) { swiglu(jobs[k]); });
        for (auto& j : jobs) mj.push_back({j.g->mat("down"), j.ga.data(), j.nt, j.y.data()});
        matmul_jobs(mj.data(), (int)mj.size());
    };
    // Adds each job's rows into `out` in job order. Split by columns (slices of 128, a
    // multiple of axpy's 4 lanes) across cores: every element gets the same adds in the
    // same order as the serial loop.
    auto scatter = [&](std::vector<Job>& jobs, bool shared) {
        constexpr int kSlice = 128;
        const int ns = D % kSlice == 0 && !serial ? D / kSlice : 1, w = D / ns;
        each(ns, [&](int si) {
            const int d0 = si * w;
            for (auto& j : jobs) {
                float* op = out + (size_t)px[j.p].first * D + d0;
                if (shared)
                    for (int t = 0; t < j.nt; t++) axpy(sigmoidf_(sg[j.p][t]), &j.y[(size_t)t * D + d0], op + (size_t)t * D, w);
                else
                    for (int t = 0; t < j.nt; t++) axpy((*j.toks)[t].second, &j.y[(size_t)t * D + d0], op + (size_t)(*j.toks)[t].first * D, w);
            }
        });
    };
    // Shared expert first (each token: shared, then experts in ascending order, as moe_qwen).
    {
        LoadedPtr g = st.next();
        timing.moe_bytes_resident += (double)g->size();
        std::vector<Job> jobs;
        if (merge) jobs.push_back({g, P, nullptr, {}, {}, {}, {}, px[P].second});
        else
            for (int p = 0; p < P; p++) jobs.push_back({g, p, nullptr, {}, {}, {}, {}, pieces[p].second});
        const Clock::time_point tm = Clock::now();
        compute(jobs);
        timing.moe_resident += since(tm);
        scatter(jobs, true);
    }
    static const bool pipeline = !(getenv("GLM_MOE_PIPELINE") && getenv("GLM_MOE_PIPELINE")[0] == '0');
    // Experts per group: 8 when groups overlap (three alive at once; 16 only added memory,
    // book 17.32), else 16 (book 17.19). GLM_MOE_GROUP overrides.
    static const int env_group = getenv("GLM_MOE_GROUP") ? atoi(getenv("GLM_MOE_GROUP")) : 0;
    const size_t kGroup = env_group > 0 ? (size_t)env_group : (pipeline && gpu::enabled) ? 8 : 16;
    // The experts of group [g0, g1): read (or found in memory), their jobs listed.
    auto collect = [&](size_t g0, std::vector<Job>& jobs) {
        const size_t g1 = std::min(used.size(), g0 + kGroup);
        for (size_t i = g0; i < g1; i++) {
            const Clock::time_point tw = Clock::now();
            LoadedPtr g = st.next();
            const double w = since(tw);
            timing.moe_wait += w;
            file_->stats.wait_ns += (uint64_t)(w * 1e9);
            if (cold_bits()) requant_cold(*g);
            const std::string& n = names[1 + i];
            (file_->pinned(n) ? timing.moe_bytes_resident : timing.moe_bytes_streamed) += (double)g->size();
            if (expert_cache) expert_used(n, g);
            if (merge && !mt[used[i]].empty()) jobs.push_back({g, P, &mt[used[i]], {}, {}, {}, {}, (int)mt[used[i]].size()});
            for (int p = 0; p < P; p++)
                if (!per[p][used[i]].empty() && !(merge && merged_piece(p, used[i])))
                    jobs.push_back({g, p, &per[p][used[i]], {}, {}, {}, {}, (int)per[p][used[i]].size()});
        }
    };
    if (!pipeline || !gpu::enabled) {
        for (size_t g0 = 0; g0 < used.size(); g0 += kGroup) {
            std::vector<Job> jobs;
            collect(g0, jobs);
            const Clock::time_point tm = Clock::now();
            compute(jobs);
            timing.moe_streamed += since(tm);
            scatter(jobs, false);  // jobs are in ascending expert order
        }
    } else {
        // Book 17.32: the GPU's matmuls of one group run while the CPU reads and gathers the
        // next group, applies SwiGLU, and adds the group before into `out`. Each group's
        // jobs, kernels and SwiGLU are as above, and the groups are added in the same order:
        // the same output. GPU queue: gate/up of g+1, then down of g, ...
        struct Group { std::vector<Job> jobs; PendingJobs gu, dn; };
        const size_t ng = (used.size() + kGroup - 1) / kGroup;
        std::vector<Group> G(ng);
        const Clock::time_point tm = Clock::now();
        const double wait0 = timing.moe_wait;
        auto start_gu = [&](Group& gr) {
            collect((size_t)(&gr - G.data()) * kGroup, gr.jobs);
            for (auto& j : gr.jobs) {  // allocations stay serial (the pool's order)
                if (j.toks) j.x.resize((size_t)j.nt * D);
                alloc_gu(j);
            }
            each((int)gr.jobs.size(), [&](int k) {
                Job& j = gr.jobs[k];
                const float* Xp = X + (size_t)px[j.p].first * D;
                for (int t = 0; t < j.nt; t++) std::memcpy(&j.x[(size_t)t * D], Xp + (size_t)(*j.toks)[t].first * D, (size_t)D * 4);
            });
            std::vector<MatJob> mj;
            for (auto& j : gr.jobs) push_gu(mj, j, j.x.data());
            matmul_jobs_start(mj.data(), (int)mj.size(), gr.gu);
        };
        auto start_dn = [&](Group& gr) {
            matmul_jobs_finish(gr.gu);
            for (auto& j : gr.jobs) gpu::fvec().swap(j.x);
            each((int)gr.jobs.size(), [&](int k) { swiglu(gr.jobs[k]); });
            std::vector<MatJob> mj;
            for (auto& j : gr.jobs) {
                gpu::fvec().swap(j.up);
                j.y.resize((size_t)j.nt * D);
                mj.push_back({j.g->mat("down"), j.ga.data(), j.nt, j.y.data()});
            }
            matmul_jobs_start(mj.data(), (int)mj.size(), gr.dn);
        };
        auto add = [&](Group& gr) {
            matmul_jobs_finish(gr.dn);
            scatter(gr.jobs, false);
            std::vector<Job>().swap(gr.jobs);
        };
        if (ng) start_gu(G[0]);
        for (size_t g = 0; g < ng; g++) {
            if (g + 1 < ng) start_gu(G[g + 1]);
            start_dn(G[g]);
            if (g > 0) add(G[g - 1]);
        }
        if (ng) add(G[ng - 1]);
        timing.moe_streamed += since(tm) - (timing.moe_wait - wait0);
    }
    if (!hinted_.empty()) {
        file_->unhint(hinted_);
        hinted_.clear();
    }
}

// ------------------------------------------------------------------ MTP draft head
// mtp(h_p, x_{p+1}) predicts x_{p+2}:  fc([norm(emb(x_{p+1})), norm(h_p)]) -> one
// full-attention decoder layer (own KV cache) -> norm -> shared lm_head.
int Engine::mtp_draft(const float* H, const std::vector<int>& next, int rope0, float* h_out, float* p_out) {
    const Config& c = cfg_;
    const int T = (int)next.size(), D = c.hidden;
    LoadedPtr mc = file_->load("mtp.common");
    std::vector<float> cat((size_t)T * 2 * D), x((size_t)T * D), h((size_t)T * D), y((size_t)T * D);
    for (int t = 0; t < T; t++) {
        float* e = &cat[(size_t)t * 2 * D];
        embed_row(next[t], e);
        rmsnorm(e, mc->f32("pre_fc_norm_embedding"), D, c.eps);
        std::memcpy(e + D, H + (size_t)t * D, (size_t)D * 4);
        rmsnorm(e + D, mc->f32("pre_fc_norm_hidden"), D, c.eps);
    }
    matmul(mc->mat("fc"), cat.data(), T, x.data());
    h = x;
    for (int t = 0; t < T; t++) rmsnorm(&h[(size_t)t * D], mc->f32("input_ln"), D, c.eps);
    std::fill(y.begin(), y.end(), 0.f);
    // Book 17.34: guess the MTP layer's experts from its input (as each main layer guesses the
    // next one's) and read the missing ones while its attention runs. Guesses only.
    static const bool mtp_predict = getenv("GLM_MTP_PREDICT") && getenv("GLM_MTP_PREDICT")[0] == '1';
    if (mtp_predict && c.qwen_moe && expert_predict) predict_experts_p("mtp.", *mc, &x[(size_t)(T - 1) * D], 1);
    attn_gqa("mtp.", *mc, h.data(), T, y.data(), mtp_cache_, mtp_count_, rope0, kt_cache_on() ? &mtp_kt_ : nullptr);
    mtp_count_ += T;
    for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
    // Book 17.34: only the last row's output feeds the head; the rows before it were needed
    // for their keys and values (now in mtp_cache_). So the MLP / experts run on the last row
    // alone: the experts of the other rows are not read. Guesses only change speed.
    static const bool last_only = !(getenv("GLM_MTP_LAST") && getenv("GLM_MTP_LAST")[0] == '0');
    const int r0 = last_only ? T - 1 : 0, TR = T - r0;
    h = x;
    for (int t = r0; t < T; t++) rmsnorm(&h[(size_t)t * D], mc->f32("post_ln"), D, c.eps);
    std::fill(y.begin(), y.end(), 0.f);
    if (c.qwen_moe) moe_qwen("mtp.", *mc, &h[(size_t)r0 * D], TR, &y[(size_t)r0 * D]);
    else mlp_sliced("mtp.", &h[(size_t)r0 * D], TR, &y[(size_t)r0 * D]);
    for (size_t i = (size_t)r0 * D; i < x.size(); i++) x[i] += y[i];
    float* last = &x[(size_t)(T - 1) * D];
    rmsnorm(last, mc->f32("norm"), D, c.eps);
    if (h_out) std::memcpy(h_out, last, (size_t)D * 4);
    float p = 0;
    const int best = draft_head(last, &p);
    if (p_out) *p_out = p;
    return best;
}

int Engine::draft_head(const float* h, float* p_out) {
    const Config& c = cfg_;
    std::vector<int> chunks;
    static const int widen_env = getenv("GLM_DRAFT_WIDEN") ? atoi(getenv("GLM_DRAFT_WIDEN")) : -1;
    const int widen = widen_env >= 0 ? widen_env : draft_widen;
    const bool widened = draft_chunks > 0 && draft_chunks < c.lm_chunks - 1 && widen > 0 && widen_count_ >= widen;
    widened_ += widened;
    if (!draft_vocab_.empty() && !(widen > 0 && widen_count_ >= widen)) {  // book 17.40: the token list
        std::vector<float> v(draft_vocab_mat_.rows);
        matmul(draft_vocab_mat_, h, 1, v.data());
        int b = 0;
        for (int r = 1; r < (int)v.size(); r++)
            if (v[r] > v[b]) b = r;
        double sm = 0;
        for (float x : v) sm += std::exp((double)x - v[b]);
        if (p_out) *p_out = sm > 0 ? (float)(1.0 / sm) : 0.f;
        return draft_vocab_[b];
    }
    if (!draft_vocab_.empty()) widened_ += !widened;  // the list's own widening
    if (draft_chunks <= 0 || draft_chunks >= c.lm_chunks - 1 || widened || !draft_vocab_.empty()) {
        for (int i = 0; i < c.lm_chunks; i++) chunks.push_back(i);
    } else {
        for (int i = 0; i < draft_chunks; i++) chunks.push_back(i);
        chunks.push_back(c.lm_chunks - 1);  // special tokens (end of turn, think tags) live at the top
    }
    std::vector<std::string> names;
    for (int i : chunks) names.push_back("lm_head.c" + std::to_string(i));
    // Book 17.32: all chunks in memory: their products in one parallel section (the same
    // kernel per row), then the same online softmax in chunk order.
    static const bool batched = !(getenv("GLM_HEAD_BATCH") && getenv("GLM_HEAD_BATCH")[0] == '0');
    std::vector<LoadedPtr> gs;
    for (size_t k = 0; batched && k < names.size(); k++) {
        LoadedPtr g = file_->pinned_ptr(names[k]);
        if (!g) { gs.clear(); break; }
        gs.push_back(std::move(g));
    }
    std::vector<std::vector<float>> tmps;
    if (!gs.empty()) {
        tmps.resize(gs.size());
        std::vector<MatJob> jobs;
        for (size_t k = 0; k < gs.size(); k++) {
            Mat w = gs[k]->mat("w");
            tmps[k].resize(w.rows);
            jobs.push_back({w, h, 1, tmps[k].data()});
        }
        matmul_jobs(jobs.data(), (int)jobs.size());
    }
    Stream st(*file_, gs.empty() ? names : std::vector<std::string>{}, 4);
    std::vector<float> tmp;
    int best = -1;
    float mx = -INFINITY;
    double sum = 0;  // online softmax over the draft vocabulary
    // Book 17.34: chunks in memory: each chunk's max, argmax and sum in parallel, merged in
    // chunk order (the sum's rounding differs, which only moves the guess's confidence).
    static const bool psoft = !(getenv("GLM_HEAD_PSOFT") && getenv("GLM_HEAD_PSOFT")[0] == '0');
    if (psoft && !gs.empty()) {
        const int n = (int)chunks.size();
        std::vector<float> cmx(n, -INFINITY);
        std::vector<double> csum(n, 0);
        std::vector<int> cbest(n, -1);
        parallel_for(n, [&](int k) {
            const float* v = tmps[k].data();
            const int R = (int)tmps[k].size();
            float m = -INFINITY;
            int b = -1;
            for (int r = 0; r < R; r++)
                if (v[r] > m) { m = v[r]; b = r; }
            double sm = 0;
            for (int r = 0; r < R; r++) sm += std::exp((double)v[r] - m);
            cmx[k] = m; csum[k] = sm; cbest[k] = chunks[k] * c.lm_chunk_rows + b;
        });
        for (int k = 0; k < n; k++)
            if (cmx[k] > mx) { mx = cmx[k]; best = cbest[k]; }
        for (int k = 0; k < n; k++) sum += csum[k] * std::exp((double)cmx[k] - mx);
        chunks.clear();  // done: skip the serial loop
    }
    for (size_t k = 0; k < chunks.size(); k++) {
        const int i = chunks[k];
        Mat w;
        if (!gs.empty()) {
            w = gs[k]->mat("w");
            tmp.swap(tmps[k]);
        } else {
            LoadedPtr g = st.next();
            w = g->mat("w");
            tmp.resize(w.rows);
            matmul(w, h, 1, tmp.data());
        }
        for (int r = 0; r < w.rows; r++) {
            const float v = tmp[r];
            if (v > mx) {
                sum = sum * std::exp((double)mx - v) + 1;
                mx = v;
                best = i * c.lm_chunk_rows + r;
            } else {
                sum += std::exp((double)v - mx);
            }
        }
    }
    if (p_out) *p_out = sum > 0 ? (float)(1.0 / sum) : 0.f;
    return best;
}

// ------------------------------------------------------------------ read-ahead plan
// Every main-model pass reads the same groups in the same order (only MoE experts
// depend on the tokens), so the next pass can be read while this one finishes and
// the MTP drafts. Pinned groups and routed experts are not planned.
std::vector<std::string> Engine::pass_groups() const {
    const Config& c = cfg_;
    if (c.littlebit) return {};  // one small group per layer, all pinned (book 17.36)
    std::vector<std::string> n;
    for (int l = 0; l < c.n_layers; l++) {
        n.push_back(Lq(l, "common"));
        const int heads = c.is_kda[l] ? c.gdn_k_heads : c.kv_heads;
        for (int j = 0; j < heads; j++) n.push_back(Lq(l, "h" + std::to_string(j)));
        if (c.qwen_moe) n.push_back(Lq(l, "shared"));
        else
            for (int s = 0; s < c.mlp_slices; s++) n.push_back(Lq(l, "m" + std::to_string(s)));
    }
    n.push_back("final");
    for (int i = 0; i < c.lm_chunks; i++) n.push_back("lm_head.c" + std::to_string(i));
    std::vector<std::string> out;
    for (auto& s : n)
        if (!file_->pinned(s)) out.push_back(std::move(s));
    return out;
}

void Engine::begin_pass() {
    if (file_->readahead() == 0) return;
    pass_seq_++;
    file_->drop_plan(pass_seq_);  // leftovers of a pass that ended differently than planned
    const std::vector<std::string> names = pass_groups();
    if (!file_->plan_has_pass(pass_seq_)) file_->plan(names, pass_seq_);
    file_->plan(names, pass_seq_ + 1);
}

// ------------------------------------------------------------------ MoE expert cache
void Engine::expert_evict_one() {
    auto it = ec_cached_.begin();
    if (it == ec_cached_.end()) return;
    const size_t sz = file_->group(it->second).size;
    file_->unpin(it->second);
    ec_bytes_ -= std::min(ec_bytes_, sz);
    ec_cached_.erase(it);
}

void Engine::expert_used(const std::string& name, const LoadedPtr& g) {
    if (pin_budget_ == 0) return;
    double& f = ec_freq_[name];
    const bool cached = file_->pinned(name);
    if (cached && ec_mapped_.count(name)) {  // mapped at load: stays, only counted
        f += ec_inc_;
        return;
    }
    if (cached) ec_cached_.erase({f, name});
    f += ec_inc_;
    if (cached) {
        ec_cached_.insert({f, name});
        return;
    }
    // Room = budget minus fixed pins, other cached experts and the KV cache (+ slack).
    const size_t kv = kv_bytes(pos_ + 256), sz = g->size();
    const size_t limit = pin_budget_ > kv ? pin_budget_ - kv : 0;
    while (budget_bytes() + sz > limit && !ec_cached_.empty() && ec_cached_.begin()->first < f) expert_evict_one();
    if (budget_bytes() + sz > limit) return;
    file_->pin_loaded(name, g);  // keeps the buffer just read: no second read
    ec_cached_.insert({f, name});
    ec_bytes_ += sz;
}

void Engine::predict_experts(int l, const Loaded& nc, const float* x, int T) {
    predict_experts_p("L" + std::to_string(l) + ".", nc, x, T);
}

void Engine::predict_experts_p(const std::string& layer, const Loaded& nc, const float* x, int T) {
    const Config& c = cfg_;
    const int D = c.hidden, E = nc.mat("router").rows, K = c.top_k;
    std::vector<float> h(x, x + (size_t)T * D), logits((size_t)T * E);
    for (int t = 0; t < T; t++) rmsnorm(&h[(size_t)t * D], nc.f32("post_ln"), D, c.eps);
    matmul(nc.mat("router"), h.data(), T, logits.data());
    add_router_bias(layer, logits.data(), T, E);  // guess the edited model's experts
    if (route_dump) dump_guess_ = logits;
    std::vector<int> idx(E);
    for (int t = 0; t < T; t++) {
        const float* s = &logits[(size_t)t * E];
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return s[a] > s[b]; });
        // Only the guesses the predictor is fairly sure of: a wrong guess is a wasted read.
        const float keep = s[idx[0]] - expert_predict_margin;
        for (int k = 0; k < K && s[idx[k]] >= keep; k++) {
            if (idx[k] >= c.n_experts) continue;  // an empty expert (17.39): nothing to read
            std::string n = layer + "e" + std::to_string(idx[k]);
            if (std::find(hinted_.begin(), hinted_.end(), n) != hinted_.end() || file_->pinned(n)) continue;
            file_->hint(n);
            hinted_.push_back(std::move(n));
            moe_stats.predicted++;
        }
    }
}

void Engine::dump_layer(int l, const float* x, int T) {
    const Config& c = cfg_;
    const int D = c.hidden, K = c.top_k, E = c.n_experts;
    const int32_t hdr[5] = {l, T, D, K, E};
    std::fwrite(hdr, sizeof hdr, 1, route_dump);
    std::fwrite(dump_routes_.data(), 2, (size_t)T * K, route_dump);
    std::vector<__fp16> h((size_t)T * D);
    for (size_t i = 0; i < h.size(); i++) h[i] = (__fp16)x[i];
    std::fwrite(h.data(), 2, h.size(), route_dump);
    std::vector<__fp16> g((size_t)T * E, (__fp16)0.f);
    if (l + 1 < c.n_layers && dump_guess_.size() == g.size())
        for (size_t i = 0; i < g.size(); i++) g[i] = (__fp16)dump_guess_[i];
    std::fwrite(g.data(), 2, g.size(), route_dump);
    dump_guess_.clear();
}

}  // namespace glm
