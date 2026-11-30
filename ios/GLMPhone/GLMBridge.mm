#import "GLMBridge.h"
#include <unistd.h>
#import <JavaScriptCore/JavaScriptCore.h>

#include "glm_engine.h"
#include "gpu.h"
#import <UIKit/UIKit.h>

#include <atomic>
#include <climits>
#include <chrono>
#include <dlfcn.h>
#include <os/proc.h>
#include <memory>
#include <string>
#include <mach/mach.h>
#include <pthread/qos.h>
#include <sys/resource.h>
#include <functional>
#include <sys/sysctl.h>
#include <sys/stat.h>

// CPU energy billed to this task so far, in joules (flash and DRAM not included), from
// the task's own power info (`task_energy`, nanojoules, Apple silicon). Unlike
// proc_pid_rusage, which the iOS sandbox answers with zeros, a task may always ask
// about itself. 0 when unavailable.
static double cpu_joules() {
    task_power_info_v2_data_t p{};
    mach_msg_type_number_t n = TASK_POWER_INFO_V2_COUNT;
    if (task_info(mach_task_self(), TASK_POWER_INFO_V2, (task_info_t)&p, &n) != KERN_SUCCESS) return 0;
#if defined(__arm64__)
    return p.task_energy / 1e9;
#else
    return 0;
#endif
}

// Battery saver (see powerSaving): draft only when the MTP head is quite sure. Same
// output and tokens per pass on the Mac, fewer drafted tokens thrown away. Utility-QoS
// I/O threads made no clear difference. Capping the compute threads
// (glm::set_compute_threads) cost energy on the 27B but helped the MoE on the Mac (book
// 10.9), so it stays off until it has been measured on a phone.
static const float kSaverDraftCut = 0.5f;
// MoE: draft only while the MTP head's confidence that every guess so far is right stays
// above 0.7. Mac, 35B: up to 5% faster and 11-16% less CPU energy than the default 0.3, the
// same text (book 17.24).
static const float kMoEDraftCut = 0.7f;

// Performance cores (hw.perflevel0); 0 if unknown.
static int performance_cores() {
    int n = 0;
    size_t len = sizeof n;
    return sysctlbyname("hw.perflevel0.logicalcpu", &n, &len, nullptr, 0) == 0 ? n : 0;
}

// Below this, a model that doesn't fit streams most of every token from flash: warn.
static const size_t kLowBudget = (size_t)2.5e9;
static const size_t kPinCap = (size_t)7e9;

// Length of the longest prefix of `s` that is complete UTF-8.
static size_t valid_utf8_prefix(const std::string &s) {
    size_t i = 0, ok = 0;
    while (i < s.size()) {
        unsigned char c = s[i];
        size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        if (i + n > s.size()) break;
        i += n;
        ok = i;
    }
    return ok;
}

@implementation GLMBridge {
    std::unique_ptr<glm::Engine> _engine;
    dispatch_queue_t _queue;
    std::atomic<bool> _cancel;
    size_t _pinned;
    std::atomic<int> _draftLength;
    std::atomic<bool> _powerSaving;
    float _draftCut;
    BOOL _moe;
    BOOL _lowMemory;
    BOOL _fastMode, _prefillLayers, _fasterMath, _gpuAttention, _gpuMatrixUnits, _measureGuessCost, _fewerExperts, _efficiencyCores;
    size_t _reserve, _modelBytes;
    std::string _expertStats;  // MoE: expert use counts across sessions
    BOOL _useGPU;
    BOOL _gpuAvailable;
    BOOL _inBackground;
    id _bgObserver, _fgObserver, _memObserver;
}

- (nullable instancetype)initWithPath:(NSString *)path
                         mappedMemory:(BOOL)mappedMemory
                             progress:(nullable void (^)(double))progress
                                error:(NSError **)error {
    if (!(self = [super init])) return nil;
    try {
        // Keep as much of the model in RAM as iOS allows (minus headroom for the
        // recurrent state, its rollback copy, I/O buffers, the Linux sandbox and the UI);
        // stream the rest past the page cache so it can't evict what's pinned.
        size_t avail = os_proc_available_memory();  // 0 on the simulator
        // GPU: shader + reusable buffers for weights / activations of a prompt (~0.4 GB).
        // MPS matmuls (book 17.30): bit-identical, but on the iPhone 17 Pro's GPU 39% slower
        // than the own kernel (GPU busy 137.7 vs 99.0 s for the same 12.8k prompt): off.
        glm::gpu::mps_matmul = false;
        _gpuAvailable = glm::gpu::init();
        _useGPU = _gpuAvailable;
        glm::gpu::enabled = _useGPU;
        // Plus the read-ahead window: streamed weights read ahead of the compute.
        glm::EngineOptions opt;
        const size_t reserve = (size_t)(_gpuAvailable ? 2.0e9 : 1.6e9) + opt.readahead_bytes, cap = kPinCap;
        _reserve = reserve;
        size_t budget = avail > reserve ? std::min(avail - reserve, cap) : 0;
        // Simulator tests: GLM_PIN_GB reproduces the phone's pinning (the simulator reports 0 available).
        if (const char *g = getenv("GLM_PIN_GB")) budget = (size_t)(atof(g) * 1e9);
        opt.io_threads = 6;
        opt.prefetch_depth = 8;
        opt.no_cache = budget > 0;
        // 32k tokens of context. The pin budget also covers the (fp16) KV cache: as a
        // chat grows, the least valuable pinned weights are released to make room.
        opt.max_context = 32768;
        if (const char *c = getenv("GLM_MAX_CONTEXT")) opt.max_context = atoi(c);  // UI tests: a chat that fills up fast
        _engine = std::make_unique<glm::Engine>(path.UTF8String, opt);
        _draftCut = _engine->draft_cut;
        _moe = _engine->config().qwen_moe;
        if (_moe) _draftCut = kMoEDraftCut;
        struct stat st {};
        _modelBytes = stat(path.UTF8String, &st) == 0 ? (size_t)st.st_size : 0;  // follows symlinks (seeded test models)
        size_t map_budget = 0;
        if (_moe) {
            // Drafts score only the 16 most common vocabulary chunks (+ special tokens):
            // the same drafts get accepted on the MoE, for ~30% less drafting work.
            _engine->draft_chunks = 16;
            // Book 17.34: other languages (Romanian: 13% of tokens past those chunks) guess
            // over the whole vocabulary while >= 3 of the last 256 tokens fall outside them.
            _engine->draft_widen = 3;
            // Book 17.40: better still, guesses over the 32,768 tokens this model writes most
            // (ranked on 10,000 of its own replies, Romanian included; 97% of their tokens): a
            // third cheaper per guess than the 16 chunks and more often right (Mac: 8% faster in
            // English, 13% in Romanian, same text). ~41 MB for the copied rows. About 7 of 256
            // tokens fall outside it even in English, so widening waits for 32 (other scripts).
            if (NSString *vp = [[NSBundle mainBundle] pathForResource:@"draft_vocab_qwen" ofType:@"bin"];
                vp && _engine->config().vocab == 248320) {
                NSData *vd = [NSData dataWithContentsOfFile:vp];
                std::vector<int> ids(vd.length / 4);
                std::memcpy(ids.data(), vd.bytes, ids.size() * 4);
                _engine->set_draft_vocab(ids);
                _engine->draft_widen = 32;
            }
            // Book 17.34: verify only the guesses worth their measured cost on this phone.
            _engine->draft_evict = true;
            // Book 17.34: guesses skip weak MTP experts that are not in memory (no flash wait).
            _engine->mtp_skip_weak = 0.1f;
            // Book 17.34: the drafter sees the prompt's last 2,048 tokens (it saw only the last
            // piece), and attends over at most its last 4,096 positions in a long chat.
            _engine->mtp_prompt = 2048;
            _engine->mtp_window = 4096;
            // The MoE reads its experts in small pieces; mark the app's reads important so
            // iOS doesn't throttle them while the screen is off (replies kept going in the
            // background read flash at about half speed).
            setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_PROCESS, IOPOL_IMPORTANT);
            // Start the expert cache with the experts this phone's chats used most.
            NSURL *dir = [NSFileManager.defaultManager URLsForDirectory:NSApplicationSupportDirectory inDomains:NSUserDomainMask][0];
            _expertStats = [dir URLByAppendingPathComponent:[@"experts-" stringByAppendingString:path.lastPathComponent]].path.UTF8String;
            _engine->load_expert_stats(_expertStats);
            // Experimental: pin as read-only file mappings. Clean file pages are not part of
            // the app's footprint, so on top of the footprint budget (which then keeps the KV
            // cache and the adaptive expert cache) map what physical RAM can hold besides the
            // app and ~3 GB for iOS. iOS may drop mapped pages under pressure; they are then
            // read again from flash on use.
            const size_t phys = (size_t)NSProcessInfo.processInfo.physicalMemory;
            // "Map 3 GB" (experimental): leave iOS 3 GB instead of 4 (2 GB mapped -> 3 GB on a
            // 12 GB iPhone; the phone kept all 2 GB resident, book 17.23).
            // Leave iOS (itself and other apps' minimum) 3 GB: mapping 3 GB was faster than
            // 2 GB and iOS kept it all (book 17.25); with 3-bit experts 10.8 tok/s (17.30).
            const size_t used = avail + (size_t)3e9;
            if (mappedMemory && budget > 0 && phys > used) {
                map_budget = std::min({phys - used, _modelBytes, (size_t)3e9});
                if (map_budget < (size_t)5e8) map_budget = 0;
            }
            const char *g = getenv("GLM_MAP_GB");  // simulator tests (reports no free memory)
            if (mappedMemory && g) map_budget = (size_t)(atof(g) * 1e9);
            _engine->file().set_pin_mmap(map_budget > 0);
        }
        void (^prog)(double) = [progress copy];
        auto last = std::make_shared<double>(-1);
        _pinned = budget > 0 ? _engine->pin(budget, [prog, last](size_t done, size_t total) {
            double f = total ? (double)done / total : 1;
            if (!prog || f - *last < 0.005) return;
            *last = f;
            dispatch_async(dispatch_get_main_queue(), ^{ prog(f); });
        }, map_budget) : 0;
        // Too little free memory to keep much of a model that doesn't fit (e.g. other apps
        // were holding memory at launch). Replies will be slow; more is pinned once iOS
        // frees memory (pinMoreIfPossible).
        _lowMemory = budget > 0 && budget < kLowBudget && _modelBytes > budget;
        if (progress) dispatch_async(dispatch_get_main_queue(), ^{ progress(1); });
    } catch (std::exception &e) {
        if (error) *error = [NSError errorWithDomain:@"GLM" code:1 userInfo:@{NSLocalizedDescriptionKey : @(e.what())}];
        return nil;
    }
    _queue = dispatch_queue_create("glm.engine", DISPATCH_QUEUE_SERIAL);
    _draftLength = _engine->draft_len;
    _powerSaving = false;
    __weak GLMBridge *weakSelf = self;
    NSNotificationCenter *nc = NSNotificationCenter.defaultCenter;
    _bgObserver = [nc addObserverForName:UIApplicationDidEnterBackgroundNotification object:nil queue:nil
                              usingBlock:^(NSNotification *n) { [weakSelf setBackground:YES]; }];
    _fgObserver = [nc addObserverForName:UIApplicationWillEnterForegroundNotification object:nil queue:nil
                              usingBlock:^(NSNotification *n) { [weakSelf setBackground:NO]; }];
    // iOS is short of memory: give some back before it has to kill the app. Runs after
    // any reply in progress (the engine isn't thread-safe).
    _memObserver = [nc addObserverForName:UIApplicationDidReceiveMemoryWarningNotification object:nil queue:nil
                               usingBlock:^(NSNotification *n) { [weakSelf memoryWarning]; }];
    return self;
}

- (NSString *)modelInfo {
    const auto &c = _engine->config();
    int kda = 0;
    for (bool b : c.is_kda) kda += b;
    if (c.arch == glm::Arch::Qwen35)
        return [NSString stringWithFormat:@"%d layers (%d Gated DeltaNet + %d attention) · hidden %d%@ · ctx %d · %.1f GB in RAM · %@%@",
                                          c.n_layers, kda, c.n_layers - kda, c.hidden,
                                          c.qwen_moe ? [NSString stringWithFormat:@" · %d experts, %d per token", c.n_experts, c.top_k] : @"",
                                          c.max_context, _engine->pinned_bytes() / 1e9,
                                          _engine->has_mtp() ? @"MTP speculative decoding" : @"no MTP head",
                                          _gpuAvailable ? @" · GPU prompt reading" : @""];
    return [NSString stringWithFormat:@"%d layers (%d KDA + %d MLA) · hidden %d · %d experts top-%d · ctx %d%@",
                                      c.n_layers, kda, c.n_layers - kda, c.hidden, c.n_experts, c.top_k, c.max_context,
                                      _gpuAvailable ? @" · GPU prompt reading" : @""];
}

- (double)pinnedGB { return _engine->pinned_bytes() / 1e9; }  // shrinks as the KV cache grows

- (void)dealloc {
    [NSNotificationCenter.defaultCenter removeObserver:_bgObserver];
    [NSNotificationCenter.defaultCenter removeObserver:_fgObserver];
    [NSNotificationCenter.defaultCenter removeObserver:_memObserver];
}

- (void)memoryWarning {
    dispatch_async(_queue, ^{
        glm::Engine &eng = *self->_engine;
        eng.shrink_expert_cache(eng.heap_expert_bytes() / 2);
        eng.file().drop_plan(INT_MAX);
        eng.file().trim();
    });
}

- (void)setBackground:(BOOL)bg {
    _inBackground = bg;
    glm::gpu::enabled = _useGPU && !bg;  // matmul() falls back to the CPU meanwhile
    if (bg) {
        // After any reply in progress: let go of weights read ahead for a next pass and of
        // the recycled read buffers. Nothing is lost; the next prompt reads them again.
        dispatch_async(_queue, ^{
            self->_engine->file().drop_plan(INT_MAX);
            self->_engine->file().trim();
            if (!self->_expertStats.empty()) self->_engine->save_expert_stats(self->_expertStats);
        });
    }
}

- (int)draftLength { return _draftLength; }
- (void)setDraftLength:(int)n { _draftLength = std::max(0, std::min(4, n)); }
- (BOOL)useGPU { return _useGPU; }
- (void)setUseGPU:(BOOL)on {
    _useGPU = on && _gpuAvailable;
    glm::gpu::enabled = _useGPU && !_inBackground;
}
- (BOOL)gpuAvailable { return _gpuAvailable; }
- (BOOL)powerSaving { return _powerSaving; }
- (BOOL)isMoE { return _moe; }
- (BOOL)lowMemory { return _lowMemory; }
- (double)mappedGB { return _engine->file().mapped_bytes() / 1e9; }
- (BOOL)fastMode { return _fastMode; }
- (void)setFastMode:(BOOL)on { _fastMode = on; }
- (BOOL)fasterMath { return _fasterMath; }
- (void)setFasterMath:(BOOL)on { _fasterMath = on; }
- (BOOL)gpuMatrixUnits { return _gpuMatrixUnits; }
- (void)setGpuMatrixUnits:(BOOL)on { _gpuMatrixUnits = on; }
- (BOOL)measureGuessCost { return _measureGuessCost; }
- (void)setMeasureGuessCost:(BOOL)on { _measureGuessCost = on; }
- (BOOL)fewerExperts { return _fewerExperts; }
- (void)setFewerExperts:(BOOL)on { _fewerExperts = on; }
- (BOOL)efficiencyCores { return _efficiencyCores; }
- (void)setEfficiencyCores:(BOOL)on { _efficiencyCores = on; }
- (BOOL)gpuMatrixAvailable { return _gpuAvailable && glm::gpu::tensor_ok(); }
- (BOOL)gpuAttention { return _gpuAttention; }
- (void)setGpuAttention:(BOOL)on { _gpuAttention = on; }
- (BOOL)prefillLayers { return _prefillLayers; }
- (void)setPrefillLayers:(BOOL)on { _prefillLayers = on; }
- (void)setPowerSaving:(BOOL)on { _powerSaving = on; }
- (BOOL)supportsTools { return _engine->config().arch == glm::Arch::Qwen35; }
- (int)contextUsed { return _engine->position(); }
- (int)contextMax { return _engine->config().max_context; }

- (NSString *)chatPromptFor:(NSString *)message first:(BOOL)first {
    return @(_engine->chat_prompt(message.UTF8String, first).c_str());
}

- (void)cancel { _cancel = true; }

- (void)resetConversation {
    dispatch_async(_queue, ^{ self->_engine->reset(); });
}

- (void)saveStateTo:(NSString *)path completion:(void (^)(BOOL))completion {
    std::string p = path.UTF8String;
    dispatch_async(_queue, ^{
        BOOL ok = YES;
        try { self->_engine->save_state(p); } catch (...) { ok = NO; }
        dispatch_async(dispatch_get_main_queue(), ^{ completion(ok); });
    });
}

- (void)loadStateFrom:(NSString *)path completion:(void (^)(BOOL))completion {
    std::string p = path.UTF8String;
    dispatch_async(_queue, ^{
        BOOL ok = self->_engine->load_state(p);
        dispatch_async(dispatch_get_main_queue(), ^{ completion(ok); });
    });
}

- (void)noteContext:(NSString *)text {
    std::string t = text.UTF8String ?: "";
    dispatch_async(_queue, ^{
        const std::vector<int> ids = self->_engine->tokenizer().encode(t);
        self->_engine->note_context(ids.data(), (int)ids.size());
    });
}

// On the engine queue, before a reply: if iOS has freed memory since the model was opened
// (another app quit), raise the pin budget and pin more of the model.
- (void)pinMoreIfPossible:(void (^)(NSString *))status {
    glm::Engine &eng = *_engine;
    if (eng.pin_budget() == 0 || eng.pin_budget() >= kPinCap || getenv("GLM_PIN_GB")) return;
    // The budget's unfilled part (the expert cache and KV cache grow into it later, and in
    // mapped mode the heap budget starts empty) is already spoken for, not free: counting
    // it as free let the budget grow past what iOS allows, and iOS killed the app.
    const size_t avail = os_proc_available_memory();
    // + sandbox, GPU buffers (more with MPS / GPU attention: scratch, scores), UI
    // GPU attention / MPS buffers, and (book 17.32) the prompt's overlapping CPU/GPU work
    // (+0.14 GB peak on the Mac at 8k tokens).
    // GPU matrix units (test): half-precision weight and input copies per batch in flight
    // (+0.27 GB peak on the Mac at 8k tokens with one job per expert, more at 12k).
    const size_t gpu_extra = (_useGPU && (glm::gpu::mps_matmul || _gpuAttention) ? (size_t)4.5e8 : 0) +
                             (_useGPU && _gpuMatrixUnits ? (size_t)5e8 : 0);
    const size_t spoken = (size_t)1.2e9 + gpu_extra + eng.unused_budget();
    if (avail < spoken + (size_t)5e8) return;
    const size_t budget = std::min(kPinCap, eng.pin_budget() + (avail - spoken));
    if (status) dispatch_async(dispatch_get_main_queue(), ^{ status(@"Keeping more of the model in memory…"); });
    eng.pin_more(budget, eng.map_budget());
    _lowMemory = budget < kLowBudget && _modelBytes > budget;
}

- (void)generate:(NSString *)text
       maxTokens:(int)maxTokens
     temperature:(float)temperature
      stopTokens:(NSArray<NSString *> *)stopTokens
         onToken:(void (^)(NSString *))onToken
        onStatus:(void (^)(NSString *))onStatus
         onStats:(void (^)(NSDictionary<NSString *, NSNumber *> *))onStats
      completion:(void (^)(NSDictionary<NSString *, NSNumber *> *, NSString *, NSString *_Nullable))completion {
    _cancel = false;
    std::string prompt = text.UTF8String;
    std::vector<int> stops;
    for (NSString *s in stopTokens) {
        int id = _engine->tokenizer().id_of(s.UTF8String);
        if (id >= 0) stops.push_back(id);
    }
    // Strong local copies: C++ lambdas below must capture these by value, never by reference.
    void (^statusCb)(NSString *) = [onStatus copy];
    void (^tokenCb)(NSString *) = [onToken copy];
    void (^statsCb)(NSDictionary *) = [onStats copy];
    void (^done)(NSDictionary *, NSString *, NSString *) = [completion copy];
    dispatch_async(_queue, ^{
        glm::Engine &eng = *self->_engine;
        auto t0 = std::chrono::steady_clock::now();
        int produced = 0;
        std::string reason = "length";
        const long gpu0 = glm::gpu::stats().calls;
        try {
            eng.draft_len = self->_draftLength;
            const bool saving = self->_powerSaving;
            const bool efficient = self->_efficiencyCores;  // book 17.40 (test), applied while writing
            eng.draft_cut = saving ? std::max(kSaverDraftCut, self->_draftCut) : self->_draftCut;
            // Book 17.38 (test): verify 1..8 tokens in turn; the text is unchanged.
            const bool sweep = self->_measureGuessCost && self->_moe;
            eng.verify_sweep = sweep ? 8 : 0;
            eng.draft_evict = self->_moe && !sweep;
            if (sweep) { eng.draft_len = 7; eng.draft_cut = 0; }
            // MoE: its matmuls are small; on the Mac, the performance cores alone were faster
            // and used less energy than every core (book 10.9).
            // Settled on the phone (book 17.14-17.21): every core (the performance cores
            // alone were slower and cost more energy), threads sleep between sections (the
            // spinning pool was slower), every guessed expert read ahead, and 2 flash reads
            // in flight (the phone's flash is full at 2) with no separate limit on guesses.
            glm::set_compute_threads(0);
            eng.expert_predict_margin = 1e9f;
            glm::set_pool_spin_us(0);
            eng.file().set_io_limits(2, 0);
            eng.skip_weak_experts = self->_fastMode ? 0.08f : 0.f;
            eng.expert_top_p = self->_fewerExperts && self->_moe ? 0.7f : 0.f;  // book 17.38 (test)
            eng.prefill_group = self->_prefillLayers ? 4 : 0;
            glm::set_q4_fast(self->_fasterMath);
            eng.gpu_prompt_attention = self->_gpuAttention;
            // Book 17.32: keys also kept transposed for the SME score kernel: bit-identical but
            // only -1.5 ms of a ~120 ms pass on the Mac at 8k tokens, for +50% KV memory taken
            // from the expert cache. Off (fixed for the app's life, so a copy never goes stale).
            eng.transposed_keys = false;
            // Book 17.32 (test): prompt matmuls in half precision on the GPU's matrix units.
            glm::gpu::tensor_matmul = self->_gpuMatrixUnits;
            [self pinMoreIfPossible:statusCb];
            std::vector<int> ids = eng.tokenizer().encode(prompt);
            if (eng.position() + (int)ids.size() >= eng.config().max_context) {
                eng.on_layer = nullptr;
                dispatch_async(dispatch_get_main_queue(), ^{
                    done(@{}, @"context", @"The conversation is too long for the context window. Start a new chat.");
                });
                return;
            }
            const size_t nprompt = ids.size();
            // The status line changes every layer (~120 times a second while writing). Each
            // update re-renders SwiftUI on the main thread, on one of the phone's 2
            // performance cores: send at most ~10 a second.
            auto lastStatus = std::make_shared<std::chrono::steady_clock::time_point>();
            auto statusDue = [lastStatus](int l, int n) {
                const auto now = std::chrono::steady_clock::now();
                if (l + 1 < n && now - *lastStatus < std::chrono::milliseconds(100)) return false;
                *lastStatus = now;
                return true;
            };
            eng.on_layer = [statusCb, nprompt, statusDue](int l, int n) {
                if (!statusDue(l, n)) return;
                NSString *s = [NSString stringWithFormat:@"Reading %zu tokens · layer %d/%d", nprompt, l + 1, n];
                dispatch_async(dispatch_get_main_queue(), ^{ statusCb(s); });
            };
            eng.set_stop_tokens(stops);
            const uint64_t wait0 = eng.file().stats.wait_ns;
            const auto tmP = eng.timing;  // where reading the prompt goes (book 17.19)
            const auto gpuP = glm::gpu::stats();
            eng.forward(ids);
            const auto tmP1 = eng.timing;
            const auto gpuP1 = glm::gpu::stats();
            glm::gpu::trim();  // writing does not use the GPU: free its buffers (~0.1-0.3 GB)
            auto t1 = std::chrono::steady_clock::now();
            // Where the writing time goes (book 10.9): blocked on flash vs. each stage's wall time.
            const uint64_t wait1 = eng.file().stats.wait_ns;
            const auto tm0 = eng.timing;
            const auto ms0 = eng.moe_stats;
            const long ev0 = eng.evict_cut_, wd0 = eng.widened_;  // book 17.34
            std::vector<double> pms0(eng.pass_ms, eng.pass_ms + glm::Engine::kPassSlots);  // book 17.38
            std::vector<long> pn0(eng.pass_n, eng.pass_n + glm::Engine::kPassSlots);
            std::vector<long> pt0(eng.pass_tok, eng.pass_tok + glm::Engine::kPassSlots);
            const double gms0 = eng.draft_total_ms;
            const long gn0 = eng.draft_total_n;
            glm::SampleParams sp;
            sp.temperature = temperature;
            std::string pending;
            const auto st0 = eng.spec_stats;
            const uint64_t bytes1 = eng.file().stats.bytes;
            const double joules1 = cpu_joules();
            double bg_s = 0;  // writing time with the app in the background (screen off)
            const double prefill_s = std::chrono::duration<double>(t1 - t0).count();
            // Writing time and tokens at each heat level (ProcessInfo.thermalState 0-3), to see
            // how much heat slows writing. Adapt to heat: draft only confident tokens and lower
            // the priority, so iOS runs the work at lower clocks / on the efficiency cores:
            // "serious" utility (Mac: 75% of the speed at half the power), "critical" background
            // (phone, screen off: a quarter of the CPU energy per token). Back to normal once
            // it cools. Fewer cores did not help: performance cores alone were slower and cost
            // more energy per token (book 17.18).
            double heatSeconds[4] = {0, 0, 0, 0}, heatTokens[4] = {0, 0, 0, 0}, heatJoules[4] = {0, 0, 0, 0};
            auto snapshot = [&]() -> NSDictionary * {
                double decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
                NSMutableDictionary *d = [NSMutableDictionary dictionary];
                for (int T = 1; T <= 8; T++) {  // book 17.38: verify passes by token count (sums)
                    d[[NSString stringWithFormat:@"pass%dMs", T]] = @(eng.pass_ms[T] - pms0[T]);
                    d[[NSString stringWithFormat:@"pass%dN", T]] = @(eng.pass_n[T] - pn0[T]);
                    d[[NSString stringWithFormat:@"pass%dTokens", T]] = @(eng.pass_tok[T] - pt0[T]);
                }
                d[@"guessMs"] = @(eng.draft_total_ms - gms0);
                d[@"guessN"] = @(eng.draft_total_n - gn0);
                d[@"measureGuessCost"] = @(eng.verify_sweep > 0 ? 1 : 0);
                d[@"fewerExperts"] = @(eng.expert_top_p > 0 ? 1 : 0);
                d[@"efficiencyCores"] = @(efficient ? 1 : 0);
                d[@"expertPairs"] = @(eng.moe_stats.pairs - ms0.pairs);
                d[@"expertPairsCut"] = @(eng.moe_stats.pairs_cut - ms0.pairs_cut);
                [d addEntriesFromDictionary:@{
                    @"promptTokens" : @(nprompt), @"promptSeconds" : @(prefill_s),
                    @"tokens" : @(produced), @"seconds" : @(decode_s),
                    @"gb" : @((eng.file().stats.bytes - bytes1) / 1e9),
                    @"drafted" : @(eng.spec_stats.drafted - st0.drafted),
                    @"accepted" : @(eng.spec_stats.accepted - st0.accepted),
                    @"passes" : @(eng.spec_stats.passes - st0.passes),
                    @"gpuCalls" : @(glm::gpu::stats().calls - gpu0),
                    @"joules" : joules1 > 0 ? @(cpu_joules() - joules1) : @(-1),  // -1: no energy counter
                    @"bgSeconds" : @(bg_s),
                    @"promptFlashWait" : @((wait1 - wait0) / 1e9),
                    @"flashWait" : @((eng.file().stats.wait_ns - wait1) / 1e9),
                    @"attnSeconds" : @(eng.timing.attn - tm0.attn),
                    @"promptAttnSeconds" : @(tmP1.attn - tmP.attn),
                    @"promptGqaSeconds" : @(tmP1.gqa - tmP.gqa),
                    @"promptGdnLayerSeconds" : @(tmP1.gdn_layer - tmP.gdn_layer),
                    @"promptMlpSeconds" : @(tmP1.mlp - tmP.mlp),
                    @"promptHeadSeconds" : @(tmP1.head - tmP.head),
                    @"promptGpuSeconds" : @(gpuP1.seconds - gpuP.seconds),
                    @"promptGpuCalls" : @(gpuP1.calls - gpuP.calls),
                    @"promptGpuBatches" : @(gpuP1.batches - gpuP.batches),
                    @"promptGpuBusySeconds" : @(gpuP1.busy_seconds - gpuP.busy_seconds),
                    @"promptGpuMpsCalls" : @(gpuP1.mps_calls - gpuP.mps_calls),
                    @"promptGpuTensorCalls" : @(gpuP1.tensor_calls - gpuP.tensor_calls),
                    @"promptGpuCopySeconds" : @(gpuP1.copy_seconds - gpuP.copy_seconds),
                    @"mpsMatmul" : @(glm::gpu::mps_matmul && glm::gpu::mps_ok() ? 1 : 0),
                    @"gpuTile" : @(glm::gpu::tile_variant()),
                    @"promptGpuAttnSeconds" : @(gpuP1.attn_seconds - gpuP.attn_seconds),
                    @"gdnSeconds" : @(eng.timing.gdn_state - tm0.gdn_state),
                    @"gqaSeconds" : @(eng.timing.gqa - tm0.gqa),
                    @"gdnLayerSeconds" : @(eng.timing.gdn_layer - tm0.gdn_layer),
                    @"mlpSeconds" : @(eng.timing.mlp - tm0.mlp),
                    @"headSeconds" : @(eng.timing.head - tm0.head),
                    @"draftSeconds" : @(eng.timing.draft - tm0.draft),
                    @"rollbackSeconds" : @(eng.timing.rollback - tm0.rollback),
                    @"expertLookups" : @(eng.moe_stats.lookups - ms0.lookups),
                    @"expertsInMemory" : @(eng.moe_stats.cached - ms0.cached),
                    @"expertsPredicted" : @(eng.moe_stats.predicted - ms0.predicted),
                    @"predictionsUsed" : @(eng.moe_stats.predicted_used - ms0.predicted_used),
                    @"fastMode" : @(self->_fastMode ? 1 : 0),
                    @"prefillLayers" : @(self->_prefillLayers ? 1 : 0),
                    @"fasterMath" : @(self->_fasterMath ? 1 : 0),
                    @"gpuAttention" : @(self->_gpuAttention ? 1 : 0),
                    @"transposedKeys" : @(eng.transposed_keys ? 1 : 0),
                    @"gpuMatrixUnits" : @(glm::gpu::tensor_matmul && glm::gpu::tensor_ok() ? 1 : 0),
                    @"draftCut" : @(eng.draft_cut),
                    @"guessesNotVerified" : @(eng.evict_cut_ - ev0),
                    @"guessesWidened" : @(eng.widened_ - wd0),
                    @"guessListExtra" : @(eng.draft_extra_size()),  // book 17.41
                    @"mtpExpertsSkipped" : @(eng.moe_stats.mtp_skipped - ms0.mtp_skipped),
                    @"heat0Seconds" : @(heatSeconds[0]), @"heat1Seconds" : @(heatSeconds[1]),
                    @"heat2Seconds" : @(heatSeconds[2]), @"heat3Seconds" : @(heatSeconds[3]),
                    @"heat0Tokens" : @(heatTokens[0]), @"heat1Tokens" : @(heatTokens[1]),
                    @"heat2Tokens" : @(heatTokens[2]), @"heat3Tokens" : @(heatTokens[3]),
                    @"heat0Joules" : @(heatJoules[0]), @"heat1Joules" : @(heatJoules[1]),
                    @"heat2Joules" : @(heatJoules[2]), @"heat3Joules" : @(heatJoules[3]),
                    @"nestedInline" : @(glm::nested_inline() ? 1 : 0),
                    @"expertsMissed" : @(eng.moe_stats.missed - ms0.missed),
                    @"expertsSkipped" : @(eng.moe_stats.skipped - ms0.skipped),
                    @"attnKernel" : @(glm::attention_kernel()),
                }];
                return d;
            };
            bool finished = false;
            // Book 17.40 (test): write at utility priority; parallel sections (dispatch_apply)
            // inherit it. The thread's disk I/O stays important; restored after the reply.
            const qos_class_t own_qos = qos_class_self();
            if (efficient) {
                pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
                setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_IMPORTANT);
            }
            struct RestoreQos {
                bool on; qos_class_t q;
                ~RestoreQos() {
                    if (!on) return;
                    pthread_set_qos_class_self_np(q == QOS_CLASS_UNSPECIFIED ? QOS_CLASS_USER_INITIATED : q, 0);
                    setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_DEFAULT);
                }
            } restore_qos{efficient, own_qos};
            while (!finished) {
                if (self->_cancel) { reason = "cancelled"; break; }
                if (produced >= maxTokens) { reason = "length"; break; }
                if (eng.position() + eng.draft_len + 3 >= eng.config().max_context) { reason = "context"; break; }
                const int tok = produced + 1;
                eng.on_layer = [statusCb, tok, statusDue](int l, int n) {
                    if (!statusDue(l, n)) return;
                    NSString *s = [NSString stringWithFormat:@"Token %d · layer %d/%d", tok, l + 1, n];
                    dispatch_async(dispatch_get_main_queue(), ^{ statusCb(s); });
                };
                if (const char *d = getenv("GLM_TOKEN_DELAY_MS")) usleep((useconds_t)atoi(d) * 1000);  // tests only
                const int heat = std::clamp((int)[NSProcessInfo processInfo].thermalState, 0, 3);
                // Book 17.38: once warm (or saving power), a step may verify none of the guesses when
                // even the first is not worth its cost: same text, ~9% less energy per token (Mac).
                eng.draft_evict_zero = self->_moe && (heat >= 1 || self->_powerSaving);
                const auto step0 = std::chrono::steady_clock::now();
                const double stepJ0 = joules1 > 0 ? cpu_joules() : 0;
                const bool bg_step = self->_inBackground;
                const std::vector<int> new_ids = eng.decode_step(sp);
                heatSeconds[heat] += std::chrono::duration<double>(std::chrono::steady_clock::now() - step0).count();
                heatTokens[heat] += new_ids.size();
                if (joules1 > 0) heatJoules[heat] += cpu_joules() - stepJ0;
                if (bg_step && self->_inBackground)
                    bg_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - step0).count();
                for (int id : new_ids) {  // 1 token, or several when the MTP drafts were right
                    if (eng.is_eos(id)) { reason = "eos"; finished = true; break; }
                    pending += eng.tokenizer().token_bytes(id);
                    produced++;
                    const bool is_stop = std::find(stops.begin(), stops.end(), id) != stops.end();
                    if (is_stop) { reason = "stop"; finished = true; }
                    if (produced >= maxTokens) { reason = "length"; finished = true; }
                    if (finished) break;
                }
                size_t ok = valid_utf8_prefix(pending);
                if (ok) {
                    NSString *piece = [[NSString alloc] initWithBytes:pending.data() length:ok encoding:NSUTF8StringEncoding];
                    pending.erase(0, ok);
                    if (piece) dispatch_async(dispatch_get_main_queue(), ^{ tokenCb(piece); });
                }
                NSDictionary *live = snapshot();
                dispatch_async(dispatch_get_main_queue(), ^{ statsCb(live); });
            }
            NSMutableDictionary *stats = [snapshot() mutableCopy];
            // Map more of the model: how much is mapped, and how much of it iOS still held
            // at the end (the rest was dropped and read from flash again).
            stats[@"mappedGB"] = @(eng.file().mapped_bytes() / 1e9);
            stats[@"mappedResidentGB"] = @(eng.file().mapped_resident_bytes() / 1e9);
            NSString *why = @(reason.c_str());
            if (!self->_expertStats.empty()) eng.save_expert_stats(self->_expertStats);
            eng.on_layer = nullptr;
            dispatch_async(dispatch_get_main_queue(), ^{ done(stats, why, nil); });
        } catch (std::exception &e) {
            eng.on_layer = nullptr;
            NSString *err = @(e.what());
            dispatch_async(dispatch_get_main_queue(), ^{ done(@{}, @"error", err); });
        }
    });
}


+ (void)runSpeedTestWithModel:(NSString *)modelPath done:(void (^)(NSString *))done {
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        const int p = performance_cores();
        std::vector<int> counts{1, 2};
        if (p > 2) counts.push_back(p);
        counts.push_back(0);
        glm::set_pool_spin_us(0);  // threads sleep between sections, the default (book 17.11)
        const std::string r0 = glm::kernel_bench(counts);
        // flash: random reads the size of one expert (1.77 MB), 1..16 in flight
        const std::string r1 = modelPath ? glm::flash_bench(modelPath.UTF8String, 1769472) : std::string("flash: no model\n");
        const std::string r2 = glm::gpu::tile_bench();  // book 17.33: tile shapes on this GPU
        NSString *report = [NSString stringWithFormat:@"performance cores %d, all cores %ld\n%s%s%s",
                            p, (long)NSProcessInfo.processInfo.activeProcessorCount, r0.c_str(), r1.c_str(), r2.c_str()];
        dispatch_async(dispatch_get_main_queue(), ^{ done(report); });
    });
}
@end

// ============================================================== JavaScript sandbox

typedef bool (*GLMShouldTerminate)(JSContextRef, void *);
typedef void (*GLMSetTimeLimit)(JSContextGroupRef, double, GLMShouldTerminate, void *);

@implementation GLMJSSandbox

// Resolves `rel` inside `dir`; nil if it escapes the sandbox.
static NSString *SandboxPath(NSString *dir, NSString *rel) {
    if (rel.length == 0 || [rel hasPrefix:@"/"] || [rel containsString:@".."]) return nil;
    NSString *p = [[dir stringByAppendingPathComponent:rel] stringByStandardizingPath];
    NSString *root = [dir stringByStandardizingPath];
    return [p hasPrefix:[root stringByAppendingString:@"/"]] ? p : nil;
}

+ (NSString *)run:(NSString *)code inDirectory:(NSString *)dir timeLimit:(double)seconds {
    [[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
    JSContext *ctx = [[JSContext alloc] init];
    NSMutableString *out = [NSMutableString string];
    __block NSString *exception = nil;
    ctx.exceptionHandler = ^(JSContext *c, JSValue *e) { exception = [e toString]; };

    // Hard wall-clock limit (JavaScriptCore's execution time limit; terminates runaway loops).
    static GLMSetTimeLimit setLimit = (GLMSetTimeLimit)dlsym(RTLD_DEFAULT, "JSContextGroupSetExecutionTimeLimit");
    if (setLimit) setLimit(JSContextGetGroup(ctx.JSGlobalContextRef), seconds, nullptr, nullptr);

    void (^log)(void) = ^{
        NSMutableArray *parts = [NSMutableArray array];
        for (JSValue *v in [JSContext currentArguments]) {
            if (v.isObject && !v.isArray) {
                JSValue *json = [[JSContext currentContext][@"JSON"] invokeMethod:@"stringify" withArguments:@[ v ]];
                [parts addObject:json.isUndefined ? [v toString] : [json toString]];
            } else [parts addObject:[v toString]];
        }
        if (out.length < 20000) [out appendFormat:@"%@\n", [parts componentsJoinedByString:@" "]];
    };
    ctx[@"console"] = @{@"log" : log, @"error" : log, @"warn" : log, @"info" : log};
    ctx[@"print"] = log;
    ctx[@"fs"] = @{
        @"read" : ^id(NSString *p) {
            NSString *path = SandboxPath(dir, p);
            NSString *s = path ? [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil] : nil;
            if (!s) [JSContext currentContext].exception = [JSValue valueWithNewErrorFromMessage:[@"cannot read " stringByAppendingString:p] inContext:[JSContext currentContext]];
            return s;
        },
        @"write" : ^BOOL(NSString *p, NSString *text) {
            NSString *path = SandboxPath(dir, p);
            if (!path) return NO;
            [[NSFileManager defaultManager] createDirectoryAtPath:[path stringByDeletingLastPathComponent] withIntermediateDirectories:YES attributes:nil error:nil];
            return [text writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:nil];
        },
        @"list" : ^NSArray *(void) {
            return [[NSFileManager defaultManager] subpathsOfDirectoryAtPath:dir error:nil] ?: @[];
        },
    };
    JSValue *result = [ctx evaluateScript:code];
    if (exception) {
        if ([exception containsString:@"JavaScript execution terminated"] || [exception containsString:@"terminated"])
            [out appendFormat:@"Error: time limit of %.0f s exceeded\n", seconds];
        else [out appendFormat:@"Error: %@\n", exception];
    } else if (result && !result.isUndefined && !result.isNull) {
        [out appendFormat:@"=> %@\n", [result toString]];
    }
    if (out.length == 0) [out appendString:@"(no output — use console.log to print results)"];
    return out;
}

@end
