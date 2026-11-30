#include <sys/resource.h>
#include <thread>
#include <chrono>
// glmcli: run a .glms model on macOS/Linux.
//
//   glmcli model.glms -p "Why is the sky blue?" [-n 128] [-t 0.7]
//   glmcli model.glms --dump-logits 1,2,3,... --prefill 8    (testing: JSON logits per position)
#include "../engine/glm_engine.h"
#include "../engine/gpu.h"

#include <chrono>
#if defined(__APPLE__)
#include <libproc.h>
#include <unistd.h>
#endif
#include <cstdio>
#include <sstream>

using namespace glm;

// CPU energy the kernel billed to this process so far (joules; Apple silicon only).
// Flash and DRAM are not included: report bytes read alongside.
static double cpu_joules() {
#if defined(__APPLE__)
    rusage_info_v6 r{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V6, (rusage_info_t*)&r) == 0) return r.ri_energy_nj / 1e9;
#endif
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: glmcli model.glms -p PROMPT [-n N] [-t TEMP] [--raw]\n");
        return 1;
    }
    if (std::string(argv[1]) == "--bench") {  // kernel speed test, no model (book 17.10)
        fputs(glm::kernel_bench({1, 2, 4, 0}).c_str(), stdout);
        if (argc > 2) fputs(glm::flash_bench(argv[2], 1769472).c_str(), stdout);  // glmcli --bench MODEL
        fputs(glm::gpu::tile_bench().c_str(), stdout);
        // CPU time used while idle afterwards: parked or waiting threads should use ~none
        struct rusage a, b;
        getrusage(RUSAGE_SELF, &a);
        std::this_thread::sleep_for(std::chrono::seconds(3));
        getrusage(RUSAGE_SELF, &b);
        auto cpu = [](const struct rusage& r) { return r.ru_utime.tv_sec + r.ru_stime.tv_sec + 1e-6 * (r.ru_utime.tv_usec + r.ru_stime.tv_usec); };
        printf("idle 3 s afterwards: %.3f s of CPU time\n", cpu(b) - cpu(a));
        return 0;
    }
    std::string path = argv[1], prompt = "Hello!", dump;
    int n = 64, prefill = 1;
    float temp = 0.7f;
    bool raw = false, spec = true, prenorm = false;
    double pin_gb = 0, map_gb = 0;
    std::string expert_stats;
    int draft = 1, ctx = 0, draft_chunks = -1, readahead_mb = -1;
    float draft_cut = -1;
    bool pin_mmap = false, no_ecache = false, no_predict = false, low_qos_io = false;
    int threads = 0;
    float predict_margin = -1;
    int flash_reads = 0, guess_reads = 0, verify_sweep = 0;
    std::string dump_hidden;
    std::string route_dump, eval_out, draft_vocab;
    int eval_n = 0;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-p" && i + 1 < argc) prompt = argv[++i];
        else if (a == "-n" && i + 1 < argc) n = atoi(argv[++i]);
        else if (a == "-t" && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (a == "--raw") raw = true;
        else if (a == "--dump-logits" && i + 1 < argc) dump = argv[++i];
        else if (a == "--prefill" && i + 1 < argc) prefill = atoi(argv[++i]);
        else if (a == "--no-spec") spec = false;
        else if (a == "--mtp-prenorm") prenorm = true;
        else if (a == "--pin" && i + 1 < argc) pin_gb = atof(argv[++i]);
        else if (a == "--draft" && i + 1 < argc) draft = atoi(argv[++i]);
        else if (a == "--gpu") gpu::enabled = gpu::init();
        else if (a == "--ctx" && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (a == "--readahead" && i + 1 < argc) readahead_mb = atoi(argv[++i]);  // MB, 0 = off
        else if (a == "--pin-mmap") pin_mmap = true;
        else if (a == "--draft-chunks" && i + 1 < argc) draft_chunks = atoi(argv[++i]);  // 0 = full vocab
        else if (a == "--draft-vocab" && i + 1 < argc) draft_vocab = argv[++i];  // book 17.40: int32 token ids
        else if (a == "--draft-cut" && i + 1 < argc) draft_cut = (float)atof(argv[++i]);  // 0 = always draft_len
        else if (a == "--no-expert-cache") no_ecache = true;
        else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);  // compute threads, 0 = all cores
        else if (a == "--low-qos-io") low_qos_io = true;
        else if (a == "--map" && i + 1 < argc) map_gb = atof(argv[++i]);  // GB pinned as file mappings (with --pin)
        else if (a == "--expert-stats" && i + 1 < argc) expert_stats = argv[++i];  // load before pinning, save at the end
        else if (a == "--no-predict") no_predict = true;
        else if (a == "--eval-logits" && i + 2 < argc) { eval_out = argv[++i]; eval_n = atoi(argv[++i]); }  // research
        else if (a == "--route-dump" && i + 1 < argc) route_dump = argv[++i];  // research: see Engine::route_dump
        else if (a == "--predict-margin" && i + 1 < argc) predict_margin = (float)atof(argv[++i]);
        else if (a == "--flash-reads" && i + 1 < argc) flash_reads = atoi(argv[++i]);
        else if (a == "--guess-reads" && i + 1 < argc) guess_reads = atoi(argv[++i]);
        else if (a == "--verify-sweep" && i + 1 < argc) verify_sweep = atoi(argv[++i]);  // book 17.38
        else if (a == "--dump-hidden" && i + 1 < argc) dump_hidden = argv[++i];  // book 17.38: <file>.ids, <file>.h
        else if (a == "-f" && i + 1 < argc) {  // prompt from a file
            FILE* pf = fopen(argv[++i], "rb");
            if (!pf) { perror(argv[i]); return 1; }
            prompt.clear();
            char buf[65536];
            for (size_t r; (r = fread(buf, 1, sizeof buf, pf)) > 0;) prompt.append(buf, r);
            fclose(pf);
        }
    }
    try {
        EngineOptions eo;
        eo.max_context = ctx;
        eo.no_cache = pin_gb > 0;  // with pinning, stream the rest past the page cache (like the phone)
        if (readahead_mb >= 0) eo.readahead_bytes = (size_t)readahead_mb << 20;
        eo.pin_mmap = pin_mmap || map_gb > 0;
        eo.low_qos_io = low_qos_io;
        set_compute_threads(threads);
        Engine eng(path, eo);
        if (draft_chunks >= 0) eng.draft_chunks = draft_chunks;
        if (!draft_vocab.empty()) {
            FILE* vf = fopen(draft_vocab.c_str(), "rb");
            if (!vf) { fprintf(stderr, "cannot open %s\n", draft_vocab.c_str()); return 1; }
            std::vector<int> ids;
            for (int32_t id; fread(&id, 4, 1, vf) == 1;) ids.push_back(id);
            fclose(vf);
            eng.set_draft_vocab(ids);
            fprintf(stderr, "draft vocabulary: %d tokens\n", eng.draft_vocab_size());
        }
        if (draft_cut >= 0) eng.draft_cut = draft_cut;
        eng.expert_cache = !no_ecache;
        eng.expert_predict = !no_predict;
        if (predict_margin >= 0) eng.expert_predict_margin = predict_margin;
        eng.file().set_io_limits(flash_reads, guess_reads);
        if (!route_dump.empty() && !(eng.route_dump = fopen(route_dump.c_str(), "ab"))) { perror(route_dump.c_str()); return 1; }
        eng.speculative = spec;
        eng.draft_len = draft;
        eng.verify_sweep = verify_sweep;
        eng.mtp_prenorm = prenorm;
        if (!expert_stats.empty() && eng.load_expert_stats(expert_stats)) fprintf(stderr, "expert stats loaded\n");
        if (pin_gb > 0) {
            size_t b = eng.pin((size_t)(pin_gb * 1e9), {}, (size_t)(map_gb * 1e9));
            fprintf(stderr, "pinned %.2f GB in RAM (%.2f GB as file mappings)\n", b / 1e9, eng.file().mapped_bytes() / 1e9);
        }
        if (!eval_out.empty()) {
            // Research: the raw text (-f) read as context, then its last eval_n tokens fed one
            // by one; every step's full logits (fp32) go to eval_out, to compare variants.
            std::vector<int> ids = eng.tokenizer().encode(prompt);
            const size_t P = ids.size() - eval_n;
            fprintf(stderr, "eval: %zu context tokens, %d scored\n", P, eval_n);
            FILE* ef = fopen(eval_out.c_str(), "wb");
            auto t0 = std::chrono::steady_clock::now();
            const std::vector<float>* lg = &eng.forward(std::vector<int>(ids.begin(), ids.begin() + P));
            auto t1 = std::chrono::steady_clock::now();
            const auto tm0 = eng.timing;
            for (size_t i = P; i < ids.size(); i++) {
                fwrite(lg->data(), 4, lg->size(), ef);
                lg = &eng.forward({ids[i]});
            }
            auto t2 = std::chrono::steady_clock::now();
            fclose(ef);
            if (eng.moe_stats.pairs)
                fprintf(stderr, "adaptive top-k: %.1f%% of pairs left out\n", 100.0 * eng.moe_stats.pairs_cut / eng.moe_stats.pairs);
            fprintf(stderr, "eval: prompt %.2fs (full attention %.2fs), %d steps %.4fs each, full attention %.4fs each\n",
                    std::chrono::duration<double>(t1 - t0).count(), tm0.gqa, eval_n,
                    std::chrono::duration<double>(t2 - t1).count() / eval_n, (eng.timing.gqa - tm0.gqa) / eval_n);
            return 0;
        }
        if (!dump.empty()) {
            std::vector<int> ids;
            std::stringstream ss(dump);
            for (std::string t; std::getline(ss, t, ',');) ids.push_back(std::stoi(t));
            // First `prefill` tokens as one batch, the rest one by one (exercises both paths).
            printf("[");
            std::vector<int> first(ids.begin(), ids.begin() + prefill);
            auto emit = [&](const std::vector<float>& lg, bool comma) {
                printf("%s[", comma ? "," : "");
                static const char* fmt = getenv("GLM_DUMP_EXACT") ? "%s%.9g" : "%s%.6g";  // exact: round-trips a float
                for (int i = 0; i < 4096 && i < (int)lg.size(); i++) printf(fmt, i ? "," : "", lg[i]);
                printf("]");
            };
            emit(eng.forward(first), false);
            for (size_t i = prefill; i < ids.size(); i++) emit(eng.forward({ids[i]}), true);
            printf("]\n");
            return 0;
        }
        std::string text = raw ? prompt : eng.chat_prompt(prompt, true);
        std::vector<int> ids = eng.tokenizer().encode(text);
        fprintf(stderr, "prompt: %zu tokens\n", ids.size());
        // Book 17.38: hidden states of every layer output, all positions (records: layer, T, T*D floats),
        // and the token ids (prompt, then each token written). Use --no-spec, no prefill group.
        FILE* hf = nullptr;
        FILE* idf = nullptr;
        if (!dump_hidden.empty()) {
            hf = fopen((dump_hidden + ".h").c_str(), "wb");
            idf = fopen((dump_hidden + ".ids").c_str(), "wb");
            fwrite(ids.data(), 4, ids.size(), idf);
            const int D = eng.config().hidden;
            eng.on_hidden = [hf, D](int l, const float* x, int T) {
                const int32_t hdr[2] = {l, T};
                fwrite(hdr, 4, 2, hf);
                fwrite(x, 4, (size_t)T * D, hf);
            };
        }
        auto t0 = std::chrono::steady_clock::now();
        eng.on_layer = [](int l, int nl) { fprintf(stderr, "\r  layer %d/%d", l + 1, nl); };
        const std::vector<float>* lg = &eng.forward(ids);
        auto t1 = std::chrono::steady_clock::now();
        fprintf(stderr, "\rprefill: %.2fs, %.2f GB read\n", std::chrono::duration<double>(t1 - t0).count(),
                eng.file().stats.bytes / 1e9);
        eng.on_layer = nullptr;
        SampleParams sp;
        sp.temperature = temp;
        (void)lg;
        int produced = 0;
        uint64_t b1 = eng.file().stats.bytes, w1 = eng.file().stats.wait_ns, p1 = eng.file().stats.planned,
                 u1 = eng.file().stats.unplanned;
        const double j1 = cpu_joules();
        const Engine::Timing tw0 = eng.timing;
        const auto sp0 = eng.spec_stats;
        bool done = false;
        while (!done && produced < n) {
            for (int id : eng.decode_step(sp)) {
                if (eng.is_eos(id) || produced >= n) { done = true; break; }
                fputs(eng.tokenizer().token_bytes(id).c_str(), stdout);
                if (idf) fwrite(&id, 4, 1, idf);
                produced++;
            }
            fflush(stdout);
        }
        auto t2 = std::chrono::steady_clock::now();
        if (hf) { eng.on_hidden = nullptr; fclose(hf); fclose(idf); }
        double s = std::chrono::duration<double>(t2 - t1).count();
        const double j = cpu_joules() - j1;
        fprintf(stderr, "\n%d tokens in %.2fs (%.2f s/token), %.2f GB read while generating (%.2f GB/token)\n", produced, s,
                produced ? s / produced : 0.0, (eng.file().stats.bytes - b1) / 1e9,
                produced ? (eng.file().stats.bytes - b1) / 1e9 / produced : 0.0);
        fprintf(stderr, "energy: CPU %.1f J while generating (%.2f J/token, %.1f W avg)\n", j, produced ? j / produced : 0.0,
                s > 0 ? j / s : 0.0);
        const Engine::Timing tg = eng.timing;
        {
            const int passes = eng.spec_stats.passes - sp0.passes;
            const double k = passes ? 1e3 / passes : 0;
            fprintf(stderr, "writing per pass (%d passes, %.2f tokens/pass): full attention %.1f ms, linear-attention layers %.1f ms (state %.1f, projections %.1f), mlp %.1f ms, head %.1f ms, drafts %.1f ms, rollback %.1f ms, total %.1f ms\n",
                    passes, passes ? (double)produced / passes : 0.0, (tg.gqa - tw0.gqa) * k, (tg.gdn_layer - tw0.gdn_layer) * k,
                    (tg.gdn_state - tw0.gdn_state) * k, (tg.gdn_proj - tw0.gdn_proj) * k, (tg.mlp - tw0.mlp) * k, (tg.head - tw0.head) * k,
                    (tg.draft - tw0.draft) * k, (tg.rollback - tw0.rollback) * k, s * k);
        }
        {  // book 17.38: verify pass time by token count
            std::string row;
            char b[64];
            for (int T = 1; T < Engine::kPassSlots; T++)
                if (eng.pass_n[T]) { snprintf(b, sizeof b, " %d:%.1fms/%.2ftok(%ld)", T, eng.pass_ms[T] / eng.pass_n[T], (double)eng.pass_tok[T] / eng.pass_n[T], eng.pass_n[T]); row += b; }
            fprintf(stderr, "verify pass ms by tokens:%s; guess %.2f ms\n", row.c_str(),
                    eng.draft_total_n ? eng.draft_total_ms / eng.draft_total_n : 0.0);
        }
        fprintf(stderr, "time (incl. prefill): attention %.2fs (linear-attention layers %.2fs with GDN state %.2fs and projections %.2fs, full attention %.2fs), mlp %.2fs, head %.2fs, drafts %.2fs, rollback %.2fs\n",
                tg.attn, tg.gdn_layer, tg.gdn_state, tg.gdn_proj, tg.gqa, tg.mlp, tg.head, tg.draft, tg.rollback);
        fprintf(stderr, "parallel sections: %llu\n", (unsigned long long)glm::g_parallel_sections.load());
        if (getenv("GLM_SECTION_TRACE")) glm::print_section_sites(stderr);
    if (gpu::enabled) { const auto g = gpu::stats(); fprintf(stderr, "gpu: %ld matmuls in %ld command buffers, %.2fs (copies %.2fs, GPU busy %.2fs)\n", g.calls, g.batches, g.seconds, g.copy_seconds, g.busy_seconds); fprintf(stderr, "gpu: %ld in place, host buffers %ld new (%.2fs) %ld reused, peak %.2f GB\n", g.inplace, g.host_new, g.host_new_seconds, g.host_reused, g.host_peak_bytes / 1e9); fprintf(stderr, "gpu: copied %.2f GB weights, %.2f GB inputs, %.2f GB outputs\n", g.copied_w / 1e9, g.copied_x / 1e9, g.copied_y / 1e9); fprintf(stderr, "gpu: tile %d%s%s\n", gpu::tile_variant(), gpu::tile_report().empty() ? "" : ", timed ", gpu::tile_report().c_str()); if (g.mps_calls) fprintf(stderr, "gpu: %ld matmuls by MPS\n", g.mps_calls); if (g.tensor_calls) fprintf(stderr, "gpu: %ld matmuls as half-precision tensor products\n", g.tensor_calls); if (g.attn_calls) fprintf(stderr, "gpu: %ld prompt attention calls, %.2fs GPU\n", g.attn_calls, g.attn_seconds); if (g.wrapped || g.wrap_failed) fprintf(stderr, "gpu: %ld ranges used in place, %ld copied (small or not wrappable)\n", g.wrapped, g.wrap_failed); }
        if (tg.moe_resident + tg.moe_streamed > 0)
            fprintf(stderr, "moe: route %.2fs, wait %.2fs, math in memory %.2fs (%.1f GB, %.1f GB/s), math read from flash %.2fs (%.1f GB, %.1f GB/s), rest %.2fs\n",
                    tg.moe_route, tg.moe_wait, tg.moe_resident, tg.moe_bytes_resident / 1e9,
                    tg.moe_bytes_resident / 1e9 / std::max(1e-9, tg.moe_resident), tg.moe_streamed, tg.moe_bytes_streamed / 1e9,
                    tg.moe_bytes_streamed / 1e9 / std::max(1e-9, tg.moe_streamed),
                    tg.mlp - tg.moe_route - tg.moe_wait - tg.moe_resident - tg.moe_streamed);
        const IOStats& io = eng.file().stats;
        fprintf(stderr, "flash wait: %.2fs of %.2fs (%.0f%%); groups planned %llu, on demand %llu, hinted %llu (used %llu)\n",
                (io.wait_ns - w1) / 1e9, s, s > 0 ? 100.0 * (io.wait_ns - w1) / 1e9 / s : 0.0,
                (unsigned long long)(io.planned - p1), (unsigned long long)(io.unplanned - u1), (unsigned long long)io.hinted,
                (unsigned long long)io.hint_hits);
        fprintf(stderr, "read-ahead unused: %.2f GB dropped (%.2f GB of it skipped before reading), %.2f GB still in flight at the end\n",
                io.dropped_bytes / 1e9, io.skipped_bytes / 1e9, eng.file().readahead_pending() / 1e9);
        if (eng.moe_stats.pairs)  // book 17.38
            fprintf(stderr, "adaptive top-k: %llu of %llu (token, expert) pairs left out (%.1f%%)\n",
                    (unsigned long long)eng.moe_stats.pairs_cut, (unsigned long long)eng.moe_stats.pairs,
                    100.0 * eng.moe_stats.pairs_cut / eng.moe_stats.pairs);
        if (eng.config().qwen_moe)
            fprintf(stderr, "experts: %llu used, %.0f%% from cache (%.2f GB cached), %.0f%% of the rest predicted\n",
                    (unsigned long long)eng.moe_stats.lookups,
                    eng.moe_stats.lookups ? 100.0 * eng.moe_stats.cached / eng.moe_stats.lookups : 0.0,
                    eng.expert_cache_bytes() / 1e9,
                    eng.moe_stats.lookups > eng.moe_stats.cached
                        ? 100.0 * eng.moe_stats.predicted_used / (eng.moe_stats.lookups - eng.moe_stats.cached) : 0.0);
        if (eng.config().qwen_moe && eng.moe_stats.missed)
            fprintf(stderr, "experts not in memory: %llu (%.2f GB), skipped %llu (%.2f GB, %.1f%% of those bytes)\n",
                    (unsigned long long)eng.moe_stats.missed, eng.moe_stats.missed_bytes / 1e9,
                    (unsigned long long)eng.moe_stats.skipped, eng.moe_stats.skipped_bytes / 1e9,
                    100.0 * eng.moe_stats.skipped_bytes / std::max(1.0, eng.moe_stats.missed_bytes));
        if (eng.has_mtp() && spec)
            fprintf(stderr, "speculation: %d passes, %d/%d drafts accepted (%.0f%%), %.2f tokens/pass\n",
                    eng.spec_stats.passes, eng.spec_stats.accepted, eng.spec_stats.drafted,
                    eng.spec_stats.drafted ? 100.0 * eng.spec_stats.accepted / eng.spec_stats.drafted : 0.0,
                    eng.spec_stats.passes ? (double)(eng.spec_stats.tokens - 1) / eng.spec_stats.passes : 0.0);
        if (eng.moe_stats.mtp_skipped) fprintf(stderr, "speculation: %llu MTP experts not in memory, skipped\n", (unsigned long long)eng.moe_stats.mtp_skipped);
        if (eng.evict_cut_) fprintf(stderr, "speculation: %ld guesses not verified (cost-aware, book 17.34)\n", eng.evict_cut_);
        if (eng.draft_vocab_size())
            fprintf(stderr, "speculation: guess list +%d tokens from the conversation, %ld guesses over the whole vocabulary\n",
                    eng.draft_extra_size(), eng.widened_);
        if (!expert_stats.empty()) eng.save_expert_stats(expert_stats);
        if (eng.route_dump) fclose(eng.route_dump);
    } catch (std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
