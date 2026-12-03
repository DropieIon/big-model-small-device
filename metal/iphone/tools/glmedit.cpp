// glmedit: research harness for forward-only model edits (router bias, residual steering).
// The model is loaded once; each prompt / text starts from a fresh context.
//
//   glmedit MODEL [edits] gen LIST OUTDIR [-n 384] [--stop STR]...
//       LIST: lines "id<TAB>prompt_file". Greedy completion of each raw prompt (no chat
//       template) until EOS, -n tokens, or a stop string; writes OUTDIR/id.txt (skips ids
//       already done, so a run can be resumed).
//   glmedit MODEL [edits] score LIST OUT.bin [--max-tok 1024]
//       LIST: one text file per line. Each file's first max-tok tokens are run in 128-token
//       passes; writes  int32 L, E, D;  double tokens, nll;  float counts[L][E] (tokens routed
//       to each expert);  float mean[L][D] (mean residual after each layer).
//       Prints the loss (nats/token) to stdout.
//
// edits: --bias FILE (float32 [L][E], added to router logits) --bias-scale A
//        --steer FILE (float32 [L][D], added to the residual after layer l) --steer-scale B
//        --draft N (MTP guesses per pass, speed only) --threads N
#include "../engine/glm_engine.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <sys/stat.h>

using namespace glm;

static std::vector<float> read_f32(const std::string& path, size_t n, float scale) {
    std::vector<float> v(n);
    FILE* f = fopen(path.c_str(), "rb");
    if (!f || fread(v.data(), 4, n, f) != n) throw std::runtime_error("cannot read " + std::to_string(n) + " floats from " + path);
    fclose(f);
    for (float& x : v) x *= scale;
    return v;
}

static std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string unescape(const std::string& s) {  // "\n" in a stop string means a newline
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 'n') { o += '\n'; i++; }
        else if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 't') { o += '\t'; i++; }
        else o += s[i];
    }
    return o;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: glmedit MODEL [--bias F --bias-scale A --steer F --steer-scale B] gen|score ...\n");
        return 1;
    }
    std::string model = argv[1], bias_f, steer_f, mode;
    float bias_scale = 1, steer_scale = 1;
    int draft = 3, threads = 0, i = 2;
    for (; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--bias" && i + 1 < argc) bias_f = argv[++i];
        else if (a == "--bias-scale" && i + 1 < argc) bias_scale = (float)atof(argv[++i]);
        else if (a == "--steer" && i + 1 < argc) steer_f = argv[++i];
        else if (a == "--steer-scale" && i + 1 < argc) steer_scale = (float)atof(argv[++i]);
        else if (a == "--draft" && i + 1 < argc) draft = atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
        else { mode = a; i++; break; }
    }
    if (mode != "gen" && mode != "score") { fprintf(stderr, "mode must be gen or score\n"); return 1; }
    try {
        set_compute_threads(threads);
        EngineOptions eo;
        eo.max_context = 4096;
        Engine eng(model, eo);
        const Config& c = eng.config();
        const int L = c.n_layers, E = c.n_experts, D = c.hidden;
        if (!bias_f.empty()) eng.router_bias = read_f32(bias_f, (size_t)L * E, bias_scale);
        if (!steer_f.empty()) eng.steer = read_f32(steer_f, (size_t)L * D, steer_scale);
        eng.draft_len = draft;
        eng.speculative = draft > 0;
        auto t0 = std::chrono::steady_clock::now();
        auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

        if (mode == "gen") {
            if (i + 1 >= argc) throw std::runtime_error("gen LIST OUTDIR");
            std::string list = argv[i], outdir = argv[i + 1];
            int n = 384;
            std::vector<std::string> stops;
            for (i += 2; i < argc; i++) {
                std::string a = argv[i];
                if (a == "-n" && i + 1 < argc) n = atoi(argv[++i]);
                else if (a == "--stop" && i + 1 < argc) stops.push_back(unescape(argv[++i]));
            }
            mkdir(outdir.c_str(), 0755);
            std::ifstream lf(list);
            SampleParams sp;
            sp.temperature = 0;
            long total_tok = 0;
            int done_n = 0;
            for (std::string line; std::getline(lf, line);) {
                const size_t tab = line.find('\t');
                if (tab == std::string::npos) continue;
                const std::string id = line.substr(0, tab), out = outdir + "/" + id + ".txt";
                struct stat st;
                if (stat(out.c_str(), &st) == 0) continue;
                eng.reset();
                const std::vector<int> ids = eng.tokenizer().encode(slurp(line.substr(tab + 1)));
                eng.forward(ids);
                std::string text;
                int produced = 0;
                bool stop = false;
                while (!stop && produced < n) {
                    for (int id_ : eng.decode_step(sp)) {
                        if (eng.is_eos(id_) || produced >= n) { stop = true; break; }
                        text += eng.tokenizer().token_bytes(id_);
                        produced++;
                        for (const std::string& s : stops) {
                            const size_t p = text.find(s);
                            if (p != std::string::npos) { text.resize(p); stop = true; break; }
                        }
                        if (stop) break;
                    }
                }
                std::string tmp = out + ".tmp";
                FILE* f = fopen(tmp.c_str(), "wb");
                fwrite(text.data(), 1, text.size(), f);
                fclose(f);
                rename(tmp.c_str(), out.c_str());
                total_tok += produced;
                done_n++;
                fprintf(stderr, "[%7.1fs] %s: %d tokens (%.3f s/token overall)\n", secs(), id.c_str(), produced,
                        total_tok ? secs() / total_tok : 0.0);
            }
            fprintf(stderr, "gen: %d prompts, %ld tokens, %.1fs\n", done_n, total_tok, secs());
            return 0;
        }

        // score
        if (i + 1 >= argc) throw std::runtime_error("score LIST OUT.bin");
        std::string list = argv[i], outp = argv[i + 1];
        int max_tok = 1024;
        for (i += 2; i < argc; i++)
            if (std::string(argv[i]) == "--max-tok" && i + 1 < argc) max_tok = atoi(argv[++i]);
        std::vector<float> counts((size_t)L * E, 0.f);
        std::vector<double> hsum((size_t)L * D, 0.0);
        eng.on_route = [&](int l, const int* ex, int T, int K) {
            if (l < 0 || l >= L) return;
            for (int t = 0; t < T * K; t++)
                if (ex[t] >= 0 && ex[t] < E) counts[(size_t)l * E + ex[t]] += 1.f;
        };
        eng.on_hidden = [&](int l, const float* x, int T) {
            for (int t = 0; t < T; t++)
                for (int d = 0; d < D; d++) hsum[(size_t)l * D + d] += x[(size_t)t * D + d];
        };
        double ntok = 0, nll = 0;
        std::ifstream lf(list);
        const int V = (int)c.vocab;
        int files = 0;
        for (std::string path; std::getline(lf, path);) {
            if (path.empty()) continue;
            std::vector<int> ids = eng.tokenizer().encode(slurp(path));
            if ((int)ids.size() > max_tok) ids.resize(max_tok);
            if (ids.size() < 2) continue;
            eng.reset();
            constexpr size_t kChunk = 128;
            for (size_t o = 0; o < ids.size(); o += kChunk) {
                std::vector<int> piece(ids.begin() + o, ids.begin() + std::min(ids.size(), o + kChunk));
                const std::vector<float>& lg = eng.forward_all(piece);
                for (size_t t = 0; t < piece.size(); t++) {
                    const size_t next = o + t + 1;
                    if (next >= ids.size()) break;
                    const float* row = &lg[t * V];
                    float mx = row[0];
                    for (int v = 1; v < V; v++) mx = std::max(mx, row[v]);
                    double s = 0;
                    for (int v = 0; v < V; v++) s += std::exp((double)row[v] - mx);
                    nll += std::log(s) + mx - row[ids[next]];
                    ntok += 1;
                }
            }
            files++;
            fprintf(stderr, "[%7.1fs] %d files, %.0f tokens, loss %.4f\n", secs(), files, ntok, nll / std::max(1.0, ntok));
        }
        // hidden means are over every token run (including each file's last one)
        double hidden_tok = 0;
        for (int e = 0; e < E; e++) hidden_tok += counts[e];
        hidden_tok /= c.top_k;
        FILE* f = fopen(outp.c_str(), "wb");
        const int32_t hdr[3] = {L, E, D};
        fwrite(hdr, 4, 3, f);
        fwrite(&ntok, 8, 1, f);
        fwrite(&nll, 8, 1, f);
        fwrite(counts.data(), 4, counts.size(), f);
        std::vector<float> mean(hsum.size());
        for (size_t k = 0; k < mean.size(); k++) mean[k] = (float)(hsum[k] / std::max(1.0, hidden_tok));
        fwrite(mean.data(), 4, mean.size(), f);
        fclose(f);
        printf("%.6f\n", nll / std::max(1.0, ntok));
        fprintf(stderr, "score: %d files, %.0f tokens, loss %.4f nats/token, %.1fs\n", files, ntok, nll / std::max(1.0, ntok), secs());
    } catch (std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
