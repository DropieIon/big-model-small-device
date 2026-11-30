// glmconvert: Hugging Face checkpoint -> .glms (Qwen3.5/3.8 dense hybrids, GLM-5.3-Flash)
//
//   glmconvert --model /path/to/hf_dir     --out model.glms [options]
//   glmconvert --hf Qwen/Qwen3.8-27B       --out model.glms [options]   (streams over HTTP, no local copy)
//
// options: --attn q1|q4|q8|bf16  --ffn ...  --experts ...  --lm ...  --max-context N  --max-layers N  --no-resume
#include "../engine/convert.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <curl/curl.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <atomic>
#include <mutex>
#include <vector>

using namespace glm;

namespace {
struct Buf {
    uint8_t* dst;
    size_t cap, len;
    std::string* str;
};
size_t on_data(char* p, size_t sz, size_t n, void* u) {
    Buf* b = (Buf*)u;
    size_t k = sz * n;
    if (b->str) { b->str->append(p, k); return k; }
    if (b->len + k > b->cap) return 0;  // server sent more than asked: abort
    std::memcpy(b->dst + b->len, p, k);
    b->len += k;
    return k;
}
void http_get(const std::string& url, uint64_t off, uint64_t n, Buf& b) {
    for (int attempt = 0;; attempt++) {
        b.len = 0;
        if (b.str) b.str->clear();
        CURL* c = curl_easy_init();
        curl_easy_setopt(c, CURLOPT_URL, url.c_str());
        curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(c, CURLOPT_USERAGENT, "glmconvert/1.0");
        curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, on_data);
        curl_easy_setopt(c, CURLOPT_WRITEDATA, &b);
        curl_easy_setopt(c, CURLOPT_LOW_SPEED_LIMIT, 1024L);
        curl_easy_setopt(c, CURLOPT_LOW_SPEED_TIME, 60L);
        char range[64];
        if (n) {
            snprintf(range, sizeof range, "%llu-%llu", (unsigned long long)off, (unsigned long long)(off + n - 1));
            curl_easy_setopt(c, CURLOPT_RANGE, range);
        }
        CURLcode rc = curl_easy_perform(c);
        long code = 0;
        curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
        curl_easy_cleanup(c);
        bool ok = rc == CURLE_OK && (code == 200 || code == 206) && (!n || b.len == n);
        if (ok) return;
        if (code == 404) throw std::runtime_error("404: " + url);
        if (attempt >= 6) throw std::runtime_error("download failed: " + url + " (http " + std::to_string(code) + ")");
        std::this_thread::sleep_for(std::chrono::seconds(1 << std::min(attempt, 4)));
    }
}
}  // namespace

int main(int argc, char** argv) {
    std::string dir, hf, out;
    ConvertOptions opt;
    bool experts_set = false, verify = false;
    try {
        for (int i = 1; i < argc; i++) {
            std::string a = argv[i];
            auto nxt = [&] { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return std::string(argv[++i]); };
            if (a == "--model") dir = nxt();
            else if (a == "--hf") hf = nxt();
            else if (a == "--out") out = nxt();
            else if (a == "--attn") opt.attn = parse_quant(nxt());
            else if (a == "--ffn") opt.ffn = parse_quant(nxt());
            else if (a == "--experts") { opt.experts = parse_quant(nxt()); experts_set = true; }
            else if (a == "--lm") opt.lm = parse_quant(nxt());
            else if (a == "--embed") opt.embed = parse_quant(nxt());
            else if (a == "--smallest") opt.attn = opt.ffn = opt.lm = opt.embed = DType::Q1_0;
            else if (a == "--max-layers") opt.max_layers = std::stoi(nxt());
            else if (a == "--max-context") opt.max_context = std::stoi(nxt());
            else if (a == "--no-resume") opt.resume = false;
            else if (a == "--verify") verify = true;
            else if (a == "--append-mtp") opt.append_mtp = true;
            else if (a == "--stop-after-stage") opt.stop_after_stage = std::stoi(nxt());  // testing
            else throw std::runtime_error("unknown arg " + a);
        }
        if (!experts_set) opt.experts = opt.ffn;  // (--smallest sets ffn, so experts follow)
        if ((dir.empty() == hf.empty()) || (out.empty() && !verify))
            throw std::runtime_error(
                "usage: glmconvert (--model HF_DIR | --hf ORG/REPO) --out FILE.glms [--attn q1|q4|q8|bf16] [--ffn ..] "
                "[--experts ..] [--lm ..] [--max-context N] [--max-layers N] [--no-resume]");
        curl_global_init(CURL_GLOBAL_DEFAULT);
        std::unique_ptr<Source> src;
        if (!dir.empty()) src = make_dir_source(dir);
        else {
            HttpFetcher f;
            // Large ranges: 8 MB parts over 8 parallel connections.
            f.fetch = [](const std::string& url, uint64_t off, uint64_t n, void* dst) {
                const uint64_t part = 8ull << 20;
                const size_t parts = (size_t)((n + part - 1) / part);
                std::atomic<size_t> next{0};
                std::string err;
                std::mutex mu;
                auto worker = [&] {
                    for (size_t i; (i = next++) < parts;) {
                        const uint64_t a = i * part, k = std::min(part, n - a);
                        try {
                            Buf b{(uint8_t*)dst + a, k, 0, nullptr};
                            http_get(url, off + a, k, b);
                        } catch (std::exception& e) {
                            std::lock_guard<std::mutex> l(mu);
                            err = e.what();
                            next = parts;
                        }
                    }
                };
                std::vector<std::thread> ts;
                for (size_t t = 1; t < std::min<size_t>(8, parts); t++) ts.emplace_back(worker);
                worker();
                for (auto& t : ts) t.join();
                if (!err.empty()) throw std::runtime_error(err);
            };
            f.fetch_all = [](const std::string& url) {
                std::string s;
                Buf b{nullptr, 0, 0, &s};
                http_get(url, 0, 0, b);
                return s;
            };
            src = make_hf_source(hf, f);
        }
        if (verify) {
            printf("%s\n", verify_model(*src, opt).c_str());
            printf("downloaded %.1f MB for verification\n", src->bytes_read / 1e6);
            return 0;
        }
        auto t0 = std::chrono::steady_clock::now();
        opt.progress = [&](const ConvertProgress& p) {
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr, "\r[%3d/%3d] %-28s read %6.2f / %6.2f GB  %5.1f MB/s  wrote %6.2f GB   ", p.stage, p.stages,
                    p.message.c_str(), p.bytes_read / 1e9, p.bytes_total / 1e9, s > 0 ? p.bytes_read / 1e6 / s : 0.0,
                    p.bytes_written / 1e9);
            if (p.stage == p.stages) fprintf(stderr, "\n");
        };
        convert_model(*src, out, opt);
        fprintf(stderr, "wrote %s\n", out.c_str());
    } catch (std::exception& e) {
        fprintf(stderr, "\nerror: %s\n", e.what());
        return 1;
    }
    return 0;
}
