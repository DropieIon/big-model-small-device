#include "convert.h"

#include "json.h"
#include "kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <list>
#include <map>
#include <stdexcept>
#include <unistd.h>

namespace glm {

DType parse_quant(const std::string& s) {
    if (s == "q4") return DType::Q4_0;
    if (s == "q8") return DType::Q8_0;
    if (s == "q1") return DType::Q1_0;
    if (s == "bf16") return DType::BF16;
    throw std::runtime_error("quant must be q1|q4|q8|bf16");
}

// ------------------------------------------------------------------ sources
namespace {

void pread_all(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* d = (uint8_t*)dst;
    while (n) {
        ssize_t r = pread(fd, d, n, (off_t)off);
        if (r <= 0) throw std::runtime_error("read failed");
        d += r; off += r; n -= r;
    }
}

struct DirSource : Source {
    std::string dir;
    std::map<std::string, int> fds;
    explicit DirSource(std::string d) : dir(std::move(d)) {}
    ~DirSource() override { for (auto& kv : fds) close(kv.second); }
    std::string read_file(const std::string& name) override {
        FILE* f = fopen((dir + "/" + name).c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + dir + "/" + name);
        std::string s;
        char buf[1 << 16];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
        fclose(f);
        return s;
    }
    void read(const std::string& file, uint64_t off, uint64_t n, void* dst) override {
        auto it = fds.find(file);
        if (it == fds.end()) {
            int fd = open((dir + "/" + file).c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("cannot open " + file);
            it = fds.emplace(file, fd).first;
        }
        pread_all(it->second, dst, n, off);
        bytes_read += n;
    }
    std::vector<std::string> safetensors_files() override {
        std::vector<std::string> files;
        DIR* d = opendir(dir.c_str());
        if (!d) throw std::runtime_error("cannot open dir " + dir);
        while (dirent* e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") files.push_back(n);
        }
        closedir(d);
        return files;
    }
};

struct HfSource : Source {
    std::string base;
    HttpFetcher f;
    HfSource(const std::string& repo, HttpFetcher fx, const std::string& rev)
        : base(repo.rfind("http", 0) == 0 ? repo + "/" : "https://huggingface.co/" + repo + "/resolve/" + rev + "/"),
          f(std::move(fx)) {}  // a full http(s) base URL is also accepted (used by tests)
    std::string read_file(const std::string& name) override {
        std::string s = f.fetch_all(base + name);
        bytes_read += s.size();
        return s;
    }
    void read(const std::string& file, uint64_t off, uint64_t n, void* dst) override {
        f.fetch(base + file, off, n, dst);
        bytes_read += n;
    }
    std::vector<std::string> safetensors_files() override {
        std::string idx;
        try { idx = read_file("model.safetensors.index.json"); } catch (...) { return {"model.safetensors"}; }
        Json j = Json::parse(idx);
        std::vector<std::string> files;
        for (auto& kv : j["weight_map"].obj)
            if (std::find(files.begin(), files.end(), kv.second.str) == files.end()) files.push_back(kv.second.str);
        return files;
    }
};

}  // namespace

std::unique_ptr<Source> make_dir_source(const std::string& dir) { return std::make_unique<DirSource>(dir); }
std::unique_ptr<Source> make_hf_source(const std::string& repo, HttpFetcher f, const std::string& rev) {
    return std::make_unique<HfSource>(repo, std::move(f), rev);
}

// ------------------------------------------------------------------ checkpoint (safetensors over a Source)
namespace {

float fp8_e4m3(uint8_t v) {
    int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
    float f;
    if (e == 15 && m == 7) f = NAN;
    else if (e == 0) f = std::ldexp((float)m, -9);
    else f = std::ldexp(1.f + m / 8.f, e - 7);
    return s ? -f : f;
}

struct STensor {
    std::string file, dtype;
    std::vector<int64_t> shape;
    uint64_t off = 0, nbytes = 0;
    int64_t rows() const { return shape.empty() ? 1 : shape[0]; }
    int64_t cols() const {
        int64_t c = 1;
        for (size_t i = 1; i < shape.size(); i++) c *= shape[i];
        return shape.empty() ? 1 : c;
    }
    size_t esize() const { return dtype == "F32" ? 4 : dtype == "F8_E4M3" ? 1 : 2; }
};

struct Checkpoint {
    Source& src;
    std::map<std::string, STensor> t;
    int block = 128;
    float lut8[256];
    size_t cache_budget, cache_used = 0;
    std::list<std::pair<std::string, std::vector<uint8_t>>> lru;  // front = most recent

    Checkpoint(Source& s, size_t budget) : src(s), cache_budget(budget) {
        for (int i = 0; i < 256; i++) lut8[i] = fp8_e4m3((uint8_t)i);
        auto files = src.safetensors_files();
        if (files.empty()) throw std::runtime_error("no .safetensors files");
        for (auto& f : files) {
            uint64_t n;
            src.read(f, 0, 8, &n);
            std::string h(n, '\0');
            src.read(f, 8, n, &h[0]);
            Json j = Json::parse(h);
            for (auto& kv : j.obj) {
                if (kv.first == "__metadata__") continue;
                STensor s;
                s.file = f;
                s.dtype = kv.second["dtype"].str;
                for (auto& x : kv.second["shape"].arr) s.shape.push_back(x.i64());
                s.off = 8 + n + (uint64_t)kv.second["data_offsets"][0].i64();
                s.nbytes = (uint64_t)kv.second["data_offsets"][1].i64() - (uint64_t)kv.second["data_offsets"][0].i64();
                t.emplace(kv.first, s);
            }
        }
    }
    bool has(const std::string& n) const { return t.count(n) != 0; }
    const STensor& get(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) throw std::runtime_error("missing tensor: " + n);
        return it->second;
    }
    // Whole tensor bytes from the LRU cache (fetched once), or null if too big to cache.
    const uint8_t* cached(const std::string& n) {
        const STensor& s = get(n);
        if (s.nbytes > cache_budget / 2) return nullptr;
        for (auto it = lru.begin(); it != lru.end(); ++it)
            if (it->first == n) {
                lru.splice(lru.begin(), lru, it);
                return lru.front().second.data();
            }
        while (cache_used + s.nbytes > cache_budget && !lru.empty()) {
            cache_used -= lru.back().second.size();
            lru.pop_back();
        }
        std::vector<uint8_t> buf(s.nbytes);
        src.read(s.file, s.off, s.nbytes, buf.data());
        cache_used += buf.size();
        lru.emplace_front(n, std::move(buf));
        return lru.front().second.data();
    }
    void drop_cache() { lru.clear(); cache_used = 0; }

    // Rows [r0, r1) as float32 (FP8 is dequantized with its block scales).
    std::vector<float> rows(const std::string& n, int64_t r0, int64_t r1) {
        const STensor& s = get(n);
        const int64_t C = s.cols(), R = r1 - r0;
        const size_t es = s.esize();
        std::vector<float> out(R * C);
        std::vector<uint8_t> tmp;
        const uint8_t* bytes = cached(n);
        if (bytes) bytes += r0 * C * es;
        else {
            tmp.resize(R * C * es);
            src.read(s.file, s.off + r0 * C * es, tmp.size(), tmp.data());
            bytes = tmp.data();
        }
        if (s.dtype == "F32") std::memcpy(out.data(), bytes, R * C * 4);
        else if (s.dtype == "BF16" || s.dtype == "F16") {
            const uint16_t* b = (const uint16_t*)bytes;
            const bool bf = s.dtype == "BF16";
            for (int64_t i = 0; i < R * C; i++) out[i] = bf ? bf16_to_f32(b[i]) : fp16_to_f32(b[i]);
        } else if (s.dtype == "F8_E4M3") {
            const float* scales = (const float*)cached(n + "_scale_inv");
            const int64_t sb = (C + block - 1) / block;
            for (int64_t r = 0; r < R; r++) {
                const float* sr = scales + ((r0 + r) / block) * sb;
                for (int64_t c = 0; c < C; c++) out[r * C + c] = lut8[bytes[r * C + c]] * sr[c / block];
            }
        } else throw std::runtime_error("unsupported dtype " + s.dtype + " for " + n);
        return out;
    }
    std::vector<float> all(const std::string& n) { return rows(n, 0, get(n).rows()); }
    // Book 17.36: a tensor's bytes as stored (int32 sign words, int64 shapes).
    std::vector<uint8_t> raw(const std::string& n) {
        const STensor& s = get(n);
        std::vector<uint8_t> b(s.nbytes);
        src.read(s.file, s.off, s.nbytes, b.data());
        return b;
    }
};

// ------------------------------------------------------------------ .glms writer (resumable)
struct Writer {
    struct T { std::string name; DType dt; uint32_t rows, cols; uint64_t rel, nbytes; };
    struct G { std::string name; uint64_t off, size; std::vector<T> ts; };
    FILE* f = nullptr;
    uint64_t pos = 0;
    std::vector<G> groups;
    std::string path, state_path, sig;
    int stage_done = -1;

    std::string existing_config;  // append mode: the file's current config JSON

    // Append mode: reopen a finished .glms, drop its directory, keep its groups.
    struct Append {};
    Writer(const std::string& p, Append) : path(p), state_path(p + ".partial") {
        f = fopen(path.c_str(), "r+b");
        if (!f) throw std::runtime_error("cannot open " + path);
        FileHeader h;
        if (fread(&h, sizeof h, 1, f) != 1 || std::memcmp(h.magic, kMagic, 8) != 0)
            throw std::runtime_error("not a .glms file: " + path);
        std::string d(h.dir_size, '\0');
        fseek(f, (long)h.dir_offset, SEEK_SET);
        if (fread(&d[0], 1, d.size(), f) != d.size()) throw std::runtime_error("truncated directory");
        size_t q = 0;
        auto u32 = [&] { uint32_t v; std::memcpy(&v, &d[q], 4); q += 4; return v; };
        auto u64 = [&] { uint64_t v; std::memcpy(&v, &d[q], 8); q += 8; return v; };
        auto str = [&] { uint32_t k = u32(); std::string r = d.substr(q, k); q += k; return r; };
        existing_config = str();
        uint32_t ng = u32();
        for (uint32_t i = 0; i < ng; i++) {
            G g;
            g.name = str(); g.off = u64(); g.size = u64();
            uint32_t nt = u32();
            for (uint32_t k = 0; k < nt; k++) {
                T t;
                t.name = str(); t.dt = (DType)u32(); t.rows = u32(); t.cols = u32(); t.rel = u64(); t.nbytes = u64();
                g.ts.push_back(t);
            }
            groups.push_back(std::move(g));
        }
        pos = h.dir_offset;
        if (ftruncate(fileno(f), (off_t)pos) != 0) throw std::runtime_error("truncate failed");
        fseek(f, (long)pos, SEEK_SET);
        stage_done = 1 << 30;  // nothing to resume
    }

    Writer(const std::string& p, const std::string& signature, bool resume)
        : path(p), state_path(p + ".partial"), sig(signature) {
        if (resume && load_state()) {
            f = fopen(path.c_str(), "r+b");
            if (f) {
                fseek(f, 0, SEEK_END);
                if ((uint64_t)ftell(f) >= pos && ftruncate(fileno(f), (off_t)pos) == 0) {
                    fseek(f, (long)pos, SEEK_SET);
                    return;
                }
                fclose(f);
            }
        }
        stage_done = -1;
        groups.clear();
        pos = 0;
        f = fopen(path.c_str(), "wb");
        if (!f) throw std::runtime_error("cannot write " + path);
        static const char header_space[kAlign] = {};
        write(header_space, sizeof header_space);
    }
    ~Writer() { if (f) fclose(f); }

    void write(const void* p, size_t n) {
        if (fwrite(p, 1, n, f) != n) throw std::runtime_error("write failed (disk full?)");
        pos += n;
    }
    void pad_to(uint64_t a) {
        static const char z[4096] = {};
        while (pos % a) write(z, std::min<uint64_t>(sizeof z, a - pos % a));
    }
    void begin(const std::string& name) { pad_to(kAlign); groups.push_back({name, pos, 0, {}}); }
    void tensor(const std::string& name, DType dt, int rows, int cols,
                const std::function<void(int r0, int r1, float* dst)>& src) {
        if ((dt == DType::Q4_0 || dt == DType::Q8_0 || dt == DType::Q1_0) && cols % QK) dt = DType::BF16;
        pad_to(64);
        G& g = groups.back();
        T t{name, dt, (uint32_t)rows, (uint32_t)cols, pos - g.off, 0};
        const size_t rb = row_bytes(dt, cols);
        const int chunk = std::max(1, (int)((64u << 20) / ((size_t)cols * 4)));
        std::vector<float> buf;
        std::vector<uint8_t> enc;
        for (int r0 = 0; r0 < rows; r0 += chunk) {
            int r1 = std::min(rows, r0 + chunk), n = r1 - r0;
            buf.resize((size_t)n * cols);
            src(r0, r1, buf.data());
            enc.resize((size_t)n * rb);
            parallel_for(n, [&](int r) {
                const float* x = buf.data() + (size_t)r * cols;
                uint8_t* y = enc.data() + (size_t)r * rb;
                switch (dt) {
                    case DType::F32: std::memcpy(y, x, (size_t)cols * 4); break;
                    case DType::BF16:
                        for (int c = 0; c < cols; c++) {
                            uint32_t u;
                            std::memcpy(&u, &x[c], 4);
                            u += 0x7fff + ((u >> 16) & 1);
                            ((uint16_t*)y)[c] = (uint16_t)(u >> 16);
                        }
                        break;
                    case DType::Q8_0: quantize_row_q8(x, (BlockQ8*)y, cols); break;
                    case DType::Q4_0: quantize_row_q4(x, (BlockQ4*)y, cols); break;
                    case DType::Q1_0: quantize_row_q1(x, (BlockQ1*)y, cols); break;
                    case DType::RAW: break;
                }
            });
            write(enc.data(), enc.size());
        }
        t.nbytes = (uint64_t)rows * rb;
        g.ts.push_back(t);
        g.size = pos - g.off;
    }
    void raw(const std::string& name, const std::string& bytes) {
        pad_to(64);
        G& g = groups.back();
        g.ts.push_back({name, DType::RAW, 1, (uint32_t)bytes.size(), pos - g.off, bytes.size()});
        write(bytes.data(), bytes.size());
        g.size = pos - g.off;
    }
    // Book 17.36: a BIN1 matrix (packed sign words, rows x cols bits) written as is.
    void bits(const std::string& name, DType dt, int rows, int cols, const std::vector<uint8_t>& packed) {
        if (packed.size() != (size_t)rows * row_bytes(dt, cols)) throw std::runtime_error(name + ": packed size");
        pad_to(64);
        G& g = groups.back();
        g.ts.push_back({name, dt, (uint32_t)rows, (uint32_t)cols, pos - g.off, packed.size()});
        write(packed.data(), packed.size());
        g.size = pos - g.off;
    }
    void mat(const std::string& name, DType dt, int rows, int cols, const float* data) {
        tensor(name, dt, rows, cols, [&](int r0, int r1, float* d) {
            std::memcpy(d, data + (size_t)r0 * cols, (size_t)(r1 - r0) * cols * 4);
        });
    }
    void end() { pad_to(kAlign); groups.back().size = pos - groups.back().off; }

    std::string serialize_groups() const {
        std::string d;
        auto u32 = [&](uint32_t v) { d.append((const char*)&v, 4); };
        auto u64 = [&](uint64_t v) { d.append((const char*)&v, 8); };
        auto str = [&](const std::string& s) { u32((uint32_t)s.size()); d += s; };
        u32((uint32_t)groups.size());
        for (auto& g : groups) {
            str(g.name); u64(g.off); u64(g.size); u32((uint32_t)g.ts.size());
            for (auto& t : g.ts) { str(t.name); u32((uint32_t)t.dt); u32(t.rows); u32(t.cols); u64(t.rel); u64(t.nbytes); }
        }
        return d;
    }
    // Durably records that everything up to `stage` is on disk.
    void checkpoint(int stage) {
        fflush(f);
        fsync(fileno(f));
        stage_done = stage;
        std::string s;
        auto u32 = [&](uint32_t v) { s.append((const char*)&v, 4); };
        u32((uint32_t)sig.size()); s += sig;
        u32((uint32_t)stage);
        s.append((const char*)&pos, 8);
        s += serialize_groups();
        std::string tmp = state_path + ".tmp";
        FILE* sf = fopen(tmp.c_str(), "wb");
        if (!sf) throw std::runtime_error("cannot write " + tmp);
        fwrite(s.data(), 1, s.size(), sf);
        fflush(sf);
        fsync(fileno(sf));
        fclose(sf);
        rename(tmp.c_str(), state_path.c_str());
    }
    bool load_state() {
        FILE* sf = fopen(state_path.c_str(), "rb");
        if (!sf) return false;
        std::string s;
        char buf[1 << 16];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, sf)) > 0) s.append(buf, n);
        fclose(sf);
        try {
            size_t p = 0;
            auto need = [&](size_t k) { if (p + k > s.size()) throw std::runtime_error("bad state"); };
            auto u32 = [&] { need(4); uint32_t v; std::memcpy(&v, &s[p], 4); p += 4; return v; };
            auto u64 = [&] { need(8); uint64_t v; std::memcpy(&v, &s[p], 8); p += 8; return v; };
            auto str = [&] { uint32_t k = u32(); need(k); std::string r = s.substr(p, k); p += k; return r; };
            if (str() != sig) return false;
            stage_done = (int)u32();
            pos = u64();
            groups.clear();
            uint32_t ng = u32();
            for (uint32_t i = 0; i < ng; i++) {
                G g;
                g.name = str(); g.off = u64(); g.size = u64();
                uint32_t nt = u32();
                for (uint32_t k = 0; k < nt; k++) {
                    T t;
                    t.name = str(); t.dt = (DType)u32(); t.rows = u32(); t.cols = u32(); t.rel = u64(); t.nbytes = u64();
                    g.ts.push_back(t);
                }
                groups.push_back(std::move(g));
            }
            return true;
        } catch (...) {
            return false;
        }
    }
    void finish(const std::string& config_json) {
        pad_to(kAlign);
        std::string dir;
        uint32_t n = (uint32_t)config_json.size();
        dir.append((const char*)&n, 4);
        dir += config_json;
        dir += serialize_groups();
        FileHeader h;
        std::memcpy(h.magic, kMagic, 8);
        h.dir_offset = pos;
        h.dir_size = dir.size();
        write(dir.data(), dir.size());
        fseek(f, 0, SEEK_SET);
        fwrite(&h, sizeof h, 1, f);
        fflush(f);
        fsync(fileno(f));
        fclose(f);
        f = nullptr;
        remove(state_path.c_str());
    }
};

// ------------------------------------------------------------------ tokenizer export
std::string build_tokenizer_blob(const std::string& json_text, int vocab_size, int max_digits) {
    Json tj = Json::parse(json_text);
    std::map<uint32_t, uint8_t> u2b;  // GPT-2 byte<->unicode table
    int n = 0;
    for (int b = 0; b < 256; b++) {
        bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        u2b[keep ? b : 256 + n++] = (uint8_t)b;
    }
    auto to_bytes = [&](const std::string& s) {
        std::string out;
        for (size_t i = 0; i < s.size();) {
            unsigned char c = s[i];
            int k = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
            uint32_t cp = k == 1 ? c : c & (0x7f >> k);
            for (int j = 1; j < k; j++) cp = (cp << 6) | (s[i + j] & 0x3f);
            auto it = u2b.find(cp);
            if (it != u2b.end()) out += (char)it->second;
            else out.append(s, i, k);
            i += k;
        }
        return out;
    };
    const Json& model = tj["model"];
    std::map<std::string, int> v;
    for (auto& kv : model["vocab"].obj) v[kv.first] = kv.second.i();
    std::vector<std::string> vocab(vocab_size);
    for (auto& kv : v) if (kv.second < vocab_size) vocab[kv.second] = to_bytes(kv.first);
    std::vector<int> specials;
    for (auto& a : tj["added_tokens"].arr) {
        int id = a["id"].i();
        if (id < vocab_size) { vocab[id] = a["content"].str; specials.push_back(id); }
    }
    std::string blob;
    auto u32 = [&](uint32_t x) { blob.append((const char*)&x, 4); };
    u32((uint32_t)vocab.size());
    for (auto& s : vocab) { u32((uint32_t)s.size()); blob += s; }
    std::vector<std::array<uint32_t, 3>> merges;
    for (auto& m : model["merges"].arr) {
        std::string a, b;
        if (m.kind == Json::Arr) { a = m[0].str; b = m[1].str; }
        else { size_t sp = m.str.find(' '); a = m.str.substr(0, sp); b = m.str.substr(sp + 1); }
        auto ia = v.find(a), ib = v.find(b), im = v.find(a + b);
        if (ia == v.end() || ib == v.end() || im == v.end()) continue;
        merges.push_back({(uint32_t)ia->second, (uint32_t)ib->second, (uint32_t)im->second});
    }
    u32((uint32_t)merges.size());
    for (auto& m : merges) { u32(m[0]); u32(m[1]); u32(m[2]); }
    u32((uint32_t)specials.size());
    for (int s : specials) u32((uint32_t)s);
    u32((uint32_t)max_digits);
    return blob;
}

Json jnum(double x) { Json j; j.kind = Json::Num; j.num = x; return j; }
Json jstr(const std::string& s) { Json j; j.kind = Json::Str; j.str = s; return j; }
Json jbool(bool b) { Json j; j.kind = Json::Bool; j.b = b; return j; }

// Shared driver state for both architectures.
struct Ctx {
    Source& src;
    Checkpoint& ck;
    Writer& w;
    const ConvertOptions& opt;
    int stages;
    uint64_t total;
    uint64_t start_bytes;

    void report(int stage, const std::string& msg) {
        if (!opt.progress) return;
        ConvertProgress p;
        p.stage = stage; p.stages = stages;
        p.bytes_read = src.bytes_read - start_bytes;
        p.bytes_total = total;
        p.bytes_written = w.pos;
        p.message = msg;
        opt.progress(p);
    }
    void check_cancel() { if (opt.cancel && opt.cancel->load()) throw ConvertCancelled(); }
    // Runs stage `s` unless a previous (resumed) run already finished it.
    template <class F>
    void stage(int s, const std::string& msg, F&& fn) {
        if (s <= w.stage_done) return;
        check_cancel();
        report(s, msg);
        fn();
        ck.drop_cache();
        w.checkpoint(s);
        report(s + 1, msg);
        if (s == opt.stop_after_stage) throw ConvertCancelled();
    }
    // Total bytes of the tensors this conversion will read.
    static uint64_t needed_bytes(const Checkpoint& ck, const std::string& P, int NL) {
        uint64_t sum = 0;
        for (auto& kv : ck.t) {
            const std::string& n = kv.first;
            bool keep = n == "lm_head.weight" || n.rfind(P + "embed_tokens", 0) == 0 || n.rfind(P + "norm", 0) == 0;
            if (n.rfind(P + "layers.", 0) == 0) keep = std::atoi(n.c_str() + P.size() + 7) < NL;
            if (keep) sum += kv.second.nbytes;
        }
        return sum;
    }
};

void write_lm_head(Ctx& x, const std::string& P, int V, int D, DType ql, int LM_CHUNK) {
    const std::string lm = x.ck.has("lm_head.weight") ? "lm_head.weight" : P + "embed_tokens.weight";
    for (int i = 0, r0 = 0; r0 < V; i++, r0 += LM_CHUNK) {
        int r1 = std::min(V, r0 + LM_CHUNK);
        x.w.begin("lm_head.c" + std::to_string(i));
        x.w.tensor("w", ql, r1 - r0, D, [&](int a, int b, float* d) {
            auto v = x.ck.rows(lm, r0 + a, r0 + b);
            std::memcpy(d, v.data(), v.size() * 4);
        });
        x.w.end();
        x.check_cancel();
    }
}

// ------------------------------------------------------------------ Qwen3.5 / Qwen3.8 (dense hybrid)
void convert_qwen(Source& src, const Json& c, Checkpoint& ck, Writer& w, const ConvertOptions& opt) {
    const int D = c["hidden_size"].i(), V = c["vocab_size"].i();
    const int NL = opt.max_layers > 0 ? opt.max_layers : c["num_hidden_layers"].i();
    const int KH = c["linear_num_key_heads"].i(), VH = c["linear_num_value_heads"].i();
    const int DK = c["linear_key_head_dim"].i(), DV = c["linear_value_head_dim"].i(), CK = c["linear_conv_kernel_dim"].i();
    const int QH = c["num_attention_heads"].i(), KVH = c["num_key_value_heads"].i(), HD = c["head_dim"].i();
    const bool moe = c.find("num_experts") && c["num_experts"].i() > 0;
    const int E = moe ? c["num_experts"].i() : 0, EI = moe ? c["moe_intermediate_size"].i() : 0;
    const int SI = moe ? (int)c.num_or("shared_expert_intermediate_size", EI) : 0;
    const int I = moe ? SI : c["intermediate_size"].i(), R = VH / KH, G = QH / KVH;
    const DType qa = opt.attn, qf = opt.ffn, ql = opt.lm;
    const Json* rp = c.find("rope_parameters");
    const double prf = rp ? rp->num_or("partial_rotary_factor", c.num_or("partial_rotary_factor", 1.0)) : c.num_or("partial_rotary_factor", 1.0);
    const double theta = rp ? rp->num_or("rope_theta", c.num_or("rope_theta", 1e7)) : c.num_or("rope_theta", 1e7);
    int S = 8;
    while (S > 1 && (I % S || (I / S) % QK)) S /= 2;
    const int IS = I / S;
    const std::string P = ck.has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    const int LM_CHUNK = 8192;

    Json cfg;
    cfg.kind = Json::Obj;
    auto set = [&](const char* k, Json j) { cfg.obj.emplace_back(k, std::move(j)); };
    Json lk, eos;
    lk.kind = eos.kind = Json::Arr;
    std::vector<bool> gdn(NL);
    for (int l = 0; l < NL; l++) {
        gdn[l] = c["layer_types"][l].str == "linear_attention";
        lk.arr.push_back(jstr(gdn[l] ? "gdn" : "attn"));
    }
    try {  // generation_config.json has the full EOS list (<|im_end|>, <|endoftext|>)
        Json gc = Json::parse(src.read_file("generation_config.json"));
        if (auto* e = gc.find("eos_token_id")) { if (e->kind == Json::Arr) eos = *e; else eos.arr.push_back(*e); }
    } catch (...) {}
    if (eos.arr.empty()) if (auto* e = c.find("eos_token_id")) { if (e->kind == Json::Arr) eos = *e; else eos.arr.push_back(*e); }
    set("arch", jstr("qwen35"));
    set("hidden_size", jnum(D)); set("num_layers", jnum(NL)); set("vocab_size", jnum(V));
    set("layer_kinds", lk);
    set("gdn_k_heads", jnum(KH)); set("gdn_v_heads", jnum(VH)); set("gdn_dk", jnum(DK)); set("gdn_dv", jnum(DV));
    set("conv_kernel", jnum(CK));
    set("q_heads", jnum(QH)); set("kv_heads", jnum(KVH)); set("head_dim", jnum(HD));
    set("rot_dim", jnum((int)(HD * prf))); set("rope_theta", jnum(theta));
    set("intermediate", jnum(I)); set("mlp_slices", jnum(S));
    if (moe) {
        set("moe", jbool(true)); set("n_experts", jnum(E)); set("top_k", jnum(c["num_experts_per_tok"].i()));
        set("moe_intermediate", jnum(EI));
    }
    set("rms_norm_eps", jnum(c["rms_norm_eps"].num));
    set("max_context", jnum(opt.max_context));
    set("lm_chunk_rows", jnum(LM_CHUNK)); set("lm_chunks", jnum((V + LM_CHUNK - 1) / LM_CHUNK));
    set("eos", eos);
    // Non-thinking mode: answers start right away (thinking traces are too slow at seconds/token).
    set("chat_first", jstr("<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    set("chat_next", jstr("<|im_end|>\n<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));

    const bool ckpt_has_mtp = ck.has("mtp.fc.weight") && opt.max_layers <= 0;
    Ctx x{src, ck, w, opt, NL + (ckpt_has_mtp ? 3 : 2), Ctx::needed_bytes(ck, P, NL), src.bytes_read};
    auto mat = [&](const std::string& as, DType dt, int rows, int cols, const float* p) { w.mat(as, dt, rows, cols, p); };
    auto rows = [&](const std::string& n, int r0, int r1) { return ck.rows(n, r0, r1); };
    auto vec = [&](const std::string& as, const std::string& n, float add) {
        auto v = ck.all(n);
        for (auto& e : v) e += add;
        w.mat(as, DType::F32, 1, (int)v.size(), v.data());
    };
    auto cols = [&](const std::vector<float>& m, int ncols, int c0, int nc) {
        std::vector<float> s((size_t)D * nc);
        for (int r = 0; r < D; r++) std::memcpy(&s[(size_t)r * nc], &m[(size_t)r * ncols + c0], (size_t)nc * 4);
        return s;
    };

    // Gated GQA attention, one group per KV head ("<g>h<j>"): q/gate rows of its G query heads, k, v, o columns.
    auto write_gqa = [&](const std::string& a, const std::string& g) {
        auto o_full = ck.all(a + "o_proj.weight");
        for (int j = 0; j < KVH; j++) {
            w.begin(g + "h" + std::to_string(j));
            std::vector<float> q((size_t)G * HD * D), gt((size_t)G * HD * D);
            for (int h = 0; h < G; h++) {  // q_proj rows per head: [q (HD) | gate (HD)]
                const int head = j * G + h;
                auto m = rows(a + "q_proj.weight", head * 2 * HD, (head + 1) * 2 * HD);
                std::memcpy(&q[(size_t)h * HD * D], m.data(), (size_t)HD * D * 4);
                std::memcpy(&gt[(size_t)h * HD * D], m.data() + (size_t)HD * D, (size_t)HD * D * 4);
            }
            mat("q", qa, G * HD, D, q.data());
            mat("gate", qa, G * HD, D, gt.data());
            { auto m = rows(a + "k_proj.weight", j * HD, (j + 1) * HD); mat("k", qa, HD, D, m.data()); }
            { auto m = rows(a + "v_proj.weight", j * HD, (j + 1) * HD); mat("v", qa, HD, D, m.data()); }
            auto o = cols(o_full, QH * HD, j * G * HD, G * HD);
            mat("o", qa, D, G * HD, o.data());
            w.end();
        }
    };
    // Dense SwiGLU MLP in S slices ("<g>m<s>"): gate/up rows + matching down columns.
    auto write_mlp = [&](const std::string& m, const std::string& g) {
        auto down = ck.all(m + "down_proj.weight");
        for (int s = 0; s < S; s++) {
            w.begin(g + "m" + std::to_string(s));
            { auto t = rows(m + "gate_proj.weight", s * IS, (s + 1) * IS); mat("gate", qf, IS, D, t.data()); }
            { auto t = rows(m + "up_proj.weight", s * IS, (s + 1) * IS); mat("up", qf, IS, D, t.data()); }
            auto dsl = cols(down, I, s * IS, IS);
            mat("down", qf, D, IS, dsl.data());
            w.end();
        }
    };
    // MoE FFN: router + shared-expert gate go into the caller's common group; here the
    // shared expert ("<g>shared") and one group per routed expert ("<g>e<k>") from the
    // fused [E, 2I, D] gate_up / [E, D, I] down tensors (read 8 experts per request).
    auto write_moe = [&](const std::string& m, const std::string& g) {
        w.begin(g + "shared");
        { auto t = ck.all(m + "shared_expert.gate_proj.weight"); mat("gate", qf, SI, D, t.data()); }
        { auto t = ck.all(m + "shared_expert.up_proj.weight"); mat("up", qf, SI, D, t.data()); }
        { auto t = ck.all(m + "shared_expert.down_proj.weight"); mat("down", qf, D, SI, t.data()); }
        w.end();
        const int B = 8;
        // Each block's expert count comes from its expert tensor (book 17.39: a router may have
        // extra rows for empty experts, which have no weights).
        const int En = (int)ck.get(m + "experts.gate_up_proj").shape[0];
        for (int e0 = 0; e0 < En; e0 += B) {
            const int e1 = std::min(En, e0 + B);
            auto gu = ck.rows(m + "experts.gate_up_proj", e0, e1);  // [(e1-e0) x 2EI x D]
            auto dn = ck.rows(m + "experts.down_proj", e0, e1);     // [(e1-e0) x D x EI]
            for (int e = e0; e < e1; e++) {
                const float* gue = gu.data() + (size_t)(e - e0) * 2 * EI * D;
                w.begin(g + "e" + std::to_string(e));
                mat("gate", opt.experts, EI, D, gue);
                mat("up", opt.experts, EI, D, gue + (size_t)EI * D);
                mat("down", opt.experts, D, EI, dn.data() + (size_t)(e - e0) * D * EI);
                w.end();
            }
            x.check_cancel();
        }
    };
    auto moe_common = [&](const std::string& m) {  // router + shared gate (into the open common group)
        { auto t = ck.all(m + "gate.weight"); mat("router", DType::BF16, (int)ck.get(m + "gate.weight").shape[0], D, t.data()); }
        { auto t = ck.all(m + "shared_expert_gate.weight"); mat("shared_gate", DType::BF16, 1, D, t.data()); }
    };
    // Multi-token-prediction head (speculative decoding draft), if the checkpoint has one.
    auto write_mtp = [&] {
        w.begin("mtp.common");
        vec("pre_fc_norm_embedding", "mtp.pre_fc_norm_embedding.weight", 1.f);
        vec("pre_fc_norm_hidden", "mtp.pre_fc_norm_hidden.weight", 1.f);
        { auto t = ck.all("mtp.fc.weight"); mat("fc", qa, D, 2 * D, t.data()); }
        vec("input_ln", "mtp.layers.0.input_layernorm.weight", 1.f);
        vec("post_ln", "mtp.layers.0.post_attention_layernorm.weight", 1.f);
        vec("q_norm", "mtp.layers.0.self_attn.q_norm.weight", 1.f);
        vec("k_norm", "mtp.layers.0.self_attn.k_norm.weight", 1.f);
        vec("norm", "mtp.norm.weight", 1.f);
        if (moe) moe_common("mtp.layers.0.mlp.");
        w.end();
        write_gqa("mtp.layers.0.self_attn.", "mtp.");
        if (moe) write_moe("mtp.layers.0.mlp.", "mtp.");
        else write_mlp("mtp.layers.0.mlp.", "mtp.");
    };
    const bool has_mtp = ck.has("mtp.fc.weight") && opt.max_layers <= 0;
    if (has_mtp) set("mtp", jbool(true));
    if (opt.append_mtp) {  // add only the MTP head to an existing .glms (use the same quant flags)
        if (!ck.has("mtp.fc.weight")) throw std::runtime_error("checkpoint has no mtp.* tensors");
        for (auto& g : w.groups)
            if (g.name == "mtp.common") throw std::runtime_error("file already has an MTP head");
        x.report(0, "MTP draft head");
        write_mtp();
        Json old = Json::parse(w.existing_config);
        bool found = false;
        for (auto& kv : old.obj) if (kv.first == "mtp") { kv.second = jbool(true); found = true; }
        if (!found) old.obj.emplace_back("mtp", jbool(true));
        w.finish(old.dump());
        x.report(x.stages, "Done");
        return;
    }

    x.stage(0, "Tokenizer & embeddings", [&] {
        w.begin("tokenizer");
        w.raw("blob", build_tokenizer_blob(src.read_file("tokenizer.json"), V, 1));
        w.end();
        w.begin("embed");
        w.tensor("w", opt.embed, V, D, [&](int a, int b, float* d) {
            auto v = rows(P + "embed_tokens.weight", a, b);
            std::memcpy(d, v.data(), v.size() * 4);
            x.check_cancel();
        });
        w.end();
    });

    for (int l = 0; l < NL; l++) {
        const std::string p = P + "layers." + std::to_string(l) + ".";
        const std::string g = "L" + std::to_string(l) + ".";
        x.stage(1 + l, "Layer " + std::to_string(l + 1) + "/" + std::to_string(NL), [&] {
            w.begin(g + "common");
            vec("input_ln", p + "input_layernorm.weight", 1.f);
            vec("post_ln", p + "post_attention_layernorm.weight", 1.f);
            if (gdn[l]) vec("norm", p + "linear_attn.norm.weight", 0.f);  // gated norm: plain weight
            else { vec("q_norm", p + "self_attn.q_norm.weight", 1.f); vec("k_norm", p + "self_attn.k_norm.weight", 1.f); }
            if (moe) moe_common(p + "mlp.");
            w.end();

            if (gdn[l]) {
                const std::string a = p + "linear_attn.";
                auto out = ck.all(a + "out_proj.weight");
                auto dt = ck.all(a + "dt_bias"), alog = ck.all(a + "A_log");
                for (int j = 0; j < KH; j++) {
                    w.begin(g + "h" + std::to_string(j));
                    const int qr = j * DK, kr = KH * DK + j * DK, vr = 2 * KH * DK + j * R * DV;
                    { auto m = rows(a + "in_proj_qkv.weight", qr, qr + DK); mat("q", qa, DK, D, m.data()); }
                    { auto m = rows(a + "in_proj_qkv.weight", kr, kr + DK); mat("k", qa, DK, D, m.data()); }
                    { auto m = rows(a + "in_proj_qkv.weight", vr, vr + R * DV); mat("v", qa, R * DV, D, m.data()); }
                    { auto m = rows(a + "in_proj_z.weight", j * R * DV, (j + 1) * R * DV); mat("z", qa, R * DV, D, m.data()); }
                    { auto m = rows(a + "in_proj_b.weight", j * R, (j + 1) * R); mat("b", DType::BF16, R, D, m.data()); }
                    { auto m = rows(a + "in_proj_a.weight", j * R, (j + 1) * R); mat("a", DType::BF16, R, D, m.data()); }
                    { auto m = rows(a + "conv1d.weight", qr, qr + DK); mat("conv_q", DType::F32, DK, CK, m.data()); }
                    { auto m = rows(a + "conv1d.weight", kr, kr + DK); mat("conv_k", DType::F32, DK, CK, m.data()); }
                    { auto m = rows(a + "conv1d.weight", vr, vr + R * DV); mat("conv_v", DType::F32, R * DV, CK, m.data()); }
                    mat("dt_bias", DType::F32, 1, R, dt.data() + j * R);
                    mat("A_log", DType::F32, 1, R, alog.data() + j * R);
                    auto o = cols(out, VH * DV, j * R * DV, R * DV);
                    mat("o", qa, D, R * DV, o.data());
                    w.end();
                }
            } else {
                write_gqa(p + "self_attn.", g);
            }
            if (moe) write_moe(p + "mlp.", g);
            else write_mlp(p + "mlp.", g);
        });
    }
    x.stage(NL + 1, "Output head", [&] {
        w.begin("final");
        vec("norm", P + "norm.weight", 1.f);
        w.end();
        write_lm_head(x, P, V, D, ql, LM_CHUNK);
    });
    if (has_mtp) x.stage(NL + 2, "MTP draft head", write_mtp);
    w.finish(cfg.dump());
    x.report(x.stages, "Done");
}

// ------------------------------------------------------------------ book 17.36: Qwen3 with LittleBit linears
// SamsungLabs/LittleBit checkpoints (e.g. LittleBitLLM/littlebit-qwen3-8b-0.55bpw): every linear is
// y = u1 * (sign(U) @ ((v1 * u2) * (sign(V) @ (v2 * x)))) plus a residual pair (_R). The signs are
// copied as packed (BIN1), the scales as fp32; one group per layer ("L<l>.lb"). Norms are Qwen3's
// plain weights (no +1), the rotary embedding is full-width, and there is no attention gate.
void convert_qwen3lb(Source& src, const Json& c, Checkpoint& ck, Writer& w, const ConvertOptions& opt) {
    const int D = c["hidden_size"].i(), V = c["vocab_size"].i(), I = c["intermediate_size"].i();
    const int NL = opt.max_layers > 0 ? opt.max_layers : c["num_hidden_layers"].i();
    const int QH = c["num_attention_heads"].i(), KVH = c["num_key_value_heads"].i();
    const int HD = c.find("head_dim") ? c["head_dim"].i() : D / QH;
    const std::string P = "model.";
    const int LM_CHUNK = 8192;
    Json cfg;
    cfg.kind = Json::Obj;
    auto set = [&](const char* k, Json j) { cfg.obj.emplace_back(k, std::move(j)); };
    Json lk, eos;
    lk.kind = eos.kind = Json::Arr;
    for (int l = 0; l < NL; l++) lk.arr.push_back(jstr("attn"));
    try {
        Json gc = Json::parse(src.read_file("generation_config.json"));
        if (auto* e = gc.find("eos_token_id")) { if (e->kind == Json::Arr) eos = *e; else eos.arr.push_back(*e); }
    } catch (...) {}
    if (eos.arr.empty()) if (auto* e = c.find("eos_token_id")) { if (e->kind == Json::Arr) eos = *e; else eos.arr.push_back(*e); }
    set("arch", jstr("qwen35")); set("littlebit", jbool(true));
    set("hidden_size", jnum(D)); set("num_layers", jnum(NL)); set("vocab_size", jnum(V));
    set("layer_kinds", lk);
    set("gdn_k_heads", jnum(0)); set("gdn_v_heads", jnum(0)); set("gdn_dk", jnum(0)); set("gdn_dv", jnum(0));
    set("conv_kernel", jnum(0));
    set("q_heads", jnum(QH)); set("kv_heads", jnum(KVH)); set("head_dim", jnum(HD));
    {
        const Json* rp = c.find("rope_parameters");
        const double th = rp && rp->kind == Json::Obj ? rp->num_or("rope_theta", c.num_or("rope_theta", 1e6)) : c.num_or("rope_theta", 1e6);
        set("rot_dim", jnum(HD)); set("rope_theta", jnum(th));
    }
    set("intermediate", jnum(I)); set("mlp_slices", jnum(1));
    set("rms_norm_eps", jnum(c["rms_norm_eps"].num));
    set("max_context", jnum(opt.max_context));
    set("lm_chunk_rows", jnum(LM_CHUNK)); set("lm_chunks", jnum((V + LM_CHUNK - 1) / LM_CHUNK));
    set("eos", eos);
    set("chat_first", jstr("<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    set("chat_next", jstr("<|im_end|>\n<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"));

    Ctx x{src, ck, w, opt, NL + 2, Ctx::needed_bytes(ck, P, NL), src.bytes_read};
    auto vec = [&](const std::string& as, const std::string& n) {
        auto v = ck.all(n);
        w.mat(as, DType::F32, 1, (int)v.size(), v.data());
    };
    auto shape = [&](const std::string& n) {
        auto b = ck.raw(n);
        int64_t v[2];
        std::memcpy(v, b.data(), 16);
        return std::pair<int, int>((int)v[0], (int)v[1]);
    };
    // One LittleBit linear "<pfx>" (out x in) as "<as>.U", ".V", ".u1", ".vu" (v1 * u2), ".v2", then the
    // residual pair with an "R" suffix.
    auto write_lb = [&](const std::string& pfx, const std::string& as, int out, int in) {
        for (const std::string suf : {"", "_R"}) {
            if (!ck.has(pfx + ".U" + suf + "_packed")) continue;
            const std::string o = as + (suf.empty() ? "" : "R");
            auto us = shape(pfx + ".U" + suf + "_shape"), vs = shape(pfx + ".V" + suf + "_shape");
            if (us.first != out || vs.second != in || us.second != vs.first)
                throw std::runtime_error(pfx + ": LittleBit shapes do not match the linear");
            const int rank = us.second;
            // Interleaved for the table-lookup kernel (binmat_t), rows padded to 16.
            w.bits(o + ".U", DType::BIN1T, (out + 15) / 16 * 16, rank, bin1_to_t(ck.raw(pfx + ".U" + suf + "_packed").data(), out, rank));
            w.bits(o + ".V", DType::BIN1T, (rank + 15) / 16 * 16, in, bin1_to_t(ck.raw(pfx + ".V" + suf + "_packed").data(), rank, in));
            auto u1 = ck.all(pfx + ".u1" + suf), u2 = ck.all(pfx + ".u2" + suf), v1 = ck.all(pfx + ".v1" + suf),
                 v2 = ck.all(pfx + ".v2" + suf);
            std::vector<float> vu(rank);
            for (int i = 0; i < rank; i++) vu[i] = v1[i] * u2[i];
            w.mat(o + ".u1", DType::F32, 1, out, u1.data());
            w.mat(o + ".vu", DType::F32, 1, rank, vu.data());
            w.mat(o + ".v2", DType::F32, 1, in, v2.data());
        }
    };
    x.stage(0, "Tokenizer & embeddings", [&] {
        w.begin("tokenizer");
        w.raw("blob", build_tokenizer_blob(src.read_file("tokenizer.json"), V, 1));
        w.end();
        w.begin("embed");
        w.tensor("w", opt.embed, V, D, [&](int a, int b, float* d) {
            auto v = ck.rows(P + "embed_tokens.weight", a, b);
            std::memcpy(d, v.data(), v.size() * 4);
            x.check_cancel();
        });
        w.end();
    });
    for (int l = 0; l < NL; l++) {
        const std::string p = P + "layers." + std::to_string(l) + ".";
        x.stage(1 + l, "Layer " + std::to_string(l + 1) + "/" + std::to_string(NL), [&] {
            w.begin("L" + std::to_string(l) + ".lb");
            vec("input_ln", p + "input_layernorm.weight");
            vec("post_ln", p + "post_attention_layernorm.weight");
            vec("q_norm", p + "self_attn.q_norm.weight");
            vec("k_norm", p + "self_attn.k_norm.weight");
            write_lb(p + "self_attn.q_proj", "q", QH * HD, D);
            write_lb(p + "self_attn.k_proj", "k", KVH * HD, D);
            write_lb(p + "self_attn.v_proj", "v", KVH * HD, D);
            write_lb(p + "self_attn.o_proj", "o", D, QH * HD);
            write_lb(p + "mlp.gate_proj", "gate", I, D);
            write_lb(p + "mlp.up_proj", "up", I, D);
            write_lb(p + "mlp.down_proj", "down", D, I);
            w.end();
        });
    }
    x.stage(NL + 1, "Output head", [&] {
        w.begin("final");
        vec("norm", P + "norm.weight");
        w.end();
        write_lm_head(x, P, V, D, opt.lm, LM_CHUNK);
    });
    w.finish(cfg.dump());
    x.report(x.stages, "Done");
}

// ------------------------------------------------------------------ GLM-5.3-Flash
void convert_glm(Source& src, const Json& c, Checkpoint& ck, Writer& w, const ConvertOptions& opt) {
    const int D = c["hidden_size"].i(), NL = opt.max_layers > 0 ? opt.max_layers : c["num_hidden_layers"].i();
    const int V = c["vocab_size"].i();
    const Json& la = c["linear_attn_config"];
    const int LH = la["num_heads"].i(), LD = la["head_dim"].i(), CK = la["short_conv_kernel_size"].i();
    const int H = c["num_attention_heads"].i(), QL = c["q_lora_rank"].i(), KVL = c["kv_lora_rank"].i();
    const int NOPE = c["qk_nope_head_dim"].i(), ROPE = c["qk_rope_head_dim"].i(), VD = c["v_head_dim"].i();
    const int E = c["n_routed_experts"].i(), HC = c["hc_mult"].i();
    const DType qa = opt.attn, qf = opt.ffn, qe = opt.experts, ql = opt.lm;
    if (ROPE != 0) throw std::runtime_error("qk_rope_head_dim != 0 is not supported (GLM-5.3-Flash is NoPE)");
    const std::string P = ck.has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    const int LM_CHUNK = 8192;

    Json cfg;
    cfg.kind = Json::Obj;
    auto set = [&](const char* k, Json j) { cfg.obj.emplace_back(k, std::move(j)); };
    Json lk, mk, eos;
    lk.kind = mk.kind = eos.kind = Json::Arr;
    std::vector<bool> kda(NL), moe(NL);
    for (int l = 0; l < NL; l++) {
        kda[l] = c["layer_types"][l].str == "linear_attention";
        moe[l] = c["mlp_layer_types"][l].str == "sparse";
        lk.arr.push_back(jstr(kda[l] ? "kda" : "mla"));
        mk.arr.push_back(jstr(moe[l] ? "moe" : "dense"));
    }
    if (auto* e = c.find("eos_token_id")) { if (e->kind == Json::Arr) eos = *e; else if (e->kind == Json::Num) eos.arr.push_back(*e); }
    set("hidden_size", jnum(D)); set("num_layers", jnum(NL)); set("vocab_size", jnum(V));
    set("layer_kinds", lk); set("mlp_kinds", mk);
    set("lin_heads", jnum(LH)); set("lin_head_dim", jnum(LD)); set("conv_kernel", jnum(CK));
    if (auto* g = la.find("gate_lower_bound")) if (g->kind == Json::Num) set("gate_lower_bound", jnum(g->num));
    set("heads", jnum(H)); set("q_lora_rank", jnum(QL)); set("kv_lora_rank", jnum(KVL));
    set("qk_head_dim", jnum(NOPE)); set("v_head_dim", jnum(VD));
    set("n_experts", jnum(E)); set("top_k", jnum(c["num_experts_per_tok"].i()));
    set("moe_intermediate", jnum(c["moe_intermediate_size"].i())); set("intermediate", jnum(c["intermediate_size"].i()));
    set("routed_scaling_factor", jnum(c["routed_scaling_factor"].num)); set("norm_topk_prob", jbool(c["norm_topk_prob"].b));
    set("swiglu_limit", jnum(c.num_or("swiglu_limit", 0)));
    set("hc_mult", jnum(HC)); set("hc_sinkhorn_iters", jnum(c["hc_sinkhorn_iters"].i())); set("hc_eps", jnum(c["hc_eps"].num));
    set("rms_norm_eps", jnum(c["rms_norm_eps"].num));
    set("max_context", jnum(c.num_or("index_topk", 2048)));
    set("lm_chunk_rows", jnum(LM_CHUNK)); set("lm_chunks", jnum((V + LM_CHUNK - 1) / LM_CHUNK));
    set("eos", eos);
    set("chat_first", jstr("[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>{msg}<|assistant|><think>"));
    set("chat_next", jstr("<|user|>{msg}<|assistant|><think>"));

    Ctx x{src, ck, w, opt, NL + 2, Ctx::needed_bytes(ck, P, NL), src.bytes_read};
    auto rows_of = [&](const std::string& n) {
        return [&ck, n](int r0, int r1, float* d) { auto v = ck.rows(n, r0, r1); std::memcpy(d, v.data(), v.size() * 4); };
    };
    auto put = [&](const std::string& as, const std::string& n, DType dt) {
        const STensor& s = ck.get(n);
        w.tensor(as, dt, (int)s.rows(), (int)s.cols(), rows_of(n));
    };
    auto put_vec = [&](const std::string& as, const std::string& n) {
        auto v = ck.all(n);
        w.mat(as, DType::F32, 1, (int)v.size(), v.data());
    };

    x.stage(0, "Tokenizer & embeddings", [&] {
        w.begin("tokenizer");
        w.raw("blob", build_tokenizer_blob(src.read_file("tokenizer.json"), V, 3));
        w.end();
        w.begin("embed");
        put("w", P + "embed_tokens.weight", opt.embed);
        w.end();
    });
    for (int l = 0; l < NL; l++) {
        const std::string p = P + "layers." + std::to_string(l) + ".";
        const std::string g = "L" + std::to_string(l) + ".";
        x.stage(1 + l, "Layer " + std::to_string(l + 1) + "/" + std::to_string(NL), [&] {
            w.begin(g + "common");
            for (const char* hc : {"hc_attn", "hc_ffn"}) {
                put(std::string(hc) + "_fn", p + hc + "_fn", DType::BF16);
                put_vec(std::string(hc) + "_base", p + hc + "_base");
                put_vec(std::string(hc) + "_scale", p + hc + "_scale");
            }
            put_vec("input_ln", p + "input_layernorm.weight");
            put_vec("post_ln", p + "post_attention_layernorm.weight");
            if (kda[l]) {
                put("f_a", p + "self_attn.f_a_proj.weight", DType::BF16);
                put("g_a", p + "self_attn.g_a_proj.weight", DType::BF16);
                put("b", p + "self_attn.b_proj.weight", DType::BF16);
                put_vec("o_norm", p + "self_attn.o_norm.weight");
            } else {
                put("q_a", p + "self_attn.q_a_proj.weight", qa);
                put_vec("q_a_ln", p + "self_attn.q_a_layernorm.weight");
                put("kv_a", p + "self_attn.kv_a_proj_with_mqa.weight", qa);
                put_vec("kv_a_ln", p + "self_attn.kv_a_layernorm.weight");
            }
            if (moe[l]) {
                put("router", p + "mlp.gate.weight", DType::BF16);
                put_vec("router_bias", p + "mlp.gate.e_score_correction_bias");
            }
            w.end();

            if (kda[l]) {
                auto o = ck.all(p + "self_attn.o_proj.weight");
                auto dt = ck.all(p + "self_attn.dt_bias");
                auto alog = ck.all(p + "self_attn.A_log");
                auto fb = ck.all(p + "self_attn.f_b_proj.weight");
                auto gb = ck.all(p + "self_attn.g_b_proj.weight");
                std::vector<float> slice((size_t)D * LD);
                for (int h = 0; h < LH; h++) {
                    w.begin(g + "h" + std::to_string(h));
                    for (const char* n : {"q", "k", "v"}) {
                        auto r = ck.rows(p + "self_attn." + n + "_proj.weight", h * LD, (h + 1) * LD);
                        w.mat(n, qa, LD, D, r.data());
                    }
                    for (const char* n : {"q", "k", "v"}) {
                        auto r = ck.rows(p + "self_attn." + n + "_conv1d.weight", h * LD, (h + 1) * LD);
                        w.mat(std::string("conv_") + n, DType::F32, LD, CK, r.data());
                    }
                    w.mat("f_b", DType::BF16, LD, LD, fb.data() + (size_t)h * LD * LD);
                    w.mat("g_b", DType::BF16, LD, LD, gb.data() + (size_t)h * LD * LD);
                    w.mat("dt_bias", DType::F32, 1, LD, dt.data() + (size_t)h * LD);
                    w.mat("A_log", DType::F32, 1, 1, alog.data() + h);
                    for (int r = 0; r < D; r++)
                        std::memcpy(&slice[(size_t)r * LD], &o[(size_t)r * LH * LD + (size_t)h * LD], (size_t)LD * 4);
                    w.mat("o", qa, D, LD, slice.data());
                    w.end();
                }
            } else {
                auto o = ck.all(p + "self_attn.o_proj.weight");
                auto kvb = ck.all(p + "self_attn.kv_b_proj.weight");
                std::vector<float> slice((size_t)D * VD), kT((size_t)KVL * NOPE);
                for (int h = 0; h < H; h++) {
                    w.begin(g + "h" + std::to_string(h));
                    auto qb = ck.rows(p + "self_attn.q_b_proj.weight", (int64_t)h * NOPE, (int64_t)(h + 1) * NOPE);
                    w.mat("q_b", qa, NOPE, QL, qb.data());
                    const float* kh = kvb.data() + (size_t)h * (NOPE + VD) * KVL;
                    for (int i = 0; i < NOPE; i++)
                        for (int r = 0; r < KVL; r++) kT[(size_t)r * NOPE + i] = kh[(size_t)i * KVL + r];
                    w.mat("k_bT", qa, KVL, NOPE, kT.data());
                    w.mat("v_b", qa, VD, KVL, kh + (size_t)NOPE * KVL);
                    for (int r = 0; r < D; r++)
                        std::memcpy(&slice[(size_t)r * VD], &o[(size_t)r * H * VD + (size_t)h * VD], (size_t)VD * 4);
                    w.mat("o", qa, D, VD, slice.data());
                    w.end();
                }
            }
            auto put_mlp = [&](const std::string& grp, const std::string& srcn, DType dt) {
                w.begin(grp);
                put("gate", srcn + "gate_proj.weight", dt);
                put("up", srcn + "up_proj.weight", dt);
                put("down", srcn + "down_proj.weight", dt);
                w.end();
            };
            if (!moe[l]) put_mlp(g + "mlp", p + "mlp.", qf);
            else {
                put_mlp(g + "shared", p + "mlp.shared_experts.", qf);
                for (int e = 0; e < E; e++) {
                    put_mlp(g + "e" + std::to_string(e), p + "mlp.experts." + std::to_string(e) + ".", qe);
                    x.check_cancel();
                }
            }
        });
    }
    x.stage(NL + 1, "Output head", [&] {
        w.begin("final");
        put_vec("norm", P + "norm.weight");
        w.end();
        write_lm_head(x, P, V, D, ql, LM_CHUNK);
    });
    w.finish(cfg.dump());
    x.report(NL + 2, "Done");
}

}  // namespace

std::string verify_model(Source& src, const ConvertOptions& opt) {
    Json root = Json::parse(src.read_file("config.json"));
    const Json& c = root.find("text_config") ? root["text_config"] : root;
    const std::string type = c.find("model_type") ? c["model_type"].str : "";
    if (type.rfind("qwen3_5", 0) != 0 || type.find("moe") != std::string::npos)
        throw std::runtime_error("verify supports dense qwen3_5 models; got " + type);
    Checkpoint ck(src, 0);
    const std::string P = ck.has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    const int64_t D = c["hidden_size"].i(), V = c["vocab_size"].i(), I = c["intermediate_size"].i();
    const int NL = opt.max_layers > 0 ? opt.max_layers : c["num_hidden_layers"].i();
    const int64_t KH = c["linear_num_key_heads"].i(), VH = c["linear_num_value_heads"].i();
    const int64_t DK = c["linear_key_head_dim"].i(), DV = c["linear_value_head_dim"].i(), CK = c["linear_conv_kernel_dim"].i();
    const int64_t QH = c["num_attention_heads"].i(), KVH = c["num_key_value_heads"].i(), HD = c["head_dim"].i();
    int n = 0;
    auto expect = [&](const std::string& name, std::vector<int64_t> shape) {
        const STensor& s = ck.get(name);
        if (s.shape != shape) {
            std::string a, b;
            for (auto x : s.shape) a += std::to_string(x) + " ";
            for (auto x : shape) b += std::to_string(x) + " ";
            throw std::runtime_error(name + ": shape [" + a + "] expected [" + b + "]");
        }
        if (s.dtype != "BF16" && s.dtype != "F32" && s.dtype != "F16") throw std::runtime_error(name + ": dtype " + s.dtype);
        n++;
    };
    expect(P + "embed_tokens.weight", {V, D});
    expect(ck.has("lm_head.weight") ? "lm_head.weight" : P + "embed_tokens.weight", {V, D});
    expect(P + "norm.weight", {D});
    int gdn = 0;
    for (int l = 0; l < NL; l++) {
        const std::string p = P + "layers." + std::to_string(l) + ".";
        expect(p + "input_layernorm.weight", {D});
        expect(p + "post_attention_layernorm.weight", {D});
        if (c["layer_types"][l].str == "linear_attention") {
            gdn++;
            const std::string a = p + "linear_attn.";
            expect(a + "in_proj_qkv.weight", {2 * KH * DK + VH * DV, D});
            expect(a + "in_proj_z.weight", {VH * DV, D});
            expect(a + "in_proj_b.weight", {VH, D});
            expect(a + "in_proj_a.weight", {VH, D});
            expect(a + "conv1d.weight", {2 * KH * DK + VH * DV, 1, CK});
            expect(a + "dt_bias", {VH});
            expect(a + "A_log", {VH});
            expect(a + "norm.weight", {DV});
            expect(a + "out_proj.weight", {D, VH * DV});
        } else {
            const std::string a = p + "self_attn.";
            expect(a + "q_proj.weight", {QH * HD * 2, D});
            expect(a + "k_proj.weight", {KVH * HD, D});
            expect(a + "v_proj.weight", {KVH * HD, D});
            expect(a + "o_proj.weight", {D, QH * HD});
            expect(a + "q_norm.weight", {HD});
            expect(a + "k_norm.weight", {HD});
        }
        expect(p + "mlp.gate_proj.weight", {I, D});
        expect(p + "mlp.up_proj.weight", {I, D});
        expect(p + "mlp.down_proj.weight", {D, I});
    }
    Json tk = Json::parse(src.read_file("tokenizer.json"));
    char buf[256];
    snprintf(buf, sizeof buf, "%s: %d layers (%d GatedDeltaNet + %d GQA), %d tensors OK, %.1f GB to read, tokenizer %zu tokens",
             type.c_str(), NL, gdn, NL - gdn, n, Ctx::needed_bytes(ck, P, NL) / 1e9, tk["model"]["vocab"].obj.size());
    return buf;
}

void convert_model(Source& src, const std::string& out_path, const ConvertOptions& opt) {
    Json root = Json::parse(src.read_file("config.json"));
    const Json& c = root.find("text_config") ? root["text_config"] : root;
    const Json* mt = c.find("model_type");
    const std::string type = mt ? mt->str : "";
    char sig[256];
    snprintf(sig, sizeof sig, "glms1|%s|%d|%d|%d|%d|%d|%d|%d", type.c_str(), (int)opt.attn, (int)opt.ffn, (int)opt.experts,
             (int)opt.lm, (int)opt.embed, opt.max_layers, opt.max_context);
    Checkpoint ck(src, opt.cache_bytes);
    if (auto* q = root.find("quantization_config"))
        if (auto* bs = q->find("weight_block_size")) ck.block = (*bs)[0].i();
    std::unique_ptr<Writer> wp = opt.append_mtp ? std::make_unique<Writer>(out_path, Writer::Append{})
                                                : std::make_unique<Writer>(out_path, sig, opt.resume);
    Writer& w = *wp;
    if (opt.append_mtp && type.rfind("qwen3_5", 0) != 0) throw std::runtime_error("--append-mtp supports qwen3_5 models");
    if (type.rfind("qwen3_5", 0) == 0) {
        convert_qwen(src, c, ck, w, opt);
    } else if (type == "qwen3") {  // LittleBit factors (book 17.36)
        convert_qwen3lb(src, c, ck, w, opt);
    } else if (type.rfind("glm5_next", 0) == 0) {
        convert_glm(src, c, ck, w, opt);
    } else {
        throw std::runtime_error("unsupported model_type '" + type + "' (supported: qwen3_5, glm5_next, qwen3 with LittleBit linears)");
    }
}

}  // namespace glm
