#include "llama-prefetch.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>
#include <map>
#include <mutex>
#include <chrono>
#include <thread>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
// mincore()'s residency vector: char * on macOS, unsigned char * on Linux
#if defined(__APPLE__)
typedef char mincore_t;
#else
typedef unsigned char mincore_t;
#endif
#define LLAMA_PREFETCH_POSIX 1
#endif

namespace {

struct mapping { const char * addr; size_t size; int fd; };

struct job { int fd; size_t off; size_t len; bool counted = false; }; // counted: someone may wait for it (pending)

int env_int(const char * name, int def) {
    const char * v = getenv(name);
    return v ? atoi(v) : def;
}

// read size; LLAMA_EXPERT_PREFETCH_CHUNK_KB (default 1024 = 1 MB reads)
const size_t CHUNK = (size_t) std::max(16, env_int("LLAMA_EXPERT_PREFETCH_CHUNK_KB", 1024)) << 10;

struct prefetcher {
    std::mutex                mtx;
    std::condition_variable   cv;
    std::deque<job>           q;   // the experts a layer is about to use
    std::deque<job>           qg;  // next-layer guesses, read only when q is empty
    std::vector<mapping>      maps;
    std::vector<std::thread>  workers;
    bool                      stop = false;
    size_t                    page = 16384;

    std::atomic<uint64_t> n_req{0}, n_chunks{0}, n_skipped{0}, bytes_read{0};
    std::atomic<uint64_t> n_rows{0}, n_row_pages{0};

    std::atomic<int64_t>      pending{0}; // counted jobs not finished yet
    std::atomic<int>          busy{0};    // workers between taking a job and finishing it
    std::condition_variable   cv_done;

    prefetcher() {
#ifdef LLAMA_PREFETCH_POSIX
        page = (size_t) sysconf(_SC_PAGESIZE);
        const int n = env_int("LLAMA_EXPERT_PREFETCH_THREADS", 8);
        for (int i = 0; i < n; ++i) {
            workers.emplace_back([this] { run(); });
        }
#endif
    }

    ~prefetcher() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : workers) {
            t.join();
        }
    }

    // map the pages into this process from the page cache, so the matmul threads do not fault on them
    void touch(const mapping * m, size_t first, size_t last) const {
        static const bool on = env_int("LLAMA_EXPERT_PREFETCH_TOUCH", 1) != 0;
        if (!on) {
            return;
        }
        last = std::min(last, m->size);
        volatile char sink = 0;
        for (size_t o = first; o < last; o += page) {
            sink ^= m->addr[o];
        }
        (void) sink;
    }

    void run() {
#ifdef LLAMA_PREFETCH_POSIX
        std::vector<char> buf(CHUNK);
        std::vector<mincore_t> vec(CHUNK / 4096 + 2);
        for (;;) {
            job j;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [this] { return stop || !q.empty() || !qg.empty(); });
                if (stop) {
                    return;
                }
                auto & from = !q.empty() ? q : qg;
                j = from.front();
                from.pop_front();
                busy++;
            }
            struct done_guard {
                prefetcher * p; bool counted;
                ~done_guard() {
                    p->busy--;
                    if (counted && p->pending.fetch_sub(1) == 1) {
                        std::lock_guard<std::mutex> lk(p->mtx);
                        p->cv_done.notify_all();
                    }
                }
            } done { this, j.counted };
            const mapping * m = nullptr;
            {
                std::lock_guard<std::mutex> lk(mtx);
                for (const auto & mm : maps) {
                    if (mm.fd == j.fd) { m = &mm; break; }
                }
            }
            const size_t first = j.off & ~(page - 1);
            const size_t last  = (j.off + j.len + page - 1) & ~(page - 1);
            // skip the read when all pages are in memory already (without this check the SSD reads 3x as
            // much for the same speed)
            // LLAMA_EXPERT_PREFETCH_SAMPLE (default 1; 0 checks every page): look at the first and last page only (the pages of a chunk are
            // read together, so they tend to leave the cache together)
            static const bool sample = env_int("LLAMA_EXPERT_PREFETCH_SAMPLE", 1) != 0;
            if (m && sample && last - first > 2*page) {
                mincore_t v0 = 0, v1 = 0;
                if (mincore((void *) (m->addr + first), page, &v0) == 0 &&
                    mincore((void *) (m->addr + last - page), page, &v1) == 0 && (v0 & 1) && (v1 & 1)) {
                    n_skipped++;
                    touch(m, first, last);
                    continue;
                }
            } else if (m) {
                const size_t npg = (last - first) / page;
                if (npg <= vec.size() && mincore((void *) (m->addr + first), last - first, vec.data()) == 0) {
                    bool all = true;
                    for (size_t i = 0; i < npg; ++i) {
                        if ((vec[i] & 1) == 0) { all = false; break; }
                    }
                    if (all) {
                        n_skipped++;
                        touch(m, first, last);
                        continue;
                    }
                }
            }
            const ssize_t r = pread(j.fd, buf.data(), j.len, (off_t) j.off);
            if (r > 0) {
                bytes_read += (uint64_t) r;
            }
            n_chunks++;
            if (m) {
                touch(m, first, last);
            }
        }
#endif
    }

    void range(const void * ptr, size_t len, bool guess) {
        const char * p = (const char *) ptr;
        {
            std::lock_guard<std::mutex> lk(mtx);
            int    fd  = -1;
            size_t off = 0;
            for (const auto & m : maps) {
                if (p >= m.addr && p + len <= m.addr + m.size) {
                    fd  = m.fd;
                    off = (size_t) (p - m.addr);
                    break;
                }
            }
            if (fd < 0) {
                return;
            }
            n_req++;
            // align to pages and split into chunks
            const size_t first = off & ~(page - 1);
            const size_t last  = off + len;
            auto & to = guess ? qg : q;
            for (size_t o = first; o < last; o += CHUNK) {
                to.push_back({ fd, o, std::min(CHUNK, last - o) });
            }
        }
        cv.notify_all();
    }
};

// reads the pages holding the given rows (deduplicated, adjacent pages merged up to CHUNK); wait: until they are in
// memory. Returns false when the rows are not in a registered mapping.
bool rows_impl(prefetcher & p, const char * base, size_t stride, size_t row_bytes, const int32_t * rows, size_t n, bool wait) {
    const mapping * m = nullptr;
    {
        std::lock_guard<std::mutex> lk(p.mtx);
        for (const auto & mm : p.maps) {
            if (base >= mm.addr && base < mm.addr + mm.size) { m = &mm; break; }
        }
    }
    if (m == nullptr) {
        return false;
    }
    const size_t base_off = (size_t) (base - m->addr);
    std::vector<size_t> pages;
    pages.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        const size_t off   = base_off + (size_t) rows[i] * stride;
        const size_t first = off & ~(p.page - 1);
        const size_t last  = std::min(off + row_bytes, m->size);
        for (size_t o = first; o < last; o += p.page) {
            pages.push_back(o);
        }
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    std::vector<job> jobs;
    for (size_t i = 0; i < pages.size(); ) {
        size_t a = pages[i], b = a + p.page;
        size_t k = i + 1;
        while (k < pages.size() && pages[k] == b && b - a < CHUNK) { b += p.page; ++k; }
        jobs.push_back({ m->fd, a, std::min(b, m->size) - a, true });
        i = k;
    }
    p.n_rows += n;
    p.n_row_pages += pages.size();
    {
        std::lock_guard<std::mutex> lk(p.mtx);
        p.pending += (int64_t) jobs.size();
        for (const auto & j : jobs) {
            p.q.push_back(j);
        }
    }
    p.cv.notify_all();
    if (wait) {
        std::unique_lock<std::mutex> lk(p.mtx);
        p.cv_done.wait(lk, [&p] { return p.pending.load() <= 0; });
    }
    return true;
}

prefetcher & get() {
    static prefetcher p;
    return p;
}

// LLAMA_EXPERT_COUNTS=FILE: count how often each expert of each layer is picked (every token, every slot),
// written as "tensor<TAB>expert<TAB>count" lines when the stats are printed. For finding rarely used experts.
const char * expert_counts_path() {
    static const char * path = getenv("LLAMA_EXPERT_COUNTS");
    return path;
}

// never freed: they are read by the atexit handler, which runs after function statics made later are gone
std::mutex & expert_counts_mutex() { static auto * m = new std::mutex; return *m; }
std::map<std::string, std::vector<uint64_t>> & expert_counts() { static auto * c = new std::map<std::string, std::vector<uint64_t>>; return *c; }

void count_experts(const char * name, const ggml_tensor * ids, int64_t n_exp) {
    std::lock_guard<std::mutex> lock(expert_counts_mutex());
    auto & c = expert_counts()[name];
    c.resize(n_exp, 0);
    for (int64_t t = 0; t < ids->ne[1]; ++t) {
        const int32_t * row = (const int32_t *) ((const char *) ids->data + t*ids->nb[1]);
        for (int64_t k = 0; k < ids->ne[0]; ++k) {
            if (row[k] >= 0 && row[k] < n_exp) {
                c[row[k]]++;
            }
        }
    }
}

// the graph op: reads the selected expert ids of a layer and queues their gate, up and down slices
void prefetch_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) nth;
    const bool guess = userdata != nullptr;
    if (ith != 0) {
        return;
    }
    const ggml_tensor * ids = dst->src[0];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    const int64_t n_exp  = dst->src[1]->ne[2];
    if (!guess && expert_counts_path() != nullptr) {
        count_experts(dst->src[1]->name, ids, n_exp);
    }
    std::vector<char>    seen(n_exp, 0);
    std::vector<int32_t> uniq;
    for (int64_t t = 0; t < n_tok; ++t) {
        const int32_t * row = (const int32_t *) ((const char *) ids->data + t*ids->nb[1]);
        for (int64_t k = 0; k < n_used; ++k) {
            const int32_t e = row[k];
            if (e >= 0 && e < n_exp && !seen[e]) {
                seen[e] = 1;
                uniq.push_back(e);
            }
        }
    }
    for (int s = 1; s <= 3; ++s) { // gate (if any), up, then down
        const ggml_tensor * w = dst->src[s];
        if (w == nullptr || w->data == nullptr) {
            continue;
        }
        for (int32_t e : uniq) {
            llama_prefetch_range((const char *) w->data + (size_t) e*w->nb[2], w->nb[2], guess);
        }
    }
}

} // namespace

bool llama_prefetch_rows_read(const void * base, size_t stride, size_t row_bytes, const int32_t * rows, size_t n_rows, bool wait) {
    static const bool on = env_int("LLAMA_EXPERT_PREFETCH_ROWS", 1) != 0;
    if (!on || !llama_prefetch_enabled() || base == nullptr || n_rows == 0) {
        return false;
    }
#ifdef LLAMA_PREFETCH_POSIX
    return rows_impl(get(), (const char *) base, stride, row_bytes, rows, n_rows, wait);
#else
    return false;
#endif
}

bool llama_prefetch_enabled() {
    static const bool on = env_int("LLAMA_EXPERT_PREFETCH", 1) != 0;
    return on;
}

bool llama_prefetch_ahead(int n_tokens) {
    // 0 off, 1 always, 2 prompt batches only (where most experts are used anyway)
    static const int mode = env_int("LLAMA_EXPERT_PREFETCH_AHEAD", 2);
    return mode == 1 || (mode == 2 && n_tokens > 8);
}

int llama_prefetch_k(int def) {
    static const int k = env_int("LLAMA_EXPERT_PREFETCH_K", 0);
    return k > 0 ? k : def;
}

void llama_prefetch_register_mapping(const void * addr, size_t size, int fd) {
    if (!llama_prefetch_enabled() || addr == nullptr || fd < 0) {
        return;
    }
#ifdef LLAMA_PREFETCH_POSIX
    auto & p = get();
    static bool once = false;
    if (!once) {
        once = true;
        atexit(llama_prefetch_print_stats);
    }
    std::lock_guard<std::mutex> lk(p.mtx);
    p.maps.push_back({ (const char *) addr, size, dup(fd) });
#endif
}

void llama_prefetch_unregister_mapping(const void * addr) {
    if (!llama_prefetch_enabled() || addr == nullptr) {
        return;
    }
#ifdef LLAMA_PREFETCH_POSIX
    // a model freed in a long-lived process (the Flash Engine app restarts the model in-process): without
    // this the stale entry keeps matching the address range the next mapping may reuse, with the old offsets
    auto & p = get();
    int fd = -1;
    {
        std::lock_guard<std::mutex> lk(p.mtx);
        for (const auto & m : p.maps) {
            if (m.addr == (const char *) addr) { fd = m.fd; break; }
        }
        if (fd < 0) {
            return;
        }
        for (auto * qq : { &p.q, &p.qg }) {
            for (auto it = qq->begin(); it != qq->end(); ) {
                if (it->fd == fd) {
                    if (it->counted) {
                        p.pending--;
                    }
                    it = qq->erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
    p.cv_done.notify_all();
    // workers hold pointers into maps while they read: wait until none is mid-job
    while (p.busy.load() > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::lock_guard<std::mutex> lk(p.mtx);
    for (auto it = p.maps.begin(); it != p.maps.end(); ++it) {
        if (it->addr == (const char *) addr) {
            close(it->fd);
            p.maps.erase(it);
            break;
        }
    }
#else
    (void) addr;
#endif
}

void llama_prefetch_clear_mappings() {
    if (!llama_prefetch_enabled()) {
        return;
    }
#ifdef LLAMA_PREFETCH_POSIX
    auto & p = get();
    std::lock_guard<std::mutex> lk(p.mtx);
    p.q.clear();
    p.qg.clear();
    for (auto & m : p.maps) {
        close(m.fd);
    }
    p.maps.clear();
#endif
}

void llama_prefetch_range(const void * ptr, size_t len, bool guess) {
    if (!llama_prefetch_enabled() || len == 0) {
        return;
    }
    get().range(ptr, len, guess);
}

void llama_prefetch_build(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * ids,
        ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down, bool guess) {
    if (!llama_prefetch_enabled() || ids == nullptr || (gate == nullptr && up == nullptr)) {
        return;
    }
    // experts without a gate (e.g. Nemotron-H: up, ReLU^2, down) pass only the tensors they have
    ggml_tensor * args[4] = { ids };
    int n_args = 1;
    for (ggml_tensor * w : { gate, up, down }) {
        if (w != nullptr) {
            args[n_args++] = w;
        }
    }
    ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, args, n_args, prefetch_op, 1, guess ? (void *) 1 : nullptr);
    ggml_build_forward_expand(gf, op);
}

void llama_prefetch_print_stats() {
    if (!llama_prefetch_enabled()) {
        return;
    }
    if (expert_counts_path() != nullptr) {
        std::lock_guard<std::mutex> lock(expert_counts_mutex());
        if (FILE * f = fopen(expert_counts_path(), "w")) {
            for (const auto & [name, c] : expert_counts()) {
                for (size_t e = 0; e < c.size(); ++e) {
                    fprintf(f, "%s\t%zu\t%llu\n", name.c_str(), e, (unsigned long long) c[e]);
                }
            }
            fclose(f);
        }
    }
    auto & p = get();
    fprintf(stderr, "expert prefetch: %llu expert reads queued, %llu chunks read (%.2f GB), %llu chunks already resident\n",
            (unsigned long long) p.n_req.load(), (unsigned long long) p.n_chunks.load(),
            p.bytes_read.load() / 1e9, (unsigned long long) p.n_skipped.load());
    if (p.n_rows.load() > 0) {
        fprintf(stderr, "table rows prefetch: %llu rows in %llu pages\n",
                (unsigned long long) p.n_rows.load(), (unsigned long long) p.n_row_pages.load());
    }
}
