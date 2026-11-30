#include <vector>
#include <string>
#include <atomic>
#include <thread>
#include "model_file.h"

#include <chrono>
#include <climits>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/resource.h>
#endif

namespace glm {

Mat Loaded::mat(const std::string& name) const {
    auto it = info->tensors.find(name);
    if (it == info->tensors.end()) throw std::runtime_error("tensor not in group: " + name);
    const TensorInfo& t = it->second;
    return Mat{t.dt, t.rows, t.cols, data_ + t.rel_off};
}

// ------------------------------------------------------------------ buffer pool
// Streamed groups are the same few sizes over and over (one per head / MLP slice /
// expert kind), so their buffers are recycled instead of being allocated, zero-filled
// and page-faulted for every read (several GB per token). Buffers are page-aligned,
// which also lets F_NOCACHE reads go straight from flash into them. Free buffers are
// marked reusable so they do not count toward the app's memory footprint.
class BufferPool {
   public:
    // Book 17.33: the madvise calls (several per writing pass) are off the engine's thread.
    // A returned buffer waits in fresh_ until a background thread marks it reusable; a
    // read that needs one takes a fresh buffer first (no system call), and only reclaims
    // an advised one on the I/O thread, piece by piece, before reading into it.
    explicit BufferPool(size_t cap) : cap_(cap) {
#if defined(__APPLE__)
        advisor_ = std::thread([this] { advise_loop(); });
#endif
    }
    ~BufferPool() {
        {
            std::lock_guard<std::mutex> l(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (advisor_.joinable()) advisor_.join();
        trim();
    }

    // A buffer of at least n bytes. *reuse: it was marked reusable, so each range must get
    // MADV_FREE_REUSE (reclaim()) before it is written. Without `reuse`, reclaimed here.
    uint8_t* get(size_t n, bool* reuse = nullptr) {
        n = round(n);
        {
            std::lock_guard<std::mutex> l(mu_);
            auto f = fresh_.find(n);
            if (f != fresh_.end() && !f->second.empty()) {  // never advised: use as is
                uint8_t* p = f->second.back();
                f->second.pop_back();
                free_bytes_ -= n;
                if (reuse) *reuse = false;
                return p;
            }
            auto it = free_.find(n);
            if (it != free_.end() && !it->second.empty()) {
                uint8_t* p = it->second.back();
                it->second.pop_back();
                free_bytes_ -= n;
                if (reuse && !inline_advice()) *reuse = true;
                else {
                    if (reuse) *reuse = false;
                    reclaim(p, n);
                }
                return p;
            }
        }
        if (reuse) *reuse = false;
        void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        return (uint8_t*)p;
    }
    static void reclaim(uint8_t* p, size_t n) {
#if defined(__APPLE__)
        madvise(p, round(n), MADV_FREE_REUSE);
#else
        (void)p; (void)n;
#endif
    }

    // Every byte of p must have been reclaimed (or never advised) since it was taken.
    void put(uint8_t* p, size_t n) {
        n = round(n);
        bool kept = false;
        {
            std::lock_guard<std::mutex> l(mu_);
            if (free_bytes_ + n <= cap_) {
#if defined(__APPLE__)
                if (inline_advice()) {  // A/B: as before 17.33
                    madvise(p, n, MADV_FREE_REUSABLE);
                    free_[n].push_back(p);
                } else {
                    fresh_[n].push_back(p);  // the advisor marks it reusable
                    ++pending_;
                }
#else
                free_[n].push_back(p);
#endif
                free_bytes_ += n;
                kept = true;
            }
        }
        if (kept) {
            cv_.notify_one();
            return;
        }
        munmap(p, n);
    }

    void trim() {
        std::lock_guard<std::mutex> l(mu_);
        for (auto* m : {&free_, &fresh_})
            for (auto& kv : *m)
                for (uint8_t* q : kv.second) munmap(q, kv.first);
        free_.clear();
        fresh_.clear();
        free_bytes_ = 0;
        pending_ = 0;
    }

   private:
    static constexpr size_t kPage = 16384;
    static size_t round(size_t n) { return (n + kPage - 1) / kPage * kPage; }
    static bool inline_advice() {
        static const bool on = getenv("GLM_POOL_ADVISOR") && getenv("GLM_POOL_ADVISOR")[0] == '0';
        return on;
    }
    void advise_loop() {
        std::unique_lock<std::mutex> l(mu_);
        for (;;) {
            cv_.wait(l, [this] { return stop_ || pending_ > 0; });
            if (stop_) return;
            // take one fresh buffer (it is not in either list while being advised)
            uint8_t* p = nullptr;
            size_t n = 0;
            for (auto& kv : fresh_)
                if (!kv.second.empty()) { p = kv.second.back(); kv.second.pop_back(); n = kv.first; break; }
            if (!p) { pending_ = 0; continue; }
            pending_--;
            l.unlock();
#if defined(__APPLE__)
            madvise(p, n, MADV_FREE_REUSABLE);
#endif
            l.lock();
            free_[n].push_back(p);
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread advisor_;
    bool stop_ = false;
    size_t pending_ = 0;
    std::unordered_map<size_t, std::vector<uint8_t*>> free_, fresh_;
    size_t free_bytes_ = 0, cap_;
};

namespace {
struct Cursor {
    const uint8_t* p;
    const uint8_t* e;
    template <class T>
    T get() {
        if (p + sizeof(T) > e) throw std::runtime_error("glms: truncated directory");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        uint32_t n = get<uint32_t>();
        if (p + n > e) throw std::runtime_error("glms: truncated string");
        std::string s((const char*)p, n);
        p += n;
        return s;
    }
};
}  // namespace

ModelFile::ModelFile(const std::string& path, int io_threads, bool no_cache)
    : pool_(std::make_shared<BufferPool>((size_t)320 << 20)) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    map_fd_ = ::open(path.c_str(), O_RDONLY);  // page-cached descriptor for mmap pins
#if defined(__APPLE__)
    // We do our own read-ahead; with no_cache we also bypass the unified buffer
    // cache so streamed weights don't evict the app's working set.
    fcntl(fd_, F_RDAHEAD, 0);
    if (no_cache) fcntl(fd_, F_NOCACHE, 1);
#else
    (void)no_cache;
#endif
    FileHeader h;
    pread_all(0, &h, sizeof h);
    if (std::memcmp(h.magic, kMagic, 8) != 0) throw std::runtime_error("not a .glms file: " + path);
    std::vector<uint8_t> dir(h.dir_size);
    pread_all(h.dir_offset, dir.data(), dir.size());
    Cursor c{dir.data(), dir.data() + dir.size()};
    config_ = Json::parse(c.str());
    uint32_t ng = c.get<uint32_t>();
    for (uint32_t g = 0; g < ng; g++) {
        std::string name = c.str();
        GroupInfo gi;
        gi.off = c.get<uint64_t>();
        gi.size = c.get<uint64_t>();
        uint32_t nt = c.get<uint32_t>();
        for (uint32_t t = 0; t < nt; t++) {
            std::string tn = c.str();
            TensorInfo ti;
            ti.dt = (DType)c.get<uint32_t>();
            ti.rows = (int)c.get<uint32_t>();
            ti.cols = (int)c.get<uint32_t>();
            ti.rel_off = c.get<uint64_t>();
            ti.nbytes = c.get<uint64_t>();
            gi.tensors.emplace(std::move(tn), ti);
        }
        groups_.emplace(std::move(name), std::move(gi));
    }
    for (int i = 0; i < std::max(1, io_threads); i++) threads_.emplace_back([this] { worker(); });
}

ModelFile::~ModelFile() {
    {
        std::lock_guard<std::mutex> l(plan_mu_);
        plan_.clear();
        hints_.clear();
    }
    {
        std::lock_guard<std::mutex> l(mu_);
        stop_ = true;
        q_.clear();  // reads nobody will consume
        gq_.clear();
        uq_.clear();
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
    if (fd_ >= 0) ::close(fd_);
    if (map_fd_ >= 0) ::close(map_fd_);
}

const GroupInfo& ModelFile::group(const std::string& name) const {
    auto it = groups_.find(name);
    if (it == groups_.end()) throw std::runtime_error("group not found: " + name);
    return it->second;
}

void ModelFile::pread_all(uint64_t off, void* dst, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    while (n) {
        ssize_t r = ::pread(fd_, d, n, (off_t)off);
        if (r <= 0) throw std::runtime_error("pread failed");
        d += r; off += r; n -= r;
    }
}

void ModelFile::read_at(uint64_t off, void* dst, size_t n) {
    pread_all(off, dst, n);
    stats.bytes += n;
    stats.reads++;
}

LoadedPtr ModelFile::wait(const std::shared_future<LoadedPtr>& f) {
    if (f.wait_for(std::chrono::seconds(0)) == std::future_status::ready) return f.get();
    auto t0 = std::chrono::steady_clock::now();
    LoadedPtr p = f.get();
    stats.wait_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    return p;
}

LoadedPtr ModelFile::load(const std::string& name) { return wait(prefetch(name)); }

// ------------------------------------------------------------------ pinning
LoadedPtr ModelFile::map_group(const GroupInfo& gi) {
    const size_t pg = (size_t)getpagesize();
    const uint64_t base = gi.off / pg * pg;
    const size_t len = (size_t)(gi.off + gi.size - base);
    void* m = mmap(nullptr, len, PROT_READ, MAP_SHARED, map_fd_, (off_t)base);
    if (m == MAP_FAILED) throw std::runtime_error("mmap failed");
#if defined(__APPLE__)
    radvisory ra{(off_t)base, (int)std::min<size_t>(len, INT_MAX)};
    fcntl(map_fd_, F_RDADVISE, &ra);
#endif
    madvise(m, len, MADV_WILLNEED);
    volatile uint8_t sink = 0;  // fault every page in now, not during the first token
    for (size_t i = 0; i < len; i += pg) sink += ((const uint8_t*)m)[i];
    (void)sink;
    auto out = std::make_shared<Loaded>();
    out->info = &gi;
    out->data_ = (uint8_t*)m + (gi.off - base);
    out->size_ = gi.size;
    out->owner_ = std::shared_ptr<void>(m, [len](void* p) { munmap(p, len); });
    stats.bytes += gi.size;
    stats.reads++;
    return out;
}

void ModelFile::pin(const std::string& name) {
    if (pinned(name)) return;
    if (!pin_mmap_) { pin_loaded(name, load(name)); return; }
    LoadedPtr p = map_group(group(name));
    std::lock_guard<std::mutex> l(pin_mu_);
    if (pinned_.count(name)) return;
    pinned_bytes_ += p->size();
    mapped_bytes_ += p->size();
    mapped_.insert(name);
    pinned_.emplace(name, p);
}

size_t ModelFile::mapped_resident_bytes() const {
    std::lock_guard<std::mutex> l(pin_mu_);
    const size_t pg = (size_t)getpagesize();
    size_t total = 0;
#if defined(__APPLE__)
    std::vector<char> vec;  // mincore's vector: char* on Apple, unsigned char* on Linux
#else
    std::vector<unsigned char> vec;
#endif
    for (const auto& name : mapped_) {
        auto it = pinned_.find(name);
        if (it == pinned_.end()) continue;
        const uintptr_t a = (uintptr_t)it->second->data(), b = a + it->second->size();
        const uintptr_t a0 = a / pg * pg;
        const size_t n = (b - a0 + pg - 1) / pg;
        vec.assign(n, 0);
        if (mincore((void*)a0, n * pg, vec.data()) != 0) continue;
        for (size_t i = 0; i < n; i++)
            if (vec[i] & 1) total += pg;
    }
    return total;
}

bool ModelFile::mapped(const std::string& name) const {
    std::lock_guard<std::mutex> l(pin_mu_);
    return mapped_.count(name) != 0;
}

void ModelFile::pin_loaded(const std::string& name, const LoadedPtr& p) {
    std::lock_guard<std::mutex> l(pin_mu_);
    if (pinned_.count(name)) return;
    pinned_bytes_ += p->size();
    pinned_.emplace(name, p);
}

void ModelFile::unpin(const std::string& name) {
    std::lock_guard<std::mutex> l(pin_mu_);
    auto it = pinned_.find(name);
    if (it == pinned_.end()) return;
    pinned_bytes_ -= it->second->size();
    if (mapped_.erase(name)) mapped_bytes_ -= it->second->size();
    pinned_.erase(it);
}

bool ModelFile::pinned(const std::string& name) const {
    std::lock_guard<std::mutex> l(pin_mu_);
    return pinned_.count(name) != 0;
}

LoadedPtr ModelFile::pinned_ptr(const std::string& name) const {
    std::lock_guard<std::mutex> l(pin_mu_);
    auto it = pinned_.find(name);
    return it == pinned_.end() ? nullptr : it->second;
}

void ModelFile::trim() { pool_->trim(); }

// ------------------------------------------------------------------ reads
std::shared_future<LoadedPtr> ModelFile::issue(const GroupInfo* gi, int kind, std::shared_ptr<std::atomic<bool>> cancel,
                                              std::shared_ptr<std::atomic<bool>> asked) {
    auto prom = std::make_shared<std::promise<LoadedPtr>>();
    std::shared_future<LoadedPtr> fut = prom->get_future().share();
    auto out = std::make_shared<Loaded>();
    out->info = gi;
    out->size_ = gi->size;
    bool reuse = false;
    out->data_ = pool_->get(gi->size, &reuse);
    {
        std::shared_ptr<BufferPool> pool = pool_;
        const size_t n = gi->size;
        out->owner_ = std::shared_ptr<void>(out->data_, [pool, n](void* p) { pool->put((uint8_t*)p, n); });
    }
    // Split big groups (MLP slices are ~19 MB) into 2 MB pieces so several I/O
    // threads hit the NVMe queue in parallel.
    const size_t piece = 2u << 20;
    size_t npieces = std::max<size_t>(1, (gi->size + piece - 1) / piece);
    auto remaining = std::make_shared<std::atomic<size_t>>(npieces);
    auto failed = std::make_shared<std::atomic<bool>>(false);
    std::lock_guard<std::mutex> l(mu_);
    for (size_t i = 0; i < npieces; i++) {
        size_t a = i * piece, b = std::min<size_t>(gi->size, a + piece);
        auto job = [this, out, prom, remaining, failed, a, b, gi, cancel, reuse] {
            try {
                // Reclaimed here on the I/O thread (book 17.33), even if the read is skipped: the
                // buffer goes back to the pool as reclaimed memory.
                if (reuse) BufferPool::reclaim(out->data_ + a, b - a);
                if (cancel && cancel->load(std::memory_order_relaxed)) stats.skipped_bytes += b - a;  // nobody will use it
                else read_at(gi->off + a, out->data_ + a, b - a);
            } catch (...) {
                if (!failed->exchange(true)) prom->set_exception(std::current_exception());
            }
            if (--*remaining == 0 && !*failed) prom->set_value(out);
        };
        // Needed reads first, then guesses, then the read-ahead plan (pick_locked).
        (kind == 0 ? uq_ : kind == 1 ? gq_ : q_).push_back(IOJob{std::move(job), asked, false});
    }
    cv_.notify_all();
    return fut;
}

std::shared_future<LoadedPtr> ModelFile::prefetch(const std::string& name) {
    if (LoadedPtr p = pinned_ptr(name)) {
        std::promise<LoadedPtr> ready;
        ready.set_value(p);
        return ready.get_future().share();
    }
    const GroupInfo* gi = &group(name);
    {
        std::lock_guard<std::mutex> l(plan_mu_);
        auto h = hints_.find(name);
        if (h != hints_.end()) {
            std::shared_future<LoadedPtr> f = h->second.fut;
            if (f.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                { std::lock_guard<std::mutex> lq(mu_); h->second.asked->store(true); }
                cv_.notify_all();  // its unstarted pieces now go before other guesses
            }
            hints_.erase(h);
            stats.hint_hits++;
            return f;
        }
        for (auto it = plan_.begin(); it != plan_.end(); ++it) {
            if (it->name != name) continue;
            if (it->issued) ahead_bytes_ -= it->bytes;
            else it->fut = issue(gi, 0);
            std::shared_future<LoadedPtr> f = it->fut;
            plan_.erase(it);
            stats.planned++;
            refill_locked();
            return f;
        }
    }
    stats.unplanned++;
    return issue(gi, 0);
}

// ------------------------------------------------------------------ read-ahead plan
void ModelFile::set_readahead(size_t bytes) {
    std::lock_guard<std::mutex> l(plan_mu_);
    readahead_ = bytes;
    refill_locked();
}

void ModelFile::plan(const std::vector<std::string>& names, int pass) {
    std::lock_guard<std::mutex> l(plan_mu_);
    for (const auto& n : names) plan_.push_back(PlanItem{n, pass, (size_t)group(n).size});
    refill_locked();
}

size_t ModelFile::readahead_pending() const {
    std::lock_guard<std::mutex> l(plan_mu_);
    return ahead_bytes_;
}

bool ModelFile::plan_has_pass(int pass) const {
    std::lock_guard<std::mutex> l(plan_mu_);
    for (const auto& it : plan_)
        if (it.pass == pass) return true;
    return false;
}

void ModelFile::drop_plan(int before_pass) {
    std::lock_guard<std::mutex> l(plan_mu_);
    for (auto it = plan_.begin(); it != plan_.end();) {
        if (it->pass >= before_pass) { ++it; continue; }
        if (it->issued) {
            ahead_bytes_ -= it->bytes;
            stats.dropped_bytes += it->bytes;
            it->cancel->store(true);
        }
        it = plan_.erase(it);
    }
    refill_locked();
}

void ModelFile::refill_locked() {
    if (readahead_ == 0) return;
    for (auto it = plan_.begin(); it != plan_.end();) {
        if (it->issued) { ++it; continue; }
        if (pinned(it->name)) { it = plan_.erase(it); continue; }
        if (ahead_bytes_ > 0 && ahead_bytes_ + it->bytes > readahead_) break;
        it->cancel = std::make_shared<std::atomic<bool>>(false);
        it->fut = issue(&group(it->name), 2, it->cancel);
        it->issued = true;
        ahead_bytes_ += it->bytes;
        ++it;
    }
}

void ModelFile::hint(const std::string& name) {
    if (pinned(name)) return;
    std::lock_guard<std::mutex> l(plan_mu_);
    if (hints_.count(name)) return;
    for (const auto& it : plan_)
        if (it.name == name) return;
    Hint h;
    h.cancel = std::make_shared<std::atomic<bool>>(false);
    h.asked = std::make_shared<std::atomic<bool>>(false);
    h.fut = issue(&group(name), 1, h.cancel, h.asked);
    hints_.emplace(name, std::move(h));
    stats.hinted++;
}

void ModelFile::unhint(const std::vector<std::string>& names) {
    std::lock_guard<std::mutex> l(plan_mu_);
    for (const auto& n : names) {
        auto h = hints_.find(n);
        if (h == hints_.end()) continue;
        h->second.cancel->store(true);  // pieces not started yet are skipped, not read
        hints_.erase(h);
    }
}

void ModelFile::set_io_limits(int max_reads, int max_guesses) {
    {
        std::lock_guard<std::mutex> l(mu_);
        max_reads_ = std::max(0, max_reads);
        max_guesses_ = std::max(0, max_guesses);
    }
    cv_.notify_all();
}

// Under mu_: the next read to start, if the limits allow one.
bool ModelFile::pick_locked(IOJob& j) {
    if (max_reads_ > 0 && inflight_ >= max_reads_) return false;
    auto take = [&](std::deque<IOJob>& d, std::deque<IOJob>::iterator it, bool guess) {
        j = std::move(*it);
        d.erase(it);
        j.guess = guess;
        inflight_++;
        if (guess) guess_inflight_++;
        return true;
    };
    if (!uq_.empty()) return take(uq_, uq_.begin(), false);
    for (auto it = gq_.begin(); it != gq_.end(); ++it)  // a guess someone now waits for
        if (it->asked && it->asked->load(std::memory_order_relaxed)) return take(gq_, it, false);
    if (!gq_.empty() && (max_guesses_ <= 0 || guess_inflight_ < max_guesses_)) return take(gq_, gq_.begin(), true);
    if (!q_.empty()) return take(q_, q_.begin(), false);
    return false;
}

void ModelFile::worker() {
#if defined(__APPLE__)
    const qos_class_t own = qos_class_self();
    bool low = false;
#endif
    for (;;) {
        IOJob job;
#if defined(__APPLE__)
        if (low != low_qos_io_.load(std::memory_order_relaxed)) {
            low = !low;
            pthread_set_qos_class_self_np(low ? QOS_CLASS_UTILITY : own, 0);
            // Utility QoS would also throttle the thread's disk I/O; the compute is waiting on it.
            setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, low ? IOPOL_IMPORTANT : IOPOL_DEFAULT);
        }
#endif
        {
            std::unique_lock<std::mutex> l(mu_);
            cv_.wait(l, [&] { return stop_ || pick_locked(job); });
            if (stop_) return;
        }
        job.fn();
        bool limited;
        {
            std::lock_guard<std::mutex> l(mu_);
            inflight_--;
            if (job.guess) guess_inflight_--;
            limited = max_reads_ > 0 || max_guesses_ > 0;
        }
        if (limited) cv_.notify_all();  // a read slot is free
    }
}

Stream::Stream(ModelFile& f, std::vector<std::string> names, int depth)
    : f_(f), names_(std::move(names)), depth_(std::max(1, depth)) {
    fill();
}

void Stream::fill() {
    while (issued_ < names_.size() && (int)inflight_.size() < depth_) inflight_.push_back(f_.prefetch(names_[issued_++]));
}

std::shared_future<LoadedPtr> Stream::next_future() {
    if (inflight_.empty()) throw std::runtime_error("Stream exhausted");
    std::shared_future<LoadedPtr> f = inflight_.front();
    inflight_.pop_front();
    pos_++;
    fill();
    return f;
}

LoadedPtr Stream::next() {
    if (inflight_.empty()) throw std::runtime_error("Stream exhausted");
    LoadedPtr p = f_.wait(inflight_.front());
    inflight_.pop_front();
    pos_++;
    fill();
    return p;
}

// Speed test of the flash (book 17.14): random reads of `bytes` from the file, past the
// page cache (F_NOCACHE), with 1..16 reads in flight. Shows how much more the flash gives
// with more parallel reads, and how long one read takes.
std::string flash_bench(const std::string& path, size_t bytes) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) return "flash: cannot open the model file\n";
#if defined(__APPLE__)
    fcntl(fd, F_NOCACHE, 1);
#endif
    const off_t size = lseek(fd, 0, SEEK_END);
    std::string out;
    char line[200];
    for (int qd : {1, 2, 4, 6, 8, 12, 16}) {
        std::atomic<uint64_t> done_bytes{0}, reads{0}, lat_ns{0};
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> ts;
        for (int t = 0; t < qd; t++)
            ts.emplace_back([&, t] {
                std::vector<uint8_t> buf(bytes + 16384);
                uint8_t* b = (uint8_t*)(((uintptr_t)buf.data() + 16383) & ~(uintptr_t)16383);
                uint64_t r = 0x9E3779B97F4A7C15ull * (t + 1) + (uint64_t)qd;
                while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(700)) {
                    r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                    const off_t off = (off_t)(r % (uint64_t)(size - (off_t)bytes)) & ~(off_t)16383;
                    const auto a = std::chrono::steady_clock::now();
                    const ssize_t n = pread(fd, b, bytes, off);
                    lat_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - a).count();
                    if (n > 0) { done_bytes += (uint64_t)n; reads++; }
                }
            });
        for (auto& th : ts) th.join();
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        snprintf(line, sizeof line, "flash, %d in flight: %.2f GB/s, %.2f ms per %.1f MB read\n", qd,
                 done_bytes.load() / secs / 1e9, reads ? lat_ns.load() / 1e6 / reads.load() : 0.0, bytes / 1e6);
        out += line;
    }
    // Book 17.32, ideas from Flash-MoE / Flash-iOS: at the app's 2 reads in flight, the
    // destination 2 MB-aligned instead of 16 KB, and each read split into 4 page-aligned
    // chunks read at once ("fanout"). Same bytes per read.
    for (int variant = 0; variant < 3; variant++) {
        const size_t align = variant == 1 ? (2u << 20) : 16384;
        const int split = variant == 2 ? 4 : 1;
        std::atomic<uint64_t> done_bytes{0}, reads{0}, lat_ns{0};
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> ts;
        for (int t = 0; t < 2; t++)
            ts.emplace_back([&, t] {
                std::vector<uint8_t> buf(bytes + align);
                uint8_t* b = (uint8_t*)(((uintptr_t)buf.data() + align - 1) & ~(uintptr_t)(align - 1));
                uint64_t r = 0x9E3779B97F4A7C15ull * (t + 7) + (uint64_t)variant;
                const size_t piece = ((bytes + split - 1) / split + 16383) & ~(size_t)16383;
                while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1500)) {
                    r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                    const off_t off = (off_t)(r % (uint64_t)(size - (off_t)bytes)) & ~(off_t)16383;
                    const auto a = std::chrono::steady_clock::now();
                    std::atomic<uint64_t> got{0};
                    auto chunk = [&](size_t c) {
                        const size_t o = c * piece;
                        if (o >= bytes) return;
                        const ssize_t n = pread(fd, b + o, std::min(piece, bytes - o), off + (off_t)o);
                        if (n > 0) got += (uint64_t)n;
                    };
                    if (split == 1) chunk(0);
                    else {
                        std::vector<std::thread> cs;
                        for (int c = 1; c < split; c++) cs.emplace_back(chunk, (size_t)c);
                        chunk(0);
                        for (auto& c : cs) c.join();
                    }
                    lat_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - a).count();
                    done_bytes += got.load();
                    reads++;
                }
            });
        for (auto& th : ts) th.join();
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        static const char* kName[3] = {"16 KB aligned (as the app)", "2 MB aligned", "each read in 4 chunks"};
        snprintf(line, sizeof line, "flash, 2 in flight, %s: %.2f GB/s, %.2f ms per read\n", kName[variant],
                 done_bytes.load() / secs / 1e9, reads ? lat_ns.load() / 1e6 / reads.load() : 0.0);
        out += line;
    }
    close(fd);
    return out;
}

}  // namespace glm
