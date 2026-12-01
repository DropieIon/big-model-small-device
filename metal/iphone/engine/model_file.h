// Reads a .glms file and streams groups from flash with an async I/O pool.
#pragma once
#include "format.h"
#include "json.h"
#include "kernels.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace glm {

struct TensorInfo {
    DType dt;
    int rows, cols;
    uint64_t rel_off, nbytes;
};

struct GroupInfo {
    uint64_t off = 0, size = 0;
    std::unordered_map<std::string, TensorInfo> tensors;
};

// A group that has been read into RAM. The bytes live in a pooled, page-aligned
// buffer (or a read-only file mapping for mmap pins) that is handed back when the
// last reference goes away.
struct Loaded {
    const GroupInfo* info = nullptr;
    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    Mat mat(const std::string& name) const;
    const float* f32(const std::string& name) const { return mat(name).f32(); }
    bool has(const std::string& name) const { return info->tensors.count(name) != 0; }

    uint8_t* data_ = nullptr;
    size_t size_ = 0;
    std::shared_ptr<void> owner_;  // releases the bytes
};
using LoadedPtr = std::shared_ptr<Loaded>;

struct IOStats {
    std::atomic<uint64_t> bytes{0}, reads{0};
    std::atomic<uint64_t> wait_ns{0};    // time compute spent blocked on reads
    std::atomic<uint64_t> planned{0};    // groups served from the read-ahead plan
    std::atomic<uint64_t> unplanned{0};  // streamed groups read on demand (plan miss)
    std::atomic<uint64_t> hinted{0}, hint_hits{0};  // speculative (hinted) reads, and those used
    // Read-ahead that was never used: bytes of planned groups dropped after being
    // issued, and the part of those whose reads had not started yet (skipped, not read).
    std::atomic<uint64_t> dropped_bytes{0}, skipped_bytes{0};
};

class BufferPool;

class ModelFile {
   public:
    explicit ModelFile(const std::string& path, int io_threads = 4, bool no_cache = false);
    ~ModelFile();

    const Json& config() const { return config_; }
    const GroupInfo& group(const std::string& name) const;
    bool has_group(const std::string& name) const { return groups_.count(name) != 0; }

    // Synchronous read of a whole group.
    LoadedPtr load(const std::string& name);
    // Asynchronous read; the future resolves when the bytes are in RAM. Served from
    // pins, hints and the read-ahead plan first; anything else jumps the I/O queue.
    std::shared_future<LoadedPtr> prefetch(const std::string& name);
    // Waits for a prefetched group, counting the time spent blocked in stats.wait_ns.
    LoadedPtr wait(const std::shared_future<LoadedPtr>& f);
    // Read an arbitrary byte range (used for embedding rows and lm_head chunks).
    void read_at(uint64_t off, void* dst, size_t n);

    // ---- read-ahead plan ---------------------------------------------------
    // The engine announces the groups a pass will read, in order. They are read up to
    // `readahead` bytes ahead of the consumer, across layer and pass boundaries, so
    // flash never idles while the CPU computes. Each entry carries a pass number;
    // drop_plan(p) forgets entries of passes before p that were never asked for.
    void set_readahead(size_t bytes);
    size_t readahead() const { return readahead_; }
    size_t readahead_pending() const;  // bytes read ahead and not yet asked for
    void plan(const std::vector<std::string>& names, int pass);
    bool plan_has_pass(int pass) const;
    void drop_plan(int before_pass);  // INT_MAX: drop everything
    // Speculative read of a group that will probably be asked for soon (e.g. the
    // experts the next layer's router is predicted to pick); unhint() drops unused ones.
    void hint(const std::string& name);
    void unhint(const std::vector<std::string>& names);

    // Keep a group resident: later loads/prefetches return it without I/O.
    // Groups already handed out stay alive (shared pointers) after unpin.
    void pin(const std::string& name);
    // Pin bytes that were already read (no second read), e.g. an expert just used.
    void pin_loaded(const std::string& name, const LoadedPtr& p);
    void unpin(const std::string& name);
    bool pinned(const std::string& name) const;
    LoadedPtr pinned_ptr(const std::string& name) const;  // null if not pinned
    size_t pinned_bytes() const { return pinned_bytes_; }
    // Of those, pinned as file mappings (pin_mmap). Clean file pages are not part of an
    // iOS app's memory footprint, so they don't count against its memory limit.
    size_t mapped_bytes() const { return mapped_bytes_; }
    // Of the mapped groups, the bytes iOS / the OS still holds in memory (mincore). Pages it
    // dropped under memory pressure are read from flash again on next use.
    size_t mapped_resident_bytes() const;
    bool mapped(const std::string& name) const;
    // Pins are read-only file mappings instead of heap copies. Clean file pages do
    // not count toward iOS's per-app memory limit, but the OS may drop them under
    // pressure (they are then faulted back in from flash).
    void set_pin_mmap(bool on) { pin_mmap_ = on; }
    bool pin_mmap() const { return pin_mmap_; }
    // I/O threads at utility QoS (efficiency cores on Apple chips) with their disk
    // reads still marked important so they are not throttled. They only issue reads.
    void set_low_qos_io(bool on) { low_qos_io_ = on; }
    // Flash queue limits (book 17.15). max_reads: reads in flight at once, over all I/O
    // threads (0 = one per thread). max_guesses: of those, reads of guessed experts
    // (hints) that nobody has asked for yet (0 = no limit). A guess that gets asked for
    // is served before other guesses. The phone's flash is full at 2 reads in flight;
    // more only lengthen the line a needed read waits in.
    void set_io_limits(int max_reads, int max_guesses);
    // Frees pooled buffers that are not in use (e.g. when the app goes idle).
    void trim();
    const std::unordered_map<std::string, GroupInfo>& groups() const { return groups_; }

    IOStats stats;

   private:
    void worker();
    void pread_all(uint64_t off, void* dst, size_t n);
    // kind: 0 needed now, 1 guess (hint), 2 read-ahead plan. Served in that order.
    std::shared_future<LoadedPtr> issue(const GroupInfo* gi, int kind,
                                        std::shared_ptr<std::atomic<bool>> cancel = nullptr,
                                        std::shared_ptr<std::atomic<bool>> asked = nullptr);
    struct IOJob {
        std::function<void()> fn;
        std::shared_ptr<std::atomic<bool>> asked;  // guesses: set once someone asks for it
        bool guess = false;                        // counted against max_guesses_
    };
    bool pick_locked(IOJob& j);
    void refill_locked();
    LoadedPtr map_group(const GroupInfo& gi);

    int fd_ = -1, map_fd_ = -1;
    bool pin_mmap_ = false;
    Json config_;
    std::unordered_map<std::string, GroupInfo> groups_;
    std::unordered_map<std::string, LoadedPtr> pinned_;
    std::atomic<size_t> pinned_bytes_{0};  // read from the UI thread
    std::atomic<size_t> mapped_bytes_{0};
    std::unordered_set<std::string> mapped_;  // under pin_mu_
    mutable std::mutex pin_mu_;
    std::shared_ptr<BufferPool> pool_;

    struct PlanItem {
        std::string name;
        int pass;
        size_t bytes;
        bool issued = false;
        std::shared_future<LoadedPtr> fut;
        std::shared_ptr<std::atomic<bool>> cancel;  // set when dropped: unstarted pieces are skipped
    };
    mutable std::mutex plan_mu_;
    std::deque<PlanItem> plan_;
    size_t ahead_bytes_ = 0;  // issued from the plan but not yet asked for
    size_t readahead_ = 0;
    struct Hint {
        std::shared_future<LoadedPtr> fut;
        std::shared_ptr<std::atomic<bool>> cancel, asked;
    };
    std::unordered_map<std::string, Hint> hints_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<IOJob> q_, gq_, uq_;  // read-ahead plan, guesses, needed now
    int max_reads_ = 0, max_guesses_ = 0, inflight_ = 0, guess_inflight_ = 0;
    std::vector<std::thread> threads_;
    bool stop_ = false;
    std::atomic<bool> low_qos_io_{false};
};

// Keeps up to `depth` groups of an ordered list in flight while the caller
// consumes them in order — this is what overlaps flash reads with compute.
class Stream {
   public:
    Stream(ModelFile& f, std::vector<std::string> names, int depth);
    LoadedPtr next();
    // The next group's read without waiting for it (the caller waits on the future).
    std::shared_future<LoadedPtr> next_future();
    bool done() const { return pos_ >= names_.size(); }

   private:
    void fill();
    ModelFile& f_;
    std::vector<std::string> names_;
    size_t pos_ = 0, issued_ = 0;
    int depth_;
    std::deque<std::shared_future<LoadedPtr>> inflight_;
};

// Flash speed test: random reads of `bytes` past the page cache, 1..16 in flight.
std::string flash_bench(const std::string& path, size_t bytes);

}  // namespace glm
