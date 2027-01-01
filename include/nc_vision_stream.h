#pragma once
// Opt-in streaming of the Pixtral encoder layers (NC_VISION_STREAM=1), host-side core.
//
// With streaming on, the 30 BF16 encoder layers are not kept on the GPU. A reader thread reads each
// layer from the already-open checkpoint into one of two device slots, through four pinned 8 MiB
// staging buffers and a copy stream of its own, while the encoder runs the previous layer.
// Layer i always uses slot i % 2. The bytes in a slot are the checkpoint bytes, stacked exactly
// as the resident loader stacks them (wq|wk|wv -> wqkv, w1|w3 -> w13), so the encoder runs the
// same kernels on the same BF16 values.
//
// Ordering. All device work is asynchronous; the host only decides who records what, and when:
//   copy stream : [wait free(s)] [H2D chunks of layer i] [record ready(s)]
//   compute     : [wait ready(s)] [kernels of layer i]   [record free(s)]
// The job that loads layer i + 2 into slot s is queued only after release(i) has recorded free(s),
// and acquire(i) waits on ready(s) only after the reader has recorded it, so each event wait sees
// the intended record. A slot is never written before the kernels of its previous layer are done.
// A pinned stage is refilled only after the copy out of it has completed.
//
// Failures. A layout that is not complete plain BF16, or any setup failure, leaves the resident
// loader in charge (nothing of the streamer stays). After setup, a failed read or copy makes the
// acquire of that layer fail; the caller ends the image with an error. A layer is used only after
// all of its bytes were read and its copies were queued.
//
// This header has no CUDA dependency: device work goes through a Backend (the CUDA one is in
// src/vision_stream.cpp) so the state machine can be tested on the CPU (tests/test_vision_stream.cpp).
// The design follows the vision streamer of ArcFlash (Apache-2.0,
// https://github.com/wojo/ArcFlash-Mistral5-4M-2x-Spark, include/af_vision_stream.h and
// src/af/vision_stream.cu); this is a separate, reduced implementation for this engine.

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace nc {
namespace vstream {

constexpr int      kSlots      = 2;            // device layer slots
constexpr int      kStages     = 4;            // pinned host staging buffers
constexpr uint64_t kStageBytes = 8ULL << 20;   // bytes per staging buffer
constexpr uint64_t kAlign      = 4096;         // alignment of each tensor inside a slot

constexpr uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// Byte offsets of one encoder layer inside a slot.
struct LayerLayout {
    uint64_t wqkv = 0, wo = 0, w13 = 0, w2 = 0, attn_norm = 0, ffn_norm = 0;
    uint64_t slot_bytes = 0;

    static LayerLayout of(uint64_t D, uint64_t F) {
        LayerLayout l;
        uint64_t top = 0;
        const auto put = [&top](uint64_t& off, uint64_t elems) {
            off = top;
            top = align_up(top + elems * 2, kAlign);
        };
        put(l.wqkv, 3 * D * D);
        put(l.wo, D * D);
        put(l.w13, 2 * F * D);
        put(l.w2, D * F);
        put(l.attn_norm, D);
        put(l.ffn_norm, D);
        l.slot_bytes = top;
        return l;
    }
};

// One checkpoint tensor of a layer and where it goes in the slot. cols == 0: a 1-D tensor of `rows`.
struct TensorSpec {
    const char* suffix;
    uint64_t rows, cols, dst;
};

inline std::vector<TensorSpec> layer_tensors(uint64_t D, uint64_t F) {
    const LayerLayout l = LayerLayout::of(D, F);
    return {
        {".attention.wq.weight",    D, D, l.wqkv},
        {".attention.wk.weight",    D, D, l.wqkv + D * D * 2},
        {".attention.wv.weight",    D, D, l.wqkv + 2 * D * D * 2},
        {".attention.wo.weight",    D, D, l.wo},
        {".feed_forward.w1.weight", F, D, l.w13},
        {".feed_forward.w3.weight", F, D, l.w13 + F * D * 2},
        {".feed_forward.w2.weight", D, F, l.w2},
        {".attention_norm.weight",  D, 0, l.attn_norm},
        {".ffn_norm.weight",        D, 0, l.ffn_norm},
    };
}

inline std::string layer_prefix(int li) { return "vision_encoder.transformer.layers." + std::to_string(li); }

// What the checkpoint says about one tensor.
struct TensorMeta {
    bool found = false;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_size   = 0;
    int      file        = -1; // file index in the archive
    uint64_t file_offset = 0;  // absolute offset of the first byte in that file
    uint64_t file_size   = 0;  // length of that file
};

// A contiguous byte range of a file and its destination offset in the slot.
struct Piece {
    int      file        = -1;
    uint64_t file_offset = 0;
    uint64_t bytes       = 0;
    uint64_t dst         = 0;
};

struct Plan {
    int hidden = 0, intermediate = 0;
    LayerLayout layout;
    std::vector<std::vector<Piece>> layers; // complete: nine pieces per layer
    std::vector<int> files;                 // distinct file indices that are read, ascending
    uint64_t total_bytes = 0;               // all layer bytes that are not kept resident
};

inline std::string shape_str(const std::vector<int64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
    return r + "]";
}

// Every layer needs all nine tensors as plain BF16 with exactly the shapes the resident loader
// uses. Returns "" when the plan is complete, otherwise why the resident loader has to be used.
template <class Lookup>
std::string build_plan(int num_layers, int hidden, int intermediate, Lookup&& lookup, Plan& out) {
    out = Plan{};
    if (num_layers <= 0 || hidden <= 0 || intermediate <= 0) return "invalid vision config";
    const uint64_t D = static_cast<uint64_t>(hidden), F = static_cast<uint64_t>(intermediate);
    const std::vector<TensorSpec> specs = layer_tensors(D, F);
    Plan p;
    p.hidden = hidden;
    p.intermediate = intermediate;
    p.layout = LayerLayout::of(D, F);
    p.layers.resize(static_cast<size_t>(num_layers));
    for (int li = 0; li < num_layers; ++li) {
        const std::string lp = layer_prefix(li);
        for (const TensorSpec& sp : specs) {
            const std::string name = lp + sp.suffix;
            const std::string stem = name.substr(0, name.size() - 7); // without ".weight"
            if (lookup(name + ".streams").found || lookup(name + ".q").found || lookup(stem + ".qscale_weight").found) {
                return name + " is stored quantized (FITQ2/MX), streaming needs plain BF16";
            }
            const TensorMeta m = lookup(name);
            if (!m.found) return name + " is missing";
            if (m.dtype != "BF16") return name + " has dtype " + m.dtype + ", streaming needs BF16";
            const std::vector<int64_t> want = sp.cols
                ? std::vector<int64_t>{static_cast<int64_t>(sp.rows), static_cast<int64_t>(sp.cols)}
                : std::vector<int64_t>{static_cast<int64_t>(sp.rows)};
            if (m.shape != want) return name + " has shape " + shape_str(m.shape) + ", expected " + shape_str(want);
            const uint64_t bytes = sp.rows * (sp.cols ? sp.cols : 1) * 2;
            if (m.data_size != bytes) {
                return name + " has " + std::to_string(m.data_size) + " bytes, expected " + std::to_string(bytes);
            }
            if (m.file < 0 || m.file_offset > m.file_size || m.file_size - m.file_offset < bytes) {
                return name + " lies outside its file";
            }
            p.layers[static_cast<size_t>(li)].push_back({m.file, m.file_offset, bytes, sp.dst});
            p.total_bytes += bytes;
            p.files.push_back(m.file);
        }
    }
    std::sort(p.files.begin(), p.files.end());
    p.files.erase(std::unique(p.files.begin(), p.files.end()), p.files.end());
    out = std::move(p);
    return {};
}

inline void close_files(std::vector<int>& fds) {
    for (int& fd : fds) {
        if (fd >= 0) ::close(fd);
        fd = -1;
    }
}

// Duplicates the descriptors the plan reads from, so they stay open after the archive closes its
// own. out[i] is the duplicate of src[i] for every used index i, -1 otherwise. On failure every
// duplicate made so far is closed again.
inline std::string dup_files(const std::vector<int>& src, const std::vector<int>& used, std::vector<int>& out) {
    out.assign(src.size(), -1);
    for (int idx : used) {
        int d = -1;
        int e = EBADF;
        if (idx >= 0 && static_cast<size_t>(idx) < src.size() && src[static_cast<size_t>(idx)] >= 0) {
            d = ::fcntl(src[static_cast<size_t>(idx)], F_DUPFD_CLOEXEC, 0);
            e = errno;
        }
        if (d < 0) {
            close_files(out);
            return "cannot duplicate checkpoint file " + std::to_string(idx) + ": " + std::strerror(e);
        }
        out[static_cast<size_t>(idx)] = d;
    }
    return {};
}

enum class ReadResult { Ok, EndOfFile, Error };

// Reads exactly n bytes at off. Retries short reads and EINTR; a read of 0 bytes before n is the end of the file.
template <class Pread>
ReadResult read_full(Pread&& pread_fn, int fd, uint8_t* buf, uint64_t n, uint64_t off, int& err) {
    err = 0;
    uint64_t have = 0;
    while (have < n) {
        errno = 0;
        const int64_t r = static_cast<int64_t>(pread_fn(fd, buf + have, static_cast<size_t>(n - have), off + have));
        if (r < 0) {
            if (errno == EINTR) continue;
            err = errno != 0 ? errno : EIO;
            return ReadResult::Error;
        }
        if (r == 0) return ReadResult::EndOfFile;
        if (static_cast<uint64_t>(r) > n - have) {
            err = EIO;
            return ReadResult::Error;
        }
        have += static_cast<uint64_t>(r);
    }
    return ReadResult::Ok;
}

struct Stats {
    uint64_t device_bytes        = 0; // own layer slots
    uint64_t pinned_bytes        = 0; // pinned staging buffers (host)
    uint64_t passes              = 0; // images started
    uint64_t abandoned           = 0; // passes that ended with a layer still acquired
    uint64_t layers_loaded       = 0;
    uint64_t bytes_read          = 0;
    uint64_t read_failures       = 0;
    uint64_t acquire_wait_us     = 0; // host time acquire() waited for the reader, summed
    uint64_t max_acquire_wait_us = 0;
};

// Backend requirements (all calls return false on failure unless noted):
//   bool     init(uint64_t slot_bytes, uint64_t stage_bytes, std::string& err); // may leave a partial allocation
//   void     destroy();                                  // frees whatever init allocated; idempotent
//   bool     bind_thread();                              // on the reader thread: make the device current
//   uint8_t* slot(int s);                                // device address of slot s
//   uint8_t* stage(int k);                               // pinned staging buffer k
//   bool     copy_wait_free(int s);                      // copy stream waits for free(s)
//   bool     stage_wait(int k);                          // host waits until the copy out of stage k is done
//   bool     copy_h2d(int s, uint64_t dst, int k, uint64_t n); // async stage k -> slot s + dst, then record stage(k)
//   bool     record_ready(int s);                        // record ready(s) on the copy stream
//   bool     compute_wait_ready(int s, void* stream);    // stream waits for ready(s)
//   bool     record_free(int s, void* stream);           // record free(s) on stream
//   bool     sync_stream(void* stream), sync_copy(), sync_free(int s), sync_device();
//   bool     is_capturing(void* stream, bool& capturing);
//   int64_t  pread(int fd, void* buf, size_t n, uint64_t off); // like ::pread, sets errno
//   void     advise(int fd, uint64_t off, uint64_t n, bool done); // page cache hint, done = bytes were used
template <class Backend>
class LayerStream {
public:
    // stage_bytes: size of each pinned staging buffer (tests use small ones)
    LayerStream(Backend backend, Plan plan, std::vector<int> fds, uint64_t stage_bytes = kStageBytes)
        : be_(std::move(backend)), plan_(std::move(plan)), fds_(std::move(fds)),
          stage_bytes_(stage_bytes > 0 ? stage_bytes : kStageBytes) {}
    ~LayerStream() { shutdown(); }
    LayerStream(const LayerStream&) = delete;
    LayerStream& operator=(const LayerStream&) = delete;

    // Allocates the slots, staging buffers and events and starts the reader thread. On failure
    // everything allocated is freed again; the destructor closes the descriptors.
    bool start(std::string& err) {
        if (plan_.layers.empty()) {
            err = "empty plan";
            return false;
        }
        allocated_ = true;
        if (!be_.init(plan_.layout.slot_bytes, stage_bytes_, err)) {
            be_.destroy();
            allocated_ = false;
            return false;
        }
        try {
            reader_ = std::thread([this] { reader_main(); });
        } catch (const std::system_error& e) {
            be_.destroy();
            allocated_ = false;
            err = std::string("cannot start the reader thread: ") + e.what();
            return false;
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return bind_state_ != 0; });
        if (bind_state_ < 0) {
            lk.unlock();
            reader_.join();
            be_.destroy();
            allocated_ = false;
            err = "the reader thread cannot use the device";
            return false;
        }
        running_ = true;
        return true;
    }

    int num_layers() const { return static_cast<int>(plan_.layers.size()); }
    const Plan& plan() const { return plan_; }
    Backend& backend() { return be_; }

    // Starts one image. Ends an abandoned image first: queued loads are dropped, a running load is
    // stopped, and a slot whose last use was never released is reused only after its stream is synchronized.
    bool begin(void* stream, uint64_t& pass, std::string& err) {
        bool capturing = false;
        if (!be_.is_capturing(stream, capturing)) {
            err = "cannot query the stream capture state";
            return false;
        }
        if (capturing) {
            err = "streamed vision layers cannot be used during CUDA graph capture";
            return false;
        }
        std::unique_lock<std::mutex> lk(mu_);
        if (!running_) {
            err = "the layer stream is not running";
            return false;
        }
        ++pass_;
        for (int s : queue_) {
            slots_[s].state = State::Empty;
            slots_[s].layer = -1;
        }
        queue_.clear();
        cv_.notify_all();
        cv_.wait(lk, [&] { return !any_state(State::Loading); });
        if (any_state(State::Acquired)) {
            for (Slot& sl : slots_) {
                if (sl.state != State::Acquired) continue;
                void* st = sl.stream;
                lk.unlock();
                const bool ok = be_.sync_stream(st);
                lk.lock();
                if (!ok) {
                    err = "cannot synchronize the stream of an abandoned image";
                    return false;
                }
                sl.state = State::Empty;
                sl.layer = -1;
                sl.wait_free = false; // everything queued on the stream before is done
            }
            ++stats_.abandoned;
        }
        for (Slot& sl : slots_) {
            if (sl.state == State::Ready || sl.state == State::Failed) {
                sl.state = State::Empty;
                sl.layer = -1;
            }
            sl.error.clear();
        }
        for (int li = 0; li < kSlots && li < num_layers(); ++li) enqueue(li, pass_);
        ++stats_.passes;
        pass = pass_;
        cv_.notify_all();
        return true;
    }

    // Makes later work on `stream` wait for the copies of `layer` and returns the slot address.
    bool acquire(int layer, void* stream, uint64_t pass, uint8_t*& base, std::string& err) {
        base = nullptr;
        if (layer < 0 || layer >= num_layers()) {
            err = "layer " + std::to_string(layer) + " out of range";
            return false;
        }
        bool capturing = false;
        if (!be_.is_capturing(stream, capturing) || capturing) {
            err = "streamed vision layers cannot be used during CUDA graph capture";
            return false;
        }
        std::unique_lock<std::mutex> lk(mu_);
        Slot& sl = slots_[layer % kSlots];
        const auto mine = [&] { return sl.layer == layer && sl.pass == pass; };
        const auto t0 = std::chrono::steady_clock::now();
        cv_.wait(lk, [&] {
            return !running_ || pass_ != pass || !mine() || (sl.state != State::Queued && sl.state != State::Loading);
        });
        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
        stats_.acquire_wait_us += us;
        stats_.max_acquire_wait_us = std::max(stats_.max_acquire_wait_us, us);
        if (!running_) {
            err = "the layer stream is shutting down";
            return false;
        }
        if (pass_ != pass) {
            err = "another image started; this encode is stale";
            return false;
        }
        if (!mine()) {
            err = "layer " + std::to_string(layer) + " was not scheduled";
            return false;
        }
        if (sl.state == State::Failed) {
            err = sl.error;
            return false;
        }
        if (sl.state != State::Ready) {
            err = "layer " + std::to_string(layer) + " is not ready";
            return false;
        }
        if (!be_.compute_wait_ready(layer % kSlots, stream)) {
            err = "cannot order the encoder after the copies of layer " + std::to_string(layer);
            return false;
        }
        sl.state = State::Acquired;
        sl.stream = stream;
        base = be_.slot(layer % kSlots);
        return true;
    }

    // Slot address of a layer that is acquired by this pass (for the later stages of the same layer).
    bool view(int layer, uint64_t pass, uint8_t*& base, std::string& err) {
        base = nullptr;
        if (layer < 0 || layer >= num_layers()) {
            err = "layer " + std::to_string(layer) + " out of range";
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        const Slot& sl = slots_[layer % kSlots];
        if (pass_ != pass) {
            err = "another image started; this encode is stale";
            return false;
        }
        if (sl.state != State::Acquired || sl.layer != layer || sl.pass != pass) {
            err = "layer " + std::to_string(layer) + " is not acquired";
            return false;
        }
        base = be_.slot(layer % kSlots);
        return true;
    }

    // Work queued on `stream` so far is the last use of `layer`. Queues layer + 2 into the same slot.
    bool release(int layer, void* stream, uint64_t pass, std::string& err) {
        if (layer < 0 || layer >= num_layers()) {
            err = "layer " + std::to_string(layer) + " out of range";
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        const int s = layer % kSlots;
        Slot& sl = slots_[s];
        if (pass_ != pass) {
            err = "another image started; this encode is stale";
            return false;
        }
        if (sl.state != State::Acquired || sl.layer != layer || sl.pass != pass) {
            err = "layer " + std::to_string(layer) + " is not acquired";
            return false;
        }
        if (!be_.record_free(s, stream)) {
            err = "cannot record the end of layer " + std::to_string(layer);
            return false; // stays acquired: the next image synchronizes before reusing the slot
        }
        sl.state = State::Empty;
        sl.layer = -1;
        sl.wait_free = true;
        free_recorded_[s] = true;
        if (layer + kSlots < num_layers()) enqueue(layer + kSlots, pass);
        cv_.notify_all();
        return true;
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        Stats s = stats_;
        s.device_bytes = static_cast<uint64_t>(kSlots) * plan_.layout.slot_bytes;
        s.pinned_bytes = static_cast<uint64_t>(kStages) * stage_bytes_;
        return s;
    }

    // Stops the reader, waits for all device work that may touch the slots, frees everything and
    // closes the descriptors. Called by the destructor; safe to call more than once.
    void shutdown() {
        if (reader_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                running_ = false;
                cv_.notify_all();
            }
            reader_.join();
        }
        if (allocated_) {
            be_.sync_copy();
            if (any_state(State::Acquired)) {
                be_.sync_device();
            } else {
                for (int s = 0; s < kSlots; ++s) {
                    if (free_recorded_[s]) be_.sync_free(s);
                }
            }
            be_.destroy();
            allocated_ = false;
        }
        close_files(fds_);
    }

private:
    enum class State { Empty, Queued, Loading, Ready, Acquired, Failed };

    struct Slot {
        State       state = State::Empty;
        int         layer = -1;
        uint64_t    pass = 0;
        bool        wait_free = false; // free(s) was recorded and no copy has waited for it yet
        void*       stream = nullptr;  // compute stream of the acquire
        std::string error;
    };

    bool any_state(State st) const {
        for (const Slot& sl : slots_) {
            if (sl.state == st) return true;
        }
        return false;
    }

    void enqueue(int layer, uint64_t pass) {
        Slot& sl = slots_[layer % kSlots];
        sl.state = State::Queued;
        sl.layer = layer;
        sl.pass = pass;
        sl.error.clear();
        queue_.push_back(layer % kSlots);
    }

    void reader_main() {
        const bool bound = be_.bind_thread();
        {
            std::lock_guard<std::mutex> lk(mu_);
            bind_state_ = bound ? 1 : -1;
            cv_.notify_all();
        }
        if (!bound) return;
        bool stage_busy[kStages] = {};
        int stage = 0;
        for (;;) {
            int s = -1, layer = -1;
            uint64_t pass = 0;
            bool wait_free = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (stop_) return;
                s = queue_.front();
                queue_.pop_front();
                Slot& sl = slots_[s];
                sl.state = State::Loading;
                layer = sl.layer;
                pass = sl.pass;
                wait_free = sl.wait_free;
                sl.wait_free = false;
            }
            std::string err;
            bool cancelled = false;
            bool waited = !wait_free;
            if (wait_free) {
                waited = be_.copy_wait_free(s);
                if (!waited) err = "cannot order the copy of layer " + std::to_string(layer) + " after its slot's last use";
            }
            uint64_t read = 0;
            for (const Piece& p : plan_.layers[static_cast<size_t>(layer)]) {
                if (!err.empty() || cancelled) break;
                for (uint64_t at = 0; at < p.bytes; at += stage_bytes_) {
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        cancelled = stop_ || pass_ != pass;
                    }
                    if (cancelled) break;
                    const uint64_t n = std::min(stage_bytes_, p.bytes - at);
                    const int fd = fds_[static_cast<size_t>(p.file)];
                    if (stage_busy[stage]) {
                        if (!be_.stage_wait(stage)) {
                            err = "cannot wait for a staging copy";
                            break;
                        }
                        stage_busy[stage] = false;
                    }
                    if (at + n < p.bytes) be_.advise(fd, p.file_offset + at + n, std::min(stage_bytes_, p.bytes - at - n), false);
                    int e = 0;
                    const ReadResult rr = read_full(
                        [this](int f, void* b, size_t c, uint64_t o) { return be_.pread(f, b, c, o); },
                        fd, be_.stage(stage), n, p.file_offset + at, e);
                    be_.advise(fd, p.file_offset + at, n, true);
                    if (rr != ReadResult::Ok) {
                        err = "cannot read encoder layer " + std::to_string(layer) + " at offset " +
                              std::to_string(p.file_offset + at) + ": " +
                              (rr == ReadResult::EndOfFile ? std::string("the file is too short") : std::string(std::strerror(e)));
                        break;
                    }
                    if (!be_.copy_h2d(s, p.dst + at, stage, n)) {
                        err = "cannot queue the copy of encoder layer " + std::to_string(layer);
                        break;
                    }
                    stage_busy[stage] = true;
                    stage = (stage + 1) % kStages;
                    read += n;
                }
            }
            if (err.empty() && !cancelled && !be_.record_ready(s)) {
                err = "cannot record the end of the copy of layer " + std::to_string(layer);
            }
            std::lock_guard<std::mutex> lk(mu_);
            Slot& sl = slots_[s];
            stats_.bytes_read += read;
            if (!waited) sl.wait_free = true; // the free(s) dependency is still owed
            if (cancelled || stop_ || pass_ != pass) {
                sl.state = State::Empty;
                sl.layer = -1;
            } else if (!err.empty()) {
                sl.state = State::Failed;
                sl.error = err;
                ++stats_.read_failures;
            } else {
                sl.state = State::Ready;
                ++stats_.layers_loaded;
            }
            cv_.notify_all();
        }
    }

    Backend          be_;
    Plan             plan_;
    std::vector<int> fds_;
    const uint64_t   stage_bytes_;

    mutable std::mutex      mu_;
    std::condition_variable cv_;
    std::thread             reader_;
    std::deque<int>         queue_;
    Slot                    slots_[kSlots];
    bool                    free_recorded_[kSlots] = {};
    uint64_t                pass_       = 0;
    int                     bind_state_ = 0; // 0 = reader starting, 1 = ready, -1 = cannot use the device
    bool                    running_    = false;
    bool                    stop_       = false;
    bool                    allocated_  = false;
    Stats                   stats_;
};

// Plans, duplicates the descriptors and starts the stream. Returns nullptr and why on any failure;
// in that case nothing is left allocated and every duplicated descriptor is closed.
template <class Backend, class Lookup>
std::unique_ptr<LayerStream<Backend>> create(int num_layers, int hidden, int intermediate, Lookup&& lookup,
                                             const std::vector<int>& archive_fds, Backend backend, std::string& why,
                                             uint64_t stage_bytes = kStageBytes) {
    Plan plan;
    why = build_plan(num_layers, hidden, intermediate, lookup, plan);
    if (!why.empty()) return nullptr;
    std::vector<int> fds;
    why = dup_files(archive_fds, plan.files, fds);
    if (!why.empty()) return nullptr;
    auto ls = std::make_unique<LayerStream<Backend>>(std::move(backend), std::move(plan), std::move(fds), stage_bytes);
    if (!ls->start(why)) return nullptr; // the destructor closes the duplicates
    return ls;
}

} // namespace vstream

class VisionLayerStream;

// The CUDA layer stream (src/vision_stream.cpp). `lookup` describes checkpoint tensors by name and
// archive_fds[i] is the open descriptor of archive file i (duplicated here, so the archive may close
// its own). drop_page_cache: drop the page cache of each chunk after it was copied.
// Returns nullptr and why when the layout or the setup is not usable; nothing is left allocated then.
std::shared_ptr<VisionLayerStream> create_vision_layer_stream(
    int num_layers, int hidden, int intermediate,
    const std::function<vstream::TensorMeta(const std::string&)>& lookup,
    const std::vector<int>& archive_fds, bool drop_page_cache, std::string& why);

} // namespace nc
