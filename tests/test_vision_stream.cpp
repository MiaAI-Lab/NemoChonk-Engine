// CPU tests for the streamed vision encoder layers (include/nc_vision_stream.h).
// A fake backend stands in for CUDA: slots and staging buffers are host memory, copies run at once,
// and every call checks the ordering rules the real device relies on (no copy into a slot in use,
// a copy into a released slot waits for its free event, the encoder waits for a recorded ready event,
// a staging buffer is refilled only after its copy completed). Reads go to real temporary files
// through ::pread with injectable short reads, EINTR, errors and early end of file.
#include "nc_vision_stream.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace nc;
using namespace nc::vstream;

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_failures;                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
        }                                                                             \
    } while (0)

int open_fd_count() {
    int n = 0;
    DIR* d = opendir("/proc/self/fd");
    if (!d) return -1;
    while (struct dirent* e = readdir(d)) {
        if (e->d_name[0] != '.') ++n;
    }
    closedir(d);
    return n - 1; // the directory stream itself
}

// ---------------------------------------------------------------------------------------------
// Fake device
// ---------------------------------------------------------------------------------------------
struct FakeGpu {
    std::mutex mu;
    uint64_t slot_bytes = 0, stage_bytes = 0;
    std::vector<std::vector<uint8_t>> slots, stages;
    int  live_allocs = 0;
    int  init_calls = 0, destroy_calls = 0;
    int  fail_init_at = -1; // 0 = slots, 1..kStages = staging buffer, kStages+1 = copy stream, kStages+2 = events
    bool bind_ok = true;
    bool capturing = false;

    // ordering state
    bool free_pending[kSlots] = {};
    bool in_use[kSlots] = {};
    bool ready_valid[kSlots] = {};
    bool stage_busy[kStages] = {};
    int  violations = 0;
    std::vector<std::string> violation_log;

    // injected failures
    bool fail_copy = false, fail_record_ready = false, fail_wait_ready = false, fail_record_free = false;
    bool fail_sync_stream = false;
    // injected IO behaviour
    size_t   short_cap = 0;      // > 0: each pread returns at most this many bytes
    int      eintr_every = 0;    // > 0: every n-th pread fails with EINTR
    long     eio_at_call = -1;   // that pread call fails with EIO
    uint64_t eof_from = UINT64_MAX; // reads at or past this offset return 0
    int      read_delay_us = 0;
    long     pread_calls = 0;

    int syncs_stream = 0, syncs_device = 0, syncs_free = 0, syncs_copy = 0;
    int copies = 0, free_waits = 0;

    void violate(const std::string& why) {
        ++violations;
        violation_log.push_back(why);
    }
};

struct FakeBackend {
    FakeGpu* g = nullptr;

    bool init(uint64_t slot_b, uint64_t stage_b, std::string& err) {
        std::lock_guard<std::mutex> lk(g->mu);
        ++g->init_calls;
        g->slot_bytes = slot_b;
        g->stage_bytes = stage_b;
        if (g->fail_init_at == 0) { err = "injected slot allocation failure"; return false; }
        g->slots.assign(kSlots, std::vector<uint8_t>(slot_b, 0xEE));
        ++g->live_allocs;
        for (int k = 0; k < kStages; ++k) {
            if (g->fail_init_at == 1 + k) { err = "injected pinned allocation failure"; return false; }
            g->stages.emplace_back(stage_b, 0);
            ++g->live_allocs;
        }
        if (g->fail_init_at == kStages + 1) { err = "injected stream failure"; return false; }
        ++g->live_allocs;
        if (g->fail_init_at == kStages + 2) { err = "injected event failure"; return false; }
        ++g->live_allocs;
        return true;
    }
    void destroy() {
        std::lock_guard<std::mutex> lk(g->mu);
        ++g->destroy_calls;
        g->slots.clear();
        g->stages.clear();
        g->live_allocs = 0;
    }
    bool bind_thread() { return g->bind_ok; }
    uint8_t* slot(int s) {
        std::lock_guard<std::mutex> lk(g->mu);
        return g->slots[static_cast<size_t>(s)].data();
    }
    uint8_t* stage(int k) {
        std::lock_guard<std::mutex> lk(g->mu);
        return g->stages[static_cast<size_t>(k)].data();
    }
    bool copy_wait_free(int s) {
        std::lock_guard<std::mutex> lk(g->mu);
        g->free_pending[s] = false;
        ++g->free_waits;
        return true;
    }
    bool stage_wait(int k) {
        std::lock_guard<std::mutex> lk(g->mu);
        g->stage_busy[k] = false;
        return true;
    }
    bool copy_h2d(int s, uint64_t dst, int k, uint64_t n) {
        std::lock_guard<std::mutex> lk(g->mu);
        if (g->fail_copy) return false;
        if (g->in_use[s]) g->violate("copy into a slot the encoder still uses");
        if (g->free_pending[s]) g->violate("copy into a released slot without waiting for its free event");
        if (dst + n > g->slot_bytes || n > g->stage_bytes) g->violate("copy out of bounds");
        else std::memcpy(g->slots[static_cast<size_t>(s)].data() + dst, g->stages[static_cast<size_t>(k)].data(), n);
        g->ready_valid[s] = false;
        g->stage_busy[k] = true;
        ++g->copies;
        return true;
    }
    bool record_ready(int s) {
        std::lock_guard<std::mutex> lk(g->mu);
        if (g->fail_record_ready) return false;
        g->ready_valid[s] = true;
        return true;
    }
    bool compute_wait_ready(int s, void*) {
        std::lock_guard<std::mutex> lk(g->mu);
        if (g->fail_wait_ready) return false;
        if (!g->ready_valid[s]) g->violate("encoder waits on a ready event that was not recorded after the copies");
        g->in_use[s] = true;
        return true;
    }
    bool record_free(int s, void*) {
        std::lock_guard<std::mutex> lk(g->mu);
        if (g->fail_record_free) return false;
        g->in_use[s] = false;
        g->free_pending[s] = true;
        return true;
    }
    void drain_locked() {
        for (int s = 0; s < kSlots; ++s) {
            g->in_use[s] = false;
            g->free_pending[s] = false;
        }
    }
    bool sync_stream(void*) {
        std::lock_guard<std::mutex> lk(g->mu);
        ++g->syncs_stream;
        if (g->fail_sync_stream) return false;
        drain_locked();
        return true;
    }
    bool sync_copy() {
        std::lock_guard<std::mutex> lk(g->mu);
        ++g->syncs_copy;
        for (bool& b : g->stage_busy) b = false;
        return true;
    }
    bool sync_free(int s) {
        std::lock_guard<std::mutex> lk(g->mu);
        ++g->syncs_free;
        g->free_pending[s] = false;
        return true;
    }
    bool sync_device() {
        std::lock_guard<std::mutex> lk(g->mu);
        ++g->syncs_device;
        drain_locked();
        return true;
    }
    bool is_capturing(void*, bool& capturing) {
        std::lock_guard<std::mutex> lk(g->mu);
        capturing = g->capturing;
        return true;
    }
    int64_t pread(int fd, void* buf, size_t n, uint64_t off) {
        int delay = 0;
        {
            std::lock_guard<std::mutex> lk(g->mu);
            ++g->pread_calls;
            for (int k = 0; k < static_cast<int>(g->stages.size()); ++k) {
                const uint8_t* b = g->stages[static_cast<size_t>(k)].data();
                const uint8_t* p = static_cast<const uint8_t*>(buf);
                if (p >= b && p < b + g->stage_bytes && g->stage_busy[k]) g->violate("staging buffer refilled before its copy completed");
            }
            if (g->eintr_every > 0 && g->pread_calls % g->eintr_every == 0) {
                errno = EINTR;
                return -1;
            }
            if (g->eio_at_call == g->pread_calls) {
                errno = EIO;
                return -1;
            }
            if (off >= g->eof_from) return 0;
            if (g->eof_from != UINT64_MAX && off + n > g->eof_from) n = static_cast<size_t>(g->eof_from - off);
            if (g->short_cap > 0 && n > g->short_cap) n = g->short_cap;
            delay = g->read_delay_us;
        }
        if (delay > 0) std::this_thread::sleep_for(std::chrono::microseconds(delay));
        return static_cast<int64_t>(::pread(fd, buf, n, static_cast<off_t>(off)));
    }
    void advise(int, uint64_t, uint64_t, bool) {}
};

using Stream = LayerStream<FakeBackend>;
void* const kStream = reinterpret_cast<void*>(0x1234);

// ---------------------------------------------------------------------------------------------
// Synthetic checkpoint on disk
// ---------------------------------------------------------------------------------------------
struct TestCkpt {
    std::string dir;
    std::vector<std::string> paths;
    std::vector<int> fds;
    std::vector<std::vector<uint8_t>> data;
    std::map<std::string, TensorMeta> meta;
    int layers = 0, D = 0, F = 0;

    TestCkpt(int L, int d, int f, int nfiles) : layers(L), D(d), F(f) {
        char tmpl[] = "/tmp/nc_vstream_test_XXXXXX";
        const char* p = mkdtemp(tmpl);
        dir = p ? p : "";
        data.resize(static_cast<size_t>(nfiles));
        for (int i = 0; i < nfiles; ++i) {
            // an odd header so tensor offsets are not aligned
            data[static_cast<size_t>(i)].assign(37 + static_cast<size_t>(i) * 11, static_cast<uint8_t>(0xA0 + i));
        }
        const auto specs = layer_tensors(static_cast<uint64_t>(D), static_cast<uint64_t>(F));
        for (int li = 0; li < L; ++li) {
            for (size_t t = 0; t < specs.size(); ++t) {
                const int file = static_cast<int>((static_cast<size_t>(li) * specs.size() + t) % static_cast<size_t>(nfiles));
                auto& buf = data[static_cast<size_t>(file)];
                buf.resize(buf.size() + 5, 0x55); // padding between tensors
                const uint64_t bytes = specs[t].rows * (specs[t].cols ? specs[t].cols : 1) * 2;
                TensorMeta m;
                m.found = true;
                m.dtype = "BF16";
                m.shape = specs[t].cols ? std::vector<int64_t>{static_cast<int64_t>(specs[t].rows), static_cast<int64_t>(specs[t].cols)}
                                        : std::vector<int64_t>{static_cast<int64_t>(specs[t].rows)};
                m.data_size = bytes;
                m.file = file;
                m.file_offset = buf.size();
                for (uint64_t b = 0; b < bytes; ++b) {
                    const uint64_t x = (static_cast<uint64_t>(li) * 1000003ULL + t * 7919ULL + b) * 2654435761ULL;
                    buf.push_back(static_cast<uint8_t>(x >> 13));
                }
                meta[layer_prefix(li) + specs[t].suffix] = m;
            }
        }
        for (int i = 0; i < nfiles; ++i) {
            const std::string path = dir + "/part" + std::to_string(i) + ".safetensors";
            FILE* fp = std::fopen(path.c_str(), "wb");
            if (fp) {
                std::fwrite(data[static_cast<size_t>(i)].data(), 1, data[static_cast<size_t>(i)].size(), fp);
                std::fclose(fp);
            }
            paths.push_back(path);
            fds.push_back(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
        }
        for (auto& kv : meta) kv.second.file_size = data[static_cast<size_t>(kv.second.file)].size();
    }
    ~TestCkpt() {
        close_originals();
        for (const auto& p : paths) ::unlink(p.c_str());
        if (!dir.empty()) ::rmdir(dir.c_str());
    }
    void close_originals() {
        for (int& fd : fds) {
            if (fd >= 0) ::close(fd);
            fd = -1;
        }
    }
    auto lookup() const {
        return [this](const std::string& name) {
            auto it = meta.find(name);
            return it == meta.end() ? TensorMeta{} : it->second;
        };
    }
};

constexpr int kD = 64, kF = 96;
constexpr uint64_t kSmallStage = 4096; // wq = 8 KiB -> 2 chunks, w1 = 12 KiB -> 3 chunks

std::unique_ptr<Stream> make_stream(const TestCkpt& ck, FakeGpu& g, std::string& why, uint64_t stage = kSmallStage) {
    FakeBackend be;
    be.g = &g;
    return create(ck.layers, ck.D, ck.F, ck.lookup(), ck.fds, be, why, stage);
}

bool slot_matches(const TestCkpt& ck, const Plan& plan, int layer, const uint8_t* base) {
    if (base == nullptr) return false;
    for (const Piece& p : plan.layers[static_cast<size_t>(layer)]) {
        if (std::memcmp(base + p.dst, ck.data[static_cast<size_t>(p.file)].data() + p.file_offset, p.bytes) != 0) return false;
    }
    return true;
}

// One full image the way step_pixtral_vision_encode drives it. split: stage 3 views the layer again.
bool run_pass(Stream& ls, const TestCkpt& ck, bool split, std::string& err) {
    uint64_t pass = 0;
    if (!ls.begin(kStream, pass, err)) return false;
    for (int li = 0; li < ls.num_layers(); ++li) {
        uint8_t* base = nullptr;
        if (!ls.acquire(li, kStream, pass, base, err)) return false;
        if (base != ls.backend().slot(li % kSlots)) { err = "layer in the wrong slot"; return false; }
        if (!slot_matches(ck, ls.plan(), li, base)) { err = "slot bytes differ from the checkpoint"; return false; }
        uint8_t* again = nullptr;
        if (!ls.view(li, pass, again, err) || again != base) return false;
        if (split && (!ls.view(li, pass, again, err) || again != base)) return false;
        if (!ls.release(li, kStream, pass, err)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------
void test_layout_and_accounting() {
    const LayerLayout l = LayerLayout::of(2048, 6144);
    CHECK(l.wqkv == 0);
    CHECK(l.wo == 25165824ULL);
    CHECK(l.w13 == 33554432ULL);
    CHECK(l.w2 == 83886080ULL);
    CHECK(l.attn_norm == 109051904ULL);
    CHECK(l.ffn_norm == 109056000ULL);
    CHECK(l.slot_bytes == 109060096ULL);
    for (uint64_t off : {l.wqkv, l.wo, l.w13, l.w2, l.attn_norm, l.ffn_norm}) CHECK(off % kAlign == 0);

    // resident bytes of 30 layers = payload (no padding needed at production sizes)
    const auto specs = layer_tensors(2048, 6144);
    CHECK(specs.size() == 9);
    uint64_t payload = 0;
    for (const auto& s : specs) payload += s.rows * (s.cols ? s.cols : 1) * 2;
    CHECK(payload == 109060096ULL);
    const double gib = 1024.0 * 1024.0 * 1024.0, mib = 1024.0 * 1024.0;
    const double resident = 30.0 * static_cast<double>(payload);
    const double device = 2.0 * static_cast<double>(l.slot_bytes);
    const double pinned = static_cast<double>(kStages) * static_cast<double>(kStageBytes);
    CHECK(std::abs(resident / gib - 3.047104) < 5e-7);
    CHECK(device / mib == 208.015625);
    CHECK(pinned / mib == 32.0);
    CHECK(std::abs((resident - device) / gib - 2.843964) < 5e-7);
    CHECK(std::abs((resident - device - pinned) / gib - 2.812714) < 5e-7);
    std::printf("  estimate: resident layers %.6f GiB, slots %.6f MiB, pinned %.0f MiB, net device %.6f GiB, net device+host %.6f GiB\n",
                resident / gib, device / mib, pinned / mib, (resident - device) / gib, (resident - device - pinned) / gib);

    // stacking matches the resident loader: wq|wk|wv rows, then w1|w3 rows; nothing overlaps
    CHECK(specs[1].dst == specs[0].dst + 2048ULL * 2048 * 2);
    CHECK(specs[2].dst == specs[0].dst + 2ULL * 2048 * 2048 * 2);
    CHECK(specs[5].dst == specs[4].dst + 6144ULL * 2048 * 2);
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto& s : specs) ranges.push_back({s.dst, s.dst + s.rows * (s.cols ? s.cols : 1) * 2});
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) CHECK(ranges[i].first >= ranges[i - 1].second);
    CHECK(ranges.back().second <= l.slot_bytes);

    // small odd dims are padded to the alignment
    const LayerLayout s = LayerLayout::of(kD, kF);
    CHECK(s.slot_bytes % kAlign == 0);
    CHECK(s.ffn_norm + static_cast<uint64_t>(kD) * 2 <= s.slot_bytes);
}

void test_plan_complete() {
    // metadata only, production shapes, 30 layers over 3 files
    std::map<std::string, TensorMeta> meta;
    const auto specs = layer_tensors(2048, 6144);
    uint64_t off[3] = {100, 200, 300};
    for (int li = 0; li < 30; ++li) {
        for (const auto& s : specs) {
            TensorMeta m;
            m.found = true;
            m.dtype = "BF16";
            m.shape = s.cols ? std::vector<int64_t>{static_cast<int64_t>(s.rows), static_cast<int64_t>(s.cols)}
                             : std::vector<int64_t>{static_cast<int64_t>(s.rows)};
            m.data_size = s.rows * (s.cols ? s.cols : 1) * 2;
            m.file = (li % 3 == 0) ? 2 : (li % 3 == 1 ? 0 : 5);
            const int fi = m.file == 2 ? 0 : (m.file == 0 ? 1 : 2);
            m.file_offset = off[fi];
            off[fi] += m.data_size;
            meta[layer_prefix(li) + s.suffix] = m;
        }
    }
    for (auto& kv : meta) kv.second.file_size = 40ULL << 30;
    const auto lookup = [&](const std::string& n) {
        auto it = meta.find(n);
        return it == meta.end() ? TensorMeta{} : it->second;
    };
    Plan plan;
    const std::string why = build_plan(30, 2048, 6144, lookup, plan);
    CHECK(why.empty());
    CHECK(plan.layers.size() == 30);
    CHECK(plan.total_bytes == 30ULL * 109060096ULL);
    CHECK((plan.files == std::vector<int>{0, 2, 5}));
    for (int li = 0; li < 30; ++li) {
        const auto& ps = plan.layers[static_cast<size_t>(li)];
        CHECK(ps.size() == 9);
        uint64_t sum = 0;
        for (size_t t = 0; t < ps.size(); ++t) {
            const TensorMeta& m = meta[layer_prefix(li) + specs[t].suffix];
            CHECK(ps[t].file == m.file);
            CHECK(ps[t].file_offset == m.file_offset);
            CHECK(ps[t].bytes == m.data_size);
            CHECK(ps[t].dst == specs[t].dst);
            sum += ps[t].bytes;
        }
        CHECK(sum == 109060096ULL);
    }
}

void test_unsupported_layouts_fall_back() {
    struct Case {
        const char* what;
        void (*edit)(std::map<std::string, TensorMeta>&);
    };
    const Case cases[] = {
        {"missing tensor", [](std::map<std::string, TensorMeta>& m) { m.erase(layer_prefix(2) + ".feed_forward.w3.weight"); }},
        {"missing norm", [](std::map<std::string, TensorMeta>& m) { m.erase(layer_prefix(0) + ".ffn_norm.weight"); }},
        {"F16 dtype", [](std::map<std::string, TensorMeta>& m) { m[layer_prefix(1) + ".attention.wo.weight"].dtype = "F16"; }},
        {"FP8 dtype", [](std::map<std::string, TensorMeta>& m) { m[layer_prefix(3) + ".attention.wq.weight"].dtype = "F8_E4M3"; }},
        {"MXFP4 packed", [](std::map<std::string, TensorMeta>& m) {
             auto& t = m[layer_prefix(1) + ".feed_forward.w2.weight"];
             t.dtype = "U8";
             t.data_size /= 4;
         }},
        {"FITQ2 streams", [](std::map<std::string, TensorMeta>& m) {
             TensorMeta q = m[layer_prefix(0) + ".attention.wq.weight"];
             q.dtype = "U32";
             m[layer_prefix(0) + ".attention.wq.weight.streams"] = q;
         }},
        {"FITQ2 q", [](std::map<std::string, TensorMeta>& m) {
             m[layer_prefix(2) + ".attention.wk.weight.q"] = m[layer_prefix(2) + ".attention.wk.weight"];
         }},
        {"qscale", [](std::map<std::string, TensorMeta>& m) {
             m[layer_prefix(3) + ".feed_forward.w1.qscale_weight"] = m[layer_prefix(3) + ".ffn_norm.weight"];
         }},
        {"transposed w2", [](std::map<std::string, TensorMeta>& m) {
             auto& t = m[layer_prefix(1) + ".feed_forward.w2.weight"];
             std::swap(t.shape[0], t.shape[1]);
         }},
        {"3-D shape", [](std::map<std::string, TensorMeta>& m) {
             m[layer_prefix(0) + ".attention.wv.weight"].shape.push_back(1);
         }},
        {"2-D norm", [](std::map<std::string, TensorMeta>& m) {
             m[layer_prefix(2) + ".attention_norm.weight"].shape.push_back(1);
         }},
        {"size mismatch", [](std::map<std::string, TensorMeta>& m) { m[layer_prefix(3) + ".attention.wo.weight"].data_size += 2; }},
        {"outside file", [](std::map<std::string, TensorMeta>& m) {
             auto& t = m[layer_prefix(3) + ".feed_forward.w1.weight"];
             t.file_offset = t.file_size - t.data_size + 1;
         }},
        {"offset past end", [](std::map<std::string, TensorMeta>& m) {
             auto& t = m[layer_prefix(0) + ".attention.wq.weight"];
             t.file_offset = t.file_size + 10;
         }},
        {"bad file index", [](std::map<std::string, TensorMeta>& m) { m[layer_prefix(1) + ".attention.wk.weight"].file = -1; }},
    };
    for (const Case& c : cases) {
        TestCkpt ck(4, kD, kF, 2);
        c.edit(ck.meta);
        FakeGpu g;
        const int fds_before = open_fd_count();
        std::string why;
        auto ls = make_stream(ck, g, why);
        if (ls != nullptr || why.empty()) std::fprintf(stderr, "  case '%s' did not fall back\n", c.what);
        CHECK(ls == nullptr);
        CHECK(!why.empty());
        CHECK(g.init_calls == 0);       // nothing allocated for a rejected layout
        CHECK(open_fd_count() == fds_before); // no duplicate left open
    }
    // invalid config
    TestCkpt ck(2, kD, kF, 1);
    Plan plan;
    CHECK(!build_plan(0, kD, kF, ck.lookup(), plan).empty());
    CHECK(!build_plan(2, 0, kF, ck.lookup(), plan).empty());
    CHECK(!build_plan(2, kD, -1, ck.lookup(), plan).empty());
    // wrong dims against a valid checkpoint (e.g. a different vision config)
    CHECK(!build_plan(2, kD * 2, kF, ck.lookup(), plan).empty());
    CHECK(plan.layers.empty());
}

void test_read_full() {
    std::vector<uint8_t> src(1000);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i * 7);
    std::vector<uint8_t> dst(1000, 0);
    int calls = 0, err = 0;
    // short reads + EINTR
    auto fake = [&](int, void* b, size_t n, uint64_t off) -> int64_t {
        ++calls;
        if (calls % 3 == 0) { errno = EINTR; return -1; }
        const size_t m = std::min<size_t>(n, 77);
        std::memcpy(b, src.data() + off, m);
        return static_cast<int64_t>(m);
    };
    CHECK(read_full(fake, 0, dst.data(), 1000, 0, err) == ReadResult::Ok);
    CHECK(dst == src);
    CHECK(err == 0);
    // end of file
    auto eof = [&](int, void* b, size_t n, uint64_t off) -> int64_t {
        if (off >= 500) return 0;
        const size_t m = std::min<size_t>(n, 500 - off);
        std::memcpy(b, src.data() + off, m);
        return static_cast<int64_t>(m);
    };
    CHECK(read_full(eof, 0, dst.data(), 1000, 0, err) == ReadResult::EndOfFile);
    // error
    auto eio = [&](int, void*, size_t, uint64_t) -> int64_t { errno = EIO; return -1; };
    CHECK(read_full(eio, 0, dst.data(), 10, 0, err) == ReadResult::Error);
    CHECK(err == EIO);
    // a read that claims more than asked for is an error, not an overrun
    auto over = [&](int, void*, size_t n, uint64_t) -> int64_t { return static_cast<int64_t>(n + 1); };
    CHECK(read_full(over, 0, dst.data(), 10, 0, err) == ReadResult::Error);
    // zero bytes is fine
    CHECK(read_full(eio, 0, dst.data(), 0, 0, err) == ReadResult::Ok);
}

void test_dup_lifetime() {
    TestCkpt ck(3, kD, kF, 2);
    FakeGpu g;
    const int fds_before = open_fd_count();
    std::string why;
    auto ls = make_stream(ck, g, why);
    CHECK(ls != nullptr);
    if (!ls) return;
    CHECK(open_fd_count() == fds_before + 2); // one duplicate per used file
    ck.close_originals();                     // what SafetensorsArchive::close_all() does
    std::string err;
    CHECK(run_pass(*ls, ck, false, err));
    CHECK(err.empty());
    ls.reset();
    CHECK(open_fd_count() == fds_before - 2); // duplicates closed, originals already closed
    CHECK(g.live_allocs == 0);
    CHECK(g.destroy_calls == 1);

    // dup failure: a used file without a valid descriptor
    TestCkpt ck2(2, kD, kF, 2);
    const int saved = ck2.fds[1];
    ck2.fds[1] = -1;
    FakeGpu g2;
    const int before2 = open_fd_count();
    auto ls2 = make_stream(ck2, g2, why);
    CHECK(ls2 == nullptr);
    CHECK(why.find("duplicate") != std::string::npos);
    CHECK(g2.init_calls == 0);
    CHECK(open_fd_count() == before2); // the duplicate of file 0 was closed again
    ::close(saved);
}

void test_state_transitions() {
    TestCkpt ck(4, kD, kF, 1);
    FakeGpu g;
    std::string why, err;
    auto ls = make_stream(ck, g, why);
    CHECK(ls != nullptr);
    if (!ls) return;
    uint8_t* base = nullptr;
    // nothing scheduled before begin
    CHECK(!ls->acquire(0, kStream, 0, base, err));
    CHECK(base == nullptr);
    uint64_t pass = 0;
    CHECK(ls->begin(kStream, pass, err));
    CHECK(pass == 1);
    CHECK(!ls->view(0, pass, base, err));             // not acquired yet
    CHECK(!ls->release(0, kStream, pass, err));        // not acquired yet
    CHECK(!ls->acquire(-1, kStream, pass, base, err)); // out of range
    CHECK(!ls->acquire(4, kStream, pass, base, err));
    CHECK(!ls->acquire(2, kStream, pass, base, err));  // layer 2 is queued only after layer 0 is released
    CHECK(err.find("not scheduled") != std::string::npos);
    CHECK(ls->acquire(0, kStream, pass, base, err));
    CHECK(slot_matches(ck, ls->plan(), 0, base));
    CHECK(!ls->acquire(0, kStream, pass, base, err)); // already acquired
    CHECK(ls->view(0, pass, base, err));
    CHECK(ls->release(0, kStream, pass, err));
    CHECK(!ls->release(0, kStream, pass, err));        // twice
    CHECK(!ls->view(0, pass, base, err));
    CHECK(ls->acquire(1, kStream, pass, base, err));
    CHECK(ls->release(1, kStream, pass, err));
    CHECK(ls->acquire(2, kStream, pass, base, err));
    CHECK(base == ls->backend().slot(0));
    CHECK(slot_matches(ck, ls->plan(), 2, base));
    CHECK(ls->release(2, kStream, pass, err));
    CHECK(ls->acquire(3, kStream, pass, base, err));
    CHECK(base == ls->backend().slot(1));
    CHECK(ls->release(3, kStream, pass, err));
    CHECK(g.violations == 0);
    const Stats st = ls->stats();
    CHECK(st.passes == 1);
    CHECK(st.layers_loaded == 4);
    CHECK(st.abandoned == 0);
    CHECK(st.device_bytes == 2 * ls->plan().layout.slot_bytes);
    CHECK(st.pinned_bytes == kStages * kSmallStage);
    CHECK(st.bytes_read == ls->plan().total_bytes);
}

void test_two_slot_reuse_and_ordering() {
    for (int L : {1, 2, 5}) {
        TestCkpt ck(L, kD, kF, 3);
        FakeGpu g;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) continue;
        for (int img = 0; img < 4; ++img) {
            const bool ok = run_pass(*ls, ck, img % 2 == 1, err);
            if (!ok) std::fprintf(stderr, "  L=%d image %d: %s\n", L, img, err.c_str());
            CHECK(ok);
        }
        const Stats st = ls->stats();
        CHECK(st.passes == 4);
        CHECK(st.layers_loaded == 4ULL * static_cast<uint64_t>(L));
        CHECK(st.bytes_read == 4 * ls->plan().total_bytes);
        CHECK(st.read_failures == 0);
        for (const auto& v : g.violation_log) std::fprintf(stderr, "  violation: %s\n", v.c_str());
        CHECK(g.violations == 0);
        // every reuse of a released slot waited for its free event (layers >= 2 of each image, and layers 0/1 of later images)
        CHECK(g.free_waits == (L >= 2 ? 4 * L - 2 : 3));
        ls.reset();
        CHECK(g.syncs_free >= 1);
        CHECK(g.live_allocs == 0);
    }
}

void test_short_reads_eintr_and_failures() {
    // short reads and EINTR: still exact
    {
        TestCkpt ck(3, kD, kF, 2);
        FakeGpu g;
        g.short_cap = 333;
        g.eintr_every = 4;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (ls) {
            CHECK(run_pass(*ls, ck, false, err));
            CHECK(g.violations == 0);
        }
    }
    // read error on a later layer: earlier layers are fine, the failing layer is never handed out,
    // the next image works again
    {
        TestCkpt ck(4, kD, kF, 1);
        FakeGpu g;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) return;
        CHECK(run_pass(*ls, ck, false, err));
        const long per_pass = g.pread_calls;
        {
            std::lock_guard<std::mutex> lk(g.mu);
            g.eio_at_call = per_pass + per_pass * 3 / 4; // inside layer 3 of the second image
        }
        uint64_t pass = 0;
        CHECK(ls->begin(kStream, pass, err));
        bool failed = false;
        int failed_layer = -1;
        for (int li = 0; li < 4 && !failed; ++li) {
            uint8_t* base = nullptr;
            if (!ls->acquire(li, kStream, pass, base, err)) {
                failed = true;
                failed_layer = li;
                CHECK(base == nullptr);
                CHECK(err.find(std::strerror(EIO)) != std::string::npos);
                break;
            }
            CHECK(slot_matches(ck, ls->plan(), li, base));
            CHECK(ls->release(li, kStream, pass, err));
        }
        CHECK(failed);
        CHECK(failed_layer >= 2);
        CHECK(ls->stats().read_failures == 1);
        {
            std::lock_guard<std::mutex> lk(g.mu);
            g.eio_at_call = -1;
        }
        CHECK(run_pass(*ls, ck, true, err)); // recovers for the next image
        CHECK(g.violations == 0);
    }
    // file shorter than the plan (truncated after setup): end of file is a failure
    {
        TestCkpt ck(2, kD, kF, 1);
        FakeGpu g;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) return;
        const Piece& last = ls->plan().layers[1].back();
        CHECK(::truncate(ck.paths[0].c_str(), static_cast<off_t>(last.file_offset + last.bytes / 2)) == 0);
        uint64_t pass = 0;
        CHECK(ls->begin(kStream, pass, err));
        uint8_t* base = nullptr;
        CHECK(ls->acquire(0, kStream, pass, base, err));
        CHECK(ls->release(0, kStream, pass, err));
        CHECK(!ls->acquire(1, kStream, pass, base, err));
        CHECK(err.find("too short") != std::string::npos);
        CHECK(base == nullptr);
    }
    // injected end of file through the backend
    {
        TestCkpt ck(2, kD, kF, 1);
        FakeGpu g;
        g.eof_from = ck.meta[layer_prefix(0) + ".feed_forward.w2.weight"].file_offset + 100;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) return;
        uint64_t pass = 0;
        CHECK(ls->begin(kStream, pass, err));
        uint8_t* base = nullptr;
        CHECK(!ls->acquire(0, kStream, pass, base, err));
        CHECK(err.find("too short") != std::string::npos);
    }
    // device-side failures of the copy path
    for (int which = 0; which < 3; ++which) {
        TestCkpt ck(2, kD, kF, 1);
        FakeGpu g;
        if (which == 0) g.fail_copy = true;
        if (which == 1) g.fail_record_ready = true;
        if (which == 2) g.fail_wait_ready = true;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) continue;
        uint64_t pass = 0;
        CHECK(ls->begin(kStream, pass, err));
        uint8_t* base = nullptr;
        CHECK(!ls->acquire(0, kStream, pass, base, err));
        CHECK(base == nullptr);
        CHECK(!err.empty());
        {
            std::lock_guard<std::mutex> lk(g.mu);
            g.fail_copy = g.fail_record_ready = g.fail_wait_ready = false;
        }
        CHECK(run_pass(*ls, ck, false, err));
    }
    // a release that cannot record its event keeps the slot; the next image synchronizes first
    {
        TestCkpt ck(3, kD, kF, 1);
        FakeGpu g;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) return;
        uint64_t pass = 0;
        CHECK(ls->begin(kStream, pass, err));
        uint8_t* base = nullptr;
        CHECK(ls->acquire(0, kStream, pass, base, err));
        {
            std::lock_guard<std::mutex> lk(g.mu);
            g.fail_record_free = true;
        }
        CHECK(!ls->release(0, kStream, pass, err));
        {
            std::lock_guard<std::mutex> lk(g.mu);
            g.fail_record_free = false;
        }
        CHECK(run_pass(*ls, ck, false, err));
        CHECK(g.syncs_stream == 1);
        CHECK(ls->stats().abandoned == 1);
        CHECK(g.violations == 0);
    }
}

void test_allocation_failure_and_fallback() {
    for (int at = 0; at <= kStages + 2; ++at) {
        TestCkpt ck(2, kD, kF, 2);
        FakeGpu g;
        g.fail_init_at = at;
        const int fds_before = open_fd_count();
        std::string why;
        auto ls = make_stream(ck, g, why);
        CHECK(ls == nullptr);
        CHECK(!why.empty());
        CHECK(g.init_calls == 1);
        CHECK(g.destroy_calls >= 1);
        CHECK(g.live_allocs == 0);
        CHECK(open_fd_count() == fds_before);
    }
    // the reader thread cannot bind the device
    {
        TestCkpt ck(2, kD, kF, 1);
        FakeGpu g;
        g.bind_ok = false;
        const int fds_before = open_fd_count();
        std::string why;
        auto ls = make_stream(ck, g, why);
        CHECK(ls == nullptr);
        CHECK(why.find("device") != std::string::npos);
        CHECK(g.live_allocs == 0);
        CHECK(open_fd_count() == fds_before);
    }
}

void test_abandon_and_restart() {
    // abandoned with a layer acquired: the next image synchronizes once, then runs exactly
    {
        TestCkpt ck(5, kD, kF, 2);
        FakeGpu g;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) return;
        uint64_t old_pass = 0;
        CHECK(ls->begin(kStream, old_pass, err));
        uint8_t* base = nullptr;
        CHECK(ls->acquire(0, kStream, old_pass, base, err));
        CHECK(ls->release(0, kStream, old_pass, err));
        CHECK(ls->acquire(1, kStream, old_pass, base, err)); // cursor dropped here
        CHECK(run_pass(*ls, ck, false, err));
        CHECK(g.syncs_stream == 1);
        CHECK(ls->stats().abandoned == 1);
        // the dropped cursor cannot touch the slots any more
        CHECK(!ls->view(1, old_pass, base, err));
        CHECK(err.find("stale") != std::string::npos);
        CHECK(!ls->release(1, kStream, old_pass, err));
        CHECK(!ls->acquire(2, kStream, old_pass, base, err));
        CHECK(g.violations == 0);
    }
    // abandoned while the reader is in the middle of a layer
    {
        TestCkpt ck(4, kD, kF, 1);
        FakeGpu g;
        g.read_delay_us = 300;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) return;
        uint64_t pass = 0;
        for (int i = 0; i < 5; ++i) CHECK(ls->begin(kStream, pass, err)); // immediate restarts
        {
            std::lock_guard<std::mutex> lk(g.mu);
            g.read_delay_us = 0;
        }
        CHECK(run_pass(*ls, ck, true, err));
        CHECK(ls->stats().abandoned == 0); // nothing was acquired, nothing to synchronize
        CHECK(g.syncs_stream == 0);
        CHECK(g.violations == 0);
    }
    // a restart stops the running load at the next chunk instead of finishing the layer
    {
        TestCkpt ck(2, kD, kF, 1);
        FakeGpu g;
        g.read_delay_us = 2000;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) return;
        size_t chunks_per_layer = 0;
        for (const Piece& p : ls->plan().layers[0]) chunks_per_layer += (p.bytes + kSmallStage - 1) / kSmallStage;
        CHECK(chunks_per_layer >= 15);
        uint64_t pass = 0;
        CHECK(ls->begin(kStream, pass, err));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(ls->begin(kStream, pass, err));
        long calls_at_restart = 0;
        {
            std::lock_guard<std::mutex> lk(g.mu);
            calls_at_restart = g.pread_calls;
            g.read_delay_us = 0;
        }
        CHECK(calls_at_restart < static_cast<long>(chunks_per_layer));
        CHECK(run_pass(*ls, ck, false, err));
        CHECK(g.violations == 0);
    }
    // destroyed with a layer acquired: waits for the whole device
    {
        TestCkpt ck(3, kD, kF, 1);
        FakeGpu g;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) return;
        uint64_t pass = 0;
        CHECK(ls->begin(kStream, pass, err));
        uint8_t* base = nullptr;
        CHECK(ls->acquire(0, kStream, pass, base, err));
        ls.reset();
        CHECK(g.syncs_device == 1);
        CHECK(g.live_allocs == 0);
    }
    // a failed abandoned-image synchronization fails the new image instead of reusing the slot
    {
        TestCkpt ck(3, kD, kF, 1);
        FakeGpu g;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) return;
        uint64_t pass = 0;
        CHECK(ls->begin(kStream, pass, err));
        uint8_t* base = nullptr;
        CHECK(ls->acquire(0, kStream, pass, base, err));
        {
            std::lock_guard<std::mutex> lk(g.mu);
            g.fail_sync_stream = true;
        }
        CHECK(!ls->begin(kStream, pass, err));
        {
            std::lock_guard<std::mutex> lk(g.mu);
            g.fail_sync_stream = false;
        }
        CHECK(run_pass(*ls, ck, false, err));
        CHECK(g.violations == 0);
    }
}

void test_capture_refused() {
    TestCkpt ck(2, kD, kF, 1);
    FakeGpu g;
    std::string why, err;
    auto ls = make_stream(ck, g, why);
    CHECK(ls != nullptr);
    if (!ls) return;
    g.capturing = true;
    uint64_t pass = 0;
    CHECK(!ls->begin(kStream, pass, err));
    CHECK(err.find("capture") != std::string::npos);
    CHECK(ls->stats().passes == 0);
    g.capturing = false;
    CHECK(ls->begin(kStream, pass, err));
    g.capturing = true;
    uint8_t* base = nullptr;
    CHECK(!ls->acquire(0, kStream, pass, base, err));
    g.capturing = false;
    CHECK(run_pass(*ls, ck, false, err));
}

void test_concurrency() {
    // an acquire waiting for a slow read returns when another image starts
    {
        TestCkpt ck(3, kD, kF, 1);
        FakeGpu g;
        g.read_delay_us = 2000;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) return;
        uint64_t pass = 0;
        CHECK(ls->begin(kStream, pass, err));
        std::atomic<int> result{-1};
        std::string werr;
        std::thread waiter([&] {
            uint8_t* base = nullptr;
            result = ls->acquire(1, kStream, pass, base, werr) ? 1 : 0;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        uint64_t pass2 = 0;
        CHECK(ls->begin(kStream, pass2, err));
        waiter.join();
        CHECK(result == 0);
        CHECK(werr.find("stale") != std::string::npos);
        {
            std::lock_guard<std::mutex> lk(g.mu);
            g.read_delay_us = 0;
        }
        CHECK(run_pass(*ls, ck, false, err));
    }
    // shutdown releases a waiting acquire
    {
        TestCkpt ck(2, kD, kF, 1);
        FakeGpu g;
        g.read_delay_us = 5000;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) return;
        uint64_t pass = 0;
        CHECK(ls->begin(kStream, pass, err));
        std::atomic<int> result{-1};
        std::thread waiter([&] {
            uint8_t* base = nullptr;
            std::string e;
            result = ls->acquire(1, kStream, pass, base, e) ? 1 : 0;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        ls->shutdown();
        waiter.join();
        CHECK(result == 0);
        CHECK(g.live_allocs == 0);
    }
    // randomized: full, split and abandoned images with jittered reads
    {
        TestCkpt ck(6, kD, kF, 3);
        FakeGpu g;
        std::string why, err;
        auto ls = make_stream(ck, g, why);
        CHECK(ls != nullptr);
        if (!ls) return;
        std::mt19937 rng(12345);
        int full = 0;
        for (int it = 0; it < 60; ++it) {
            {
                std::lock_guard<std::mutex> lk(g.mu);
                g.read_delay_us = static_cast<int>(rng() % 50);
                g.short_cap = (rng() % 3 == 0) ? 1 + rng() % 5000 : 0;
            }
            const int mode = static_cast<int>(rng() % 4);
            if (mode == 0) {
                uint64_t pass = 0;
                CHECK(ls->begin(kStream, pass, err));
                const int stop = static_cast<int>(rng() % 6);
                for (int li = 0; li <= stop; ++li) {
                    uint8_t* base = nullptr;
                    CHECK(ls->acquire(li, kStream, pass, base, err));
                    CHECK(slot_matches(ck, ls->plan(), li, base));
                    if (li < stop || rng() % 2) CHECK(ls->release(li, kStream, pass, err));
                }
            } else {
                const bool ok = run_pass(*ls, ck, mode == 2, err);
                if (!ok) std::fprintf(stderr, "  random image %d: %s\n", it, err.c_str());
                CHECK(ok);
                ++full;
            }
        }
        CHECK(full > 20);
        for (const auto& v : g.violation_log) std::fprintf(stderr, "  violation: %s\n", v.c_str());
        CHECK(g.violations == 0);
    }
}

} // namespace

int main() {
    test_layout_and_accounting();
    test_plan_complete();
    test_unsupported_layouts_fall_back();
    test_read_full();
    test_dup_lifetime();
    test_state_transitions();
    test_two_slot_reuse_and_ordering();
    test_short_reads_eintr_and_failures();
    test_allocation_failure_and_fallback();
    test_abandon_and_restart();
    test_capture_refused();
    test_concurrency();
    std::printf("test_vision_stream: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
