// CUDA side of the opt-in streamed Pixtral encoder layers (NC_VISION_STREAM=1).
// The state machine is in include/nc_vision_stream.h; this file supplies the device work.
#include "nc_vision.h"
#include "nc_vision_stream.h"

#include <cstdio>
#include <fcntl.h>
#include <limits>
#include <unistd.h>

namespace nc {

namespace {

struct CudaStreamBackend {
    int          device = 0;
    bool         drop_page_cache = true;
    uint64_t     slot_bytes = 0, stage_bytes = 0;
    uint8_t*     slots = nullptr;
    uint8_t*     stages[vstream::kStages] = {};
    cudaStream_t copy = nullptr;
    cudaEvent_t  stage_ev[vstream::kStages] = {};
    cudaEvent_t  ready_ev[vstream::kSlots] = {};
    cudaEvent_t  free_ev[vstream::kSlots] = {};

    static bool ok(cudaError_t e) {
        if (e == cudaSuccess) return true;
        cudaGetLastError(); // do not leave a non-sticky error for later checks
        return false;
    }

    bool init(uint64_t slot_b, uint64_t stage_b, std::string& err) {
        slot_bytes = slot_b;
        stage_bytes = stage_b;
        if (!ok(cudaGetDevice(&device))) {
            err = "no current CUDA device";
            return false;
        }
        void* p = nullptr;
        size_t free_b = 0, total_b = 0;
        if (slot_bytes > (std::numeric_limits<size_t>::max() / static_cast<size_t>(vstream::kSlots)) ||
            (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
             static_cast<size_t>(vstream::kSlots) * slot_bytes >= free_b)) {
            err = "cannot allocate the two encoder layer slots: requested bytes exceed free device memory";
            return false;
        }
        cudaError_t e = cudaMalloc(&p, static_cast<size_t>(vstream::kSlots) * slot_bytes);
        if (e != cudaSuccess) {
            cudaGetLastError();
            err = std::string("cannot allocate the two encoder layer slots: ") + cudaGetErrorString(e);
            return false;
        }
        slots = static_cast<uint8_t*>(p);
        for (int k = 0; k < vstream::kStages; ++k) {
            e = cudaHostAlloc(&p, static_cast<size_t>(stage_bytes), cudaHostAllocDefault);
            if (e != cudaSuccess) {
                cudaGetLastError();
                err = std::string("cannot allocate pinned staging memory: ") + cudaGetErrorString(e);
                return false;
            }
            stages[k] = static_cast<uint8_t*>(p);
        }
        if (!ok(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking))) {
            copy = nullptr;
            err = "cannot create the copy stream";
            return false;
        }
        const auto mk = [](cudaEvent_t& ev) {
            if (ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming))) return true;
            ev = nullptr;
            return false;
        };
        for (auto& ev : stage_ev) if (!mk(ev)) { err = "cannot create events"; return false; }
        for (auto& ev : ready_ev) if (!mk(ev)) { err = "cannot create events"; return false; }
        for (auto& ev : free_ev)  if (!mk(ev)) { err = "cannot create events"; return false; }
        return true;
    }

    void destroy() {
        for (auto& ev : stage_ev) { if (ev) cudaEventDestroy(ev); ev = nullptr; }
        for (auto& ev : ready_ev) { if (ev) cudaEventDestroy(ev); ev = nullptr; }
        for (auto& ev : free_ev)  { if (ev) cudaEventDestroy(ev); ev = nullptr; }
        if (copy) cudaStreamDestroy(copy);
        copy = nullptr;
        for (auto& st : stages) { if (st) cudaFreeHost(st); st = nullptr; }
        if (slots) cudaFree(slots);
        slots = nullptr;
    }

    bool     bind_thread() { return ok(cudaSetDevice(device)); }
    uint8_t* slot(int s) { return slots + static_cast<size_t>(s) * slot_bytes; }
    uint8_t* stage(int k) { return stages[k]; }
    bool     copy_wait_free(int s) { return ok(cudaStreamWaitEvent(copy, free_ev[s], 0)); }
    bool     stage_wait(int k) { return ok(cudaEventSynchronize(stage_ev[k])); }
    bool     copy_h2d(int s, uint64_t dst, int k, uint64_t n) {
        return ok(cudaMemcpyAsync(slot(s) + dst, stages[k], static_cast<size_t>(n), cudaMemcpyHostToDevice, copy)) &&
               ok(cudaEventRecord(stage_ev[k], copy));
    }
    bool record_ready(int s) { return ok(cudaEventRecord(ready_ev[s], copy)); }
    bool compute_wait_ready(int s, void* stream) {
        return ok(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), ready_ev[s], 0));
    }
    bool record_free(int s, void* stream) { return ok(cudaEventRecord(free_ev[s], static_cast<cudaStream_t>(stream))); }
    bool sync_stream(void* stream) { return ok(cudaStreamSynchronize(static_cast<cudaStream_t>(stream))); }
    bool sync_copy() { return copy == nullptr || ok(cudaStreamSynchronize(copy)); }
    bool sync_free(int s) { return free_ev[s] == nullptr || ok(cudaEventSynchronize(free_ev[s])); }
    bool sync_device() { return ok(cudaDeviceSynchronize()); }
    bool is_capturing(void* stream, bool& capturing) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (!ok(cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st))) return false;
        capturing = (st != cudaStreamCaptureStatusNone);
        return true;
    }
    int64_t pread(int fd, void* buf, size_t n, uint64_t off) {
        return static_cast<int64_t>(::pread(fd, buf, n, static_cast<off_t>(off)));
    }
    void advise(int fd, uint64_t off, uint64_t n, bool done) {
        if (done && drop_page_cache) {
            posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(n), POSIX_FADV_DONTNEED);
        } else if (!done) {
            posix_fadvise(fd, static_cast<off_t>(off), static_cast<off_t>(n), POSIX_FADV_WILLNEED);
        }
    }
};

using CudaLayerStream = vstream::LayerStream<CudaStreamBackend>;

void report_failure(const char* what, int layer, const std::string& err) {
    std::fprintf(stderr, "[vision] Streamed encoder %s (layer %d) failed: %s\n", what, layer, err.c_str());
}

} // namespace

class VisionLayerStream {
public:
    explicit VisionLayerStream(std::unique_ptr<CudaLayerStream> c) : core(std::move(c)) {}
    std::unique_ptr<CudaLayerStream> core;
};

std::shared_ptr<VisionLayerStream> create_vision_layer_stream(
    int num_layers, int hidden, int intermediate,
    const std::function<vstream::TensorMeta(const std::string&)>& lookup,
    const std::vector<int>& archive_fds, bool drop_page_cache, std::string& why)
{
    CudaStreamBackend be;
    be.drop_page_cache = drop_page_cache;
    auto core = vstream::create(num_layers, hidden, intermediate, lookup, archive_fds, be, why);
    if (!core) return nullptr;
    return std::make_shared<VisionLayerStream>(std::move(core));
}

bool vision_stream_begin(VisionLayerStream& vs, cudaStream_t stream, uint64_t& pass) {
    std::string err;
    if (vs.core->begin(stream, pass, err)) return true;
    report_failure("image start", 0, err);
    return false;
}

bool vision_stream_layer(VisionLayerStream& vs, int layer, cudaStream_t stream, uint64_t pass, bool acquire,
                         VisionLayerWeights& out) {
    std::string err;
    uint8_t* base = nullptr;
    const bool got = acquire ? vs.core->acquire(layer, stream, pass, base, err) : vs.core->view(layer, pass, base, err);
    if (!got) {
        report_failure(acquire ? "acquire" : "view", layer, err);
        return false;
    }
    const auto& plan = vs.core->plan();
    const auto& l = plan.layout;
    const int D = plan.hidden, F = plan.intermediate;
    const auto lin = [](LinearWeight& w, uint8_t* p, int N, int K) {
        w = LinearWeight{};
        w.data = p;
        w.N = N;
        w.K = K;
        w.mode = WeightQuantMode::BF16;
    };
    out = VisionLayerWeights{};
    out.attn_norm = reinterpret_cast<__nv_bfloat16*>(base + l.attn_norm);
    out.ffn_norm  = reinterpret_cast<__nv_bfloat16*>(base + l.ffn_norm);
    lin(out.wqkv, base + l.wqkv, 3 * D, D);
    lin(out.wo,   base + l.wo,   D, D);
    lin(out.w13,  base + l.w13,  2 * F, D);
    lin(out.w2,   base + l.w2,   D, F);
    return true;
}

bool vision_stream_release(VisionLayerStream& vs, int layer, cudaStream_t stream, uint64_t pass) {
    std::string err;
    if (vs.core->release(layer, stream, pass, err)) return true;
    report_failure("release", layer, err);
    return false;
}

VisionStreamReport vision_stream_report(const VisionLayerStream& vs) {
    VisionStreamReport r;
    const vstream::Stats s = vs.core->stats();
    r.active              = true;
    r.layers              = vs.core->num_layers();
    r.layer_bytes         = vs.core->plan().total_bytes;
    r.device_bytes        = s.device_bytes;
    r.pinned_bytes        = s.pinned_bytes;
    r.passes              = s.passes;
    r.abandoned           = s.abandoned;
    r.layers_loaded       = s.layers_loaded;
    r.bytes_read          = s.bytes_read;
    r.read_failures       = s.read_failures;
    r.acquire_wait_us     = s.acquire_wait_us;
    r.max_acquire_wait_us = s.max_acquire_wait_us;
    return r;
}

} // namespace nc
