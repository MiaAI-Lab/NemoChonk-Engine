#include "nc_nvme_prefix.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/xattr.h>
#include <tuple>
#include <unistd.h>
#include <utility>
#if defined(__aarch64__) && defined(__linux__)
#include <arm_acle.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
namespace nc::nvme_prefix {
namespace {
using u64 = uint64_t;
constexpr size_t CHUNK = BOUNCE_BYTES;
constexpr size_t BOUNCE_ALIGN = 64 * 1024; // The largest page of the systems used: a pinned buffer shares none.
static_assert(BOUNCE_ALIGN % HEADER_BYTES == 0);
bool add_overflow(u64 a, u64 b, u64& out) {
    if (a > UINT64_MAX - b) return true;
    out = a + b;
    return false;
}
bool mul_overflow(u64 a, u64 b, u64& out) {
    if (a && b > UINT64_MAX / a) return true;
    out = a * b;
    return false;
}
void put32(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
void put64(uint8_t* p, u64 v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
uint32_t get32(const uint8_t* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
    return v;
}
u64 get64(const uint8_t* p) {
    u64 v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<u64>(p[i]) << (8 * i);
    return v;
}
struct Fnv {
    u64 h = 14695981039346656037ULL;
    void byte(uint8_t b) { h = (h ^ b) * 1099511628211ULL; }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) byte(v >> (8 * i)); }
    void u64v(u64 v) { for (int i = 0; i < 8; ++i) byte(v >> (8 * i)); }
};
struct Crc {
    uint32_t c = 0xffffffffU;
    static const uint32_t (&tables())[8][256] {
        static uint32_t t[8][256];
        static bool init = false;
        if (!init) {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t r = i;
                for (int b = 0; b < 8; ++b) r = (r >> 1) ^ (0xedb88320U & (0U - (r & 1U)));
                t[0][i] = r;
            }
            for (int k = 1; k < 8; ++k) {
                for (uint32_t i = 0; i < 256; ++i) {
                    uint32_t prev = t[k - 1][i];
                    t[k][i] = (prev >> 8) ^ t[0][prev & 0xffU];
                }
            }
            init = true;
        }
        return t;
    }
    static uint32_t by_table(uint32_t v, const void* data, size_t n) {
        const auto& t = tables();
        const auto* p = static_cast<const uint8_t*>(data);
        while (n >= 8) {
            uint32_t w0 = get32(p);
            uint32_t w1 = get32(p + 4);
            v ^= w0;
            v = t[7][v & 0xffU] ^
                t[6][(v >> 8) & 0xffU] ^
                t[5][(v >> 16) & 0xffU] ^
                t[4][(v >> 24) & 0xffU] ^
                t[3][w1 & 0xffU] ^
                t[2][(w1 >> 8) & 0xffU] ^
                t[1][(w1 >> 16) & 0xffU] ^
                t[0][(w1 >> 24) & 0xffU];
            p += 8;
            n -= 8;
        }
        while (n--) {
            v = (v >> 8) ^ t[0][(v ^ *p++) & 0xffU];
        }
        return v;
    }
#if defined(__aarch64__) && defined(__linux__)
    // The attribute allows the instruction in this function only, so the build needs no flag for it.
#if defined(__clang__)
    __attribute__((target("crc")))
#else
    __attribute__((target("+crc")))
#endif
    static uint32_t by_instruction(uint32_t v, const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (; n >= 8; p += 8, n -= 8) {
            uint64_t w;
            std::memcpy(&w, p, sizeof(w));
            v = __crc32d(v, w);
        }
        while (n--) v = __crc32b(v, *p++);
        return v;
    }
#else
    static uint32_t by_instruction(uint32_t v, const void* data, size_t n) { return by_table(v, data, n); }
#endif
    void update(const void* data, size_t n) { c = crc32_update(c, data, n, has_crc32_instruction()); }
    uint32_t finish() const { return c ^ 0xffffffffU; }
};
bool derive(Metadata& m) {
    u64 pages = 0, x = 0;
    if (mul_overflow(m.num_tokens, 4, m.token_bytes) ||
        mul_overflow(m.image_span_count, 32, m.span_bytes) ||
        add_overflow(m.token_bytes, m.span_bytes, m.stream_payload_offset) ||
        mul_overflow(m.num_layers, m.num_pages, pages) ||
        mul_overflow(pages, m.kv_page_bytes, m.kv_bytes) ||
        mul_overflow(pages, m.idx_page_bytes, m.indexer_bytes)) return false;
    m.stream_bytes = m.kv_bytes;
    for (u64 v : {m.indexer_bytes, m.conv_bytes, m.ssm_bytes, m.hidden_bytes})
        if (add_overflow(m.stream_bytes, v, x)) return false; else m.stream_bytes = x;
    if (add_overflow(m.stream_payload_offset, m.stream_bytes, m.payload_bytes) ||
        add_overflow(m.payload_bytes, HEADER_BYTES, x) ||
        x > static_cast<u64>(std::numeric_limits<off_t>::max()) ||
        m.stream_payload_offset > SIZE_MAX || m.payload_bytes > SIZE_MAX) return false;
    return true;
}
Metadata from_header(const Header& h, bool* ok = nullptr) {
    Metadata m{};
    m.model_config_hash = h.model_config_hash;
    m.numeric_mode_tag = h.numeric_mode_tag; m.rank = h.rank;
    m.world = h.world; m.num_layers = h.num_layers;
    m.kv_page_bytes = h.kv_page_bytes; m.idx_page_bytes = h.idx_page_bytes;
    m.conv_bytes = h.conv_bytes; m.ssm_bytes = h.ssm_bytes; m.hidden_bytes = h.hidden_bytes;
    m.num_tokens = h.num_tokens; m.num_pages = h.num_pages;
    m.token_seq_hash = h.token_seq_hash; m.image_span_count = h.image_span_count;
    m.image_span_hash = h.image_span_hash; m.mtp_valid = h.mtp_valid;
    bool good = derive(m) && m.payload_bytes == h.payload_bytes && m.stream_bytes == h.stream_bytes;
    if (ok) *ok = good;
    return m;
}
bool same_meta(const Metadata& a, const Metadata& b) {
    return std::tie(a.model_config_hash, a.numeric_mode_tag, a.rank, a.world, a.num_layers,
        a.kv_page_bytes, a.idx_page_bytes, a.conv_bytes, a.ssm_bytes, a.hidden_bytes,
        a.num_tokens, a.num_pages, a.token_seq_hash, a.image_span_count, a.image_span_hash,
        a.token_bytes, a.span_bytes, a.stream_payload_offset, a.kv_bytes, a.indexer_bytes,
        a.stream_bytes, a.payload_bytes, a.mtp_valid) ==
        std::tie(b.model_config_hash, b.numeric_mode_tag, b.rank, b.world, b.num_layers,
        b.kv_page_bytes, b.idx_page_bytes, b.conv_bytes, b.ssm_bytes, b.hidden_bytes,
        b.num_tokens, b.num_pages, b.token_seq_hash, b.image_span_count, b.image_span_hash,
        b.token_bytes, b.span_bytes, b.stream_payload_offset, b.kv_bytes, b.indexer_bytes,
        b.stream_bytes, b.payload_bytes, b.mtp_valid);
}
bool identity_matches(const Metadata& m, const Config& c) {
    return m.model_config_hash == c.model_config_hash && m.numeric_mode_tag == c.numeric_mode_tag &&
        m.rank == c.rank && m.world == c.world && m.num_layers == c.num_layers &&
        m.kv_page_bytes == c.kv_page_bytes && m.idx_page_bytes == c.idx_page_bytes &&
        m.conv_bytes == c.conv_bytes && m.ssm_bytes == c.ssm_bytes && m.hidden_bytes == c.hidden_bytes;
}
bool metadata_compatible(const Metadata& a, const Metadata& b) {
    return a.model_config_hash == b.model_config_hash &&
        a.numeric_mode_tag == b.numeric_mode_tag && a.world == b.world &&
        a.num_layers == b.num_layers && a.kv_page_bytes == b.kv_page_bytes &&
        a.idx_page_bytes == b.idx_page_bytes && a.hidden_bytes == b.hidden_bytes &&
        a.num_tokens == b.num_tokens && a.num_pages == b.num_pages &&
        a.token_seq_hash == b.token_seq_hash && a.image_span_count == b.image_span_count &&
        a.image_span_hash == b.image_span_hash && a.mtp_valid == b.mtp_valid;
}
Header make_header(const Metadata& m) {
    Header h{};
    h.magic = MAGIC; h.version = VERSION; h.header_bytes = HEADER_BYTES;
    h.model_config_hash = m.model_config_hash; h.numeric_mode_tag = m.numeric_mode_tag;
    h.rank = m.rank; h.world = m.world; h.num_layers = m.num_layers;
    h.kv_page_bytes = m.kv_page_bytes; h.idx_page_bytes = m.idx_page_bytes;
    h.conv_bytes = m.conv_bytes; h.ssm_bytes = m.ssm_bytes; h.hidden_bytes = m.hidden_bytes;
    h.num_tokens = m.num_tokens; h.num_pages = m.num_pages; h.token_seq_hash = m.token_seq_hash;
    h.image_span_hash = m.image_span_hash; h.image_span_count = m.image_span_count;
    h.payload_bytes = m.payload_bytes; h.stream_bytes = m.stream_bytes;
    h.mtp_valid = m.mtp_valid;
    return h;
}
bool valid_header(const Header& h) {
    if (h.magic != MAGIC || h.version != VERSION || h.header_bytes != HEADER_BYTES ||
        h.mtp_valid > 1 || compute_header_crc32(h) != h.header_crc32) return false;
    return std::all_of(h.reserved.begin(), h.reserved.end(), [](uint8_t b) { return b == 0; });
}
bool valid_spans(const std::vector<ImageSpan>& spans, u64 tokens) {
    u64 previous_end = 0;
    for (const auto& s : spans) {
        if (!s.num_tokens || s.start_pos >= s.end_pos || s.end_pos > tokens ||
            s.num_tokens > s.end_pos - s.start_pos || s.start_pos < previous_end) return false;
        previous_end = s.end_pos;
    }
    return true;
}
std::vector<uint8_t> encode_metadata(const Metadata& m, const Snapshot& s) {
    std::vector<uint8_t> out(static_cast<size_t>(m.stream_payload_offset));
    for (size_t i = 0; i < s.tokens.size(); ++i)
        put32(out.data() + i * 4, static_cast<uint32_t>(s.tokens[i]));
    size_t at = static_cast<size_t>(m.token_bytes);
    for (const auto& s : s.image_spans) {
        put64(out.data() + at, s.start_pos); put64(out.data() + at + 8, s.end_pos);
        put64(out.data() + at + 16, s.num_tokens); put64(out.data() + at + 24, s.hash);
        at += 32;
    }
    return out;
}
bool decode_metadata(const std::vector<uint8_t>& in, const Metadata& m,
                     std::vector<int32_t>& tokens, std::vector<ImageSpan>& spans) {
    if (in.size() != m.stream_payload_offset) return false;
    tokens.resize(static_cast<size_t>(m.num_tokens));
    for (size_t i = 0; i < tokens.size(); ++i) {
        uint32_t u = get32(in.data() + i * 4);
        std::memcpy(&tokens[i], &u, sizeof(u));
    }
    spans.resize(m.image_span_count);
    size_t at = static_cast<size_t>(m.token_bytes);
    for (auto& s : spans) {
        s.start_pos = get64(in.data() + at); s.end_pos = get64(in.data() + at + 8);
        s.num_tokens = get64(in.data() + at + 16); s.hash = get64(in.data() + at + 24);
        at += 32;
    }
    return valid_spans(spans, m.num_tokens) && hash_tokens(tokens) == m.token_seq_hash &&
           hash_image_spans(spans) == m.image_span_hash;
}
std::string filename_for(const Metadata& m) {
    Fnv f;
    for (u64 v : {m.model_config_hash, m.kv_page_bytes, m.idx_page_bytes, m.conv_bytes,
         m.ssm_bytes, m.hidden_bytes, m.num_tokens, m.num_pages, m.token_seq_hash,
         m.image_span_hash, m.stream_bytes, m.payload_bytes}) f.u64v(v);
    for (uint32_t v : {m.numeric_mode_tag, m.rank, m.world, m.num_layers, m.image_span_count, m.mtp_valid}) f.u32(v);
    char name[96];
    std::snprintf(name, sizeof(name), "ncprefix-%016llx-r%u.ncpre",
                  static_cast<unsigned long long>(f.h), m.rank);
    return name;
}
std::string path_for(const Config& c, const Metadata& m) {
    return (std::filesystem::path(c.directory) / filename_for(m)).string();
}
bool read_exact(int fd, void* buffer, size_t bytes, u64 offset) {
    auto* p = static_cast<uint8_t*>(buffer);
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = pread(fd, p + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { if (n == 0) errno = EIO; return false; }
        done += static_cast<size_t>(n);
    }
    return true;
}
bool write_exact(int fd, const void* buffer, size_t bytes, u64 offset) {
    const auto* p = static_cast<const uint8_t*>(buffer);
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = pwrite(fd, p + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { if (n == 0) errno = EIO; return false; }
        done += static_cast<size_t>(n);
    }
    return true;
}
struct Fd {
    int fd = -1;
    ~Fd() { if (fd >= 0) ::close(fd); }
    bool close() { int f = fd; fd = -1; return f < 0 || ::close(f) == 0; }
};
struct Temp {
    Fd fd;
    std::string path;
    ~Temp() { if (!path.empty()) unlink(path.c_str()); }
};
enum class Attempt { Ok, Error, DirectEinval, Corrupt };
Attempt io_error(bool direct) {
    return direct && errno == EINVAL ? Attempt::DirectEinval : Attempt::Error;
}
bool sync_directory(const std::string& path) {
    Fd d{open(path.c_str(), O_RDONLY | O_DIRECTORY)};
    return d.fd >= 0 && fsync(d.fd) == 0 && d.close();
}
u64 env_u64(const char* name, u64 fallback) {
    const char* s = getenv(name);
    if (!s) return fallback;
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') ++s;
    if (!*s || *s == '-') return fallback;
    char* end = nullptr;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    return errno || !end || *end ? fallback : static_cast<u64>(v);
}
u64 gib(u64 n) {
    constexpr u64 G = 1ULL << 30;
    return n > UINT64_MAX / G ? UINT64_MAX : n * G;
}
// A conversation that was not stored because a file covers nearly all of it. Kept as an attribute of the file.
struct Reliance {
    u64 num_tokens = 0, token_hash = 0, span_hash = 0;
    bool operator==(const Reliance& o) const {
        return num_tokens == o.num_tokens && token_hash == o.token_hash && span_hash == o.span_hash;
    }
};
constexpr const char* RELIANCE_ATTR = "user.ncprefix.reliances";
constexpr size_t MAX_RELIANCES = 32; // A file with this many is never deleted for one conversation.
struct Entry {
    Metadata meta;
    std::string path;
    std::vector<int32_t> tokens;
    std::vector<ImageSpan> spans;
    u64 bytes = 0, mtime = 0, lru = 0;
    std::vector<Reliance> reliances;
};
bool spans_before(const std::vector<ImageSpan>& spans, u64 n, std::vector<ImageSpan>& out) {
    out.clear();
    for (const auto& s : spans) {
        if (s.start_pos >= n) continue;
        if (s.end_pos > n) return false;
        out.push_back(s);
    }
    return true;
}
Reliance reliance_of(const std::vector<int32_t>& tokens, const std::vector<ImageSpan>& spans) {
    return {tokens.size(), hash_tokens(tokens), hash_image_spans(spans)};
}
bool contains(const Snapshot& s, const Reliance& r) {
    std::vector<ImageSpan> spans;
    return r.num_tokens <= s.tokens.size() && spans_before(s.image_spans, r.num_tokens, spans) &&
        reliance_of({s.tokens.begin(), s.tokens.begin() + static_cast<std::ptrdiff_t>(r.num_tokens)}, spans) == r;
}
} // namespace
bool has_crc32_instruction() {
#if defined(__aarch64__) && defined(__linux__)
    static const bool has = (getauxval(AT_HWCAP) & HWCAP_CRC32) != 0;
    return has;
#else
    return false;
#endif
}
uint32_t crc32_update(uint32_t crc, const void* data, size_t bytes, bool use_instruction) {
    return use_instruction ? Crc::by_instruction(crc, data, bytes) : Crc::by_table(crc, data, bytes);
}
uint32_t compute_header_crc32(const Header& h) {
    const auto* p = reinterpret_cast<const uint8_t*>(&h);
    constexpr size_t at = offsetof(Header, header_crc32);
    Crc c;
    c.update(p, at);
    c.update(p + at + sizeof(h.header_crc32), sizeof(h) - at - sizeof(h.header_crc32));
    return c.finish();
}
u64 hash_tokens(const std::vector<int32_t>& tokens) {
    Fnv f; f.u64v(tokens.size());
    for (int32_t t : tokens) f.u32(static_cast<uint32_t>(t));
    return f.h;
}
u64 hash_image_spans(const std::vector<ImageSpan>& spans) {
    Fnv f; f.u64v(spans.size());
    for (const auto& s : spans) {
        f.u64v(s.start_pos); f.u64v(s.end_pos); f.u64v(s.num_tokens); f.u64v(s.hash);
    }
    return f.h;
}
bool should_skip_save(uint64_t existing_tokens, uint64_t new_tokens, uint64_t min_delta) {
    if (!min_delta || existing_tokens > new_tokens) return false;
    return min_delta > new_tokens - existing_tokens;
}
bool should_skip_save(const Snapshot& snapshot, const Metadata& local_meta,
                      const LookupResult& exact_hit, const LookupResult& longest_hit,
                      const Config& config, uint64_t page_tokens) {
    if (!page_tokens || local_meta.num_tokens != snapshot.tokens.size() ||
        local_meta.num_pages != snapshot.num_pages ||
        local_meta.mtp_valid > 1 ||
        local_meta.mtp_valid != (snapshot.mtp_valid ? 1u : 0u)) return false;
    const uint64_t local_pages = local_meta.num_tokens / page_tokens +
        (local_meta.num_tokens % page_tokens != 0);
    if (!local_pages || local_meta.num_pages != local_pages) return false;
    if (exact_hit.found && identity_matches(exact_hit.metadata, config) &&
        metadata_compatible(exact_hit.metadata, local_meta)) return true;
    if (!config.min_delta || !longest_hit.found) return false;

    const Metadata& best = longest_hit.metadata;
    if (!identity_matches(best, config) || !identity_matches(local_meta, config) ||
        best.mtp_valid > 1 || best.mtp_valid != local_meta.mtp_valid ||
        !best.num_tokens || best.num_tokens > local_meta.num_tokens) return false;
    const uint64_t best_pages = best.num_tokens / page_tokens +
        (best.num_tokens % page_tokens != 0);
    if (!best_pages || best.num_pages != best_pages) return false;
    if (!valid_spans(snapshot.image_spans, snapshot.tokens.size())) return false;

    const size_t prefix_len = static_cast<size_t>(best.num_tokens);
    const std::vector<int32_t> prefix_tokens(snapshot.tokens.begin(),
                                             snapshot.tokens.begin() + prefix_len);
    std::vector<ImageSpan> prefix_spans;
    for (const auto& span : snapshot.image_spans) {
        if (span.start_pos < best.num_tokens) {
            if (span.end_pos > best.num_tokens) return false;
            prefix_spans.push_back(span);
        }
    }
    if (best.token_seq_hash != hash_tokens(prefix_tokens) ||
        best.image_span_count != prefix_spans.size() ||
        best.image_span_hash != hash_image_spans(prefix_spans)) return false;
    return should_skip_save(best.num_tokens, local_meta.num_tokens, config.min_delta);
}
Config Config::from_env() {
    Config c;
    if (const char* d = getenv("NC_NVME_PREFIX_DIR")) c.directory = d;
    c.max_bytes = gib(env_u64("NC_NVME_PREFIX_MAX_GB", 100));
    c.min_free_bytes = gib(env_u64("NC_NVME_PREFIX_MIN_FREE_GB", 20));
    c.min_tokens = env_u64("NC_NVME_PREFIX_MIN_LEN", 32768);
    c.min_delta = env_u64("NC_NVME_PREFIX_MIN_DELTA", 32768);
    c.allow_milestones = env_u64("NC_NVME_PREFIX_MILESTONES", 0) != 0;
    c.idle_s = std::min<u64>(env_u64("NC_NVME_PREFIX_IDLE_S", 0), 1000000);
    c.busy_mbps = std::min<u64>(env_u64("NC_NVME_PREFIX_BUSY_MBPS", 64), 1000000);
    return c;
}
struct Cache::Impl {
    Config cfg;
    mutable std::mutex mu;
    std::map<std::string, Entry> entries;
    std::array<void*, 2> bounce{};
    std::array<bool, 2> pinned{};
    std::function<void(void*)> unpin;
    u64 total_bytes = 0, next_lru = 0, fallbacks = 0, tmp_seq = 0;
    bool initialized = false, last_direct = false;
    struct Writer {
        Metadata m;
        std::vector<uint8_t> encoded;
        std::string final_path;
        bool direct = true;
        Temp tmp;
        Crc crc;
        u64 pos = 0;
        size_t chunk = 0;
    };
    Snapshot saving_text;
    std::unique_ptr<Writer> saving; // The file between begin_save and end_save.
    explicit Impl(Config c) : cfg(std::move(c)) {}
    ~Impl() {
        for (size_t i = 0; i < bounce.size(); ++i) {
            if (pinned[i] && unpin) unpin(bounce[i]);
            free(bounce[i]);
        }
    }
    bool ensure_bounce() {
        if (bounce[0] && bounce[1]) return true;
        for (void*& p : bounce) {
            if (!p && posix_memalign(&p, BOUNCE_ALIGN, BOUNCE_BYTES) != 0) p = nullptr;
            if (!p) return false;
        }
        return true;
    }
    bool erase_key(const std::string& key) {
        auto it = entries.find(key);
        if (it == entries.end()) return false;
        if (unlink(it->second.path.c_str()) != 0 && errno != ENOENT) return false;
        total_bytes -= it->second.bytes;
        entries.erase(it);
        return true;
    }
    bool evict_one(const std::string& keep = {}) {
        auto best = entries.end();
        for (auto it = entries.begin(); it != entries.end(); ++it)
            if (it->first != keep && (best == entries.end() || it->second.lru < best->second.lru)) best = it;
        return best != entries.end() && erase_key(best->first);
    }
    bool scan_one(int dirfd, const char* name) {
        Fd f{openat(dirfd, name, O_RDONLY | O_NOFOLLOW)};
        struct stat st{};
        Header h{};
        if (f.fd < 0 || fstat(f.fd, &st) != 0 || !S_ISREG(st.st_mode)) return true;
        auto corrupt = [&] { if (f.fd >= 0) f.close(); unlinkat(dirfd, name, 0); return true; };
        if (st.st_size < static_cast<off_t>(HEADER_BYTES) ||
            !read_exact(f.fd, &h, sizeof(h), 0) || !valid_header(h)) return corrupt();
        bool good = false;
        Metadata m = from_header(h, &good);
        if (!good || m.num_tokens == 0 || m.num_pages == 0 || !m.world || m.rank >= m.world ||
            !m.num_layers || static_cast<u64>(st.st_size) != m.payload_bytes + HEADER_BYTES ||
            filename_for(m) != name) return corrupt();
        if (!identity_matches(m, cfg)) return true;
        std::vector<uint8_t> encoded(static_cast<size_t>(m.stream_payload_offset));
        Entry e;
        if (!read_exact(f.fd, encoded.data(), encoded.size(), HEADER_BYTES) ||
            !decode_metadata(encoded, m, e.tokens, e.spans)) return corrupt();
        e.meta = m; e.path = (std::filesystem::path(cfg.directory) / name).string();
        e.bytes = static_cast<u64>(st.st_size);
        e.mtime = static_cast<u64>(st.st_mtim.tv_sec) * 1000000000ULL + st.st_mtim.tv_nsec;
        e.reliances.resize(MAX_RELIANCES);
        const ssize_t attr = fgetxattr(f.fd, RELIANCE_ATTR, e.reliances.data(), MAX_RELIANCES * sizeof(Reliance));
        e.reliances.resize(attr > 0 ? static_cast<size_t>(attr) / sizeof(Reliance) : 0);
        entries[name] = std::move(e);
        total_bytes += static_cast<u64>(st.st_size);
        return true;
    }
    bool rescan() {
        entries.clear(); total_bytes = next_lru = 0; initialized = false;
        std::error_code ec;
        std::filesystem::create_directories(cfg.directory, ec);
        if (ec) return false;
        DIR* dir = opendir(cfg.directory.c_str());
        if (!dir) return false;
        while (dirent* de = readdir(dir)) {
            std::string name = de->d_name;
            if (name.rfind("ncprefix-", 0) != 0) continue;
            if (name.find(".tmp") != std::string::npos) unlinkat(dirfd(dir), de->d_name, 0);
            else if (name.size() > 6 && name.compare(name.size() - 6, 6, ".ncpre") == 0)
                scan_one(dirfd(dir), de->d_name);
        }
        closedir(dir);
        std::vector<std::pair<u64, std::string>> order;
        for (const auto& kv : entries) order.push_back({kv.second.mtime, kv.first});
        std::sort(order.begin(), order.end());
        for (const auto& v : order) entries[v.second].lru = ++next_lru;
        while (total_bytes > cfg.max_bytes && evict_one()) {}
        initialized = total_bytes <= cfg.max_bytes;
        return initialized;
    }
    Attempt open_tmp(Writer& w) {
        if (w.direct && cfg.test_inject_direct_einval) return Attempt::DirectEinval;
        w.tmp.path = w.final_path + ".tmp." + std::to_string(getpid()) + "." + std::to_string(++tmp_seq);
        w.tmp.fd.fd = open(w.tmp.path.c_str(), O_CREAT | O_EXCL | O_WRONLY | (w.direct ? O_DIRECT : 0), 0600);
        return w.tmp.fd.fd < 0 ? io_error(w.direct) : Attempt::Ok;
    }
    // upto is a multiple of HEADER_BYTES or the end of the payload.
    Attempt write_payload(Writer& w, u64 upto, const StreamWriteCallback& cb) {
        while (w.pos < upto) {
            size_t valid = static_cast<size_t>(std::min<u64>(CHUNK, upto - w.pos));
            size_t io = w.direct ? (valid + HEADER_BYTES - 1) & ~(HEADER_BYTES - 1) : valid;
            auto* b = static_cast<uint8_t*>(bounce[w.chunk++ & 1]);
            std::memset(b + valid, 0, io - valid);
            size_t done = 0;
            while (done < valid) {
                u64 at = w.pos + done;
                size_t n = valid - done;
                if (at < w.m.stream_payload_offset) {
                    n = static_cast<size_t>(std::min<u64>(n, w.m.stream_payload_offset - at));
                    std::memcpy(b + done, w.encoded.data() + at, n);
                } else {
                    if (!cb(at - w.m.stream_payload_offset, b + done, n)) return Attempt::Error;
                }
                done += n;
            }
            w.crc.update(b, valid);
            if (!write_exact(w.tmp.fd.fd, b, io, HEADER_BYTES + w.pos)) return io_error(w.direct);
            w.pos += valid;
        }
        return Attempt::Ok;
    }
    Attempt publish_tmp(Writer& w) {
        Header h = make_header(w.m);
        h.payload_crc32 = w.crc.finish(); h.header_crc32 = compute_header_crc32(h);
        if (ftruncate(w.tmp.fd.fd, static_cast<off_t>(w.m.payload_bytes + HEADER_BYTES)) != 0 ||
            !write_exact(w.tmp.fd.fd, &h, sizeof(h), 0)) return io_error(w.direct);
        if (fsync(w.tmp.fd.fd) != 0 || !w.tmp.fd.close()) return Attempt::Error;
        if (rename(w.tmp.path.c_str(), w.final_path.c_str()) != 0) return Attempt::Error;
        w.tmp.path.clear();
        return sync_directory(cfg.directory) ? Attempt::Ok : Attempt::Error;
    }
    std::unique_ptr<Writer> make_writer(const Metadata& m, const Snapshot& s, bool direct) {
        auto w = std::make_unique<Writer>();
        w->m = m; w->encoded = encode_metadata(m, s); w->final_path = path_for(cfg, m); w->direct = direct;
        return w;
    }
    Metadata describe(const Snapshot& s) const {
        Metadata m{};
        m.model_config_hash = cfg.model_config_hash; m.numeric_mode_tag = cfg.numeric_mode_tag;
        m.rank = cfg.rank; m.world = cfg.world; m.num_layers = cfg.num_layers;
        m.kv_page_bytes = cfg.kv_page_bytes; m.idx_page_bytes = cfg.idx_page_bytes;
        m.conv_bytes = cfg.conv_bytes; m.ssm_bytes = cfg.ssm_bytes; m.hidden_bytes = cfg.hidden_bytes;
        m.num_tokens = s.tokens.size(); m.num_pages = s.num_pages;
        m.token_seq_hash = hash_tokens(s.tokens); m.image_span_count = s.image_spans.size();
        m.image_span_hash = hash_image_spans(s.image_spans); m.mtp_valid = s.mtp_valid ? 1 : 0;
        if (!derive(m)) m.payload_bytes = 0;
        return m;
    }
    bool can_take(const Snapshot& s, const Metadata& m) {
        if (s.tokens.empty() || s.tokens.size() < cfg.min_tokens || !s.num_pages ||
            s.image_spans.size() > UINT32_MAX || !valid_spans(s.image_spans, s.tokens.size())) return false;
        if (!m.payload_bytes || !m.num_layers || !m.world || m.rank >= m.world ||
            m.payload_bytes + HEADER_BYTES > cfg.max_bytes) return false;
        struct statvfs sv{};
        if (statvfs(cfg.directory.c_str(), &sv) != 0) return false;
        u64 unit = sv.f_frsize ? sv.f_frsize : sv.f_bsize;
        if (!unit) return false;
        u64 avail = sv.f_bavail > UINT64_MAX / unit ? UINT64_MAX : sv.f_bavail * unit;
        u64 file_bytes = m.payload_bytes + HEADER_BYTES;
        if (avail < cfg.min_free_bytes || file_bytes > avail - cfg.min_free_bytes) return false;
        return ensure_bounce();
    }
    void add_entry(const Metadata& m, const std::string& path, const Snapshot& s) {
        const std::string key = filename_for(m);
        auto old = entries.find(key);
        if (old != entries.end()) total_bytes -= old->second.bytes;
        Entry e;
        e.meta = m; e.path = path; e.tokens = s.tokens; e.spans = s.image_spans;
        e.bytes = m.payload_bytes + HEADER_BYTES; e.lru = ++next_lru;
        struct stat st{};
        if (stat(path.c_str(), &st) == 0)
            e.mtime = static_cast<u64>(st.st_mtim.tv_sec) * 1000000000ULL + st.st_mtim.tv_nsec;
        total_bytes += e.bytes;
        entries[key] = std::move(e);
    }
    bool save(const Snapshot& s, const StreamWriteCallback& cb, LookupResult* saved) {
        const Metadata m = describe(s);
        if (!cb || !can_take(s, m)) return false;
        u64 file_bytes = m.payload_bytes + HEADER_BYTES;
        std::string key = filename_for(m);
        u64 old_bytes = entries.count(key) ? entries[key].bytes : 0;
        while (total_bytes - old_bytes > cfg.max_bytes - file_bytes) {
            if (!evict_one(key)) return false;
        }
        Attempt result = Attempt::Error;
        for (bool direct : {true, false}) {
            auto w = make_writer(m, s, direct);
            result = open_tmp(*w);
            if (result == Attempt::Ok) result = write_payload(*w, m.payload_bytes, cb);
            if (result == Attempt::Ok) result = publish_tmp(*w);
            if (result == Attempt::DirectEinval && direct) { ++fallbacks; continue; }
            last_direct = result == Attempt::Ok && direct;
            break;
        }
        if (result != Attempt::Ok) return false;
        add_entry(m, path_for(cfg, m), s);
        if (saved) *saved = LookupResult{true, path_for(cfg, m), m};
        return true;
    }
    bool write_save(u64 upto, const StreamWriteCallback& cb) {
        if (!saving || !cb) return false;
        upto = upto >= saving->m.payload_bytes ? saving->m.payload_bytes : upto & ~static_cast<u64>(HEADER_BYTES - 1);
        Attempt result = saving->tmp.fd.fd < 0 ? open_tmp(*saving) : Attempt::Ok;
        if (result == Attempt::Ok) result = write_payload(*saving, upto, cb);
        if (result == Attempt::DirectEinval) { // Once more from the start, without O_DIRECT.
            ++fallbacks;
            saving = make_writer(saving->m, saving_text, false);
            result = open_tmp(*saving);
            if (result == Attempt::Ok) result = write_payload(*saving, upto, cb);
        }
        return result == Attempt::Ok;
    }
    bool end_save(bool keep) {
        const auto w = std::move(saving); // Its end deletes a file that is not published below.
        const Snapshot text = std::move(saving_text);
        saving_text = {};
        if (!keep) return true;
        if (!w || w->tmp.fd.fd < 0 || w->pos != w->m.payload_bytes) return false;
        if (publish_tmp(*w) != Attempt::Ok) {
            if (w->tmp.path.empty()) unlink(w->final_path.c_str()); // It already had its final name.
            return false;
        }
        last_direct = w->direct;
        add_entry(w->m, w->final_path, text);
        return true;
    }
    std::map<std::string, Entry>::iterator find(const Metadata& key) {
        auto best = entries.end();
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            const Metadata& m = it->second.meta;
            if (!identity_matches(m, cfg) ||
                std::tie(m.model_config_hash, m.numeric_mode_tag, m.world, m.num_layers,
                    m.kv_page_bytes, m.idx_page_bytes, m.num_tokens, m.num_pages,
                    m.token_seq_hash, m.image_span_count, m.image_span_hash, m.mtp_valid) !=
                std::tie(key.model_config_hash, key.numeric_mode_tag, key.world, key.num_layers,
                    key.kv_page_bytes, key.idx_page_bytes, key.num_tokens, key.num_pages,
                    key.token_seq_hash, key.image_span_count, key.image_span_hash, key.mtp_valid)) continue;
            if (best == entries.end() || it->second.lru > best->second.lru) best = it;
        }
        return best;
    }
    bool drop(const Metadata& key) {
        auto it = find(key);
        return it == entries.end() || erase_key(it->first);
    }
    Attempt load_attempt(const Entry& e, const std::vector<uint8_t>& encoded,
                         const StreamReadCallback& cb, bool direct) {
        if (direct && cfg.test_inject_direct_einval) return Attempt::DirectEinval;
        Fd f{open(e.path.c_str(), O_RDONLY | O_NOFOLLOW | (direct ? O_DIRECT : 0))};
        if (f.fd < 0) return io_error(direct);
        struct stat st{};
        Header h{};
        if (fstat(f.fd, &st) != 0) return Attempt::Error;
        if (!S_ISREG(st.st_mode) || static_cast<u64>(st.st_size) != e.bytes) return Attempt::Corrupt;
        if (!read_exact(f.fd, &h, sizeof(h), 0)) return direct && errno == EINVAL ?
            Attempt::DirectEinval : Attempt::Corrupt;
        bool good = false;
        Metadata m = from_header(h, &good);
        if (!valid_header(h) || !good || !same_meta(m, e.meta) || !identity_matches(m, cfg))
            return Attempt::Corrupt;
        Crc crc;
        u64 pos = 0;
        size_t chunk = 0;
        while (pos < e.meta.payload_bytes) {
            size_t valid = static_cast<size_t>(std::min<u64>(CHUNK, e.meta.payload_bytes - pos));
            size_t io = direct ? (valid + HEADER_BYTES - 1) & ~(HEADER_BYTES - 1) : valid;
            auto* b = static_cast<uint8_t*>(bounce[chunk++ & 1]);
            if (direct) {
                size_t got = 0;
                while (got < valid) {
                    size_t rem = io - got;
                    ssize_t n;
                    do { n = pread(f.fd, b + got, rem, static_cast<off_t>(HEADER_BYTES + pos + got)); } while (n < 0 && errno == EINTR);
                    if (n < 0) return io_error(direct);
                    if (n == 0) return Attempt::Corrupt;
                    got += static_cast<size_t>(n);
                }
            } else if (!read_exact(f.fd, b, valid, HEADER_BYTES + pos)) return Attempt::Corrupt;
            size_t done = 0;
            while (done < valid) {
                u64 at = pos + done;
                size_t n = valid - done;
                if (at < e.meta.stream_payload_offset) {
                    n = static_cast<size_t>(std::min<u64>(n, e.meta.stream_payload_offset - at));
                    if (std::memcmp(b + done, encoded.data() + at, n) != 0) return Attempt::Corrupt;
                } else if (!cb(at - e.meta.stream_payload_offset, b + done, n)) return Attempt::Error;
                done += n;
            }
            crc.update(b, valid);
            pos += valid;
        }
        return crc.finish() == h.payload_crc32 ? Attempt::Ok : Attempt::Corrupt;
    }
    bool load(const LookupResult& hit, const StreamReadCallback& cb) {
        if (!hit.found || !cb) return false;
        std::string key = filename_for(hit.metadata);
        auto it = entries.find(key);
        if (it == entries.end() || hit.path != it->second.path || !same_meta(hit.metadata, it->second.meta) ||
            !ensure_bounce()) return false;
        std::vector<uint8_t> encoded = encode_metadata(it->second.meta,
            Snapshot{it->second.tokens, it->second.spans, it->second.meta.num_pages,
                     it->second.meta.mtp_valid != 0});
        Attempt result = Attempt::Error;
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool direct = attempt == 0;
            result = load_attempt(it->second, encoded, cb, direct);
            if (result == Attempt::DirectEinval && direct) { ++fallbacks; continue; }
            last_direct = result == Attempt::Ok && direct;
            break;
        }
        if (result == Attempt::Corrupt) erase_key(key);
        return result == Attempt::Ok;
    }
};
Cache::Cache(Config config) : impl_(std::make_unique<Impl>(std::move(config))) {}
Cache::~Cache() = default;
bool Cache::enabled() const { return !impl_->cfg.directory.empty(); }
bool Cache::startup() {
    if (!enabled()) return true;
    std::lock_guard<std::mutex> lock(impl_->mu);
    try { return impl_->rescan(); } catch (...) { return false; }
}
bool Cache::scan() { return startup(); }
bool Cache::prepare_buffers(const std::function<bool(void*, size_t)>& pin, std::function<void(void*)> unpin) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->ensure_bounce()) return false;
    impl_->unpin = std::move(unpin);
    for (size_t i = 0; i < impl_->bounce.size(); ++i) {
        if (impl_->pinned[i]) continue;
        std::memset(impl_->bounce[i], 0, BOUNCE_BYTES);
        impl_->pinned[i] = pin(impl_->bounce[i], BOUNCE_BYTES);
    }
    return true;
}
LookupResult Cache::longest_prefix(const Snapshot& request) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    try {
        if (!enabled()) return {};
        if (!impl_->initialized && !impl_->rescan()) return {};
        if (!valid_spans(request.image_spans, request.tokens.size())) return {};
        auto best = impl_->entries.end();
        for (auto it = impl_->entries.begin(); it != impl_->entries.end(); ++it) {
            const Entry& e = it->second;
            u64 n = e.meta.num_tokens;
            if (n < impl_->cfg.min_tokens || n > request.tokens.size() ||
                (best != impl_->entries.end() && n <= best->second.meta.num_tokens) ||
                !std::equal(e.tokens.begin(), e.tokens.end(), request.tokens.begin())) continue;
            std::vector<ImageSpan> prefix;
            bool matches = true;
            for (const auto& s : request.image_spans) {
                if (s.start_pos < n) {
                    if (s.end_pos > n) { matches = false; break; }
                    prefix.push_back(s);
                }
            }
            if (matches && prefix == e.spans) best = it;
        }
        if (best == impl_->entries.end()) return {};
        best->second.lru = ++impl_->next_lru;
        utimensat(AT_FDCWD, best->second.path.c_str(), nullptr, 0);
        return LookupResult{true, best->second.path, best->second.meta};
    } catch (...) { return {}; }
}
LookupResult Cache::exact(const Metadata& key) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    try {
        if (!enabled() || (!impl_->initialized && !impl_->rescan())) return {};
        auto best = impl_->find(key);
        if (best == impl_->entries.end()) return {};
        best->second.lru = ++impl_->next_lru;
        utimensat(AT_FDCWD, best->second.path.c_str(), nullptr, 0);
        return LookupResult{true, best->second.path, best->second.meta};
    } catch (...) { return {}; }
}
bool Cache::save(const Snapshot& s, const StreamWriteCallback& cb, LookupResult* saved) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    try {
        if (!enabled() || (!impl_->initialized && !impl_->rescan())) return false;
        return impl_->save(s, cb, saved);
    } catch (...) { return false; }
}
bool Cache::load(const LookupResult& hit, const StreamReadCallback& cb) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    try {
        if (!enabled() || (!impl_->initialized && !impl_->rescan())) return false;
        return impl_->load(hit, cb);
    } catch (...) { return false; }
}
bool Cache::invalidate(const LookupResult& hit) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    try {
        if (!enabled() || (!impl_->initialized && !impl_->rescan()) || !hit.found) return false;
        auto it = impl_->entries.find(filename_for(hit.metadata));
        return it != impl_->entries.end() && hit.path == it->second.path && impl_->erase_key(it->first);
    } catch (...) { return false; }
}
Metadata Cache::describe(const Snapshot& s) const { return impl_->describe(s); }
bool Cache::begin_save(const Snapshot& s) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    try {
        if (!enabled() || (!impl_->initialized && !impl_->rescan()) || impl_->saving) return false;
        const Metadata m = impl_->describe(s);
        if (!impl_->can_take(s, m)) return false;
        impl_->saving_text = s;
        impl_->saving = impl_->make_writer(m, s, true);
        return true;
    } catch (...) { return false; }
}
bool Cache::write_save(u64 upto, const StreamWriteCallback& cb) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    try { return impl_->write_save(upto, cb); } catch (...) { return false; }
}
bool Cache::end_save(bool keep) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    try { return impl_->end_save(keep); } catch (...) { return false; }
}
LookupResult Cache::stored_in(const std::vector<int32_t>& tokens, const std::vector<ImageSpan>& spans,
                              bool mtp_valid, bool or_longer) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    LookupResult best{};
    std::vector<ImageSpan> of_file, of_tokens;
    for (const auto& kv : impl_->entries) {
        const Entry& e = kv.second;
        const u64 n = e.meta.num_tokens, len = tokens.size(), common = std::min(n, len);
        if ((n > len && !or_longer) || (n != len && !should_skip_save(common, std::max(n, len), impl_->cfg.min_delta)) ||
            (best.found && n <= best.metadata.num_tokens) || (e.meta.mtp_valid != 0) != mtp_valid ||
            !std::equal(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(common), e.tokens.begin()) ||
            !spans_before(e.spans, common, of_file) || !spans_before(spans, common, of_tokens) ||
            of_file != of_tokens) continue;
        best = LookupResult{true, e.path, e.meta};
    }
    return best;
}
void Cache::rely_on(const LookupResult& hit, const Snapshot& s) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto it = hit.found ? impl_->find(hit.metadata) : impl_->entries.end();
    if (it == impl_->entries.end()) return;
    auto& all = it->second.reliances;
    if (all.size() >= MAX_RELIANCES) return;
    // An earlier state of the same conversation is replaced.
    all.erase(std::remove_if(all.begin(), all.end(), [&](const Reliance& r) { return contains(s, r); }), all.end());
    all.push_back(reliance_of(s.tokens, s.image_spans));
    // On a file system without attributes it is known until the next start only.
    (void)setxattr(it->second.path.c_str(), RELIANCE_ATTR, all.data(), all.size() * sizeof(Reliance), 0);
}
bool Cache::others_rely_on(const LookupResult& hit, const Snapshot& s) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    auto it = hit.found ? impl_->find(hit.metadata) : impl_->entries.end();
    if (it == impl_->entries.end()) return false;
    const auto& all = it->second.reliances;
    return all.size() >= MAX_RELIANCES ||
        !std::all_of(all.begin(), all.end(), [&](const Reliance& r) { return contains(s, r); });
}
LookupResult Cache::over_limit(const Metadata& keep) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->total_bytes <= impl_->cfg.max_bytes) return {};
    const auto kept = impl_->find(keep);
    const Entry* oldest = nullptr;
    for (auto it = impl_->entries.begin(); it != impl_->entries.end(); ++it)
        if (it != kept && (!oldest || it->second.lru < oldest->lru)) oldest = &it->second;
    return oldest ? LookupResult{true, oldest->path, oldest->meta} : LookupResult{};
}
std::vector<Metadata> Cache::keys() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::vector<Metadata> out;
    for (const auto& kv : impl_->entries) out.push_back(kv.second.meta);
    return out;
}
bool Cache::has(const Metadata& key) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->find(key) != impl_->entries.end();
}
bool Cache::drop(const Metadata& key) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->drop(key);
}
bool Cache::keep_only(const std::vector<Metadata>& keys) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::vector<std::string> kept;
    for (const Metadata& key : keys) {
        auto it = impl_->find(key);
        if (it != impl_->entries.end()) kept.push_back(it->first);
    }
    bool ok = true;
    for (auto it = impl_->entries.begin(); it != impl_->entries.end();) {
        const std::string name = (it++)->first;
        if (std::find(kept.begin(), kept.end(), name) == kept.end()) ok = impl_->erase_key(name) && ok;
    }
    return ok;
}
u64 Cache::direct_io_fallbacks() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->fallbacks;
}
bool Cache::last_io_was_direct() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->last_direct;
}
} // namespace nc::nvme_prefix
