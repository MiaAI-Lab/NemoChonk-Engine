#undef NDEBUG
#include "nc_nvme_idle.h"
#include "nc_prefill_chunk.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <sys/xattr.h>
#include <unistd.h>

using namespace nc::nvme_prefix;
namespace fs = std::filesystem;
using std::chrono::milliseconds;
using std::chrono::seconds;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

constexpr int WORLD = 4;
constexpr uint64_t PAGE = 3ULL << 20; // One page per conversation, so that a file takes a few pieces of 1 MiB.
const Clock::time_point T0 = Clock::time_point{} + std::chrono::hours(1);

std::vector<int32_t> text(size_t n, int seed) {
    std::vector<int32_t> t(n);
    for (size_t i = 0; i < n; ++i) t[i] = static_cast<int32_t>(i * 7 + static_cast<size_t>(seed) * 1000003);
    return t;
}
std::vector<int32_t> grown(std::vector<int32_t> t, size_t more, int seed) {
    const auto tail = text(more, seed);
    t.insert(t.end(), tail.begin(), tail.end());
    return t;
}
Snapshot snap(std::vector<int32_t> t) { return Snapshot{std::move(t), {}, 1, true}; }

// Four ranks with a store each, and rank 0's decisions. Only the network between them is left out.
struct Lane {
    fs::path root;
    Config cfg[WORLD];
    std::unique_ptr<Cache> cache[WORLD];
    std::unique_ptr<IdleStore> store;
    std::vector<std::string> log;
    int count[7] = {};
    int fail_rank = -1;            // This rank answers no to fail_op, after it has done it.
    RankOp fail_op = RankOp::Write;
    bool lost = false;             // lost_op reaches only ranks 0 and 1.
    RankOp lost_op = RankOp::Write;
    int silent_rank = -1;          // This rank does silent_op, and its answer does not arrive.
    RankOp silent_op = RankOp::Write;

    explicit Lane(uint64_t max_files = 100, uint64_t idle_s = 60) {
        std::string pattern = (fs::temp_directory_path() / "nc-nvme-idle-XXXXXX").string();
        CHECK(mkdtemp(pattern.data()) != nullptr);
        root = pattern;
        for (int r = 0; r < WORLD; ++r) {
            Config& c = cfg[r];
            c.directory = (root / std::to_string(r)).string();
            c.max_bytes = max_files * (PAGE + (1ULL << 20)); c.min_free_bytes = 0;
            c.rank = static_cast<uint32_t>(r); c.world = WORLD; c.num_layers = 1;
            c.kv_page_bytes = PAGE; c.conv_bytes = 3 + static_cast<uint64_t>(r); c.ssm_bytes = 5;
            c.idle_s = idle_s;
        }
        restart();
    }
    ~Lane() { store.reset(); fs::remove_all(root); }
    bool restart() {
        store.reset();
        for (int r = 0; r < WORLD; ++r) {
            cache[r] = std::make_unique<Cache>(cfg[r]);
            CHECK(cache[r]->startup());
        }
        store = std::make_unique<IdleStore>(*cache[0], cfg[0],
            [this](const RankCommand& c, std::string& no) { return run(c, no); },
            [this](const std::string& line) { log.push_back(line); });
        return store->start();
    }
    bool run(const RankCommand& c, std::string& no) {
        ++count[static_cast<int>(c.op)];
        const bool sent = !(lost && c.op == lost_op);
        bool own_ok = true, answered = true;
        std::string others;
        for (int r = 0; r < (sent ? WORLD : 2); ++r) {
            bool ok = cache[r] && run_on_rank(*cache[r], c, [r](uint64_t off, void* dst, size_t n) {
                std::memset(dst, static_cast<int>(off >> 20) + r, n);
                return true;
            });
            if (r == fail_rank && c.op == fail_op) ok = false;
            if (r == 0) own_ok = ok;
            else if (r == silent_rank && c.op == silent_op) answered = false;
            else if (!ok) others += " " + std::to_string(r);
        }
        return rank_result(sent, own_ok, others, answered, no) == RankResult::Done;
    }
    int ops(RankOp op) const { return count[static_cast<int>(op)]; }
    // One request from its admission to the end of its answer.
    void ask(int place, const std::vector<int32_t>& prompt, Clock::time_point end, int slot = 0) {
        store->use(slot, prompt, {});
        store->prompt_done(slot, place, snap(prompt));
        store->finished(slot, end);
    }
    void settle(Clock::time_point now) { for (int i = 0; i < 50; ++i) store->step(now, false); }
    // The number of files whose names contain `part`; it must be the same on every rank.
    int files(const char* part = ".ncpre") const {
        int n[WORLD] = {};
        for (int r = 0; r < WORLD; ++r)
            for (const auto& e : fs::directory_iterator(cfg[r].directory))
                n[r] += e.path().filename().string().find(part) != std::string::npos;
        for (int r = 1; r < WORLD; ++r) CHECK(n[r] == n[0]);
        return n[0];
    }
    bool has(const std::vector<int32_t>& t) const {
        const Metadata key = cache[0]->describe(snap(t));
        for (int r = 1; r < WORLD; ++r) CHECK(cache[r]->has(key) == cache[0]->has(key));
        return cache[0]->has(key);
    }
};

void test_stored_once_when_idle() {
    Lane l;
    const auto a = text(40000, 1);
    l.store->use(0, a, {});
    l.store->prompt_done(0, 5, snap(a));
    CHECK(!l.store->wait(T0));                    // In use by its own answer, however long that takes.
    l.settle(T0 + seconds(1000));
    CHECK(l.ops(RankOp::Begin) == 0);
    const auto end = T0 + seconds(1000);
    l.store->finished(0, end);
    l.settle(end + milliseconds(59999));
    CHECK(l.ops(RankOp::Begin) == 0 && l.files() == 0);
    l.ask(5, a, end + seconds(59));               // Used again: the time starts anew.
    l.settle(end + seconds(118));
    CHECK(l.ops(RankOp::Begin) == 0);
    for (int s = 119; s < 4000; ++s) l.settle(end + seconds(s));
    CHECK(l.ops(RankOp::Begin) == 1 && l.ops(RankOp::Publish) == 1 && l.files() == 1 && l.files("") == 1 && l.has(a));
    l.ask(5, a, end + seconds(5000));             // Unchanged: nothing to store.
    l.settle(end + seconds(6000));
    CHECK(l.ops(RankOp::Begin) == 1 && l.log.empty() && !l.store->wait(end + seconds(6000)));
    // The files are readable on every rank.
    for (int r = 0; r < WORLD; ++r) {
        const auto hit = l.cache[r]->exact(l.cache[0]->describe(snap(a)));
        CHECK(l.cache[r]->load(hit, [r](uint64_t off, const void* src, size_t n) {
            const auto* p = static_cast<const uint8_t*>(src);
            return n == 0 || p[0] == static_cast<uint8_t>((off >> 20) + static_cast<uint64_t>(r));
        }));
    }
    // Too short to be stored.
    l.ask(6, text(32767, 9), end + seconds(6000));
    l.settle(end + seconds(9000));
    CHECK(l.ops(RankOp::Begin) == 1);
}

void test_stored_text_starts_the_next_request() {
    const auto prompt = text(40000, 1);
    const std::vector<int32_t> thinking = text(500, 2), answer = text(300, 3), question = text(20, 4);
    // Thinking on: the next request leaves the thinking text out. Thinking off: the web server adds an empty block of two
    // tokens to this request only.
    for (int suffix : {0, 2}) {
        Lane l;
        auto sent = grown(prompt, static_cast<size_t>(suffix), 5);
        const size_t len = stored_prompt_len(sent.size(), suffix, false);
        l.store->use(0, sent, {});
        l.store->prompt_done(0, 0, snap({sent.begin(), sent.begin() + static_cast<std::ptrdiff_t>(len)}));
        l.store->finished(0, T0);
        l.settle(T0 + seconds(60));
        auto next = prompt;
        next.insert(next.end(), answer.begin(), answer.end());
        next.insert(next.end(), question.begin(), question.end());
        const auto hit = l.cache[0]->longest_prefix(snap(next));
        CHECK(hit.found && hit.metadata.num_tokens == prompt.size());
    }
    CHECK(stored_prompt_len(100, 2, true) == 100); // With a picture the server does not say what it added.
    CHECK(stored_prompt_len(2, 2, false) == 2);
}

void test_wait() {
    Lane l;
    CHECK(!l.store->wait(T0));
    l.ask(1, text(40000, 1), T0 + seconds(20));
    l.ask(2, text(40000, 2), T0 + seconds(5));
    CHECK(l.store->wait(T0 + seconds(30)) == Clock::duration(seconds(35)));
    CHECK(l.store->wait(T0 + seconds(70)) == Clock::duration::zero());
    l.store->step(T0 + seconds(70), false);
    CHECK(l.store->wait(T0 + seconds(70)) == Clock::duration::zero()); // Being stored.
    l.settle(T0 + seconds(70));
    CHECK(l.has(text(40000, 2)));
    CHECK(l.store->wait(T0 + seconds(71)) == Clock::duration(seconds(9)));
    l.settle(T0 + seconds(80));
    CHECK(!l.store->wait(T0 + seconds(81)));
}

void test_rate() {
    Config c;
    c.directory = "/nonexistent"; c.world = 1; c.num_layers = 1; c.idle_s = 60;
    c.kv_page_bytes = 4000000000ULL; c.conv_bytes = c.ssm_bytes = 1;
    CHECK(c.busy_mbps == 64);
    Cache cache(c); // Only names the file: the commands below write nothing.
    for (int step_ms : {5, 35, 55, 400, 2600}) {
        uint64_t written = 0;
        IdleStore store(cache, c, [&](const RankCommand& cmd, std::string&) {
            if (cmd.op == RankOp::Write) written = cmd.upto;
            return true;
        }, [](const std::string&) {});
        store.prompt_done(0, 0, snap(text(40000, 1)));
        store.finished(0, T0 - seconds(60));
        store.step(T0, true);
        uint64_t before = 0;
        auto t = T0;
        while (t < T0 + seconds(20)) {
            t += milliseconds(step_ms);
            store.step(t, true);
            const auto us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t - T0).count());
            CHECK(written <= 64 * us && written - before <= STORE_BUSY_MAX_PIECE);
            CHECK(written == before || written - before >= STORE_BUSY_MIN_PIECE);
            before = written;
        }
        CHECK(written > (step_ms <= 400 ? 1200000000ULL : 400000000ULL)); // 1280 MB are allowed.
        for (int i = 1; i <= 100; ++i) { // Without requests: a piece each time, although no time passes.
            store.step(t, false);
            CHECK(written == before + static_cast<uint64_t>(i) * BOUNCE_BYTES);
        }
    }
    CHECK(store_piece(true, 0, seconds(100)) == 0);
}

void test_stop() {
    Lane l;
    const auto a = text(40000, 1), b = text(40000, 2);
    l.ask(1, a, T0);
    auto t = T0 + seconds(60);
    l.store->step(t, true);
    l.store->step(t += milliseconds(20), true);
    CHECK(l.files(".tmp") == 1 && l.files() == 1); // The name of the unfinished file contains both.
    l.store->use(3, b, {});                        // Another conversation does not stop it.
    CHECK(l.ops(RankOp::Abort) == 0);
    l.store->use(0, grown(a, 100, 7), {});
    CHECK(l.ops(RankOp::Abort) == 1 && l.files("") == 0);
    l.settle(t + seconds(500));
    CHECK(l.ops(RankOp::Begin) == 1);
    l.store->finished(0, t + seconds(500));        // That request ended before its prompt was read.
    l.settle(t + seconds(560));
    CHECK(l.has(a) && l.files("") == 1);

    // The memory is needed for others.
    l.ask(2, b, t);
    l.store->step(t + seconds(600), true);
    l.store->step(t + milliseconds(600020), true);
    l.store->dropped(2);
    CHECK(l.ops(RankOp::Abort) == 2 && !l.has(b) && l.files("") == 1 && !l.store->wait(t));

    // The process ends in the middle.
    const pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        l.ask(2, b, t);
        l.store->step(t + seconds(700), true);
        l.store->step(t + milliseconds(700020), true);
        _exit(0);
    }
    int status = 1;
    CHECK(waitpid(child, &status, 0) == child && status == 0);
    CHECK(l.files(".tmp") == 1);
    CHECK(l.restart() && l.files(".tmp") == 0 && l.files("") == 1 && l.has(a) && !l.has(b));
}

void test_drop_order() {
    Lane l;
    const auto s1 = text(100000, 1), s2 = text(100000, 2), s3 = text(99000, 3), u1 = text(100000, 4), u2 = text(100000, 5);
    for (const auto& t : {s1, s2, s3}) l.ask(0, t, T0), l.settle(T0 + seconds(60)), l.store->dropped(0);
    CHECK(l.files() == 3);
    // The third was used once more since: its file is 1,000 tokens shorter. The two that are not stored are the oldest.
    const std::vector<std::vector<int32_t>> memory = {u1, s1, u2, s2, grown(s3, 1000, 6)};
    const uint64_t lru[] = {1, 5, 2, 4, 3};
    std::vector<nc::PrefixEvictCandidate> all;
    for (size_t i = 0; i < memory.size(); ++i)
        all.push_back({static_cast<int>(memory[i].size()), lru[i], 400, false,
                       l.cache[0]->stored_in(memory[i], {}, true, true).found});
    const std::vector<int> expected = {4, 3, 1, 0, 2};
    for (int way = 0; way < 3; ++way) {
        auto cands = all;
        for (int e : expected) {
            const int victim = way == 2 ? nc::choose_load_place(cands)
                                        : nc::choose_prefix_eviction_victim(cands, way == 0);
            CHECK(victim == e);
            cands[static_cast<size_t>(victim)].is_protected = true;
        }
        CHECK((way == 2 ? nc::choose_load_place(cands) : nc::choose_prefix_eviction_victim(cands, way == 0)) == -1);
    }
    auto cands = all;
    cands[2].len = 0;
    CHECK(nc::choose_load_place(cands) == 2);       // An empty place first.
    for (auto& c : all) c.stored = false;           // Without the setting: the one unused for longest.
    CHECK(nc::choose_load_place(all) == 0);
    // The checkpoint at the last turn boundary goes with its conversation, a system prompt that others share does not.
    const auto part = [&](size_t n) { return std::vector<int32_t>(s1.begin(), s1.begin() + static_cast<std::ptrdiff_t>(n)); };
    CHECK(l.cache[0]->stored_in(part(99500), {}, true, true).found && !l.cache[0]->stored_in(part(99500), {}, true).found);
    CHECK(!l.cache[0]->stored_in(part(9000), {}, true, true).found);
    CHECK(!l.cache[0]->stored_in(grown(s1, 32768, 8), {}, true, true).found);
}

void test_missing_or_damaged_file() {
    for (bool missing : {true, false}) {
        Lane l;
        const auto a = text(40000, 1);
        l.ask(0, a, T0);
        l.settle(T0 + seconds(60));
        const Metadata key = l.cache[0]->describe(snap(a));
        CHECK(l.files() == 1 && l.store->usable(key));
        if (missing) {
            CHECK(l.cache[2]->drop(key));
            CHECK(!l.store->usable(key));
        } else {
            const auto hit = l.cache[2]->exact(key);
            std::fstream f(hit.path, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(2000000); f.put('x'); f.close();
            CHECK(!l.cache[2]->load(hit, [](uint64_t, const void*, size_t) { return true; }));
            l.store->unreadable(key, " 2");
        }
        CHECK(l.files("") == 0 && l.log.size() == 1);
        l.settle(T0 + seconds(200)); // Still in memory, so it is stored again.
        CHECK(l.files() == 1 && l.has(a));
    }
}

void test_refusal_and_failed_write() {
    const auto a = text(40000, 1);
    for (int way = 0; way < 4; ++way) {
        Lane l;
        if (way == 0) { l.cfg[2].min_free_bytes = UINT64_MAX; l.restart(); }
        else { l.fail_rank = way == 3 ? 0 : 2; l.fail_op = way == 2 ? RankOp::Publish : RankOp::Write; }
        l.ask(0, a, T0);
        l.settle(T0 + seconds(60));
        CHECK(l.files("") == 0 && l.ops(RankOp::Begin) == 1 && l.log.size() == 1);
        CHECK(l.log[0].find(way == 3 ? "rank 0;" : "rank 2;") != std::string::npos);
        if (way == 0) CHECK(l.ops(RankOp::Write) == 0);
        // Also not after its next turn, which would be due before.
        l.ask(1, grown(a, 100, 2), T0 + seconds(100));
        l.settle(T0 + seconds(60) + STORE_RETRY - milliseconds(1));
        CHECK(l.ops(RankOp::Begin) == 1 && l.files("") == 0 && l.log.size() == 1);
        l.settle(T0 + seconds(60) + STORE_RETRY);
        CHECK(l.ops(RankOp::Begin) == 2 && l.log.size() == 2);
        if (way == 0) continue;
        l.fail_rank = -1;
        l.settle(T0 + seconds(60) + 2 * STORE_RETRY);
        CHECK(l.files() == 1 && l.has(grown(a, 100, 2)));
    }
}

void test_grown_conversation() {
    const auto a = text(40000, 1), a2 = grown(a, 32768, 2), b = grown(a, 500, 3);
    const auto first = [&](Lane& l) { l.ask(0, a, T0); l.settle(T0 + seconds(60)); CHECK(l.has(a)); };
    { // Only the longer file is left. Also when the earlier state was dropped before the prompt was read.
        for (bool dropped : {false, true}) {
            Lane l; first(l);
            l.store->use(0, a2, {});
            if (dropped) l.store->dropped(0);
            l.store->prompt_done(0, 1, snap(a2));
            l.store->finished(0, T0 + seconds(100));
            CHECK(l.has(a));
            l.settle(T0 + seconds(160));
            CHECK(l.has(a2) && !l.has(a) && l.files("") == 1);
        }
    }
    { // The new file failed.
        Lane l; first(l);
        l.fail_rank = 3; l.fail_op = RankOp::Publish;
        l.ask(1, a2, T0 + seconds(100));
        l.settle(T0 + seconds(160));
        CHECK(!l.has(a2) && l.has(a) && l.files("") == 1);
    }
    { // After a restart the conversation is loaded from the older file.
        Lane l; first(l);
        CHECK(l.restart());
        l.store->use(4, a2, {});
        l.store->loaded(4, 7, snap(a), l.cache[0]->longest_prefix(snap(a2)));
        l.store->prompt_done(4, 1, snap(a2));
        l.store->finished(4, T0);
        l.settle(T0 + seconds(60));
        CHECK(l.has(a2) && !l.has(a) && l.files("") == 1);
    }
    for (bool answered : {false, true}) { // A second conversation in memory starts with it.
        Lane l; first(l);
        l.store->use(1, b, {});
        l.ask(1, a2, T0 + seconds(100));
        if (answered) l.store->prompt_done(1, 2, snap(b)), l.store->finished(1, T0 + seconds(150));
        l.settle(T0 + seconds(160));
        CHECK(l.has(a2) && l.has(a));
    }
    { // A conversation that never was in this file is stored: the file is not its own.
        Lane l; first(l);
        l.store->dropped(0);
        l.ask(1, a2, T0 + seconds(100));
        l.settle(T0 + seconds(160));
        CHECK(l.has(a2) && l.has(a));
    }
    for (bool restart : {false, true}) { // A second one was not stored because of it, and is no longer in memory.
        Lane l; first(l);
        l.store->use(1, b, {}); l.store->use(2, a2, {});
        l.store->prompt_done(1, 1, snap(b)); l.store->finished(1, T0 + seconds(100));
        l.settle(T0 + seconds(160));
        CHECK(l.files("") == 1);
        l.store->dropped(1);
        if (restart) {
            const auto hit = l.cache[0]->longest_prefix(snap(a2));
            if (setxattr(hit.path.c_str(), "user.test", "1", 1, 0) != 0) {
                std::puts("SKIP: the temporary folder has no file attributes");
                continue;
            }
            CHECK(l.restart());
            l.store->use(2, a2, {});
            l.store->loaded(2, 7, snap(a), hit);
        }
        l.store->prompt_done(2, 2, snap(a2)); l.store->finished(2, T0 + seconds(200));
        l.settle(T0 + seconds(260));
        CHECK(l.has(a2) && l.has(a));
    }
    { // A second one starts with it and is still being read. It was admitted after the longer one was read.
        for (bool cancelled : {false, true}) {
            Lane l; first(l);
            l.ask(1, a2, T0 + seconds(100));
            l.store->use(1, grown(a, 300000, 4), {});
            if (cancelled) l.store->finished(1, T0 + seconds(110));
            l.settle(T0 + seconds(160));
            CHECK(l.has(a2) && l.has(a) != cancelled);
        }
    }
    { // Loaded, asked the same once more, then grown.
        Lane l; first(l);
        CHECK(l.restart());
        l.store->use(4, a, {});
        l.store->loaded(4, 7, snap(a), l.cache[0]->longest_prefix(snap(a)));
        l.store->prompt_done(4, 7, snap(a)); l.store->finished(4, T0);
        l.settle(T0 + seconds(60));
        l.ask(1, a2, T0 + seconds(100)); l.settle(T0 + seconds(160));
        CHECK(l.has(a2) && !l.has(a) && l.files("") == 1);
    }
    { // Many short turns take only one of the places for those that rely on a file.
        Lane l; first(l);
        auto turn = a;
        for (int i = 1; i <= 40; ++i) {
            turn = grown(turn, 10, 100 + i);
            l.ask(i, turn, T0 + seconds(100 * i)); l.settle(T0 + seconds(100 * i + 60));
        }
        CHECK(l.ops(RankOp::Begin) == 1);
        l.ask(41, grown(turn, 32768, 4), T0 + seconds(5000)); l.settle(T0 + seconds(5060));
        CHECK(!l.has(a) && l.files("") == 1);
    }
    { // The same conversation was not stored because of it at an earlier turn: that does not keep it.
        Lane l; first(l);
        l.ask(1, b, T0 + seconds(100)); l.settle(T0 + seconds(160));
        const auto b2 = grown(b, 32768, 4);
        l.ask(2, b2, T0 + seconds(200)); l.settle(T0 + seconds(260));
        CHECK(l.has(b2) && !l.has(a) && l.files("") == 1);
    }
}

// Memory pressure takes the newest turn first, because it frees the most pages. The turn before is then stored.
void test_newest_turn_dropped() {
    const auto a = text(100000, 1), a2 = grown(a, 5000, 2), a3 = grown(a2, 5000, 3);
    for (int way = 0; way < 4; ++way) {
        Lane l;
        l.ask(0, a, T0); l.ask(1, a2, T0 + seconds(10));
        auto t = T0 + seconds(20);
        if (way == 1) {                             // In the middle of writing it.
            l.store->step(t = T0 + seconds(70), true);
            l.store->step(t += milliseconds(20), true);
            CHECK(l.files(".tmp") == 1);
        }
        if (way == 2) l.ask(2, a3, T0 + seconds(15)), l.store->dropped(2); // The last two turns, the newest first.
        if (way == 3) l.ask(2, a3, T0 + seconds(15));                      // The one in the middle first.
        l.store->dropped(1);
        if (way == 3) l.store->dropped(2);
        CHECK(l.files("") == 0 && l.store->wait(t).has_value());
        CHECK(l.store->wait(t) == Clock::duration(way == 0 ? seconds(50) : way == 1 ? seconds(0) : seconds(55)));
        l.settle(t + *l.store->wait(t));
        CHECK(l.has(a) && l.files("") == 1 && l.ops(RankOp::Publish) == 1);
        l.settle(t + seconds(4000));
        CHECK(l.ops(RankOp::Publish) == 1 && !l.store->wait(t + seconds(4000)));
        l.store->dropped(0);                        // No mark is left without its pages.
        l.settle(t + seconds(9000));
        CHECK(l.ops(RankOp::Begin) == (way == 1 ? 2 : 1));
    }
    { // Of two earlier turns the longer one is stored.
        Lane l;
        l.ask(0, a, T0); l.ask(1, a2, T0); l.ask(2, a3, T0);
        l.store->dropped(2); l.settle(T0 + seconds(500));
        CHECK(l.has(a2) && l.files("") == 1);
    }
    { // The newest turn is dropped while its answer is still being written.
        Lane l;
        l.ask(0, a, T0);
        l.store->use(1, a2, {}); l.store->prompt_done(1, 1, snap(a2)); l.store->dropped(1);
        CHECK(!l.store->wait(T0 + seconds(500)));
        l.store->finished(1, T0 + seconds(500));
        CHECK(l.store->wait(T0 + seconds(500)) == Clock::duration(seconds(60)));
        l.settle(T0 + seconds(560));
        CHECK(l.has(a));
    }
    { // The newest turn was stored: the turn before it is not stored as well, except when that file is lost.
        Lane l;
        l.ask(0, a, T0); l.ask(1, a2, T0); l.settle(T0 + seconds(60));
        CHECK(l.has(a2) && !l.has(a));
        l.store->dropped(1); l.settle(T0 + seconds(500));
        CHECK(l.files("") == 1 && l.ops(RankOp::Begin) == 1);
        l.store->unreadable(l.cache[0]->describe(snap(a2)), " 2"); l.settle(T0 + seconds(1000));
        CHECK(l.has(a) && l.files("") == 1);
    }
    for (bool dropped : {false, true}) { // The newest turn was stored and dropped, then the turn before goes on differently.
        Lane l;
        const auto d = grown(a, 8000, 4);
        l.ask(0, a, T0); l.ask(1, a2, T0); l.settle(T0 + seconds(60));
        l.store->dropped(1);
        l.ask(2, d, T0 + seconds(100));
        if (dropped) l.store->dropped(2);
        l.settle(T0 + seconds(500));
        CHECK(l.has(a2) && l.has(d) != dropped && l.has(a) == dropped && l.files("") == 2);
    }
    { // A state with the empty thinking block (two tokens more) and the same prompt again without it: both are stored,
      // and what continues without it does not delete the file with it.
        Lane l;
        const auto with = grown(a, 2, 4);
        l.ask(0, with, T0);
        l.store->use(0, with, {}); l.store->prompt_done(0, 1, snap(a)); l.store->finished(0, T0);
        l.settle(T0 + seconds(60));
        CHECK(l.has(with) && l.has(a));
        CHECK(l.restart());
        l.store->use(0, with, {});
        l.store->loaded(0, 0, snap(with), l.cache[0]->longest_prefix(snap(with)));
        l.store->prompt_done(0, 1, snap(a)); l.store->finished(0, T0 + seconds(100));
        l.store->dropped(0);
        l.ask(2, grown(a, 40000, 5), T0 + seconds(110)); l.settle(T0 + seconds(500));
        CHECK(l.has(with) && l.has(grown(a, 40000, 5)));
    }
    { // The turn before goes on from the file that the newest turn came from, so that file is deleted after the next one.
        Lane l;
        l.ask(5, a, T0); l.settle(T0 + seconds(60)); l.store->dropped(5);
        l.store->use(0, a2, {});
        l.ask(1, a2, T0 + seconds(100), 1);          // Read before the file was loaded for the other request.
        l.store->loaded(0, 5, snap(a), l.cache[0]->longest_prefix(snap(a2)));
        l.store->prompt_done(0, 1, snap(a2)); l.store->dropped(5);
        l.store->use(2, a3, {}); l.store->loaded(2, 5, snap(a), l.cache[0]->longest_prefix(snap(a3)));
        l.store->prompt_done(2, 2, snap(a3)); l.store->dropped(5);
        l.store->finished(0, T0 + seconds(100)); l.store->finished(2, T0 + seconds(100));
        l.store->dropped(2);
        l.ask(3, grown(a2, 40000, 6), T0 + seconds(110)); l.settle(T0 + seconds(500));
        CHECK(l.has(grown(a2, 40000, 6)) && !l.has(a) && l.files("") == 1);
    }
    { // The newest turn was not stored, but the file it was loaded from has more than the turn before it.
        Lane l;
        l.ask(5, a2, T0); l.settle(T0 + seconds(60)); l.store->dropped(5);
        const auto longer = grown(a2, 40000, 4);
        l.ask(0, a, T0 + seconds(100));
        l.store->use(1, longer, {});
        l.store->loaded(1, 5, snap(a2), l.cache[0]->longest_prefix(snap(longer)));
        l.store->prompt_done(1, 1, snap(longer)); l.store->finished(1, T0 + seconds(100));
        l.store->dropped(5); l.store->dropped(1); l.settle(T0 + seconds(500));
        CHECK(l.has(a2) && l.files("") == 1 && !l.store->wait(T0 + seconds(500)));
    }
    { // Asked again as it was, the turn before is a conversation of its own. A later one does not hold up its storing.
        Lane l;
        l.ask(0, a, T0);
        l.store->use(3, a2, {}); l.store->prompt_done(3, 1, snap(a2));
        l.ask(0, a, T0);
        l.store->step(T0 + seconds(60), true);
        l.store->step(T0 + milliseconds(60020), true);
        l.store->dropped(1);
        l.store->finished(3, T0 + seconds(61));
        CHECK(l.files(".tmp") == 1 && l.store->wait(T0 + seconds(61)) == Clock::duration::zero());
        l.settle(T0 + seconds(200));
        CHECK(l.has(a) && l.ops(RankOp::Abort) == 0);
    }
    { // The turn before was stored by itself since. Its file is still its own when the newest turn is dropped.
        Lane l;
        l.ask(0, a, T0); l.store->use(1, a2, {}); l.store->prompt_done(1, 1, snap(a2));
        l.ask(0, a, T0); l.settle(T0 + seconds(60));
        l.store->finished(1, T0 + seconds(60)); l.store->dropped(1); l.settle(T0 + seconds(200));
        CHECK(l.has(a) && l.ops(RankOp::Begin) == 1);
        l.ask(2, grown(a, 32768, 4), T0 + seconds(300)); l.settle(T0 + seconds(400));
        CHECK(!l.has(a) && l.files("") == 1);
    }
    for (int turns : {1, 2}) { // Also the waiting time after a refusal is taken over, and the file it was loaded from.
        Lane l;
        l.ask(5, a, T0); l.settle(T0 + seconds(60));
        l.ask(0, grown(a, 40000, 5), T0 + seconds(100));
        l.fail_rank = 2;
        if (turns == 1) l.settle(T0 + seconds(160));
        l.ask(1, grown(grown(a, 40000, 5), 10, 6), T0 + seconds(200));
        if (turns == 2) l.settle(T0 + seconds(260));
        l.fail_rank = -1;
        l.store->dropped(5); l.store->dropped(1);
        l.settle(T0 + seconds(600));
        CHECK(l.ops(RankOp::Begin) == 2 && l.has(a));
        l.settle(T0 + seconds(2000));
        CHECK(l.has(grown(a, 40000, 5)) && !l.has(a) && l.files("") == 1);
    }
    { // Two requests with the same prompt: the second is read when the first is being stored.
        Lane l;
        l.store->use(1, a, {});
        l.ask(0, a, T0);
        l.store->finished(1, T0);
        l.store->step(T0 + seconds(60), true);
        l.store->step(T0 + milliseconds(60020), true);
        CHECK(l.files(".tmp") == 1);
        l.store->prompt_done(1, 0, snap(a));
        CHECK(l.ops(RankOp::Abort) == 1 && l.files("") == 0);
    }
}

// The state after an answer is marked too, under the least size of a prompt.
void test_reply_crosses_least_size() {
    Lane l;
    const auto p = text(30000, 1), r = grown(p, 5000, 2);
    l.store->use(0, p, {});
    l.store->prompt_done(0, 1, snap(p));            // Too short for a mark.
    l.store->reply_done(0, 2, snap(r));
    CHECK(!l.store->wait(T0));                      // In use until its request has ended.
    l.store->finished(0, T0);
    CHECK(l.store->wait(T0) == Clock::duration(seconds(60)));
    l.settle(T0 + milliseconds(59999));
    CHECK(l.ops(RankOp::Begin) == 0);
    l.settle(T0 + seconds(60));
    CHECK(l.has(r) && l.files("") == 1 && l.log.empty());
}

void test_reply_below_least_size_or_growth() {
    { // Below the least size.
        Lane l;
        const auto p = text(30000, 1);
        l.store->use(0, p, {});
        l.store->prompt_done(0, 1, snap(p));
        l.store->reply_done(0, 2, snap(grown(p, 2767, 2)));
        l.store->finished(0, T0);
        CHECK(!l.store->wait(T0));
        l.settle(T0 + seconds(1000));
        CHECK(l.ops(RankOp::Begin) == 0 && l.files("") == 0);
    }
    const auto a = text(40000, 1);
    // Over the file of its own prompt, which is stored first, whichever of the two has the lower place.
    for (int reply_place : {1, 9}) {
        for (size_t more : {size_t{300}, size_t{32767}, size_t{32768}}) {
            Lane l;
            const auto r = grown(a, more, 2);
            l.store->use(0, a, {});
            l.store->prompt_done(0, 5, snap(a));
            l.store->reply_done(0, reply_place, snap(r));
            l.store->finished(0, T0);
            l.settle(T0 + seconds(1000));
            const bool grew = more >= 32768;
            CHECK(l.has(a) && l.has(r) == grew && l.ops(RankOp::Begin) == (grew ? 2 : 1));
            CHECK(!l.store->wait(T0 + seconds(1000)) && l.log.empty());
        }
    }
    { // Over the file of an earlier turn.
        Lane l;
        l.ask(0, a, T0); l.settle(T0 + seconds(60));
        const auto b = grown(a, 100, 3);
        l.store->use(0, b, {});
        l.store->prompt_done(0, 1, snap(b));
        l.store->reply_done(0, 2, snap(grown(b, 200, 4)));
        l.store->finished(0, T0 + seconds(100));
        l.settle(T0 + seconds(1000));
        CHECK(l.ops(RankOp::Begin) == 1 && l.has(a) && l.files("") == 1 && !l.store->wait(T0 + seconds(1000)));
    }
}

// The table of saved prefixes is full: the state after the answer takes the place of its own prompt's state, which is
// dropped before the request has ended.
void test_reply_after_its_prompt_was_dropped() {
    const auto a = text(40000, 1), r = grown(a, 300, 2);
    for (bool earlier : {false, true}) {
        Lane l;
        if (earlier) l.ask(0, text(35000, 1), T0 - seconds(10)); // The turn before is still in memory, and not stored.
        l.store->use(1, a, {});
        l.store->prompt_done(1, 3, snap(a));
        l.store->dropped(3);
        l.store->reply_done(1, 3, snap(r));
        CHECK(!l.store->wait(T0));
        l.store->finished(1, T0);
        CHECK(l.store->wait(T0) == Clock::duration(seconds(60)));
        l.settle(T0 + seconds(1000));
        // With the turn before, that one is stored, and the answer has less than the least growth over it.
        CHECK(l.has(earlier ? text(35000, 1) : r) && l.files("") == 1 && l.cache[0]->stored_in(r, {}, true).found);
        CHECK(!l.store->wait(T0 + seconds(1000)) && l.log.empty());
    }
}

// Every order in which the scheduler publishes the state after an answer, drops saved prefixes and ends the request.
void test_reply_in_every_order() {
    enum Publish { NewPlace, PromptsPlace, OthersPlace, NotPublished };
    enum Later { Nothing, Prompt, Reply, PromptThenReply, ReplyThenPrompt };
    const auto other = text(50000, 7);
    for (size_t prompt_len : {size_t{30000}, size_t{40000}}) {
        const auto p = text(prompt_len, 1), r = grown(p, 3000, 2);
        const bool prompt_marked = prompt_len >= 32768;
        for (Publish publish : {NewPlace, PromptsPlace, OthersPlace, NotPublished}) {
            for (Later later : {Nothing, Prompt, Reply, PromptThenReply, ReplyThenPrompt}) {
                Lane l;
                l.ask(2, other, T0 - seconds(1000), 5); l.settle(T0 - seconds(900));
                CHECK(l.has(other));
                l.store->use(0, p, {});
                l.store->prompt_done(0, 1, snap(p));
                int prompt_place = 1, reply_place = -1;
                if (publish == NewPlace) reply_place = 3;
                if (publish == PromptsPlace) { l.store->dropped(1); prompt_place = -1; reply_place = 1; }
                if (publish == OthersPlace) { l.store->dropped(2); reply_place = 2; }
                if (reply_place >= 0) l.store->reply_done(0, reply_place, snap(r));
                l.store->finished(0, T0);
                const auto drop = [&](int& place) { if (place >= 0) l.store->dropped(place); place = -1; };
                if (later == Prompt || later == PromptThenReply) drop(prompt_place);
                if (later != Nothing && later != Prompt) drop(reply_place);
                if (later == ReplyThenPrompt) drop(prompt_place);
                // What is left in memory of the conversation, and is long enough to be stored.
                const std::vector<int32_t>* left = reply_place >= 0 ? &r : prompt_place >= 0 && prompt_marked ? &p : nullptr;
                CHECK(l.store->wait(T0).has_value() == (left != nullptr));
                l.settle(T0 + seconds(1000));
                CHECK(!left || l.cache[0]->stored_in(*left, {}, true).found);
                CHECK(l.ops(RankOp::Begin) == (left ? 2 : 1) && l.log.empty() && !l.store->wait(T0 + seconds(1000)));
            }
        }
    }
}

// The state after the answer does not take the place of the prompt's state in the store.
void test_reply_beside_its_prompt() {
    const auto p = text(40000, 1);
    const auto turn = [](Lane& l, const std::vector<int32_t>& prompt, const std::vector<int32_t>& reply, int place, int at) {
        l.store->use(0, prompt, {});
        l.store->prompt_done(0, place, snap(prompt));
        l.store->reply_done(0, place + 1, snap(reply));
        l.store->finished(0, T0 + seconds(at));
        l.settle(T0 + seconds(at + 60));
    };
    { // The next request leaves the thinking text out: it still starts with the file of the prompt.
        Lane l;
        const std::vector<int32_t> thinking = text(500, 2), answer = text(300, 3), question = text(20, 4);
        auto r = p;
        r.insert(r.end(), thinking.begin(), thinking.end());
        r.insert(r.end(), answer.begin(), answer.end());
        turn(l, p, r, 0, 0);
        auto next = p;
        next.insert(next.end(), answer.begin(), answer.end());
        next.insert(next.end(), question.begin(), question.end());
        const auto hit = l.cache[0]->longest_prefix(snap(next));
        CHECK(hit.found && hit.metadata.num_tokens == p.size() && l.files("") == 1);
    }
    { // The next request contains the whole answer: only the longer file is left, as without the answer's mark.
        Lane l;
        const auto r = grown(p, 800, 2), p2 = grown(r, 32768, 3), r2 = grown(p2, 800, 4);
        turn(l, p, r, 0, 0);
        CHECK(l.has(p) && l.ops(RankOp::Begin) == 1);
        turn(l, p2, r2, 2, 100);
        CHECK(l.has(p2) && !l.has(p) && l.files("") == 1 && l.ops(RankOp::Begin) == 2 && l.log.empty());
    }
}

// A later state of a conversation is stored: its older files go, with marks of answers as without them.
void test_reply_leaves_one_file() {
    const auto turn = [](Lane& l, const std::vector<int32_t>& prompt, const std::vector<int32_t>& reply, int place, int at) {
        l.store->use(0, prompt, {});
        l.store->prompt_done(0, place, snap(prompt));
        l.store->reply_done(0, place + 1, snap(reply));
        l.store->finished(0, T0 + seconds(at));
        l.settle(T0 + seconds(at + 60));
    };
    { // Six turns, and each next request leaves the thinking text out.
        Lane l;
        const std::vector<int32_t> thinking = text(500, 2), answer = text(300, 3);
        auto p = text(40000, 1);
        for (int t = 0; t < 6; ++t) {
            auto r = p;
            r.insert(r.end(), thinking.begin(), thinking.end());
            r.insert(r.end(), answer.begin(), answer.end());
            turn(l, p, r, 2 * t, 100 * t);
            CHECK(l.has(p) && l.files("") == 1 && l.ops(RankOp::Begin) == t + 1 && l.log.empty());
            p.insert(p.end(), answer.begin(), answer.end());
            p = grown(p, 40000 - answer.size(), 10 + t);
        }
    }
    // A long answer has a file of its own beside that of its prompt, until the next turn is settled: that one counts as
    // stored in the answer's file, or is stored itself.
    for (size_t more : {size_t{100}, size_t{40000}}) {
        Lane l;
        const auto p = text(40000, 1), r = grown(p, 40000, 2), p2 = grown(r, more, 3);
        turn(l, p, r, 0, 0);
        CHECK(l.has(p) && l.has(r) && l.files("") == 2);
        turn(l, p2, grown(p2, 300, 4), 2, 100);
        CHECK(!l.has(p) && l.has(more < 32768 ? r : p2) && l.files("") == 1 && l.log.empty());
        CHECK(l.ops(RankOp::Begin) == (more < 32768 ? 2 : 3));
    }
    { // The file of another conversation stays, also while the next state of that one is not stored yet.
        Lane l;
        const auto x = text(40000, 5), x2 = grown(x, 40000, 6), p = text(50000, 1);
        l.ask(7, x, T0, 3); l.settle(T0 + seconds(60));
        l.store->use(3, x2, {}); l.store->prompt_done(3, 8, snap(x2));
        turn(l, p, grown(p, 300, 2), 0, 100);
        CHECK(l.has(x) && l.has(p) && l.files("") == 2);
    }
    { // The table was full: the turn before took over when the prompt's state was dropped, and has a file of its own.
        Lane l;
        const auto e = text(35000, 1), a = text(40000, 1), r = grown(a, 40000, 2), p2 = grown(r, 100, 3);
        l.ask(0, e, T0 - seconds(10));
        l.store->use(1, a, {});
        l.store->prompt_done(1, 3, snap(a));
        l.store->dropped(3);
        l.store->reply_done(1, 3, snap(r));
        l.store->finished(1, T0);
        l.settle(T0 + seconds(60));
        CHECK(l.has(e) && l.has(r) && l.files("") == 2);
        turn(l, p2, grown(p2, 300, 4), 4, 100);
        CHECK(!l.has(e) && l.has(r) && l.files("") == 1 && l.log.empty());
    }
}

// A full table drops the prompt's state of one branch while another branch is still answering: the state after the
// answer before takes over as a prompt's state, and keeps the file that it is stored in.
void test_reply_takes_over_for_a_branch() {
    const auto p1 = text(40000, 1), r1 = grown(p1, 300, 2), a = grown(r1, 40000, 3), b = grown(r1, 40000, 4);
    Lane l;
    l.store->use(0, p1, {}); l.store->prompt_done(0, 0, snap(p1)); l.store->reply_done(0, 1, snap(r1));
    l.store->finished(0, T0); l.settle(T0 + seconds(60));
    CHECK(l.has(p1) && l.files("") == 1);
    l.store->use(0, a, {}); l.store->prompt_done(0, 2, snap(a));
    l.store->use(1, b, {}); l.store->prompt_done(1, 3, snap(b));
    l.store->finished(1, T0 + seconds(100));
    l.store->dropped(3);
    l.store->finished(0, T0 + seconds(110));
    l.settle(T0 + seconds(160)); l.settle(T0 + seconds(170));
    const auto hit = l.cache[0]->longest_prefix(snap(grown(b, 100, 5)));
    CHECK(l.has(p1) && l.has(a) && l.files("") == 2 && l.log.empty());
    CHECK(hit.found && hit.metadata.num_tokens == p1.size());
}

// The state after an answer that is also the state of a prompt counts as that of a prompt.
void test_reply_state_of_a_prompt() {
    const auto a = text(40000, 1), b = grown(a, 500, 2), a2 = grown(a, 32768, 3);
    Lane l;
    l.ask(0, a, T0); l.settle(T0 + seconds(60));
    l.store->use(1, b, {}); l.store->prompt_done(1, 3, snap(b)); l.store->finished(1, T0 + seconds(100));
    l.store->use(2, a, {}); l.store->prompt_done(2, 0, snap(a));
    l.store->reply_done(2, 3, snap(b));             // Another slot's answer ends in the same state.
    l.store->finished(2, T0 + seconds(100));
    l.ask(1, a2, T0 + seconds(100));
    l.settle(T0 + seconds(160));
    CHECK(l.has(a2) && l.has(a) && l.files("") == 2); // A prompt's state that is not stored by itself keeps the file.
}

// Two slots end their answers in the same state while it is being stored.
void test_reply_while_its_state_is_stored() {
    Lane l;
    const auto p = text(30000, 1), r = grown(p, 5000, 2);
    l.store->use(0, p, {}); l.store->reply_done(0, 1, snap(r)); l.store->finished(0, T0);
    l.store->step(T0 + seconds(60), true);
    l.store->step(T0 + milliseconds(60020), true);
    CHECK(l.files(".tmp") == 1);
    l.store->use(1, p, {}); l.store->reply_done(1, 1, snap(r));
    CHECK(l.ops(RankOp::Abort) == 1 && l.files("") == 0);
}

// A worker takes over the page list of its entry at the begin of a store only after its check passed.
void test_worker_takes_pages() {
    const std::vector<uint32_t> before = {7, 8, 9}, sent = {1, 2};
    for (int way = 0; way < 8; ++way) {
        const bool payload_read = way & 1, identity_matches = way & 2, metadata_matches = way & 4;
        std::vector<uint32_t> of_entry = before, pages = sent;
        const bool taken = worker_takes_pages(payload_read, identity_matches, metadata_matches, of_entry, std::move(pages));
        CHECK(taken == (way == 7) && of_entry == (taken ? sent : before));
    }
}

void test_rank_result() {
    std::string no = "x";
    CHECK(rank_result(true, true, "", true, no) == RankResult::Done && no.empty());
    // Not built, or not sent to every rank: no rank is named, whatever the ranks that got it did.
    for (bool own_ok : {false, true}) {
        for (const char* others : {"", " 1", " 1 3"}) {
            for (bool answered : {false, true}) {
                no = "x";
                CHECK(rank_result(false, own_ok, others, answered, no) == RankResult::NotSent && no.empty());
            }
        }
    }
    // A rank that said no, whether the others answered or not.
    for (bool answered : {false, true}) {
        CHECK(rank_result(true, false, "", answered, no) == RankResult::Failed && no == " 0");
        CHECK(rank_result(true, true, " 2", answered, no) == RankResult::Failed && no == " 2");
        CHECK(rank_result(true, false, " 1 3", answered, no) == RankResult::Failed && no == " 0 1 3");
    }
    // Only an answer is missing: that is the network again, and no rank is named.
    no = "x";
    CHECK(rank_result(true, true, "", false, no) == RankResult::NotSent && no.empty());
}

// A command that did not reach every rank says nothing about the file.
void test_command_not_sent() {
    const auto a = text(40000, 1);
    {
        Lane l;
        l.ask(0, a, T0); l.settle(T0 + seconds(60));
        const Metadata key = l.cache[0]->describe(snap(a));
        // The check before a load.
        l.lost = true; l.lost_op = RankOp::Check;
        CHECK(!l.store->usable(key));
        l.lost = false;
        // The load, as nvme_load_prefix sorts it: rank 0 did not read, and the one rank that got the command said no.
        std::string no;
        if (rank_result(false, false, " 1", true, no) == RankResult::Failed) l.store->unreadable(key, no);
        l.store->unreadable(key, no);
        CHECK(l.has(a) && l.files("") == 1 && l.log.empty() && l.ops(RankOp::Drop) == 0);
        l.settle(T0 + seconds(5000));               // It still counts as stored.
        CHECK(l.ops(RankOp::Begin) == 1 && !l.store->wait(T0 + seconds(5000)) && l.store->usable(key));
        // A rank that could not read its file: the file is deleted on all ranks, and the line names the rank.
        if (rank_result(true, true, " 2", true, no) == RankResult::Failed) l.store->unreadable(key, no);
        CHECK(l.files("") == 0 && l.log.size() == 1);
        CHECK(l.log[0].find("is deleted on all ranks, because it is missing or could not be loaded on rank 2") != std::string::npos);
        l.settle(T0 + seconds(6000));
        CHECK(l.has(a) && l.ops(RankOp::Begin) == 2);
    }
    // A store: it fails, and its line says that the command was not sent, also when a rank failed as well.
    for (RankOp op : {RankOp::Begin, RankOp::Write, RankOp::Publish}) {
        for (int fail_rank : {-1, 0, 1}) {
            Lane l;
            l.lost = true; l.lost_op = op;
            l.fail_rank = fail_rank; l.fail_op = op;
            l.ask(0, a, T0); l.settle(T0 + seconds(60));
            CHECK(l.files("") == 0 && l.log.size() == 1);
            CHECK(l.log[0].find("is not stored, the command did not reach every rank; next try after") != std::string::npos);
            l.lost = false; l.fail_rank = -1;
            l.settle(T0 + seconds(60) + STORE_RETRY);
            CHECK(l.has(a) && l.files("") == 1 && l.log.size() == 1);
        }
    }
    // No line of a failed store has an empty reason.
    for (RankOp op : {RankOp::Begin, RankOp::Write, RankOp::Publish}) {
        for (int fail_rank = 0; fail_rank < WORLD; ++fail_rank) {
            Lane l;
            l.fail_rank = fail_rank; l.fail_op = op;
            l.ask(0, a, T0); l.settle(T0 + seconds(60));
            const std::string reason = "is not stored, refused or failed on rank " + std::to_string(fail_rank) + "; next try after";
            CHECK(l.files("") == 0 && l.log.size() == 1 && l.log[0].find(reason) != std::string::npos);
        }
    }
    { // At the start.
        Lane l;
        l.lost = true; l.lost_op = RankOp::KeepOnly;
        CHECK(!l.store->start() && l.log.size() == 1);
        CHECK(l.log[0].find("because the command did not reach every rank") != std::string::npos);
    }
}

// A rank whose answer does not arrive says as little about the file as a command that was not sent.
void test_answer_missing() {
    const auto a = text(40000, 1);
    {
        Lane l;
        l.ask(0, a, T0); l.settle(T0 + seconds(60));
        const Metadata key = l.cache[0]->describe(snap(a));
        l.silent_rank = 2; l.silent_op = RankOp::Check;
        CHECK(!l.store->usable(key));               // The check before a load.
        std::string no;                             // The load, as nvme_load_prefix sorts it.
        if (rank_result(true, true, "", false, no) == RankResult::Failed) l.store->unreadable(key, no);
        CHECK(l.has(a) && l.files("") == 1 && l.log.empty() && l.ops(RankOp::Drop) == 0);
        l.settle(T0 + seconds(5000));               // It still counts as stored.
        CHECK(l.ops(RankOp::Begin) == 1 && !l.store->wait(T0 + seconds(5000)));
        // Another rank said that it does not have the file: that one is named, and the file is deleted.
        CHECK(l.cache[3]->drop(key));
        CHECK(!l.store->usable(key) && l.files("") == 0 && l.log.size() == 1);
        CHECK(l.log[0].find("could not be loaded on rank 3") != std::string::npos && l.log[0].find("rank 2") == std::string::npos);
    }
    // A store fails, with the reason of a command that was not sent, and is tried again.
    for (RankOp op : {RankOp::Begin, RankOp::Write, RankOp::Publish}) {
        Lane l;
        l.silent_rank = 2; l.silent_op = op;
        l.ask(0, a, T0); l.settle(T0 + seconds(60));
        CHECK(l.files("") == 0 && l.log.size() == 1);
        CHECK(l.log[0].find("is not stored, the command did not reach every rank; next try after") != std::string::npos);
        l.silent_rank = -1;
        l.settle(T0 + seconds(60) + STORE_RETRY);
        CHECK(l.has(a) && l.files("") == 1 && l.log.size() == 1);
    }
    { // A rank that said no is named, also when the answer of another one is missing.
        Lane l;
        l.silent_rank = 2; l.fail_rank = 3;
        l.ask(0, a, T0); l.settle(T0 + seconds(60));
        CHECK(l.log.size() == 1 && l.log[0].find("is not stored, refused or failed on rank 3; next try after") != std::string::npos);
    }
}

// What the choice of a saved prefix to drop reads for each of them, without its tokens, is what stored_in answers.
void test_stored_state_of_entries() {
    Lane l;
    const auto s = text(100000, 1);
    const auto part = [&](size_t n) { return std::vector<int32_t>(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(n)); };
    const std::vector<std::vector<int32_t>> held = {
        s,                    // 0: stored below
        part(100000 - 32767), // 1: an earlier turn, and the file has fewer than NC_NVME_PREFIX_MIN_DELTA tokens more
        part(100000 - 32768), // 2: an earlier turn, and the file has that many more
        grown(s, 32767, 2),   // 3: over the file, which lacks fewer than that
        grown(s, 32768, 2),   // 4: over the file, which lacks that many
        text(100000, 3),      // 5: not stored
    };
    const std::vector<bool> stored = {true, true, false, true, false, false};
    // The state of every saved prefix equals the answer of stored_in, and `stored` while the file exists.
    const auto same = [&](bool file) {
        for (size_t i = 0; i < held.size(); ++i) {
            const bool on_ssd = l.store->on_ssd(static_cast<int>(i));
            if (on_ssd != l.cache[0]->stored_in(held[i], {}, true, /*or_longer=*/true).found) return false;
            if (on_ssd != (file && stored[i])) return false;
        }
        return true;
    };
    for (size_t i = 0; i < held.size(); ++i) l.store->holds(static_cast<int>(i), snap(held[i]));
    CHECK(same(false) && !l.store->on_ssd(6));       // Nothing is stored yet, and place 6 holds nothing.
    l.ask(0, s, T0); l.settle(T0 + seconds(60));
    CHECK(l.has(s) && same(true));
    // Loaded from the file.
    l.store->use(4, grown(s, 10, 4), {});
    l.store->loaded(4, 7, snap(s), l.cache[0]->longest_prefix(snap(grown(s, 10, 4))));
    l.store->finished(4, T0 + seconds(60));
    CHECK(l.store->on_ssd(7) && l.cache[0]->stored_in(s, {}, true, true).found);
    // Published when the file exists already.
    l.store->holds(8, snap(held[1])); l.store->holds(9, snap(held[2]));
    CHECK(l.store->on_ssd(8) && !l.store->on_ssd(9));
    // The file is deleted afterwards.
    l.store->unreadable(l.cache[0]->describe(snap(s)), " 2");
    CHECK(!l.has(s) && same(false) && !l.store->on_ssd(7) && !l.store->on_ssd(8));
    l.settle(T0 + seconds(200));                    // Still in memory, so it is stored again.
    CHECK(l.has(s) && same(true) && l.store->on_ssd(7) && l.store->on_ssd(8));
    // Dropped from memory.
    l.store->dropped(1); l.store->dropped(7);
    CHECK(!l.store->on_ssd(1) && !l.store->on_ssd(7) && l.store->on_ssd(0) && l.store->on_ssd(3));
    // Files are deleted to make room, also when a rank says no to that.
    for (int fail_rank : {-1, 2}) {
        Lane room(2);
        const auto a = text(40000, 4), b = text(40000, 5), c = text(40000, 6), d = text(40000, 7);
        int place = 0;
        for (const auto& t : {a, b, c, d}) room.store->holds(place++, snap(t));
        room.ask(0, a, T0); room.ask(1, b, T0, 1); room.ask(2, c, T0, 2); room.settle(T0 + seconds(60));
        CHECK(room.store->on_ssd(1) && room.store->on_ssd(2) && !room.store->on_ssd(0) && !room.store->on_ssd(3));
        room.fail_rank = fail_rank; room.fail_op = RankOp::Drop;
        room.ask(3, d, T0 + seconds(100), 3); room.settle(T0 + seconds(160));
        CHECK(!room.store->on_ssd(1) && room.store->on_ssd(3));
        CHECK(room.store->on_ssd(2) == room.cache[0]->stored_in(c, {}, true, true).found);
    }
}

void test_room() {
    const auto a = text(40000, 1), b = text(40000, 2), c = text(40000, 3), d = text(40000, 4);
    const auto store = [](Lane& l, int place, const std::vector<int32_t>& t, int at) {
        l.ask(place, t, T0 + seconds(at)); l.settle(T0 + seconds(at + 60));
    };
    { // A damaged file: only its own conversation is stored again, not those whose files were deleted to make room.
        Lane l(2);
        store(l, 0, a, 0); store(l, 1, b, 100); store(l, 2, c, 200); store(l, 3, d, 300);
        CHECK(!l.has(a) && !l.has(b) && l.has(c) && l.has(d) && l.ops(RankOp::Begin) == 4);
        l.store->unreadable(l.cache[0]->describe(snap(d)), " 2");
        l.settle(T0 + seconds(5000));
        CHECK(l.has(c) && l.has(d) && l.ops(RankOp::Begin) == 5);
        store(l, 0, a, 6000);                       // Asked again unchanged: stored again.
        CHECK(l.has(a) && l.ops(RankOp::Begin) == 6);
    }
    { // A turn that is not stored because of a file counts as a use of that file.
        Lane l(2);
        store(l, 0, a, 0); store(l, 1, b, 100); store(l, 2, grown(a, 10, 5), 200); store(l, 3, c, 300);
        CHECK(l.has(a) && !l.has(b) && l.has(c));
    }
    { // The file just written is never the one to delete, even when it is the oldest.
        Lane l(1);
        const auto copy = [](uint64_t, void* dst, size_t n) { std::memset(dst, 1, n); return true; };
        for (const auto& t : {a, b})
            CHECK(l.cache[0]->begin_save(snap(t)) && l.cache[0]->write_save(UINT64_MAX, copy) && l.cache[0]->end_save(true));
        const Metadata key = l.cache[0]->describe(snap(a));
        CHECK(l.cache[0]->over_limit(key).metadata.token_seq_hash == l.cache[0]->describe(snap(b)).token_seq_hash);
        CHECK(!l.cache[0]->stored_in(a, {}, false).found && l.cache[0]->stored_in(a, {}, true).found);
        l.cache[0]->drop(key); l.cache[0]->drop(l.cache[0]->describe(snap(b)));
        // An incomplete file is not published. One that fails after it has its name is deleted.
        CHECK(l.cache[0]->begin_save(snap(a)) && l.cache[0]->write_save(1 << 20, copy) && !l.cache[0]->end_save(true));
        CHECK(l.files("") == 0 && !l.cache[0]->has(key));
        CHECK(l.cache[0]->begin_save(snap(a)) && l.cache[0]->write_save(UINT64_MAX, copy));
        if (geteuid() == 0) { std::puts("SKIP: root can open any folder"); return; }
        fs::permissions(l.cfg[0].directory, fs::perms::owner_write | fs::perms::owner_exec);
        const bool published = l.cache[0]->end_save(true);
        fs::permissions(l.cfg[0].directory, fs::perms::owner_all);
        CHECK(!published && l.files("") == 0 && !l.cache[0]->has(key));
    }
}

// The file system refuses O_DIRECT: the file is written once more from the start.
void test_without_direct_io() {
    Lane l;
    for (auto& c : l.cfg) c.test_inject_direct_einval = true;
    CHECK(l.restart());
    const auto a = text(40000, 1);
    l.ask(0, a, T0); l.settle(T0 + seconds(60));
    CHECK(l.has(a) && l.files("") == 1 && l.log.empty());
    for (int r = 0; r < WORLD; ++r) {
        const auto hit = l.cache[r]->exact(l.cache[0]->describe(snap(a)));
        CHECK(l.cache[r]->direct_io_fallbacks() == 1 && l.cache[r]->load(hit, [](uint64_t, const void*, size_t) { return true; }));
    }
}

void test_equal_stores() {
    Lane l(2);
    const auto a = text(40000, 1), b = text(40000, 2), c = text(40000, 3);
    l.ask(0, a, T0); l.settle(T0 + seconds(60));
    l.ask(1, b, T0); l.settle(T0 + seconds(60));
    CHECK(l.cache[0]->longest_prefix(snap(a)).found); // Rank 0 used a last, the others b. Rank 0's order counts.
    l.ask(2, c, T0); l.settle(T0 + seconds(60));
    CHECK(l.has(a) && !l.has(b) && l.has(c) && l.files("") == 2);

    // At the start: a file that rank 0 does not have, and one that another rank does not have.
    CHECK(l.cache[0]->drop(l.cache[0]->describe(snap(a))) && l.cache[3]->drop(l.cache[0]->describe(snap(c))));
    CHECK(l.restart() && l.files("") == 0 && l.log.size() == 1);

    // A rank whose store is switched off: no rank deletes its files, and none is used.
    l.ask(0, a, T0); l.settle(T0 + seconds(60));
    CHECK(l.has(a));
    l.cache[1].reset();
    CHECK(!l.store->start() && l.cache[0]->has(l.cache[0]->describe(snap(a))));
}

void test_settings() {
    unsetenv("NC_NVME_PREFIX_IDLE_S"); unsetenv("NC_NVME_PREFIX_BUSY_MBPS");
    CHECK(Config::from_env().idle_s == 0 && Config::from_env().busy_mbps == 64);
    setenv("NC_NVME_PREFIX_IDLE_S", "60", 1); setenv("NC_NVME_PREFIX_BUSY_MBPS", "200", 1);
    CHECK(Config::from_env().idle_s == 60 && Config::from_env().busy_mbps == 200);
    unsetenv("NC_NVME_PREFIX_IDLE_S"); unsetenv("NC_NVME_PREFIX_BUSY_MBPS");
}

int main() {
    test_settings();
    test_stored_once_when_idle();
    test_stored_text_starts_the_next_request();
    test_wait();
    test_rate();
    test_stop();
    test_drop_order();
    test_missing_or_damaged_file();
    test_refusal_and_failed_write();
    test_grown_conversation();
    test_newest_turn_dropped();
    test_reply_crosses_least_size();
    test_reply_below_least_size_or_growth();
    test_reply_after_its_prompt_was_dropped();
    test_reply_in_every_order();
    test_reply_beside_its_prompt();
    test_reply_leaves_one_file();
    test_reply_takes_over_for_a_branch();
    test_reply_state_of_a_prompt();
    test_reply_while_its_state_is_stored();
    test_worker_takes_pages();
    test_rank_result();
    test_command_not_sent();
    test_answer_missing();
    test_stored_state_of_entries();
    test_room();
    test_without_direct_io();
    test_equal_stores();
    std::puts("nvme_idle: all tests passed");
}
