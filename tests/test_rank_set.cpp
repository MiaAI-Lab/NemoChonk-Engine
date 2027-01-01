// Standalone CPU coverage for the rank-set decision: which model folder a rank may load, and which it refuses.
// With arguments it answers for a folder on disk instead, so that a test of the build tool can hand it a built set:
//   test_rank_set <dir> <rank> <count>
//       prints `load`, or `refused <verdict>: <line>`; exit code 0 for load, 1 for a refusal.
//   test_rank_set <dir> <rank> <count> <tensor> <whole rows> <whole cols> <stored rows> <stored cols> <stored hex>
//       takes one expert tensor of that folder the loader's way and prints `whole <hex>` or `cut <hex>`, the
//       bytes the rank reads; a refusal as above.
#undef NDEBUG
#include "nc_rank_set.h"
#include "nc_expert_slice.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <unistd.h>
#include <vector>

using nc::RankSetDecision;
using nc::RankSetManifest;
using nc::RankSetVerdict;

static const std::string SET_DIR = "/models/flash-rank2";

static RankSetManifest present(const std::string& text) {
    RankSetManifest m;
    m.state = RankSetManifest::State::Present;
    m.text = text;
    return m;
}

// A manifest as the build tool writes it, with nested records that carry keys of the same names.
static std::string manifest(const std::string& top) {
    return "{\n  \"cut_tensors\": {\"layers.0.experts.0.w1.weight\": {\"dim\": 0, \"start\": 3584, \"rank\": 7, "
           "\"rank_count\": 9, \"format_version\": 5, \"shape\": [7168, 768]}},\n"
           "  \"files\": [{\"name\": \"a \\\"quoted\\\" } name.safetensors\", \"size\": 12, \"rank\": 7}],\n" +
           top + "  \"source_index_sha256\": \"00ff\"\n}\n";
}

static RankSetDecision refused(const RankSetDecision& d, RankSetVerdict want, std::set<std::string>& lines) {
    assert(!d.load());
    assert(d.verdict == want);
    assert(!d.has_manifest);
    assert(!d.line.empty() && d.line.find('\n') == std::string::npos);
    assert(lines.insert(d.line).second); // every refusal has a line of its own
    return d;
}

static bool has(const RankSetDecision& d, const std::string& part) { return d.line.find(part) != std::string::npos; }

static void test_decisions() {
    std::set<std::string> lines;
    const int rank = 2, tp = 4;
    const std::string good = manifest("  \"format_version\": 1,\n  \"rank\": 2,\n  \"rank_count\": 4,\n");

    // Loaded: a matching, finished set.
    RankSetDecision ok = nc::check_rank_set(SET_DIR, present(good), true, rank, tp);
    assert(ok.load() && ok.has_manifest && ok.line.empty());
    assert(nc::check_cut_tensor(ok, SET_DIR, "layers.0.experts.0.w1.weight", true, rank, tp).load());
    assert(nc::check_cut_tensor(ok, SET_DIR, "mtp_layers.0.experts.0.w1.weight", false, rank, tp).load());

    // Refused: a manifest for another rank. The line names the folder, the manifest's values and the engine's.
    RankSetDecision d = refused(nc::check_rank_set(SET_DIR, present(good), true, 3, tp), RankSetVerdict::OtherRank, lines);
    assert(has(d, SET_DIR) && has(d, "rank-local.json says rank 2 of 4") && has(d, "started as rank 3 of 4"));

    // Refused: a manifest for another rank count.
    d = refused(nc::check_rank_set(SET_DIR, present(manifest("\"format_version\": 1, \"rank\": 2, \"rank_count\": 8,")),
                                   true, rank, tp),
                RankSetVerdict::OtherRankCount, lines);
    assert(has(d, SET_DIR) && has(d, "says rank 2 of 8") && has(d, "started as rank 2 of 4"));

    // Refused: another format version.
    d = refused(nc::check_rank_set(SET_DIR, present(manifest("\"format_version\": 2, \"rank\": 2, \"rank_count\": 4,")),
                                   true, rank, tp),
                RankSetVerdict::OtherFormatVersion, lines);
    assert(has(d, SET_DIR) && has(d, "format_version 2") && has(d, "started as rank 2 of 4"));

    // Refused: a manifest that cannot be read. Unreadable file, cut-off text, and text that is no object.
    RankSetManifest unreadable;
    unreadable.state = RankSetManifest::State::Unreadable;
    d = refused(nc::check_rank_set(SET_DIR, unreadable, true, rank, tp), RankSetVerdict::ManifestUnreadable, lines);
    assert(has(d, SET_DIR) && has(d, "rank-local.json") && has(d, "started as rank 2 of 4"));
    for (const std::string& text : {good.substr(0, good.size() / 2), std::string(), std::string("[1, 2, 4]"),
                                    std::string("{\"format_version\": 1, \"rank\": 2, \"rank_count\": 4} x"),
                                    std::string("{\"format_version\": 1 \"rank\": 2, \"rank_count\": 4}"),
                                    // The three values fit, but the text is not JSON.
                                    std::string("{\"a\": [}, \"format_version\": 1, \"rank\": 2, \"rank_count\": 4}"),
                                    std::string("{\"a\": @@@, \"format_version\": 1, \"rank\": 2, \"rank_count\": 4}"),
                                    std::string("{\"format_version\": 1, \"rank\": 02, \"rank_count\": 4}"),
                                    std::string("{\"a\": [@@@], \"format_version\": 1, \"rank\": 2, \"rank_count\": 4}"),
                                    std::string("{\"a\": {\"b\" 1}, \"format_version\": 1, \"rank\": 2, \"rank_count\": 4}")}) {
        const RankSetDecision u = nc::check_rank_set(SET_DIR, present(text), true, rank, tp);
        assert(!u.load() && u.verdict == RankSetVerdict::ManifestUnreadable && u.line == d.line);
    }

    // Refused: no rank at the top level, while nested records hold a `rank` key (7 above).
    d = refused(nc::check_rank_set(SET_DIR, present(manifest("\"format_version\": 1, \"rank_count\": 4,")), true, 7, tp),
                RankSetVerdict::ManifestIncomplete, lines);
    assert(has(d, SET_DIR) && has(d, "for: rank;") && has(d, "started as rank 7 of 4"));
    // A value that is no integer is missing too.
    for (const char* top : {"\"format_version\": 1, \"rank\": \"2\", \"rank_count\": 4,",
                            "\"format_version\": 1, \"rank\": 2.0, \"rank_count\": 4,",
                            "\"format_version\": 1, \"rank\": null, \"rank_count\": 4,"}) {
        const RankSetDecision u = nc::check_rank_set(SET_DIR, present(manifest(top)), true, rank, tp);
        assert(!u.load() && u.verdict == RankSetVerdict::ManifestIncomplete);
    }
    assert(nc::check_rank_set(SET_DIR, present("{}"), true, rank, tp).verdict == RankSetVerdict::ManifestIncomplete);

    // Refused: a matching manifest without `.complete`.
    d = refused(nc::check_rank_set(SET_DIR, present(good), false, rank, tp), RankSetVerdict::NotComplete, lines);
    assert(has(d, SET_DIR) && has(d, ".complete") && has(d, "says rank 2 of 4") && has(d, "started as rank 2 of 4"));

    // Loaded: a whole checkpoint has no manifest; `.complete` does not matter for it.
    const RankSetDecision whole = nc::check_rank_set(SET_DIR, RankSetManifest{}, false, rank, tp);
    assert(whole.load() && !whole.has_manifest);
    assert(nc::check_cut_tensor(whole, SET_DIR, "layers.0.experts.0.w1.weight", false, rank, tp).load());

    // Refused: a cut tensor in a folder without a manifest.
    d = refused(nc::check_cut_tensor(whole, SET_DIR, "layers.0.experts.0.w1.weight", true, rank, tp),
                RankSetVerdict::CutWithoutManifest, lines);
    assert(has(d, SET_DIR) && has(d, "layers.0.experts.0.w1.weight") && has(d, "cut weights need their rank-local.json") &&
           has(d, "started as rank 2 of 4"));

    assert(lines.size() == 7);
}

// The loader's own path for one tensor: find_expert_slice() says whether it is cut, check_cut_tensor() decides.
static RankSetDecision load_tensor(const RankSetDecision& set, const std::vector<int64_t>& stored, nc::ExpertShape full,
                                   nc::ExpertShape local, int rank, int tp) {
    nc::ExpertSlice s;
    assert(nc::find_expert_slice(stored, static_cast<uint64_t>(stored[0] * stored[1]), full, local, rank, s));
    return nc::check_cut_tensor(set, SET_DIR, "layers.0.experts.0.w1.weight", s.cut, rank, tp);
}

static void test_with_the_slice_rule() {
    const nc::ExpertShape full{7168, 768};
    const RankSetDecision no_manifest_tp4 = nc::check_rank_set(SET_DIR, RankSetManifest{}, false, 2, 4);
    const RankSetDecision no_manifest_tp1 = nc::check_rank_set(SET_DIR, RankSetManifest{}, false, 0, 1);
    assert(no_manifest_tp4.load() && no_manifest_tp1.load());

    // Loaded: a whole checkpoint without a manifest.
    assert(load_tensor(no_manifest_tp4, {7168, 768}, full, {1792, 768}, 2, 4).load());
    // Loaded: the same at one rank, where the whole shape is also the cut shape. It must not count as cut.
    assert(load_tensor(no_manifest_tp1, {7168, 768}, full, full, 0, 1).load());
    // Refused: the cut tensor of a four-rank set in that folder.
    assert(load_tensor(no_manifest_tp4, {1792, 768}, full, {1792, 768}, 2, 4).verdict ==
           RankSetVerdict::CutWithoutManifest);
}

static bool write_file(const std::string& path, const std::string& text) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool wrote = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    return std::fclose(f) == 0 && wrote;
}

// The same decisions from a real folder, as the loader asks for them. Every answer is taken first and the
// folder removed before anything is asserted, so a failure leaves nothing behind.
static void test_from_a_folder() {
    const char* tmp = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/nc_rank_set_XXXXXX";
    const char* made = mkdtemp(&tmpl[0]);
    assert(made);
    const std::string dir = made;
    const std::string mpath = dir + "/" + nc::RANK_SET_MANIFEST, cpath = dir + "/" + nc::RANK_SET_COMPLETE;
    bool files_ok = true;

    const RankSetDecision empty = nc::check_rank_set_dir(dir, 1, 4);             // empty folder: no manifest
    const RankSetDecision no_dir = nc::check_rank_set_dir(dir + "/missing", 1, 4); // the loader reports that itself

    files_ok &= write_file(mpath, manifest("\"format_version\": 1, \"rank\": 1, \"rank_count\": 4,"));
    const RankSetDecision unfinished = nc::check_rank_set_dir(dir, 1, 4);
    files_ok &= write_file(cpath, "");
    const RankSetDecision ok = nc::check_rank_set_dir(dir, 1, 4);
    const RankSetDecision other_rank = nc::check_rank_set_dir(dir, 0, 4);
    const RankSetDecision other_count = nc::check_rank_set_dir(dir, 1, 2);

    files_ok &= write_file(mpath, "not json");
    const RankSetDecision garbage = nc::check_rank_set_dir(dir, 1, 4);
    files_ok &= unlink(mpath.c_str()) == 0;
    files_ok &= mkdir(mpath.c_str(), 0700) == 0;                                  // a folder under the manifest's name
    const RankSetDecision not_a_file = nc::check_rank_set_dir(dir, 1, 4);

    rmdir(mpath.c_str());
    unlink(mpath.c_str());
    unlink(cpath.c_str());
    const bool removed = rmdir(dir.c_str()) == 0;

    assert(files_ok && removed);
    assert(empty.load() && !empty.has_manifest);
    assert(no_dir.load());
    assert(unfinished.verdict == RankSetVerdict::NotComplete);
    assert(ok.load() && ok.has_manifest);
    assert(other_rank.verdict == RankSetVerdict::OtherRank && other_rank.line.find(dir) != std::string::npos);
    assert(other_count.verdict == RankSetVerdict::OtherRankCount);
    assert(garbage.verdict == RankSetVerdict::ManifestUnreadable);
    assert(not_a_file.verdict == RankSetVerdict::ManifestUnreadable);
}

static const char* verdict_name(RankSetVerdict v) {
    switch (v) {
        case RankSetVerdict::Load:               return "Load";
        case RankSetVerdict::ManifestUnreadable: return "ManifestUnreadable";
        case RankSetVerdict::ManifestIncomplete: return "ManifestIncomplete";
        case RankSetVerdict::OtherFormatVersion: return "OtherFormatVersion";
        case RankSetVerdict::OtherRank:          return "OtherRank";
        case RankSetVerdict::OtherRankCount:     return "OtherRankCount";
        case RankSetVerdict::NotComplete:        return "NotComplete";
        case RankSetVerdict::CutWithoutManifest: return "CutWithoutManifest";
    }
    return "?";
}

static int refusal(const RankSetDecision& d) {
    std::printf("refused %s: %s\n", verdict_name(d.verdict), d.line.c_str());
    return 1;
}

static int usage() {
    std::fputs("usage: test_rank_set [<dir> <rank> <count> [<tensor> <whole rows> <whole cols> <stored rows> "
               "<stored cols> <stored hex>]]\n", stderr);
    return 2;
}

static bool to_int(const char* text, int64_t& out) {
    char* end = nullptr;
    errno = 0;
    out = std::strtoll(text, &end, 10);
    return *text && !*end && errno == 0;
}

static bool from_hex(const std::string& hex, std::vector<uint8_t>& out) {
    if (hex.size() % 2) return false;
    for (size_t i = 0; i < hex.size(); i += 2) {
        char* end = nullptr;
        const std::string pair = hex.substr(i, 2);
        out.push_back(static_cast<uint8_t>(std::strtoul(pair.c_str(), &end, 16)));
        if (*end) return false;
    }
    return true;
}

// The folder's decision, and for one expert tensor the loader's path: find_expert_slice() on the stored shape,
// check_cut_tensor(), copy_expert_slice(). As in load_moe_layer (src/weight_loader.cpp), w1 and its scale are
// split along the rows and w2 and its scale along the columns, into <count> equal parts.
static int answer(int argc, char** argv) {
    int64_t n[6] = {};
    for (int i = 0; i < 2; ++i)
        if (!to_int(argv[2 + i], n[i])) return usage();
    const std::string dir = argv[1];
    const int rank = static_cast<int>(n[0]), count = static_cast<int>(n[1]);
    if (count < 1) return usage();

    const RankSetDecision set = nc::check_rank_set_dir(dir, rank, count);
    if (!set.load()) return refusal(set);
    if (argc == 4) {
        std::puts("load");
        return 0;
    }

    const std::string tensor = argv[4];
    for (int i = 0; i < 4; ++i)
        if (!to_int(argv[5 + i], n[2 + i])) return usage();
    std::vector<uint8_t> stored;
    if (!from_hex(argv[9], stored)) return usage();
    const bool split_rows = tensor.find(".w1.") != std::string::npos;
    if (!split_rows && tensor.find(".w2.") == std::string::npos) return usage();

    const nc::ExpertShape full{n[2], n[3]};
    const nc::ExpertShape local{split_rows ? full.rows / count : full.rows, split_rows ? full.cols : full.cols / count};
    nc::ExpertSlice s;
    if (!nc::find_expert_slice({n[4], n[5]}, stored.size(), full, local, rank, s)) {
        std::printf("refused Shape: %s stored as [%lld, %lld] is neither whole nor cut\n", tensor.c_str(),
                    static_cast<long long>(n[4]), static_cast<long long>(n[5]));
        return 1;
    }
    const RankSetDecision d = nc::check_cut_tensor(set, dir, tensor, s.cut, rank, count);
    if (!d.load()) return refusal(d);

    std::vector<uint8_t> part(s.rows * s.row_bytes);
    nc::copy_expert_slice(part.data(), stored.data(), s);
    std::fputs(s.cut ? "cut " : "whole ", stdout);
    for (uint8_t b : part) std::printf("%02x", b);
    std::putchar('\n');
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 4 || argc == 10) return answer(argc, argv);
    if (argc != 1) return usage();
    test_decisions();
    test_with_the_slice_rule();
    test_from_a_folder();
    std::puts("rank set: ok");
    return 0;
}
