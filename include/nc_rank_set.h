#pragma once

#include <cerrno>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>

namespace nc {

// A rank set is a model folder whose expert tensors are cut to one rank's part. It carries a manifest
// `rank-local.json` (format version, rank, rank count, ...) and an empty file `.complete`, written last.
// A cut tensor does not say which rank it was cut for, so the manifest is what keeps a set of another
// rank from loading. This header holds that decision and needs no GPU headers, so a host test covers it.

constexpr int RANK_SET_FORMAT_VERSION = 1;
constexpr const char* RANK_SET_MANIFEST = "rank-local.json";
constexpr const char* RANK_SET_COMPLETE = ".complete";

// What the model folder holds under the manifest's name.
struct RankSetManifest {
    enum class State { Absent, Unreadable, Present };
    State       state = State::Absent;
    std::string text; // the file's contents when Present
};

enum class RankSetVerdict {
    Load,
    ManifestUnreadable,  // the file cannot be read, or is not one JSON object
    ManifestIncomplete,  // format_version, rank or rank_count is missing at the top level, or is no integer
    OtherFormatVersion,
    OtherRank,
    OtherRankCount,
    NotComplete,         // `.complete` is missing or cannot be read: the set does not count as finished
    CutWithoutManifest,  // a cut tensor in a folder without a manifest
};

struct RankSetDecision {
    RankSetVerdict verdict      = RankSetVerdict::Load;
    bool           has_manifest = false; // a manifest was found and accepted
    std::string    line;                 // for a refusal: the one line to print

    bool load() const { return verdict == RankSetVerdict::Load; }
};

namespace rank_set_detail {

inline void skip_ws(const std::string& t, size_t& p) {
    while (p < t.size() && (t[p] == ' ' || t[p] == '\t' || t[p] == '\n' || t[p] == '\r')) ++p;
}

// `p` stands on the opening quote; on success it stands behind the closing one.
inline bool skip_string(const std::string& t, size_t& p, std::string* out) {
    if (p >= t.size() || t[p] != '"') return false;
    const size_t start = ++p;
    while (p < t.size() && t[p] != '"') p += (t[p] == '\\') ? 2 : 1;
    if (p >= t.size()) return false;
    if (out) out->assign(t, start, p - start);
    ++p;
    return true;
}

inline bool is_end_of_scalar(const std::string& t, size_t p) {
    return p >= t.size() || t[p] == ',' || t[p] == '}' || t[p] == ']' || t[p] == ' ' || t[p] == '\t' ||
           t[p] == '\n' || t[p] == '\r';
}

inline bool skip_digits(const std::string& t, size_t& p) {
    const size_t start = p;
    while (p < t.size() && t[p] >= '0' && t[p] <= '9') ++p;
    return p > start;
}

// A JSON number: -?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?
inline bool skip_number(const std::string& t, size_t& p) {
    if (p < t.size() && t[p] == '-') ++p;
    const size_t start = p;
    if (!skip_digits(t, p)) return false;
    if (t[start] == '0' && p - start > 1) return false; // no leading zero
    if (p < t.size() && t[p] == '.') {
        ++p;
        if (!skip_digits(t, p)) return false;
    }
    if (p < t.size() && (t[p] == 'e' || t[p] == 'E')) {
        ++p;
        if (p < t.size() && (t[p] == '+' || t[p] == '-')) ++p;
        if (!skip_digits(t, p)) return false;
    }
    return true;
}

// Step over one JSON value of any kind without keeping it: a string, a number, true, false, null, or an
// object or array of such values. Anything else is not JSON, and the manifest counts as unreadable.
inline bool skip_value(const std::string& t, size_t& p, int depth = 0) {
    constexpr int MAX_DEPTH = 64;
    if (p >= t.size() || depth > MAX_DEPTH) return false;
    const char open = t[p];
    if (open == '"') return skip_string(t, p, nullptr);
    if (open == '{' || open == '[') {
        const char close = open == '{' ? '}' : ']';
        ++p;
        skip_ws(t, p);
        if (p < t.size() && t[p] == close) { ++p; return true; }
        for (;;) {
            if (open == '{') {
                if (!skip_string(t, p, nullptr)) return false;
                skip_ws(t, p);
                if (p >= t.size() || t[p] != ':') return false;
                ++p;
                skip_ws(t, p);
            }
            if (!skip_value(t, p, depth + 1)) return false;
            skip_ws(t, p);
            if (p >= t.size()) return false;
            if (t[p] == close) { ++p; return true; }
            if (t[p] != ',') return false;
            ++p;
            skip_ws(t, p);
        }
    }
    for (const char* word : {"true", "false", "null"}) {
        const size_t n = std::char_traits<char>::length(word);
        if (t.compare(p, n, word) == 0) {
            p += n;
            return is_end_of_scalar(t, p);
        }
    }
    return skip_number(t, p) && is_end_of_scalar(t, p);
}

// An integer and nothing else: 4, -1. Not 4.0, not "4", not 04.
inline bool read_int(const std::string& t, size_t p, long long& out) {
    const bool neg = p < t.size() && t[p] == '-';
    if (neg) ++p;
    const size_t start = p;
    long long v = 0;
    while (p < t.size() && t[p] >= '0' && t[p] <= '9' && p - start < 18) v = v * 10 + (t[p++] - '0');
    if (p == start || (t[start] == '0' && p - start > 1)) return false;
    if (!is_end_of_scalar(t, p)) return false;
    out = neg ? -v : v;
    return true;
}

struct TopLevel {
    bool      has_version = false, has_rank = false, has_count = false;
    long long version = 0, rank = 0, count = 0;
};

// Read the three values from the members of the outermost object only. The manifest of a real set holds
// tens of thousands of nested records under `files` and `cut_tensors`; a key of the same name in there
// never counts. Returns false when the text is not one JSON object.
inline bool read_top_level(const std::string& t, TopLevel& out) {
    size_t p = 0;
    skip_ws(t, p);
    if (p >= t.size() || t[p] != '{') return false;
    ++p;
    skip_ws(t, p);
    if (p < t.size() && t[p] == '}') {
        ++p;
    } else {
        for (;;) {
            std::string key;
            if (!skip_string(t, p, &key)) return false;
            skip_ws(t, p);
            if (p >= t.size() || t[p] != ':') return false;
            ++p;
            skip_ws(t, p);
            if (key == "format_version") out.has_version = read_int(t, p, out.version);
            else if (key == "rank")      out.has_rank    = read_int(t, p, out.rank);
            else if (key == "rank_count") out.has_count  = read_int(t, p, out.count);
            if (!skip_value(t, p)) return false;
            skip_ws(t, p);
            if (p >= t.size()) return false;
            if (t[p] == '}') { ++p; break; }
            if (t[p] != ',') return false;
            ++p;
            skip_ws(t, p);
        }
    }
    skip_ws(t, p);
    return p == t.size();
}

inline std::string started_as(int rank, int rank_count) {
    return "the engine was started as rank " + std::to_string(rank) + " of " + std::to_string(rank_count);
}

} // namespace rank_set_detail

// Decide before any weight is read: may this folder be loaded by rank `rank` of `rank_count`?
// A folder without a manifest is a whole checkpoint and loads as it always did. A folder with one must
// be a finished set (format version 1, `.complete` found) for exactly this rank and rank count.
inline RankSetDecision check_rank_set(const std::string& dir, const RankSetManifest& manifest,
                                      bool complete_exists, int rank, int rank_count)
{
    using namespace rank_set_detail;
    RankSetDecision d;
    if (manifest.state == RankSetManifest::State::Absent) return d;

    const std::string where = "[loader] Rank set " + dir + ": ";
    const std::string started = started_as(rank, rank_count);
    auto refuse = [&](RankSetVerdict v, const std::string& what) {
        d.verdict = v;
        d.line = where + what + "; " + started;
        return d;
    };

    TopLevel m;
    if (manifest.state == RankSetManifest::State::Unreadable || !read_top_level(manifest.text, m))
        return refuse(RankSetVerdict::ManifestUnreadable,
                      std::string(RANK_SET_MANIFEST) + " cannot be read as a JSON object");
    if (!m.has_version || !m.has_rank || !m.has_count) {
        std::string missing;
        if (!m.has_version) missing += " format_version";
        if (!m.has_rank)    missing += " rank";
        if (!m.has_count)   missing += " rank_count";
        return refuse(RankSetVerdict::ManifestIncomplete,
                      std::string(RANK_SET_MANIFEST) + " has no integer at its top level for:" + missing);
    }

    const std::string says = std::string(RANK_SET_MANIFEST) + " says rank " + std::to_string(m.rank) + " of " +
                             std::to_string(m.count) + ", format_version " + std::to_string(m.version);
    if (m.version != RANK_SET_FORMAT_VERSION)
        return refuse(RankSetVerdict::OtherFormatVersion,
                      "unknown format version (" + says + "; this engine reads format_version " +
                          std::to_string(RANK_SET_FORMAT_VERSION) + ")");
    if (m.rank != rank)
        return refuse(RankSetVerdict::OtherRank, "built for another rank (" + says + ")");
    if (m.count != rank_count)
        return refuse(RankSetVerdict::OtherRankCount, "built for another rank count (" + says + ")");
    if (!complete_exists)
        return refuse(RankSetVerdict::NotComplete,
                      std::string(RANK_SET_COMPLETE) + " is missing or cannot be read, so the set does not count as "
                                                       "finished (" + says + ")");

    d.has_manifest = true;
    return d;
}

// Decide for one expert tensor, after check_rank_set() said load: a tensor that is cut to one rank's
// part (ExpertSlice::cut) is only accepted from a folder whose manifest was checked.
inline RankSetDecision check_cut_tensor(const RankSetDecision& set, const std::string& dir,
                                        const std::string& tensor, bool is_cut, int rank, int rank_count)
{
    RankSetDecision d = set;
    if (!set.load() || !is_cut || set.has_manifest) return d;
    d.verdict = RankSetVerdict::CutWithoutManifest;
    d.line = "[loader] Expert tensor " + tensor + " in " + dir + " is cut to one rank's part, but the folder has no " +
             RANK_SET_MANIFEST + ": cut weights need their " + RANK_SET_MANIFEST + "; " +
             rank_set_detail::started_as(rank, rank_count);
    return d;
}

// Look at the folder: read the manifest if there is one, see whether `.complete` exists, and decide.
inline RankSetDecision check_rank_set_dir(const std::string& dir, int rank, int rank_count)
{
    RankSetManifest manifest;
    const std::string path = dir + "/" + RANK_SET_MANIFEST;
    struct stat st;
    if (::stat(path.c_str(), &st) == 0) {
        manifest.state = RankSetManifest::State::Unreadable;
        std::ifstream f(path, std::ios::binary);
        std::ostringstream ss;
        if (S_ISREG(st.st_mode) && f && (ss << f.rdbuf()) && !f.bad()) {
            manifest.text = ss.str();
            manifest.state = RankSetManifest::State::Present;
        }
    } else if (errno != ENOENT && errno != ENOTDIR) {
        manifest.state = RankSetManifest::State::Unreadable;
    }
    const bool complete = ::stat((dir + "/" + RANK_SET_COMPLETE).c_str(), &st) == 0;
    return check_rank_set(dir, manifest, complete, rank, rank_count);
}

} // namespace nc
