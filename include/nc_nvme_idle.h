#pragma once
#include "nc_nvme_prefix.h"
#include <algorithm>
#include <chrono>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

// Storing conversations on the SSD only when nobody uses them (NC_NVME_PREFIX_IDLE_S). Free of CUDA and of the network
// between the ranks, so that it can be tested on the host. Rank 0 decides everything here; the other ranks only carry
// out one command at a time and answer each once, so no rank ever waits for another between two commands.
namespace nc::nvme_prefix {

// What every rank does, rank 0 included. `key` names the file except for KeepOnly.
enum class RankOp : int32_t {
    Check    = 0, // have the file
    Begin    = 1, // say whether the file can be taken, without writing
    Write    = 2, // write the payload up to `upto`
    Publish  = 3, // give the complete file its name
    Abort    = 4, // delete the unfinished file, if there is one
    Drop     = 5, // delete the file, if there is one
    KeepOnly = 6  // delete every file that is not in `keys`
};
struct RankCommand {
    RankOp op = RankOp::Check;
    Metadata key;
    uint64_t upto = 0;
    int place = -1;                 // Begin: index of the conversation among the saved prefixes
    const Snapshot* text = nullptr; // Begin
    std::vector<Metadata> keys;
};
inline bool run_on_rank(Cache& cache, const RankCommand& c, const StreamWriteCallback& copy_to_host) {
    switch (c.op) {
        case RankOp::Check:    return cache.has(c.key);
        case RankOp::Begin:    return c.text && cache.begin_save(*c.text);
        case RankOp::Write:    return cache.write_save(c.upto, copy_to_host);
        case RankOp::Publish:  return cache.end_save(true);
        case RankOp::Abort:    return cache.end_save(false);
        case RankOp::Drop:     return cache.drop(c.key);
        case RankOp::KeepOnly: return cache.keep_only(c.keys);
    }
    return false;
}
// A worker at the begin of a store: it takes over the page list of its entry only when the payload was read and the
// identity and the metadata of the file match its own. Else the entry stays as it was, and the worker answers no.
inline bool worker_takes_pages(bool payload_read, bool identity_matches, bool metadata_matches,
                               std::vector<uint32_t>& of_entry, std::vector<uint32_t>&& sent) {
    if (!payload_read || !identity_matches || !metadata_matches) return false;
    of_entry = std::move(sent);
    return true;
}
// How a command for all ranks ended.
enum class RankResult { Done, NotSent, Failed };
// Sorts it from whether the command was built and sent to every rank, whether rank 0 did its own part, which of the
// other ranks said no (`others`, each as " <rank>"), and whether every rank that got the command answered. A command
// that was not sent says nothing about the file, whatever the ranks that got it did: `no` then names no rank. Else
// `no` names every rank that failed. A missing answer is the network again, not a bad file: when nothing else failed
// it counts as not sent.
inline RankResult rank_result(bool sent, bool own_ok, const std::string& others, bool answered, std::string& no) {
    no.clear();
    if (!sent) return RankResult::NotSent;
    if (!own_ok) no = " 0";
    no += others;
    if (!no.empty()) return RankResult::Failed;
    return answered ? RankResult::Done : RankResult::NotSent;
}
// Runs a command on all ranks and collects all answers. True only when every rank said yes; else `no` names the ranks
// that failed, as rank_result gives them: nothing when the command was not sent or an answer is missing, and rank 0
// alone when it refused before anything was sent.
using AllRanks = std::function<bool(const RankCommand& command, std::string& no)>;

using Clock = std::chrono::steady_clock;
inline constexpr std::chrono::seconds STORE_RETRY{600}; // after a rank refused a conversation or failed to write it
inline constexpr uint64_t STORE_BUSY_MIN_PIECE = 1ULL << 20;
inline constexpr uint64_t STORE_BUSY_MAX_PIECE = 64ULL << 20;

// How much of the prompt is stored: not what the web server adds only for this answer (cache_before_suffix), because the
// next request does not contain it.
inline size_t stored_prompt_len(size_t prompt_len, int cache_before_suffix, bool has_images) {
    if (cache_before_suffix <= 0 || has_images || static_cast<size_t>(cache_before_suffix) >= prompt_len) return prompt_len;
    return prompt_len - static_cast<size_t>(cache_before_suffix);
}

// Bytes to write now. While requests run it is what busy_mbps allows for the time since the last piece, so the pieces
// follow the length of the steps between them; 0 means not yet.
inline uint64_t store_piece(bool busy, uint64_t busy_mbps, Clock::duration since_last) {
    if (!busy) return BOUNCE_BYTES;
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(since_last).count();
    const uint64_t bytes = us > 0 ? busy_mbps * static_cast<uint64_t>(us) : 0; // 10^6 bytes/s = 1 byte/us
    if (bytes < STORE_BUSY_MIN_PIECE) return 0;
    return std::min(bytes, STORE_BUSY_MAX_PIECE) & ~static_cast<uint64_t>(HEADER_BYTES - 1);
}

inline bool starts_with(const std::vector<int32_t>& tokens, const std::vector<ImageSpan>& spans,
                        const Snapshot& start, size_t start_len) {
    if (start_len > tokens.size() || start_len > start.tokens.size() ||
        !std::equal(start.tokens.begin(), start.tokens.begin() + static_cast<std::ptrdiff_t>(start_len), tokens.begin()))
        return false;
    const auto before = [start_len](const std::vector<ImageSpan>& all) {
        std::vector<ImageSpan> out;
        for (const auto& s : all) if (s.start_pos < start_len) out.push_back(s);
        return out;
    };
    return before(spans) == before(start.image_spans);
}

class IdleStore {
public:
    IdleStore(Cache& cache, const Config& config, AllRanks all_ranks, std::function<void(const std::string&)> log)
        : cache_(cache), cfg_(config), all_ranks_(std::move(all_ranks)), log_(std::move(log)) {}

    // Makes the stores of the ranks equal. False when a rank cannot use its store: then none may be used.
    bool start() {
        RankCommand c;
        c.op = RankOp::KeepOnly; c.keys = cache_.keys();
        if (!run(c)) {
            log_("the store is switched off on all ranks, because " + why("it cannot be used on rank"));
            return false;
        }
        for (const Metadata& key : c.keys) usable(key);
        return true;
    }
    // Before a load: whether every rank has the file. When one has not, no rank keeps it, so that it is stored again.
    bool usable(const Metadata& key) {
        if (run(RankOp::Check, key)) return true;
        unreadable(key, no_);
        return false;
    }
    // `no` names the ranks that do not have the file or could not load it. Without a rank nothing is deleted: the
    // command was not sent then, or an answer is missing (rank_result), and the file is as good as before.
    void unreadable(const Metadata& key, const std::string& no) {
        if (no.empty()) return;
        log_("the file of " + std::to_string(key.num_tokens) + " tokens is deleted on all ranks, because it is missing or "
             "could not be loaded on rank" + no);
        run(RankOp::Drop, key);
        // Only what was in this file is stored again, not what was in files deleted earlier to make room.
        for (auto& [place, m] : marks_)
            if (std::tie(m.in.num_tokens, m.in.token_seq_hash, m.in.image_span_hash, m.in.mtp_valid) ==
                std::tie(key.num_tokens, key.token_seq_hash, key.image_span_hash, key.mtp_valid)) m.stored = false;
    }

    // A request was admitted to a slot. Every marked conversation that it continues is in use until the slot is done.
    void use(int slot, const std::vector<int32_t>& prompt, const std::vector<ImageSpan>& spans) {
        Origin& from = origins_[slot] = Origin{};
        from.prompt = prompt; from.spans = spans;
        for (auto& [place, mark] : marks_) {
            if (!starts_with(prompt, spans, mark.text, mark.text.tokens.size())) continue;
            mark.users.insert(slot);
            from.add(mark.file, mark.not_before);
            if (place == storing_) abort();
        }
    }
    // The slot's conversation was loaded from `file` to `place`.
    void loaded(int slot, int place, Snapshot text, const LookupResult& file) {
        holds(place, text);
        Mark& m = marks_[place] = Mark{};
        m.text = std::move(text); m.file = file; m.in = file.metadata; m.stored = true; m.users.insert(slot);
        origins_[slot].add(file, {});
    }
    // The slot's prompt was read, and its end is saved at `place`. It replaces the earlier states of the conversation,
    // which are not stored by themselves as long as it is in memory.
    void prompt_done(int slot, int place, Snapshot text) {
        if (text.tokens.size() < cfg_.min_tokens) return;
        if (place == storing_) abort(); // Another slot had the same prompt.
        for (auto& [earlier, mark] : marks_)
            if (mark.text.tokens.size() < text.tokens.size() && mark.users.erase(slot)) mark.replaced = true;
        mark(slot, place, std::move(text), false);
    }
    // The slot's answer has ended, and the state after it is saved at `place`. It is marked as the prompt's state is,
    // with the same least size, and with the same least growth when its storing begins. It does not replace the
    // prompt's state: the next request is sure to start with that one, and may leave out a part of the answer.
    void reply_done(int slot, int place, Snapshot text) {
        if (text.tokens.size() < cfg_.min_tokens) return;
        if (place == storing_) abort(); // Another slot had the same answer.
        mark(slot, place, std::move(text), true);
    }
    // The slot's request has ended, whatever the reason. The time without use starts here.
    void finished(int slot, Clock::time_point now) {
        origins_.erase(slot);
        for (auto& [place, mark] : marks_)
            if (mark.users.erase(slot) && mark.users.empty()) mark.last_used = now;
    }
    // The saved prefix at `place` holds `text` now, whether it is marked or not. Needed only for on_ssd.
    void holds(int place, Snapshot text) {
        Held& h = held_[place];
        h.text = std::move(text);
        h.on_ssd = in_a_file(h.text);
    }
    // For the choice of a saved prefix to drop, which asks for each of them: whether the one at `place` is on the SSD, as
    // stored_in with or_longer answers it. That answer is worked out when the saved prefix or the files change, so
    // nothing is compared here.
    bool on_ssd(int place) const {
        const auto it = held_.find(place);
        return it != held_.end() && it->second.on_ssd;
    }
    // The saved prefix at `place` is about to be dropped. Its pages are free for others when this returns.
    void dropped(int place) {
        held_.erase(place);
        if (place == storing_) abort();
        const auto it = marks_.find(place);
        if (it == marks_.end()) return;
        const Mark gone = std::move(it->second);
        marks_.erase(it);
        if (gone.replaced) return;
        // The longest earlier state in memory takes over, so that what is left of the conversation is still stored.
        Mark* left = nullptr;
        for (auto& [other, mark] : marks_)
            if (starts_with(gone.text.tokens, gone.text.image_spans, mark.text, mark.text.tokens.size()) &&
                (!left || mark.text.tokens.size() > left->text.tokens.size())) left = &mark;
        if (!left) return;
        left->reply = false; // A prompt started with it, so the next request does as well.
        left->users.insert(gone.users.begin(), gone.users.end());
        const bool in_older = !gone.stored && gone.file.found &&
            gone.file.metadata.num_tokens >= left->text.tokens.size() && cache_.has(gone.file.metadata);
        const bool stored = gone.stored || in_older;
        if (!left->replaced && (!left->stored || stored)) return; // It is due by itself, or stored as well.
        left->replaced = false;
        left->stored = stored;
        left->in = in_older ? gone.file.metadata : gone.in;
        left->own(gone.file);
        left->last_used = std::max(left->last_used, gone.last_used);
        left->not_before = std::max(left->not_before, gone.not_before);
    }

    // How long the scheduler may sleep when it has no request. Nothing: until the next request.
    std::optional<Clock::duration> wait(Clock::time_point now) const {
        if (storing_ >= 0) return Clock::duration::zero();
        std::optional<Clock::duration> least;
        for (const auto& [place, mark] : marks_) {
            if (!mark.waits()) continue;
            const auto left = std::max(due(mark) - now, Clock::duration::zero());
            if (!least || left < *least) least = left;
        }
        return least;
    }
    // Between two steps of the scheduler: begins to store a conversation that is due, or writes the next piece of it.
    void step(Clock::time_point now, bool busy) {
        if (storing_ < 0) { begin(now); return; }
        const uint64_t piece = store_piece(busy, cfg_.busy_mbps, now - last_piece_);
        if (!piece) return;
        last_piece_ = now;
        written_ += piece;
        const bool last = written_ >= key_.payload_bytes;
        RankCommand c;
        c.op = RankOp::Write; c.key = key_; c.upto = last ? UINT64_MAX : written_;
        if (!run(c)) { fail(now); return; }
        if (!last) return;
        if (!run(RankOp::Publish, key_)) { fail(now); return; }
        stored();
    }
    void abort() {
        if (storing_ < 0) return;
        storing_ = -1;
        run(RankOp::Abort, key_);
    }

private:
    struct Mark {
        Snapshot text;
        LookupResult file;    // The file that this conversation was stored in or loaded from.
        Metadata in;          // Of the file because of which it counts as stored.
        std::set<int> users;  // Slots whose requests continue it.
        Clock::time_point last_used{}, not_before{};
        bool stored = false;  // Nothing left to do, also when the file was deleted later to make room.
        bool replaced = false; // By a later state of the conversation.
        bool reply = false;   // The state after an answer, not that of a prompt.
        // Not a file with more than this text: that one belongs to another branch of the conversation, or to one whose
        // prompt ended with what the web server adds only for an answer.
        void own(const LookupResult& f) {
            const uint64_t n = f.metadata.num_tokens;
            if (n > file.metadata.num_tokens && n <= text.tokens.size()) file = f;
        }
        bool waits() const { return !stored && !replaced && users.empty(); }
    };
    // A slot's prompt, and what its conversation takes over from its earlier state, which may be dropped before the
    // prompt was read.
    struct Origin {
        std::vector<int32_t> prompt;
        std::vector<ImageSpan> spans;
        LookupResult file;
        Clock::time_point not_before{};
        void add(const LookupResult& f, Clock::time_point t) {
            if (f.found && (!file.found || f.metadata.num_tokens > file.metadata.num_tokens)) file = f;
            not_before = std::max(not_before, t);
        }
    };
    void mark(int slot, int place, Snapshot text, bool reply) {
        auto [it, is_new] = marks_.try_emplace(place);
        Mark& m = it->second;
        m.reply = reply && (is_new || m.reply); // The same state as a prompt's is a prompt's.
        if (is_new) {
            const Origin& from = origins_[slot];
            m.text = std::move(text); m.own(from.file); m.not_before = from.not_before;
        }
        m.stored = m.replaced = false; // Its file may have been deleted to make room.
        m.users.insert(slot);
    }
    Clock::time_point due(const Mark& m) const {
        return std::max(m.last_used + std::chrono::seconds(cfg_.idle_s), m.not_before);
    }
    struct Held {
        Snapshot text;
        bool on_ssd = false;
    };
    bool in_a_file(const Snapshot& text) const {
        return cache_.stored_in(text.tokens, text.image_spans, text.mtp_valid, /*or_longer=*/true).found;
    }
    // `more` when commands that change the files follow at once: the last of them works out the states.
    bool run(const RankCommand& c, bool more = false) {
        no_.clear();
        const bool ok = all_ranks_(c, no_);
        // A file was stored or deleted, on this rank also when another rank said no. Not by KeepOnly: its list is
        // that of this rank's files.
        if (!more && (c.op == RankOp::Publish || c.op == RankOp::Drop)) held_changed();
        return ok;
    }
    void held_changed() {
        for (auto& [place, h] : held_) h.on_ssd = in_a_file(h.text);
    }
    // Why the last command failed, for a line of the log: on which ranks, or that it was not sent or not answered.
    std::string why(const char* on_rank) const {
        return no_.empty() ? "the command did not reach every rank" : on_rank + no_;
    }
    bool run(RankOp op, const Metadata& key, bool more = false) {
        RankCommand c;
        c.op = op; c.key = key;
        return run(c, more);
    }
    void begin(Clock::time_point now) {
        // Of those that are due at the same time the state after an answer comes last: it then counts as stored in the
        // file of its prompt, when it has less than the least growth over it.
        const auto before = [this](const Mark& a, const Mark& b) {
            return due(a) != due(b) ? due(a) < due(b) : !a.reply && b.reply;
        };
        auto next = marks_.end();
        for (auto it = marks_.begin(); it != marks_.end(); ++it)
            if (it->second.waits() && due(it->second) <= now &&
                (next == marks_.end() || before(it->second, next->second))) next = it;
        if (next == marks_.end()) return;
        Mark& m = next->second;
        const LookupResult hit = cache_.stored_in(m.text.tokens, m.text.image_spans, m.text.mtp_valid);
        if (hit.found) {
            // The state after an answer does not keep the file: the next state of its conversation replaces it.
            if (!m.reply) cache_.rely_on(hit, m.text);
            cache_.exact(hit.metadata); // Counts as a use of the file.
            m.in = hit.metadata;
            m.stored = true;
            drop_earlier(next->first);
            return;
        }
        RankCommand c;
        c.op = RankOp::Begin; c.key = key_ = cache_.describe(m.text); c.text = &m.text; c.place = next->first;
        storing_ = next->first; written_ = 0; last_piece_ = now;
        if (!run(c)) fail(now);
    }
    void fail(Clock::time_point now) {
        log_("a conversation of " + std::to_string(key_.num_tokens) + " tokens (" +
             std::to_string(key_.payload_bytes / 1000000) + " MB) is not stored, " + why("refused or failed on rank") +
             "; next try after " + std::to_string(STORE_RETRY.count()) + " s at the earliest");
        marks_[storing_].not_before = now + STORE_RETRY;
        abort();
        run(RankOp::Drop, key_); // A rank may have published it already.
    }
    void stored() {
        Mark& m = marks_[storing_];
        const int place = std::exchange(storing_, -1);
        const LookupResult older = std::exchange(m.file, cache_.exact(key_));
        m.in = key_;
        m.stored = true;
        if (older.found && older.metadata.num_tokens < key_.num_tokens && !needed(older, place, m.text))
            run(RankOp::Drop, older.metadata);
        drop_earlier(place);
        bool deleted = false;
        for (;;) {
            const LookupResult oldest = cache_.over_limit(key_);
            if (!oldest.found) break;
            deleted = true;
            if (!run(RankOp::Drop, oldest.metadata, /*more=*/true)) break;
        }
        if (deleted) held_changed();
    }
    // The conversation at `place` is stored now. The earlier states that it replaced may have files of their own that
    // it did not take over, such as the file of a prompt beside that of its answer: those go as its older file does.
    void drop_earlier(int place) {
        const Mark& m = marks_[place];
        for (auto& [other, earlier] : marks_) {
            const LookupResult& file = earlier.file;
            if (!earlier.replaced || !file.found || file.metadata.num_tokens >= m.in.num_tokens ||
                !starts_with(m.text.tokens, m.text.image_spans, earlier.text, earlier.text.tokens.size()) ||
                !cache_.has(file.metadata) || needed(file, place, m.text)) continue;
            run(RankOp::Drop, file.metadata);
        }
    }
    // Whether another conversation needs the older file of the one at `place`: one in memory or still being read that
    // starts with it, or one that was not stored because of it. Not the state after an answer: the next request is
    // not sure to start with it, so it keeps no file but its own.
    bool needed(const LookupResult& older, int place, const Snapshot& text) const {
        if (cache_.others_rely_on(older, text)) return true;
        const size_t len = static_cast<size_t>(older.metadata.num_tokens);
        for (const auto& [other, mark] : marks_)
            if (other != place && !mark.replaced && !mark.reply &&
                starts_with(mark.text.tokens, mark.text.image_spans, text, len)) return true;
        for (const auto& [slot, from] : origins_)
            if (starts_with(from.prompt, from.spans, text, len)) return true;
        return false;
    }

    Cache& cache_;
    const Config cfg_;
    AllRanks all_ranks_;
    std::function<void(const std::string&)> log_;
    std::map<int, Mark> marks_; // By the index of the saved prefix.
    std::map<int, Origin> origins_; // By slot.
    std::map<int, Held> held_;  // By the index of the saved prefix, marked or not.
    int storing_ = -1;          // The one that is being stored.
    Metadata key_;
    uint64_t written_ = 0;
    Clock::time_point last_piece_{};
    std::string no_;
};

} // namespace nc::nvme_prefix
