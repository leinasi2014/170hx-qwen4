#include "core/host/perf.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace seppia::perf {
namespace {

std::string format_gate(const Gate& g) {
    if (!g.seen) return "N/A";
    if (!g.off) return "ON";
    return std::string("OFF(") + (g.reason ? g.reason : "unknown") + ")";
}

void write_stderr(std::string_view line) {
    std::string out(line);
    out += '\n';
    std::fwrite(out.data(), 1, out.size(), stderr);
}

}  // namespace

State& state() {
    static State s;
    return s;
}

void State::reset() {
    decode_graph = spec_graph = l2_hints = l2_persist = prefill_gemm_pin = sliding_l2_split =
        moe_mma = {};
    std::lock_guard<std::mutex> lk(notes_mu);
    notes.clear();
    emitted_notes.clear();
}

void State::note(const char* tag, const char* reason) {
    std::lock_guard<std::mutex> lk(notes_mu);
    auto& entry = notes[tag ? tag : "unknown"];
    ++entry.first;
    if (entry.second.empty() && reason && *reason) entry.second = reason;
}

EmitLines State::take_emit(const Summary& s) const {
    const double accept = s.spec_rounds > 0
                              ? static_cast<double>(s.spec_accepted_tokens) / static_cast<double>(s.spec_rounds)
                              : 0.0;
    const double total_s = s.prefill_s + s.decode_s;
    const char* kv_ptr = s.kv_format.empty() ? "" : s.kv_format.data();
    const char* reuse_ptr = s.reuse_mode.empty() ? "" : s.reuse_mode.data();
    char buf[768];
    std::snprintf(
        buf, sizeof(buf),
        "[seppia:perf] decode_graph=%s spec_graph=%s l2_hints=%s l2_persist=%s "
        "prefill_gemm_pin=%s sliding_l2_split=%s moe_mma=%s kv_format=%.*s reuse=%.*s "
        "reused=%d prefilled=%d generated=%d accept=%.2f/rnd prefill=%.3fs decode=%.3fs "
        "ttft=%.3fs total=%.3fs",
        format_gate(decode_graph).c_str(), format_gate(spec_graph).c_str(),
        format_gate(l2_hints).c_str(), format_gate(l2_persist).c_str(),
        format_gate(prefill_gemm_pin).c_str(), format_gate(sliding_l2_split).c_str(),
        format_gate(moe_mma).c_str(),
        static_cast<int>(s.kv_format.size()), kv_ptr,
        static_cast<int>(s.reuse_mode.size()), reuse_ptr,
        s.reused_tokens, s.prompt_tokens - s.reused_tokens,
        s.generated_tokens, accept, s.prefill_s, s.decode_s, s.ttft_s, total_s);

    EmitLines out{};
    out.summary = buf;

    std::string warns;
    auto add_warn = [&](std::string_view item) {
        if (!warns.empty()) warns += "; ";
        warns += item;
    };
    const std::pair<const char*, const Gate*> gates[] = {
        {"decode_graph", &decode_graph},
        {"spec_graph", &spec_graph},
        {"l2_hints", &l2_hints},
        {"l2_persist", &l2_persist},
        {"prefill_gemm_pin", &prefill_gemm_pin},
        {"sliding_l2_split", &sliding_l2_split},
        {"moe_mma", &moe_mma},
    };
    for (const auto& [name, g] : gates) {
        if (g->warn_off) {
            add_warn(std::string(name) + "=OFF(" + (g->reason ? g->reason : "unknown") + ")");
        }
    }
    struct NoteDelta {
        std::string tag;
        std::size_t count;
        std::string reason;
    };
    std::vector<NoteDelta> deltas;
    {
        std::lock_guard<std::mutex> lk(notes_mu);
        for (const auto& [tag, info] : notes) {
            const auto it = emitted_notes.find(tag);
            const std::size_t prev = it != emitted_notes.end() ? it->second : 0;
            if (info.first > prev) {
                deltas.push_back(NoteDelta{tag, info.first - prev, info.second});
                emitted_notes[tag] = info.first;
            }
        }
    }
    std::sort(deltas.begin(), deltas.end(),
              [](const NoteDelta& a, const NoteDelta& b) { return a.tag < b.tag; });
    for (const NoteDelta& d : deltas) {
        add_warn(d.tag + "(x" + std::to_string(d.count) + ": " +
                 (d.reason.empty() ? std::string("fallback") : d.reason) + ")");
    }
    if (!warns.empty()) out.warning = "[seppia:perf:warn] " + warns;
    return out;
}

void State::emit(const Summary& s) const {
    const EmitLines lines = take_emit(s);
    write_stderr(lines.summary);
    if (!lines.warning.empty()) write_stderr(lines.warning);
}

}  // namespace seppia::perf
