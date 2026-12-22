#include "core/host/gguf.h"
#include "text/chat.h"
#include "text/pretokenize.h"
#include "text/tokenizer.h"
#include "text/unicode.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace seppia::text;
using Json = nlohmann::json;

constexpr std::string_view k_split_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

constexpr std::string_view k_qwen4_split_pattern =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

std::array<std::string, 256> byte_symbols() {
  std::array<std::string, 256> out;
  std::int32_t next = 256;
  for (int b = 0; b < 256; ++b) {
    const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    out[static_cast<std::size_t>(b)] = unicode::codepoint_to_utf8(visible ? b : next++);
  }
  return out;
}

std::string to_byte_level(std::string_view raw, const std::array<std::string, 256>& syms) {
  std::string out;
  for (const char c : raw) out += syms[static_cast<unsigned char>(c)];
  return out;
}

struct SyntheticVocab {
  std::vector<std::string> tokens;
  std::vector<std::int32_t> token_types;
  std::vector<std::string> merges;
  std::int32_t bos_id = -1;
  std::int32_t eos_id = -1;
  std::string hf_json;
  std::string chat_template;
};

SyntheticVocab build_synthetic_vocab(std::string_view split_pattern = k_split_pattern) {
  SyntheticVocab v;
  const auto syms = byte_symbols();
  Json vocab_obj = Json::object();

  for (int b = 0; b < 256; ++b) {
    vocab_obj[syms[static_cast<std::size_t>(b)]] = b;
    v.tokens.push_back(syms[static_cast<std::size_t>(b)]);
    v.token_types.push_back(1);
  }

  const auto add_merge = [&](std::string_view left_raw, std::string_view right_raw) {
    const std::string l = to_byte_level(left_raw, syms);
    const std::string r = to_byte_level(right_raw, syms);
    const std::string merged = l + r;
    const auto id = static_cast<std::int32_t>(v.tokens.size());
    vocab_obj[merged] = id;
    v.tokens.push_back(merged);
    v.token_types.push_back(1);
    v.merges.push_back(l + " " + r);
  };

  add_merge("H", "e");
  add_merge("He", "l");
  add_merge("Hel", "l");
  add_merge("Hell", "o");
  add_merge(" ", "w");
  add_merge(" w", "o");
  add_merge(" wo", "r");
  add_merge(" wor", "l");
  add_merge(" worl", "d");
  add_merge("'", "m");
  add_merge("'", "t");
  add_merge("d", "o");
  add_merge("do", "n");
  add_merge("'", "h");
  add_merge("'h", "i");
  add_merge("1", "2");
  add_merge(" ", " ");

  Json added_arr = Json::array();
  const auto add_special = [&](std::string_view content, std::int32_t gguf_type, bool special) {
    const auto id = static_cast<std::int32_t>(v.tokens.size());
    v.tokens.push_back(std::string(content));
    v.token_types.push_back(gguf_type);
    added_arr.push_back({{"id", id},
                         {"content", std::string(content)},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", false},
                         {"special", special}});
    return id;
  };

  v.bos_id = add_special(k_message_system, 3, true);
  v.eos_id = add_special(k_endoftext, 3, true);
  add_special(k_message_user, 3, true);
  add_special(k_message_model, 3, true);
  add_special(k_message_tool, 3, true);
  add_special(k_content_text, 3, true);
  add_special(k_content_thinking, 3, true);
  add_special(k_content_image, 3, true);
  add_special(k_content_invoke_tool_json, 3, true);
  add_special(k_content_invoke_tool_text, 3, true);
  add_special(k_content_tool_error, 3, true);
  add_special(k_end_message, 3, true);
  add_special(k_end_sampling, 3, true);
  add_special(k_image_placeholder, 5, true);
  add_special("<|custom_user_tok|>", 4, false);
  add_special("<|custom_user_tok_long|>", 4, false);

  Json root = {
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array({{{"type", "Split"},
                       {"pattern", {{"Regex", std::string(split_pattern)}}},
                       {"behavior", "Isolated"},
                       {"invert", false}},
                      {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}}},
      {"added_tokens", added_arr},
      {"model",
       {{"type", "BPE"},
        {"ignore_merges", true},
        {"byte_fallback", false},
        {"dropout", nullptr},
        {"vocab", vocab_obj},
        {"merges", v.merges}}},
  };
  v.hf_json = root.dump();
  v.chat_template =
      "{%- for m in messages -%}"
      "{%- if m.role == 'system' -%}<|message_system|><|content_text|>{{ m.content }}<|end_message|>"
      "{%- elif m.role == 'user' -%}<|message_user|><|content_text|>{{ m.content }}<|end_message|>"
      "{%- elif m.role == 'assistant' -%}"
      "{%- if m.reasoning_content -%}<|message_model|><|content_thinking|>{{ m.reasoning_content }}<|end_message|>{%- endif -%}"
      "{%- if m.content -%}<|message_model|><|content_text|>{{ m.content }}<|end_message|>{%- endif -%}"
      "{%- endif -%}"
      "{%- endfor -%}";
  return v;
}

class GgufWriter {
 public:
  void u32(std::uint32_t v) { append(&v, sizeof(v)); }
  void i32(std::int32_t v) { append(&v, sizeof(v)); }
  void u64(std::uint64_t v) { append(&v, sizeof(v)); }

  void str(std::string_view s) {
    u64(s.size());
    append(s.data(), s.size());
  }

  void kv_string(std::string_view key, std::string_view val) {
    str(key);
    u32(static_cast<std::uint32_t>(seppia::gguf::ValueType::string));
    str(val);
    ++kv_count_;
  }

  void kv_u32(std::string_view key, std::uint32_t val) {
    str(key);
    u32(static_cast<std::uint32_t>(seppia::gguf::ValueType::uint32));
    u32(val);
    ++kv_count_;
  }

  void kv_string_array(std::string_view key, const std::vector<std::string>& vals) {
    str(key);
    u32(static_cast<std::uint32_t>(seppia::gguf::ValueType::array));
    u32(static_cast<std::uint32_t>(seppia::gguf::ValueType::string));
    u64(vals.size());
    for (const auto& s : vals) str(s);
    ++kv_count_;
  }

  void kv_i32_array(std::string_view key, const std::vector<std::int32_t>& vals) {
    str(key);
    u32(static_cast<std::uint32_t>(seppia::gguf::ValueType::array));
    u32(static_cast<std::uint32_t>(seppia::gguf::ValueType::int32));
    u64(vals.size());
    for (const std::int32_t x : vals) i32(x);
    ++kv_count_;
  }

  void write_file(const std::filesystem::path& path) const {
    std::vector<std::uint8_t> header;
    const auto put = [&](const void* p, std::size_t n) {
      const auto* b = static_cast<const std::uint8_t*>(p);
      header.insert(header.end(), b, b + n);
    };
    const char magic[4] = {'G', 'G', 'U', 'F'};
    const std::uint32_t version = 3;
    const std::uint64_t tensor_count = 0;
    put(magic, 4);
    put(&version, 4);
    put(&tensor_count, 8);
    put(&kv_count_, 8);

    std::ofstream out(path, std::ios::binary);
    SEPPIA_TEST_CHECK(out.good());
    out.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(body_.data()), static_cast<std::streamsize>(body_.size()));
    const std::size_t total = header.size() + body_.size();
    const std::size_t pad = (32 - (total % 32)) % 32;
    for (std::size_t i = 0; i < pad; ++i) out.put('\0');
    SEPPIA_TEST_CHECK(out.good());
  }

 private:
  void append(const void* p, std::size_t n) {
    const auto* b = static_cast<const std::uint8_t*>(p);
    body_.insert(body_.end(), b, b + n);
  }

  std::uint64_t kv_count_ = 0;
  std::vector<std::uint8_t> body_;
};

class SyncBarrier {
 public:
  explicit SyncBarrier(int count) : threshold_(count), count_(count) {}

  void arrive_and_wait() {
    std::unique_lock lk(mu_);
    const int gen = gen_;
    if (--count_ == 0) {
      ++gen_;
      count_ = threshold_;
      cv_.notify_all();
    } else {
      cv_.wait(lk, [&] { return gen_ != gen; });
    }
  }

 private:
  int threshold_ = 0;
  int count_ = 0;
  int gen_ = 0;
  std::mutex mu_;
  std::condition_variable cv_;
};

Tokenizer make_custom_tok(const std::array<std::string, 256>& syms,
                          const std::vector<std::pair<std::string, std::string>>& merge_pairs,
                          const std::vector<std::string>& extra_vocab,
                          const std::vector<std::string>& added_strs,
                          bool ignore_merges, bool use_qwen4, bool use_nfc = false) {
  Json vocab_obj = Json::object();
  std::int32_t next_id = 0;
  for (int b = 0; b < 256; ++b) vocab_obj[syms[static_cast<std::size_t>(b)]] = next_id++;
  std::vector<std::string> merges;
  for (const auto& [l, r] : merge_pairs) {
    const std::string ls = to_byte_level(l, syms);
    const std::string rs = to_byte_level(r, syms);
    const std::string ms = ls + rs;
    if (!vocab_obj.contains(ms)) vocab_obj[ms] = next_id++;
    merges.push_back(ls + " " + rs);
  }
  for (const std::string& raw : extra_vocab) {
    const std::string sym = to_byte_level(raw, syms);
    if (!vocab_obj.contains(sym)) vocab_obj[sym] = next_id++;
  }
  Json added_arr = Json::array();
  for (const std::string& s : added_strs) {
    added_arr.push_back({{"id", next_id++},
                         {"content", s},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", false},
                         {"special", true}});
  }
  const std::string_view pat = use_qwen4 ? k_qwen4_split_pattern : k_split_pattern;
  Json root = {
      {"normalizer", use_nfc ? Json::object({{"type", "NFC"}}) : Json(nullptr)},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array({
             {{"type", "Split"},
              {"pattern", {{"Regex", std::string(pat)}}},
              {"behavior", "Isolated"},
              {"invert", false}},
             {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
         })}}},
      {"decoder", {{"type", "ByteLevel"}}},
      {"added_tokens", added_arr},
      {"model",
       {{"type", "BPE"},
        {"ignore_merges", ignore_merges},
        {"byte_fallback", false},
        {"dropout", nullptr},
        {"vocab", vocab_obj},
        {"merges", merges}}},
  };
  return Tokenizer::from_json(root.dump());
}

std::vector<std::string> collect_pieces(std::string_view text, Tokenizer::SplitRule rule) {
  std::vector<std::string> out;
  scan_pieces(
      text, rule,
      [](void* raw, std::span<const std::string_view> pieces) {
        auto* dst = static_cast<std::vector<std::string>*>(raw);
        for (const std::string_view p : pieces) dst->emplace_back(p);
      },
      &out);
  return out;
}

}  // namespace

int main() {
  return seppia::test::run("text_tokenizer", [] {
    const SyntheticVocab sv = build_synthetic_vocab();
    const Tokenizer hf_tok = Tokenizer::from_json(sv.hf_json);

    seppia::test::TempDir tmp("seppia_tok_test");
    const auto gguf_path = tmp.child("synthetic.gguf");
    {
      GgufWriter w;
      w.kv_string("tokenizer.ggml.model", "gpt2");
      w.kv_string("tokenizer.ggml.pre", "o200k");
      w.kv_u32("tokenizer.ggml.bos_token_id", static_cast<std::uint32_t>(sv.bos_id));
      w.kv_u32("tokenizer.ggml.eos_token_id", static_cast<std::uint32_t>(sv.eos_id));
      w.kv_string_array("tokenizer.ggml.tokens", sv.tokens);
      w.kv_i32_array("tokenizer.ggml.token_type", sv.token_types);
      w.kv_string_array("tokenizer.ggml.merges", sv.merges);
      w.kv_string("tokenizer.chat_template", sv.chat_template);
      w.write_file(gguf_path);
    }

    const seppia::gguf::File gfile(gguf_path);
    const Tokenizer gguf_tok = Tokenizer::from_gguf(gfile);
    const Tokenizer gguf_via_load = Tokenizer::load(gguf_path);

    SEPPIA_TEST_EQ(gguf_tok.vocab_size(), hf_tok.vocab_size());
    SEPPIA_TEST_EQ(gguf_tok.added_tokens().size(), hf_tok.added_tokens().size());
    SEPPIA_TEST_CHECK(gguf_tok.bos_token_id().has_value());
    SEPPIA_TEST_EQ(*gguf_tok.bos_token_id(), sv.bos_id);
    SEPPIA_TEST_CHECK(gguf_tok.eos_token_id().has_value());
    SEPPIA_TEST_EQ(*gguf_tok.eos_token_id(), sv.eos_id);
    SEPPIA_TEST_EQ(gguf_tok.pre_tokenizer(), std::string_view("o200k"));
    SEPPIA_TEST_CHECK(gguf_tok.split_rule() == Tokenizer::SplitRule::inkling2);

    const auto custom_id = gguf_tok.token_id("<|custom_user_tok|>");
    const auto custom_long_id = gguf_tok.token_id("<|custom_user_tok_long|>");
    const auto unused_id = gguf_tok.token_id(k_image_placeholder);
    SEPPIA_TEST_CHECK(custom_id.has_value() && custom_long_id.has_value() && unused_id.has_value());
    SEPPIA_TEST_CHECK(gguf_tok.is_added(*custom_id) && !gguf_tok.is_special(*custom_id));
    SEPPIA_TEST_CHECK(gguf_tok.is_added(*unused_id) && gguf_tok.is_special(*unused_id));

    const std::vector<std::string> samples = {
        "",
        "Hello world",
        "  Hello world! I'm 123456789.",
        "café 中文 😀👍🏽",
        "<|message_user|><|content_text|>Hello world<|end_message|><|endoftext|>",
        "<|custom_user_tok_long|><|custom_user_tok|>Hello",
        "a<|unused_200054|>b",
    };

    for (const std::string& s : samples) {
      const auto hf_sp = hf_tok.encode(s, true);
      const auto gg_sp = gguf_tok.encode(s, true);
      const auto ld_sp = gguf_via_load.encode(s, true);
      SEPPIA_TEST_CHECK(hf_sp == gg_sp);
      SEPPIA_TEST_CHECK(hf_sp == ld_sp);
      SEPPIA_TEST_EQ(gguf_tok.decode(gg_sp), s);
      SEPPIA_TEST_EQ(gguf_tok.decode_lossy(gg_sp), s);

      const auto hf_pl = hf_tok.encode(s, false);
      const auto gg_pl = gguf_tok.encode(s, false);
      SEPPIA_TEST_CHECK(hf_pl == gg_pl);
      SEPPIA_TEST_EQ(gguf_tok.decode(gg_pl), s);
    }

    const auto merged_hello = gguf_tok.encode("Hello world", false);
    SEPPIA_TEST_EQ(merged_hello.size(), std::size_t{2});

    const auto lm_ids = gguf_tok.encode("<|custom_user_tok_long|>", true);
    SEPPIA_TEST_EQ(lm_ids.size(), std::size_t{1});
    SEPPIA_TEST_EQ(lm_ids[0], *custom_long_id);

    std::vector<int32_t> b_ids;
    std::vector<TokenBoundary> boundaries;
    const std::string b_text = "Hello<|end_message|> world<|endoftext|>";
    gguf_tok.encode_special(b_text, b_ids, &boundaries, 10);
    SEPPIA_TEST_EQ(boundaries.size(), std::size_t{2});
    SEPPIA_TEST_EQ(boundaries[0].byte, std::size_t{10 + 5 + k_end_message.size()});
    SEPPIA_TEST_EQ(boundaries[1].byte, std::size_t{10 + b_text.size()});
    SEPPIA_TEST_EQ(boundaries[1].tokens, b_ids.size());

    SEPPIA_TEST_CHECK(gguf_tok.token_bytes(-1).empty());
    SEPPIA_TEST_CHECK(gguf_tok.token_bytes(1 << 20).empty());
    SEPPIA_TEST_CHECK(gguf_tok.token_bytes_view(-1).empty());
    SEPPIA_TEST_CHECK(!gguf_tok.token_id("<|missing|>").has_value());

    const ChatFormat gguf_fmt = ChatFormat::from_gguf(gfile);
    const ChatFormat load_fmt = ChatFormat::load(gguf_path);
    const nlohmann::ordered_json msgs = {
        {{"role", "developer"}, {"content", "Be concise."}},
        {{"role", "user"}, {"content", "Hello world"}},
        {{"role", "assistant"}, {"reasoning", "think"}, {"content", "Hi"}},
        {{"role", "user"}, {"content", "Again"}},
    };
    ChatOptions opts;
    opts.enable_thinking = false;
    const RenderedPrompt p1 = gguf_fmt.render(msgs, nullptr, opts);
    const RenderedPrompt p2 = load_fmt.render(msgs, nullptr, opts);
    SEPPIA_TEST_EQ(p1.text, p2.text);
    SEPPIA_TEST_CHECK(p1.ids == p2.ids);
    SEPPIA_TEST_CHECK(p1.prefill_ids == gguf_fmt.no_thinking_prefill());
    SEPPIA_TEST_CHECK(p1.text.find("<|message_system|><|content_text|>Be concise.<|end_message|>") != std::string::npos);
    SEPPIA_TEST_CHECK(p1.text.find("<|message_model|><|content_thinking|>think<|end_message|>") != std::string::npos);
    SEPPIA_TEST_CHECK(p1.text.ends_with("<|message_model|><|content_text|>"));

    const RenderedPrompt p_warm = gguf_fmt.render(msgs, nullptr, opts);
    SEPPIA_TEST_EQ(p_warm.text, p1.text);
    SEPPIA_TEST_CHECK(p_warm.ids == p1.ids);

    const auto bad_gguf = tmp.child("bad.gguf");
    {
      GgufWriter w;
      w.kv_string("tokenizer.ggml.model", "gpt2");
      w.write_file(bad_gguf);
    }
    const seppia::gguf::File bad_file(bad_gguf);
    SEPPIA_TEST_THROWS(Tokenizer::from_gguf(bad_file), std::invalid_argument);
    SEPPIA_TEST_THROWS(ChatFormat::from_gguf(bad_file), std::invalid_argument);

    const SyntheticVocab q4_sv = build_synthetic_vocab(k_qwen4_split_pattern);
    const Tokenizer q4_json_tok = Tokenizer::from_json(q4_sv.hf_json);
    const auto q4_gguf_path = tmp.child("qwen4_tok.gguf");
    {
      GgufWriter w;
      w.kv_string("tokenizer.ggml.model", "gpt2");
      w.kv_string("tokenizer.ggml.pre", "qwen35");
      w.kv_string_array("tokenizer.ggml.tokens", q4_sv.tokens);
      w.kv_i32_array("tokenizer.ggml.token_type", q4_sv.token_types);
      w.kv_string_array("tokenizer.ggml.merges", q4_sv.merges);
      w.write_file(q4_gguf_path);
    }
    const seppia::gguf::File q4_gfile(q4_gguf_path);
    const Tokenizer q4_gguf_tok = Tokenizer::from_gguf(q4_gfile);
    SEPPIA_TEST_EQ(q4_gguf_tok.pre_tokenizer(), std::string_view("qwen35"));
    SEPPIA_TEST_CHECK(q4_gguf_tok.split_rule() == Tokenizer::SplitRule::qwen4);

    SEPPIA_TEST_EQ(hf_tok.encode("123", false).size(), std::size_t{2});
    SEPPIA_TEST_EQ(q4_json_tok.encode("123", false).size(), std::size_t{3});
    SEPPIA_TEST_EQ(q4_json_tok.encode("don't", false).size(), std::size_t{2});
    SEPPIA_TEST_EQ(q4_json_tok.encode("'hi", false).size(), std::size_t{1});

    for (const std::string_view s : {"don't I'm 12345 'hi Hello world!\n  ", "caf\xc3\xa9 9876"}) {
      const auto a = q4_json_tok.encode(s, false);
      const auto b = q4_gguf_tok.encode(s, false);
      SEPPIA_TEST_CHECK(a == b);
      SEPPIA_TEST_EQ(q4_json_tok.decode(a), std::string(s));
    }

    {
      const auto& lut = ascii_class_table();
      for (int cp = 0; cp < 128; ++cp) {
        SEPPIA_TEST_EQ(lut[static_cast<std::size_t>(cp)], classify_codepoint(cp));
      }
    }

    {
      const auto ab_ink = collect_pieces("A\xE4\xB8\xAD" "B", Tokenizer::SplitRule::inkling2);
      SEPPIA_TEST_EQ(ab_ink.size(), std::size_t{2});
      SEPPIA_TEST_EQ(ab_ink[0], std::string("A\xE4\xB8\xAD"));
      SEPPIA_TEST_EQ(ab_ink[1], std::string("B"));

      const auto abb_ink = collect_pieces("A\xE4\xB8\xAD\xE4\xB8\xAD" "B", Tokenizer::SplitRule::inkling2);
      SEPPIA_TEST_EQ(abb_ink.size(), std::size_t{2});
      SEPPIA_TEST_EQ(abb_ink[0], std::string("A\xE4\xB8\xAD\xE4\xB8\xAD"));
      SEPPIA_TEST_EQ(abb_ink[1], std::string("B"));

      const auto mark_a = collect_pieces("\xCC\x81" "A", Tokenizer::SplitRule::inkling2);
      SEPPIA_TEST_EQ(mark_a.size(), std::size_t{2});
      SEPPIA_TEST_EQ(mark_a[0], std::string("\xCC\x81"));
      SEPPIA_TEST_EQ(mark_a[1], std::string("A"));

      const auto long_s_ink = collect_pieces("don'\xC5\xBF", Tokenizer::SplitRule::inkling2);
      SEPPIA_TEST_EQ(long_s_ink.size(), std::size_t{1});
      SEPPIA_TEST_EQ(long_s_ink[0], std::string("don'\xC5\xBF"));

      const auto long_s_q4 = collect_pieces("don'\xC5\xBF", Tokenizer::SplitRule::qwen4);
      SEPPIA_TEST_EQ(long_s_q4.size(), std::size_t{2});
      SEPPIA_TEST_EQ(long_s_q4[0], std::string("don"));
      SEPPIA_TEST_EQ(long_s_q4[1], std::string("'\xC5\xBF"));

      const auto ws_ink = collect_pieces("   \n  hello   ", Tokenizer::SplitRule::inkling2);
      SEPPIA_TEST_EQ(ws_ink.size(), std::size_t{4});
      SEPPIA_TEST_EQ(ws_ink[0], std::string("   \n"));
      SEPPIA_TEST_EQ(ws_ink[1], std::string(" "));
      SEPPIA_TEST_EQ(ws_ink[2], std::string(" hello"));
      SEPPIA_TEST_EQ(ws_ink[3], std::string("   "));

      SEPPIA_TEST_CHECK(collect_pieces("", Tokenizer::SplitRule::inkling2).empty());
      const auto one_piece = collect_pieces("x", Tokenizer::SplitRule::qwen4);
      SEPPIA_TEST_EQ(one_piece.size(), std::size_t{1});
      SEPPIA_TEST_EQ(one_piece[0], std::string("x"));
    }

    {
      const auto syms = byte_symbols();

      const Tokenizer no_added = make_custom_tok(syms, {{"a", "b"}}, {}, {}, true, false);
      SEPPIA_TEST_EQ(no_added.decode(no_added.encode("ab cd", true)), std::string("ab cd"));

      const Tokenizer one_byte_added = make_custom_tok(syms, {}, {}, {"$", "<"}, true, false);
      const auto oba_ids = one_byte_added.encode("$x<", true);
      SEPPIA_TEST_EQ(oba_ids.size(), std::size_t{3});
      SEPPIA_TEST_EQ(oba_ids[0], *one_byte_added.token_id("$"));
      SEPPIA_TEST_EQ(oba_ids[2], *one_byte_added.token_id("<"));

      const Tokenizer two_bucket_tok =
          make_custom_tok(syms, {{"a", "b"}}, {}, {"<|s|>", "[EOS]"}, true, false);
      for (std::size_t pad = 0; pad < 16u; ++pad) {
        const std::string s = std::string(pad, 'x') + "<|s|>mid[EOS]tail";
        const auto ids = two_bucket_tok.encode(s, true);
        SEPPIA_TEST_EQ(two_bucket_tok.decode(ids), s);
        SEPPIA_TEST_CHECK(std::find(ids.begin(), ids.end(), *two_bucket_tok.token_id("<|s|>")) != ids.end());
        SEPPIA_TEST_CHECK(std::find(ids.begin(), ids.end(), *two_bucket_tok.token_id("[EOS]")) != ids.end());
      }

      const Tokenizer long_lcp = make_custom_tok(
          syms, {}, {}, {"<|long_prefix_a|>", "<|long_prefix_b|>", "<|a|>", "<|a|>extra"}, true, false);
      const auto lcp_ids =
          long_lcp.encode("<|a|>extra<|long_prefix_b|><|a|><|long_prefix_a|>", true);
      SEPPIA_TEST_EQ(lcp_ids.size(), std::size_t{4});
      SEPPIA_TEST_EQ(lcp_ids[0], *long_lcp.token_id("<|a|>extra"));
      SEPPIA_TEST_EQ(lcp_ids[1], *long_lcp.token_id("<|long_prefix_b|>"));
      SEPPIA_TEST_EQ(lcp_ids[2], *long_lcp.token_id("<|a|>"));
      SEPPIA_TEST_EQ(lcp_ids[3], *long_lcp.token_id("<|long_prefix_a|>"));

      std::vector<std::string> many_added;
      many_added.reserve(2048);
      for (int i = 0; i < 2048; ++i) many_added.push_back("<|tok_" + std::to_string(i) + "|>");
      const Tokenizer big_added = make_custom_tok(syms, {{"a", "b"}}, {}, many_added, true, false);
      const std::string html_str =
          "<|tok_0|><div>a < b && c < d</div><|tok_2047|><span>ab</span>";
      const auto big_ids = big_added.encode(html_str, true);
      SEPPIA_TEST_EQ(big_ids.front(), *big_added.token_id("<|tok_0|>"));
      SEPPIA_TEST_EQ(big_added.decode(big_ids), html_str);

      const Tokenizer non_fold = make_custom_tok(syms, {{"x", "y"}}, {"xyzw"}, {}, false, false);
      const auto nf_ids1 = non_fold.encode("xyzw", false);
      const auto nf_ids2 = non_fold.encode("xyzw", false);
      SEPPIA_TEST_CHECK(nf_ids1 == nf_ids2);
      SEPPIA_TEST_EQ(nf_ids1.size(), std::size_t{3});
      SEPPIA_TEST_EQ(non_fold.decode(nf_ids1), std::string("xyzw"));

      const Tokenizer nfc_tok = make_custom_tok(syms, {{"a", "b"}}, {}, {}, false, true, true);
      SEPPIA_TEST_CHECK(nfc_tok.encode("cafe\xCC\x81", false) == nfc_tok.encode("caf\xC3\xA9", false));
      {
        Json bad_norm = Json::parse(sv.hf_json);
        bad_norm["normalizer"] = Json::object({{"type", "NFD"}});
        SEPPIA_TEST_THROWS(Tokenizer::from_json(bad_norm.dump()), std::invalid_argument);
      }

      const Tokenizer unsafe_bpe =
          make_custom_tok(syms, {{"a", "b"}, {"ab", "c"}, {"b", "c"}}, {}, {}, false, false);
      const Tokenizer unsafe_rev =
          make_custom_tok(syms, {{"ab", "c"}, {"a", "b"}}, {}, {}, false, false);
      SEPPIA_TEST_EQ(unsafe_bpe.decode(unsafe_bpe.encode("abcab", false)), std::string("abcab"));
      const auto ur_ids = unsafe_rev.encode("abcab", false);
      SEPPIA_TEST_EQ(ur_ids.size(), std::size_t{2});
      SEPPIA_TEST_EQ(unsafe_rev.token_bytes(ur_ids[0]), std::string("abc"));
      SEPPIA_TEST_EQ(unsafe_rev.token_bytes(ur_ids[1]), std::string("ab"));

      const Tokenizer wc_tok =
          make_custom_tok(syms, {{"a", "b"}, {"c", "d"}, {"e", "f"}}, {}, {}, false, false);
      const std::string slice15_a("abcdefghijklmno");
      const std::string slice15_b("abcdefghijklmnq");
      const std::string slice16_a("abcdefghijklmnop");
      const std::string slice16_b("abcdefghijklmnoq");
      SEPPIA_TEST_EQ(wc_tok.decode(wc_tok.encode(slice15_a, false)), slice15_a);
      SEPPIA_TEST_EQ(wc_tok.decode(wc_tok.encode(slice15_b, false)), slice15_b);
      SEPPIA_TEST_CHECK(wc_tok.encode(slice15_a, false) != wc_tok.encode(slice15_b, false));
      SEPPIA_TEST_EQ(wc_tok.decode(wc_tok.encode(slice16_a, false)), slice16_a);
      SEPPIA_TEST_EQ(wc_tok.decode(wc_tok.encode(slice16_b, false)), slice16_b);
      SEPPIA_TEST_CHECK(wc_tok.encode(slice16_a, false) != wc_tok.encode(slice16_b, false));

      const std::string long_word(100u * 1024u, 'a');
      const auto lw_ids = unsafe_bpe.encode(long_word, false);
      SEPPIA_TEST_EQ(unsafe_bpe.decode(lw_ids), long_word);

      const std::vector<int32_t> bad_utf8_ids = {
          static_cast<int32_t>('A'), 0xFF, static_cast<int32_t>('B'), -5, 9999999};
      SEPPIA_TEST_EQ(wc_tok.decode(bad_utf8_ids), std::string("A\xFF" "B", 3));
      SEPPIA_TEST_EQ(wc_tok.decode_lossy(bad_utf8_ids), std::string("A\xEF\xBF\xBD" "B"));
    }

    {
      std::mt19937 rng(0x5E991Au);
      const std::array<std::string_view, 5> units = {
          "Hello world! I'm 123456.\n",
          "alpha beta gamma delta epsilon\n",
          "k123 flag true arr 123456789\n",
          "caf\xC3\xA9 A\xE4\xB8\xAD" "B don'\xC5\xBF \xCC\x81" "A\n",
          "<|end_message|>Hello world<|custom_user_tok_long|>\n",
      };
      for (const Tokenizer* tok_ptr : {&hf_tok, &q4_json_tok}) {
        for (int trial = 0; trial < 10; ++trial) {
          std::string doc;
          std::vector<std::string> pieces_src;
          const std::size_t target = 72u * 1024u + static_cast<std::size_t>(rng() % 24576u);
          while (doc.size() < target) {
            const std::string_view u = units[rng() % units.size()];
            doc.append(u);
            pieces_src.emplace_back(u);
          }
          std::vector<int32_t> par_ids;
          std::vector<TokenBoundary> par_b;
          tok_ptr->encode_special(doc, par_ids, &par_b, 17u);

          std::vector<int32_t> ser_ids;
          std::vector<TokenBoundary> ser_b;
          std::size_t byte_off = 0;
          for (const std::string& seg : pieces_src) {
            tok_ptr->encode_special(seg, ser_ids, &ser_b, 17u + byte_off);
            byte_off += seg.size();
          }
          SEPPIA_TEST_CHECK(par_ids == ser_ids);
          SEPPIA_TEST_EQ(par_b.size(), ser_b.size());
          for (std::size_t i = 0; i < par_b.size(); ++i) {
            SEPPIA_TEST_EQ(par_b[i].byte, ser_b[i].byte);
            SEPPIA_TEST_EQ(par_b[i].tokens, ser_b[i].tokens);
          }
        }
      }

      std::string tier2_doc;
      while (tier2_doc.size() < 96u * 1024u) tier2_doc += "Hello world alpha123 ";
      tier2_doc.pop_back();
      std::vector<WorkChunk> tier2_chunks;
      split_ordinary_chunks(tier2_doc, 0u, 0u, Tokenizer::SplitRule::inkling2, tier2_chunks);
      SEPPIA_TEST_CHECK(tier2_chunks.size() >= 4u);
      std::vector<int32_t> tier2_ser;
      for (const WorkChunk& c : tier2_chunks) {
        const auto part = hf_tok.encode(
            std::string_view(tier2_doc).substr(c.byte_begin, c.byte_end - c.byte_begin), false);
        tier2_ser.insert(tier2_ser.end(), part.begin(), part.end());
      }
      SEPPIA_TEST_CHECK(hf_tok.encode(tier2_doc, false) == tier2_ser);

      std::string tier3_doc;
      while (tier3_doc.size() < 96u * 1024u) {
        tier3_doc += "{\"id\":123456,\"ok\":true,\"arr\":[1,2,3]},";
      }
      std::vector<WorkChunk> tier3_chunks;
      split_ordinary_chunks(tier3_doc, 0u, 0u, Tokenizer::SplitRule::qwen4, tier3_chunks);
      SEPPIA_TEST_CHECK(tier3_chunks.size() >= 4u);
      std::vector<int32_t> tier3_ser;
      for (const WorkChunk& c : tier3_chunks) {
        const auto part = q4_json_tok.encode(
            std::string_view(tier3_doc).substr(c.byte_begin, c.byte_end - c.byte_begin), false);
        tier3_ser.insert(tier3_ser.end(), part.begin(), part.end());
      }
      SEPPIA_TEST_CHECK(q4_json_tok.encode(tier3_doc, false) == tier3_ser);
    }

    {
      nlohmann::ordered_json conv = nlohmann::ordered_json::array();
      std::vector<int32_t> prev_cold;
      std::vector<int32_t> prev_warm;
      std::string body(12u * 1024u, ' ');
      for (std::size_t i = 0; i < body.size(); ++i) {
        body[i] = (i % 64u == 63u) ? '\n' : static_cast<char>('a' + (i % 26u));
      }
      for (int turn = 0; turn < 10; ++turn) {
        conv.push_back({{"role", (turn & 1) == 0 ? "user" : "assistant"},
                        {"content", "Turn " + std::to_string(turn) + "\n" + body}});
        const RenderedPrompt rp = gguf_fmt.render(conv, nullptr, opts);
        const std::vector<int32_t> cold = gguf_tok.encode(rp.text, true);
        SEPPIA_TEST_CHECK(cold == rp.ids);
        if (!prev_cold.empty()) {
          const std::size_t prefix_len = prev_cold.size() - 2u;
          SEPPIA_TEST_CHECK(cold.size() > prefix_len);
          SEPPIA_TEST_CHECK(std::equal(prev_cold.begin(),
                                       prev_cold.begin() + static_cast<std::ptrdiff_t>(prefix_len),
                                       cold.begin()));
          SEPPIA_TEST_CHECK(std::equal(prev_warm.begin(),
                                       prev_warm.begin() + static_cast<std::ptrdiff_t>(prefix_len),
                                       rp.ids.begin()));
        }
        prev_cold = cold;
        prev_warm = rp.ids;
      }
    }

    {
      const auto syms = byte_symbols();
      const Tokenizer tok_a = make_custom_tok(
          syms, {{"H", "e"}, {"He", "l"}, {"Hel", "l"}, {"Hell", "o"}, {" ", "w"}, {" w", "o"}},
          {"nonfoldable"}, {"<|turn|>"}, false, true, true);
      const Tokenizer tok_b = make_custom_tok(
          syms, {{"l", "l"}, {"e", "l"}, {"H", "el"}, {" ", "w"}, {"o", "r"}},
          {"nonfoldable"}, {"<|turn|>"}, false, true, true);
      const Tokenizer cold_tok = make_custom_tok(
          syms, {{"H", "e"}, {"He", "l"}, {"Hel", "l"}, {"Hell", "o"}, {" ", "w"}, {" w", "o"}},
          {"nonfoldable"}, {"<|turn|>"}, false, true, true);

      const std::string unit = "<|turn|>Hello world nonfoldable cafe\xCC\x81 12345!\n";
      std::string big_valid;
      big_valid.reserve(132u * 1024u);
      while (big_valid.size() < 128u * 1024u) big_valid += unit;

      std::string big_invalid = big_valid;
      big_invalid[80u * 1024u] = static_cast<char>(0xFF);
      big_invalid[80u * 1024u + 1u] = static_cast<char>(0xFE);

      std::vector<int32_t> expected_a;
      std::vector<int32_t> expected_b;
      for (std::size_t off = 0; off < big_valid.size(); off += unit.size()) {
        const auto pa = tok_a.encode(std::string_view(big_valid).substr(off, unit.size()), true);
        const auto pb = tok_b.encode(std::string_view(big_valid).substr(off, unit.size()), true);
        expected_a.insert(expected_a.end(), pa.begin(), pa.end());
        expected_b.insert(expected_b.end(), pb.begin(), pb.end());
      }
      SEPPIA_TEST_CHECK(expected_a != expected_b);

      constexpr int k_threads = 8;
      SyncBarrier sync_point(k_threads);
      std::atomic<int> failures{0};
      std::atomic<int> invalid_caught{0};
      std::vector<std::thread> threads;
      threads.reserve(k_threads);
      for (int t = 0; t < k_threads; ++t) {
        threads.emplace_back([&, t] {
          try {
            sync_point.arrive_and_wait();
            if (t < 2) {
              bool threw = false;
              try {
                (void)cold_tok.encode(big_invalid, true);
              } catch (const std::invalid_argument&) {
                threw = true;
              }
              if (threw) {
                invalid_caught.fetch_add(1, std::memory_order_relaxed);
              } else {
                failures.fetch_add(1, std::memory_order_relaxed);
              }
            } else {
              std::vector<int32_t> ids;
              std::vector<TokenBoundary> bounds;
              cold_tok.encode_special(big_valid, ids, &bounds, 0u);
              if (ids != expected_a || bounds.empty()) {
                failures.fetch_add(1, std::memory_order_relaxed);
              }
              if (cold_tok.decode(ids).empty()) {
                failures.fetch_add(1, std::memory_order_relaxed);
              }
            }
            sync_point.arrive_and_wait();
            for (int iter = 0; iter < 3; ++iter) {
              const bool use_a = ((t + iter) & 1) == 0;
              const Tokenizer& cur = use_a ? tok_a : tok_b;
              const auto ids = cur.encode(big_valid, true);
              if (ids != (use_a ? expected_a : expected_b)) {
                failures.fetch_add(1, std::memory_order_relaxed);
              }
            }
          } catch (...) {
            failures.fetch_add(1, std::memory_order_relaxed);
          }
        });
      }
      for (std::thread& th : threads) th.join();
      SEPPIA_TEST_EQ(failures.load(std::memory_order_acquire), 0);
      SEPPIA_TEST_EQ(invalid_caught.load(std::memory_order_acquire), 2);
    }
  });
}
