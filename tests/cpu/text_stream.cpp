#include "text/chat.h"
#include "text/tokenizer.h"
#include "text/unicode.h"
#include "test_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using namespace seppia::text;
using Json = nlohmann::json;

constexpr std::string_view k_split_pattern =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

ChatFormat make_test_format() {
  Json vocab = Json::object();
  std::int32_t next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    vocab[unicode::codepoint_to_utf8(visible ? b : next_cp++)] = b;
  }

  Json added = Json::array();
  std::int32_t next_id = 256;
  const auto add = [&](std::string_view content) {
    added.push_back({{"id", next_id++},
                     {"content", std::string(content)},
                     {"single_word", false},
                     {"lstrip", false},
                     {"rstrip", false},
                     {"normalized", false},
                     {"special", true}});
  };
  add(k_endoftext);
  add(k_message_user);
  add(k_message_model);
  add(k_message_system);
  add(k_message_tool);
  add(k_content_text);
  add(k_content_image);
  add(k_end_sampling);
  add(k_content_thinking);
  add(k_end_message);
  add(k_content_tool_error);
  add(k_content_invoke_tool_json);
  add(k_content_invoke_tool_text);

  Json root = {
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array({{{"type", "Split"},
                       {"pattern", {{"Regex", std::string(k_split_pattern)}}},
                       {"behavior", "Isolated"},
                       {"invert", false}},
                      {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}}},
      {"added_tokens", added},
      {"model",
       {{"type", "BPE"},
        {"ignore_merges", true},
        {"byte_fallback", false},
        {"dropout", nullptr},
        {"vocab", vocab},
        {"merges", Json::array()}}},
  };
  return ChatFormat::from_parts(Tokenizer::from_json(root.dump()), "{{ messages[0].content }}");
}

std::vector<int32_t> raw_bytes_to_ids(std::string_view bytes) {
  std::vector<int32_t> ids;
  ids.reserve(bytes.size());
  for (const char c : bytes) ids.push_back(static_cast<unsigned char>(c));
  return ids;
}

void append_ids(std::vector<int32_t>& dst, const std::vector<int32_t>& src) {
  dst.insert(dst.end(), src.begin(), src.end());
}

void test_thinking_and_text(const ChatFormat& fmt) {
  const std::string seq =
      "<|message_model|><|content_thinking|>2+2=4<|end_message|>"
      "<|message_model|><|content_text|>The answer is 4.<|end_message|>"
      "<|content_model_end_sampling|>";
  const auto ids = fmt.tokenizer().encode(seq, true);
  StreamParser p = fmt.parser({});
  std::vector<Delta> all;
  for (const int32_t id : ids) p.feed(id, all);
  SEPPIA_TEST_CHECK(p.finished());
  p.finish(all);
  const Completion r = p.result();
  SEPPIA_TEST_EQ(r.reasoning_content, "2+2=4");
  SEPPIA_TEST_EQ(r.content, "The answer is 4.");
  SEPPIA_TEST_CHECK(r.tool_calls.empty());
  SEPPIA_TEST_CHECK(r.finish_reason.has_value());
  SEPPIA_TEST_EQ(*r.finish_reason, "stop");

  const auto merged = merge_deltas(all);
  SEPPIA_TEST_EQ(merged.size(), std::size_t{2});
  SEPPIA_TEST_EQ(merged[0].reasoning_content, "2+2=4");
  SEPPIA_TEST_EQ(merged[1].content, "The answer is 4.");

  const Completion np = fmt.parse(ids);
  SEPPIA_TEST_EQ(np.reasoning_content, r.reasoning_content);
  SEPPIA_TEST_EQ(np.content, r.content);
  SEPPIA_TEST_CHECK(np.finish_reason == r.finish_reason);
}

void test_split_utf8_and_invalid(const ChatFormat& fmt) {
  const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
  const std::string emoji_text = "é中😀👍🏽 ok";
  std::vector<int32_t> ids = {id_of(k_message_model), id_of(k_content_text)};
  append_ids(ids, raw_bytes_to_ids(emoji_text));
  ids.push_back(id_of(k_end_message));
  ids.push_back(id_of(k_end_sampling));

  StreamParser p = fmt.parser({});
  std::vector<Delta> deltas;
  for (const int32_t id : ids) {
    const auto step = p.feed(id);
    for (const auto& d : step) {
      SEPPIA_TEST_CHECK(unicode::is_valid_utf8(d.content));
      deltas.push_back(d);
    }
    SEPPIA_TEST_CHECK(p.pending_utf8_bytes() <= 4);
  }
  p.finish(deltas);
  SEPPIA_TEST_EQ(p.result().content, emoji_text);
  SEPPIA_TEST_EQ(p.pending_utf8_bytes(), std::size_t{0});

  {
    std::vector<int32_t> cut = {id_of(k_message_model), id_of(k_content_text), 'o', 'k', 0xF0, 0x9F};
    StreamParser pc = fmt.parser({});
    for (const int32_t id : cut) (void)pc.feed(id);
    SEPPIA_TEST_EQ(pc.result().content, "ok");
    const auto fin = pc.finish();
    SEPPIA_TEST_EQ(fin.size(), std::size_t{1});
    SEPPIA_TEST_EQ(fin[0].content, "\xEF\xBF\xBD");
    SEPPIA_TEST_EQ(pc.result().content, "ok\xEF\xBF\xBD");
    SEPPIA_TEST_EQ(*pc.finish_reason(), "length");
  }

  {
    std::vector<int32_t> bad = {id_of(k_message_model), id_of(k_content_text), 'a', 0x80, 'b',
                                id_of(k_end_message),   id_of(k_end_sampling)};
    StreamParser pb = fmt.parser({});
    std::vector<Delta> d0 = pb.feed(bad[0]);
    std::vector<Delta> d1 = pb.feed(bad[1]);
    std::vector<Delta> d2 = pb.feed(bad[2]);
    std::vector<Delta> d3 = pb.feed(bad[3]);
    std::vector<Delta> d4 = pb.feed(bad[4]);
    SEPPIA_TEST_CHECK(d0.empty() && d1.empty());
    SEPPIA_TEST_EQ(d2.size(), std::size_t{1});
    SEPPIA_TEST_EQ(d2[0].content, "a");
    SEPPIA_TEST_CHECK(d3.empty());
    SEPPIA_TEST_EQ(d4.size(), std::size_t{1});
    SEPPIA_TEST_EQ(d4[0].content, "\xEF\xBF\xBD" "b");
    (void)pb.feed(bad[5]);
    (void)pb.feed(bad[6]);
    (void)pb.finish();
    SEPPIA_TEST_EQ(pb.result().content, "a\xEF\xBF\xBD" "b");
  }
}

void test_think_tags(const ChatFormat& fmt) {
  const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
  const std::string body = "<think>step 1 <tag> step 2</think>Final answer <thi";
  std::vector<int32_t> ids = {id_of(k_message_model), id_of(k_content_text)};
  append_ids(ids, raw_bytes_to_ids(body));
  ids.push_back(id_of(k_end_message));
  ids.push_back(id_of(k_end_sampling));

  StreamOptions opts;
  opts.parse_think_tags = true;
  StreamParser p = fmt.parser({}, opts);
  std::vector<Delta> deltas;
  for (const int32_t id : ids) {
    p.feed(id, deltas);
    SEPPIA_TEST_CHECK(p.pending_tag_bytes() <= 7);
  }
  p.finish(deltas);
  const Completion r = p.result();
  SEPPIA_TEST_EQ(r.reasoning_content, "step 1 <tag> step 2");
  SEPPIA_TEST_EQ(r.content, "Final answer <thi");
  SEPPIA_TEST_EQ(p.pending_tag_bytes(), std::size_t{0});

  StreamOptions stop_opts;
  stop_opts.parse_think_tags = true;
  stop_opts.stop = {"STOP"};
  StreamParser ps = fmt.parser({}, stop_opts);
  std::vector<int32_t> sids = {id_of(k_message_model), id_of(k_content_text)};
  append_ids(sids, raw_bytes_to_ids("Hello <think>plan</think>world"));
  sids.push_back(id_of(k_end_message));
  sids.push_back(id_of(k_end_sampling));
  std::vector<Delta> sdeltas;
  for (const int32_t id : sids) ps.feed(id, sdeltas);
  ps.finish(sdeltas);
  std::string before_reason;
  bool seen_reason = false;
  for (const auto& d : sdeltas) {
    if (!d.reasoning_content.empty()) seen_reason = true;
    if (!seen_reason) before_reason += d.content;
  }
  SEPPIA_TEST_EQ(before_reason, "Hello ");
  SEPPIA_TEST_EQ(ps.result().reasoning_content, "plan");
  SEPPIA_TEST_EQ(ps.result().content, "Hello world");
}

void test_tool_calls(const ChatFormat& fmt) {
  const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
  int counter = 0;
  auto factory = [&counter] { return "call_" + std::to_string(counter++); };

  {
    std::vector<int32_t> ids = {id_of(k_message_model)};
    append_ids(ids, raw_bytes_to_ids("get_weather"));
    ids.push_back(id_of(k_content_invoke_tool_json));
    append_ids(ids, raw_bytes_to_ids(R"({"name":"get_weather","args":{"city":"Paris","nested":{"a":1}}}   )"));
    ids.push_back(id_of(k_end_message));
    ids.push_back(id_of(k_end_sampling));

    StreamParser p = fmt.parser({}, {}, factory);
    std::vector<Delta> deltas;
    for (const int32_t id : ids) p.feed(id, deltas);
    p.finish(deltas);
    const Completion r = p.result();
    SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(r.tool_calls[0].id, "call_0");
    SEPPIA_TEST_EQ(r.tool_calls[0].name, "get_weather");
    SEPPIA_TEST_EQ(r.tool_calls[0].arguments, R"({"city":"Paris","nested":{"a":1}})");
    SEPPIA_TEST_EQ(*r.finish_reason, "tool_calls");

    const auto merged = merge_deltas(deltas);
    SEPPIA_TEST_EQ(merged.size(), std::size_t{1});
    SEPPIA_TEST_CHECK(merged[0].tool_call.has_value());
    SEPPIA_TEST_EQ(merged[0].tool_call->arguments, R"({"city":"Paris","nested":{"a":1}})");
  }

  {
    counter = 0;
    std::vector<int32_t> ids = {id_of(k_message_model)};
    append_ids(ids, raw_bytes_to_ids("fallback_fn"));
    ids.push_back(id_of(k_content_invoke_tool_json));
    append_ids(ids, raw_bytes_to_ids(R"({"args":{"x":2},"name":""})"));
    ids.push_back(id_of(k_end_message));
    ids.push_back(id_of(k_end_sampling));

    const Completion r = fmt.parse(ids, {}, {}, factory);
    SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(r.tool_calls[0].name, "fallback_fn");
    SEPPIA_TEST_EQ(r.tool_calls[0].arguments, R"({"x":2})");
    SEPPIA_TEST_EQ(*r.finish_reason, "tool_calls");
  }

  {
    counter = 0;
    StreamOptions opts;
    opts.accumulate = false;
    opts.id_factory = factory;
    std::vector<int32_t> ids = {id_of(k_message_model)};
    append_ids(ids, raw_bytes_to_ids("f"));
    ids.push_back(id_of(k_content_invoke_tool_json));
    append_ids(ids, raw_bytes_to_ids(R"({"name":"f","args":{"k":"v"}})"));
    ids.push_back(id_of(k_end_message));
    ids.push_back(id_of(k_end_sampling));

    StreamParser p = fmt.parser({}, opts);
    std::vector<Delta> deltas;
    for (const int32_t id : ids) p.feed(id, deltas);
    p.finish(deltas);
    SEPPIA_TEST_EQ(*p.finish_reason(), "tool_calls");
    SEPPIA_TEST_CHECK(p.result().tool_calls.empty());
    const auto merged = merge_deltas(deltas);
    SEPPIA_TEST_EQ(merged.size(), std::size_t{1});
    SEPPIA_TEST_EQ(merged[0].tool_call->arguments, R"({"k":"v"})");
  }
}

void test_stop_strings(const ChatFormat& fmt) {
  const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
  std::vector<int32_t> ids = {id_of(k_message_model), id_of(k_content_text)};
  append_ids(ids, raw_bytes_to_ids("hello 😀 world"));
  ids.push_back(id_of(k_end_message));

  StreamParser p = fmt.parser({}, {"world", "😀"});
  std::vector<Delta> deltas;
  for (const int32_t id : ids) p.feed(id, deltas);
  p.finish(deltas);
  SEPPIA_TEST_CHECK(p.finished());
  SEPPIA_TEST_EQ(p.result().content, "hello ");
  SEPPIA_TEST_EQ(*p.finish_reason(), "stop");
  SEPPIA_TEST_CHECK(p.stop_sequence().has_value());
  SEPPIA_TEST_EQ(*p.stop_sequence(), "😀");
  SEPPIA_TEST_CHECK(p.result().stop_sequence.has_value());
  SEPPIA_TEST_EQ(*p.result().stop_sequence, "😀");

  StreamParser peos = fmt.parser({}, {"NOT_FOUND"});
  std::vector<int32_t> eos_ids = {id_of(k_message_model), id_of(k_content_text)};
  append_ids(eos_ids, raw_bytes_to_ids("clean"));
  eos_ids.push_back(id_of(k_end_message));
  eos_ids.push_back(id_of(k_end_sampling));
  for (const int32_t id : eos_ids) (void)peos.feed(id);
  (void)peos.finish();
  SEPPIA_TEST_CHECK(!peos.stop_sequence().has_value());
  SEPPIA_TEST_CHECK(!peos.result().stop_sequence.has_value());
}

void test_long_stream_stability(const ChatFormat& fmt) {
  const auto id_of = [&](std::string_view s) { return *fmt.tokenizer().token_id(s); };
  const auto prefill = fmt.no_thinking_prefill();

  StreamOptions opts;
  opts.stop = {"<END_MARKER>"};
  opts.accumulate = false;
  opts.parse_think_tags = true;
  StreamParser p = fmt.parser(prefill, opts);

  const std::string chunk = "abc😀";
  std::vector<Delta> deltas;
  std::size_t total_bytes = 0;
  constexpr int k_tokens = 100000;
  for (int i = 0; i < k_tokens; ++i) {
    deltas.clear();
    const int32_t tok = static_cast<unsigned char>(chunk[static_cast<std::size_t>(i) % chunk.size()]);
    p.feed(tok, deltas);
    for (const auto& d : deltas) total_bytes += d.content.size() + d.reasoning_content.size();
    SEPPIA_TEST_CHECK(p.pending_utf8_bytes() <= 64);
    SEPPIA_TEST_CHECK(p.held_stop_bytes() <= 64);
    SEPPIA_TEST_CHECK(p.pending_tag_bytes() <= 7);
  }
  deltas.clear();
  p.finish(deltas);
  for (const auto& d : deltas) total_bytes += d.content.size() + d.reasoning_content.size();
  SEPPIA_TEST_EQ(p.num_tokens(), k_tokens);
  SEPPIA_TEST_CHECK(total_bytes > 90000);
  SEPPIA_TEST_CHECK(p.result().content.empty());

  StreamOptions adv_opts;
  adv_opts.accumulate = false;
  StreamParser adv = fmt.parser(prefill, adv_opts);
  for (int i = 0; i < 10000; ++i) {
    deltas.clear();
    adv.feed(0xFF, deltas);
    SEPPIA_TEST_CHECK(adv.pending_utf8_bytes() <= 64);
  }
  deltas.clear();
  adv.finish(deltas);
  SEPPIA_TEST_EQ(adv.pending_utf8_bytes(), std::size_t{0});

  StreamOptions tool_opts;
  tool_opts.accumulate = false;
  tool_opts.id_factory = [] { return std::string("call_long"); };
  StreamParser tp = fmt.parser({}, tool_opts);
  tp.feed(id_of(k_message_model), deltas);
  tp.feed(id_of(k_content_invoke_tool_json), deltas);
  for (const int32_t id : raw_bytes_to_ids(R"({"name":"write","args":{"data":")")) {
    deltas.clear();
    tp.feed(id, deltas);
  }
  std::size_t arg_bytes = 0;
  for (int i = 0; i < 50000; ++i) {
    deltas.clear();
    tp.feed('x', deltas);
    for (const auto& d : deltas) {
      if (d.tool_call) arg_bytes += d.tool_call->arguments.size();
    }
  }
  for (const int32_t id : raw_bytes_to_ids(R"("}})")) {
    deltas.clear();
    tp.feed(id, deltas);
    for (const auto& d : deltas) {
      if (d.tool_call) arg_bytes += d.tool_call->arguments.size();
    }
  }
  deltas.clear();
  tp.feed(id_of(k_end_message), deltas);
  tp.feed(id_of(k_end_sampling), deltas);
  tp.finish(deltas);
  SEPPIA_TEST_EQ(*tp.finish_reason(), "tool_calls");
  SEPPIA_TEST_CHECK(arg_bytes >= 50000);
}

constexpr const char* k_qwen4_gguf_template = R"JINJA({%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') == 'text' -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- elif item.get('type') in ('image', 'image_url') -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('video', 'video_url') -%}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('audio', 'audio_url') -%}
                {{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}
            {%- else -%}
                {{- raise_exception('Unexpected content part type ' ~ item.get('type') ~ '. Supported types are text, image, image_url, video, video_url, audio and audio_url.') -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is not none -%}
        {{- content | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_reasoning(reasoning) -%}
    {%- if reasoning is string -%}
        {{- reasoning -}}
    {%- elif reasoning is iterable and reasoning is not mapping -%}
        {%- for item in reasoning -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') in (none, 'text') -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- else -%}
                {{- item | tojson -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif reasoning is not none -%}
        {{- reasoning | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_tools(tools) -%}
    {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' -}}
    {%- for tool in tools -%}
        {%- if tool is not mapping -%}
            {{- raise_exception('Unexpected tool spec ' ~ tool ~ '. Expected a function schema dict.') -}}
        {%- elif tool.get('type') == 'function' and 'function' in tool -%}
            {{- tool | tojson -}}
        {%- elif 'function' in tool -%}
            {{- ({'type': 'function', 'function': tool['function']}) | tojson -}}
        {%- else -%}
            {{- ({'type': 'function', 'function': tool}) | tojson -}}
        {%- endif -%}
        {{- '\n' -}}
    {%- endfor -%}
    {{- '</tools>\n\nIf you choose to call a function, use exactly this format:\n' -}}
    {{- '<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>' -}}
{%- endmacro -%}
{%- macro render_tool_calls(tool_calls) -%}
    {%- for tool_call in tool_calls -%}
        {%- if tool_call.function is mapping -%}
            {%- set name = tool_call.function.get('name', '') -%}
            {%- set arguments = tool_call.function.get('arguments') -%}
        {%- else -%}
            {%- set name = tool_call.get('name', '') -%}
            {%- set arguments = tool_call.get('arguments') -%}
        {%- endif -%}
        {{- '<tool_call>\n<function=' ~ name ~ '>\n' -}}
        {%- if arguments is mapping -%}
            {%- for arg_name, arg_value in arguments | items -%}
                {{- '<parameter=' ~ (arg_name if arg_name is string else arg_name | tojson) ~ '>\n' -}}
                {{- arg_value if arg_value is string else arg_value | tojson -}}
                {{- '\n</parameter>\n' -}}
            {%- endfor -%}
        {%- elif arguments is not none and (arguments is not string or (arguments | trim) != '')  -%}
            {{- raise_exception('Unexpected argument types. Expected dict.') -}}
        {%- endif -%}
        {{- '</function>\n</tool_call>' -}}
    {%- endfor -%}
{%- endmacro -%}
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is not none and enable_thinking is not boolean -%}
    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{%- set preserve_thinking = preserve_thinking | default(true) -%}
{%- if preserve_thinking is not none and preserve_thinking is not boolean -%}
    {{- raise_exception('Unexpected preserve_thinking ' ~ preserve_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set preserve_thinking = true if preserve_thinking is none else preserve_thinking -%}
{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}
    {{- '\n\n' -}}
    {{- render_tools(tools) -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}
{%- for message in messages + [none] -%}
    {%- if message is none or message.get('role') != 'tool' -%}
        {%- if not order.unresolved -%}
            {%- set order.pending = order.pending | sort(attribute='position') -%}
        {%- endif -%}
        {%- for item in order.pending -%}
            {%- set order.messages = order.messages + [item.message] -%}
        {%- endfor -%}
        {%- set order.pending = [] -%}
        {%- set order.unresolved = false -%}
        {%- if message is not none -%}
            {%- if message.get('role') == 'assistant' -%}
                {%- set order.call_ids = [] -%}
                {%- for call in message.get('tool_calls') or [] -%}
                    {%- if call is mapping and call.get('id') is not none -%}
                        {%- set order.call_ids = order.call_ids + [call.id | string] -%}
                    {%- endif -%}
                {%- endfor -%}
            {%- endif -%}
            {%- set order.messages = order.messages + [message] -%}
        {%- endif -%}
    {%- else -%}
        {%- set content = message.get('content') -%}
        {%- if content is iterable and content is not string and content is not mapping -%}
            {%- for part in content -%}
                {%- if part is not string and (part is not mapping or part.get('type') != 'text') -%}
                    {%- set order.unresolved = true -%}
                {%- endif -%}
            {%- endfor -%}
        {%- elif content is not none and content is not string -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set cid = message.get('tool_call_id') -%}
        {%- set match = namespace(position=none) -%}
        {%- for call_id in order.call_ids -%}
            {%- if cid is not none and call_id == (cid | string) and match.position is none -%}
                {%- set match.position = loop.index0 -%}
            {%- endif -%}
        {%- endfor -%}
        {%- if match.position is none -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set order.pending = order.pending + [{'position': match.position, 'message': message}] -%}
    {%- endif -%}
{%- endfor -%}
{%- set messages = order.messages -%}
{%- set ns = namespace(last_user=-1) -%}
{%- if not preserve_thinking -%}
    {%- for message in messages -%}
        {%- if message.get('role') == 'user' -%}
            {%- set ns.last_user = loop.index0 -%}
        {%- endif -%}
    {%- endfor -%}
{%- endif -%}
{%- for message in messages -%}
    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}
    {%- if role in ('system', 'user') -%}
        {{- '<|im_start|>' + role + '\n' + render_content(message.get('content')) + '<|im_end|>\n' -}}
    {%- elif role == 'assistant' -%}
        {%- if not preserve_thinking and loop.index0 < ns.last_user -%}
            {%- set reasoning = '' -%}
        {%- elif 'reasoning_content' in message -%}
            {%- set reasoning = render_reasoning(message['reasoning_content']) | trim -%}
        {%- elif 'reasoning' in message -%}
            {%- set reasoning = render_reasoning(message['reasoning']) | trim -%}
        {%- else -%}
            {%- set reasoning = '' -%}
        {%- endif -%}
        {%- set content = render_content(message.get('content')) | trim -%}
        {{- '<|im_start|>assistant\n<think>' -}}
        {%- if effort == 'off' and not reasoning -%}
            {{- '</think>' -}}
            {%- set think_completion = '' -%}
        {%- else -%}
            {%- set think_completion = reasoning + '</think>' -%}
        {%- endif -%}
        {%- generation -%}
        {{- think_completion + content -}}
        {%- if message.get('tool_calls') -%}
            {{- render_tool_calls(message['tool_calls']) -}}
        {%- endif -%}
        {{- '<|im_end|>' -}}
        {%- endgeneration -%}
        {{- '\n' -}}
    {%- elif role == 'tool' -%}
        {{- '<|im_start|>tool\n' + render_content(message.get('content')) + '\n<|im_end|>\n' -}}
    {%- else -%}
        {{- raise_exception('Unexpected message role ' ~ message.get('role') ~ '. Supported roles are system, developer, user, assistant and tool.') -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {{- '<think>' -}}
    {%- if effort == 'off' -%}
        {{- '</think>' -}}
    {%- endif -%}
{%- endif -%}
)JINJA";

ChatFormat make_qwen4_format() {
  Json vocab = Json::object();
  std::int32_t next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    vocab[unicode::codepoint_to_utf8(visible ? b : next_cp++)] = b;
  }
  Json added = Json::array();
  std::int32_t next_id = 256;
  const auto add = [&](std::string_view content) {
    added.push_back({{"id", next_id++},
                     {"content", std::string(content)},
                     {"single_word", false},
                     {"lstrip", false},
                     {"rstrip", false},
                     {"normalized", false},
                     {"special", true}});
  };
  add("<|endoftext|>");
  add("<|im_start|>");
  add("<|im_end|>");
  add("<|vision_start|>");
  add("<|vision_end|>");
  add("<|image_pad|>");
  add("<tool_call>");
  add("</tool_call>");
  add("<tool_response>");
  add("</tool_response>");
  add("<think>");
  add("</think>");

  Json root = {
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array({{{"type", "Split"},
                       {"pattern", {{"Regex", std::string(k_split_pattern)}}},
                       {"behavior", "Isolated"},
                       {"invert", false}},
                      {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}}},
      {"added_tokens", added},
      {"model",
       {{"type", "BPE"},
        {"ignore_merges", true},
        {"byte_fallback", false},
        {"dropout", nullptr},
        {"vocab", vocab},
        {"merges", Json::array()}}},
  };
  return ChatFormat::from_parts(Tokenizer::from_json(root.dump()), k_qwen4_gguf_template);
}

void test_qwen4_jinja_and_tool_choice() {
  const ChatFormat fmt = make_qwen4_format();
  const int32_t think_start = *fmt.tokenizer().token_id("<think>");
  const int32_t think_end = *fmt.tokenizer().token_id("</think>");
  using OJson = nlohmann::ordered_json;

  const OJson tools = OJson::array({
      {{"type", "function"},
       {"function",
        {{"name", "get_weather"},
         {"description", "Get current weather"},
         {"parameters",
          {{"type", "object"},
           {"properties",
            {{"city", {{"type", "string"}}},
             {"days", {{"type", "integer"}}},
             {"zip_code", {{"type", "string"}}}}},
           {"required", OJson::array({"city"})}}}}}},
      {{"type", "function"},
       {"function",
        {{"name", "calc"},
         {"description", "Evaluate math"},
         {"parameters", {{"type", "object"}, {"properties", {{"expr", {{"type", "string"}}}}}}}}}},
  });

  {
    const OJson msgs = OJson::array({{{"role", "user"}, {"content", "Weather in Tokyo?"}}});
    ChatOptions opts;
    const RenderedPrompt r = fmt.render(msgs, tools, opts);
    SEPPIA_TEST_CHECK(r.text.find("Reasoning effort is set to high.") != std::string::npos);
    SEPPIA_TEST_CHECK(r.text.find("<tools>\n") != std::string::npos);
    SEPPIA_TEST_CHECK(r.text.find("\"get_weather\"") != std::string::npos);
    SEPPIA_TEST_CHECK(r.text.find("\"calc\"") != std::string::npos);
    SEPPIA_TEST_CHECK(r.text.find("<tool_call>\n<function={function-name}>") != std::string::npos);
    SEPPIA_TEST_CHECK(r.text.ends_with("<|im_start|>assistant\n<think>"));
    SEPPIA_TEST_CHECK(r.thinking_enabled);
    SEPPIA_TEST_EQ(r.prefill_ids.size(), std::size_t{1});
    SEPPIA_TEST_EQ(r.prefill_ids[0], think_start);
  }

  {
    const OJson msgs = OJson::array({{{"role", "user"}, {"content", "hi"}}});
    ChatOptions opts;
    opts.reasoning_effort = "off";
    const RenderedPrompt r = fmt.render(msgs, nullptr, opts);
    SEPPIA_TEST_CHECK(r.text.find("Reasoning effort is set to off.") != std::string::npos);
    SEPPIA_TEST_CHECK(r.text.ends_with("<|im_start|>assistant\n<think></think>"));
    SEPPIA_TEST_CHECK(!r.thinking_enabled);
    SEPPIA_TEST_EQ(r.prefill_ids.size(), std::size_t{2});
    SEPPIA_TEST_EQ(r.prefill_ids[0], think_start);
    SEPPIA_TEST_EQ(r.prefill_ids[1], think_end);

    opts.reasoning_effort = "none";
    const RenderedPrompt r_none_eff = fmt.render(msgs, nullptr, opts);
    SEPPIA_TEST_CHECK(!r_none_eff.thinking_enabled);
    SEPPIA_TEST_CHECK(r_none_eff.text.ends_with("<|im_start|>assistant\n<think></think>"));

    opts.reasoning_effort = 0;
    SEPPIA_TEST_CHECK(!fmt.render(msgs, nullptr, opts).thinking_enabled);

    opts.reasoning_effort = "low";
    const RenderedPrompt r_low = fmt.render(msgs, nullptr, opts);
    SEPPIA_TEST_CHECK(r_low.text.find("Reasoning effort is set to low.") != std::string::npos);
    SEPPIA_TEST_CHECK(r_low.thinking_enabled);
    opts.reasoning_effort = "max";
    const RenderedPrompt r_max = fmt.render(msgs, nullptr, opts);
    SEPPIA_TEST_CHECK(r_max.text.find("Reasoning effort is set to xhigh.") != std::string::npos);
    SEPPIA_TEST_CHECK(r_max.thinking_enabled);

    ChatOptions conflict;
    conflict.enable_thinking = true;
    conflict.enable_thinking_explicit = true;
    conflict.reasoning_effort = "off";
    bool threw = false;
    try {
      (void)fmt.render(msgs, nullptr, conflict);
    } catch (const ChatError&) {
      threw = true;
    }
    SEPPIA_TEST_CHECK(threw);
  }

  {
    const OJson msgs = OJson::array({
        {{"role", "user"}, {"content", "Check Tokyo and Paris"}},
        {{"role", "assistant"},
         {"content", nullptr},
         {"reasoning_content", "Call both tools"},
         {"tool_calls",
          OJson::array({
              {{"id", "c1"}, {"type", "function"}, {"function", {{"name", "get_weather"}, {"arguments", R"({"city":"Tokyo","days":2})"}}}},
              {{"id", "c2"}, {"type", "function"}, {"function", {{"name", "get_weather"}, {"arguments", R"({"city":"Paris","days":1})"}}}},
          })}},
        {{"role", "tool"}, {"tool_call_id", "c2"}, {"content", "Paris: 18C"}},
        {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "Tokyo: 22C"}},
    });
    const RenderedPrompt r = fmt.render(msgs, tools, ChatOptions{});
    SEPPIA_TEST_CHECK(r.text.find("<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>") != std::string::npos);
    SEPPIA_TEST_CHECK(r.text.find("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n1\n</parameter>\n</function>\n</tool_call>") != std::string::npos);
    const std::size_t pos_tokyo = r.text.find("<|im_start|>tool\nTokyo: 22C\n<|im_end|>\n");
    const std::size_t pos_paris = r.text.find("<|im_start|>tool\nParis: 18C\n<|im_end|>\n");
    SEPPIA_TEST_CHECK(pos_tokyo != std::string::npos && pos_paris != std::string::npos && pos_tokyo < pos_paris);
  }

  {
    const OJson msgs = OJson::array({{{"role", "user"}, {"content", "hi"}}});
    ChatOptions none_opts;
    none_opts.tool_choice = "none";
    const RenderedPrompt r_none = fmt.render(msgs, tools, none_opts);
    SEPPIA_TEST_CHECK(r_none.text.find("<tools>") == std::string::npos);

    ChatOptions req_opts;
    req_opts.tool_choice = "required";
    const RenderedPrompt r_req = fmt.render(msgs, tools, req_opts);
    SEPPIA_TEST_CHECK(r_req.text.find("<tools>") != std::string::npos);
    SEPPIA_TEST_CHECK(r_req.text.find("must call at least one") != std::string::npos);

    bool threw_empty_req = false;
    try {
      (void)fmt.render(msgs, nullptr, req_opts);
    } catch (const ChatError& e) {
      threw_empty_req = (e.param == "tool_choice");
    }
    SEPPIA_TEST_CHECK(threw_empty_req);

    ChatOptions fn_opts;
    fn_opts.tool_choice = OJson{{"type", "function"}, {"function", {{"name", "get_weather"}}}};
    const RenderedPrompt r_fn = fmt.render(msgs, tools, fn_opts);
    SEPPIA_TEST_CHECK(r_fn.text.find("\"get_weather\"") != std::string::npos);
    SEPPIA_TEST_CHECK(r_fn.text.find("\"calc\"") == std::string::npos);
    SEPPIA_TEST_CHECK(r_fn.text.find("get_weather") != std::string::npos);

    ChatOptions bad_fn;
    bad_fn.tool_choice = OJson{{"type", "function"}, {"function", {{"name", "missing_tool"}}}};
    bool threw_missing = false;
    try {
      (void)fmt.render(msgs, tools, bad_fn);
    } catch (const ChatError& e) {
      threw_missing = (e.param == "tool_choice");
    }
    SEPPIA_TEST_CHECK(threw_missing);

    ChatOptions bad_type;
    bad_type.tool_choice = 42;
    bool threw_type = false;
    try {
      (void)fmt.render(msgs, tools, bad_type);
    } catch (const ChatError& e) {
      threw_type = (e.param == "tool_choice");
    }
    SEPPIA_TEST_CHECK(threw_type);
  }
}

void test_qwen4_tool_call_parser() {
  const ChatFormat fmt = make_qwen4_format();
  const int32_t think_start = *fmt.tokenizer().token_id("<think>");
  const int32_t think_end = *fmt.tokenizer().token_id("</think>");
  const int32_t tc_open = *fmt.tokenizer().token_id("<tool_call>");
  const int32_t tc_close = *fmt.tokenizer().token_id("</tool_call>");
  const int32_t im_end = *fmt.tokenizer().token_id("<|im_end|>");

  ToolParamTypes param_types;
  param_types["write_code"]["zip_code"] = "string";
  param_types["write_code"]["code"] = "string";
  param_types["write_code"]["count"] = "integer";
  param_types["write_code"]["ratio"] = "number";
  param_types["write_code"]["dry_run"] = "boolean";
  param_types["write_code"]["meta"] = "object";
  param_types["write_code"]["tags"] = "array";

  {
    int n = 0;
    StreamOptions opts;
    opts.tool_param_types = param_types;
    opts.id_factory = [&n] { return "call_q4_" + std::to_string(n++); };

    std::vector<int32_t> ids;
    append_ids(ids, raw_bytes_to_ids("Let's plan using "));
    ids.push_back(tc_open);
    append_ids(ids, raw_bytes_to_ids(" inside think"));
    ids.push_back(tc_close);
    ids.push_back(think_end);
    append_ids(ids, raw_bytes_to_ids("\n\n"));
    ids.push_back(tc_open);
    append_ids(ids, raw_bytes_to_ids(
                        "\n<function=write_code>\n"
                        "<parameter=zip_code>\n01234\n</parameter>\n"
                        "<parameter=code>\n  def f():\n      return \"a\\nb\" # </function>\n</parameter>\n"
                        "<parameter=count>\n7\n</parameter>\n"
                        "<parameter=ratio>\n0.25\n</parameter>\n"
                        "<parameter=dry_run>\ntrue\n</parameter>\n"
                        "<parameter=meta>\n{\"k\": [1, null, false]}\n</parameter>\n"
                        "<parameter=tags>\n[\"x\", \"y\"]\n</parameter>\n"
                        "</function>\n"));
    ids.push_back(tc_close);
    append_ids(ids, raw_bytes_to_ids("\n"));
    ids.push_back(tc_open);
    append_ids(ids, raw_bytes_to_ids("\n<function=get_time>\n</function>\n"));
    ids.push_back(tc_close);
    ids.push_back(im_end);

    StreamParser p = fmt.parser(std::array<int32_t, 1>{think_start}, opts);
    std::vector<Delta> deltas;
    for (const int32_t id : ids) p.feed(id, deltas);
    p.finish(deltas);
    const Completion r = p.result();
    SEPPIA_TEST_EQ(r.reasoning_content, "Let's plan using <tool_call> inside think</tool_call>");
    SEPPIA_TEST_CHECK(r.content.empty());
    SEPPIA_TEST_EQ(*r.finish_reason, "tool_calls");
    SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{2});
    SEPPIA_TEST_EQ(r.tool_calls[0].id, "call_q4_0");
    SEPPIA_TEST_EQ(r.tool_calls[0].name, "write_code");
    const Json parsed0 = Json::parse(r.tool_calls[0].arguments);
    SEPPIA_TEST_EQ(parsed0.at("zip_code").get<std::string>(), std::string("01234"));
    SEPPIA_TEST_EQ(parsed0.at("code").get<std::string>(),
                   std::string("  def f():\n      return \"a\\nb\" # </function>"));
    SEPPIA_TEST_EQ(parsed0.at("count").get<int>(), 7);
    SEPPIA_TEST_CHECK(parsed0.at("ratio").get<double>() == 0.25);
    SEPPIA_TEST_EQ(parsed0.at("dry_run").get<bool>(), true);
    SEPPIA_TEST_EQ(parsed0.at("meta").at("k")[0].get<int>(), 1);
    SEPPIA_TEST_CHECK(parsed0.at("meta").at("k")[1].is_null());
    SEPPIA_TEST_EQ(parsed0.at("tags").size(), std::size_t{2});

    SEPPIA_TEST_EQ(r.tool_calls[1].id, "call_q4_1");
    SEPPIA_TEST_EQ(r.tool_calls[1].name, "get_time");
    SEPPIA_TEST_EQ(r.tool_calls[1].arguments, "{}");

    int tc_delta_count = 0;
    for (const Delta& d : deltas) {
      if (d.tool_call) {
        SEPPIA_TEST_EQ(d.tool_call->index, tc_delta_count);
        SEPPIA_TEST_CHECK(d.tool_call->id.has_value());
        SEPPIA_TEST_CHECK(d.tool_call->name.has_value());
        ++tc_delta_count;
      }
    }
    SEPPIA_TEST_EQ(tc_delta_count, 2);
  }

  {
    int n = 0;
    StreamOptions opts;
    opts.id_factory = [&n] { return "call_plain_" + std::to_string(n++); };
    std::vector<int32_t> ids = raw_bytes_to_ids(
        "Sure.\n<tool_call>\n<function=add>\n<parameter=a>\n10\n</parameter>\n"
        "<parameter=b>\n20\n</parameter>\n</function>\n</tool_call>");
    ids.push_back(im_end);
    const Completion r = fmt.parse(ids, std::array<int32_t, 2>{think_start, think_end}, opts);
    SEPPIA_TEST_EQ(r.content, "Sure.\n");
    SEPPIA_TEST_EQ(*r.finish_reason, "tool_calls");
    SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(r.tool_calls[0].name, "add");
    const Json parsed = Json::parse(r.tool_calls[0].arguments);
    SEPPIA_TEST_EQ(parsed.at("a").get<int>(), 10);
    SEPPIA_TEST_EQ(parsed.at("b").get<int>(), 20);
  }

  {
    int n = 0;
    StreamOptions opts;
    opts.id_factory = [&n] { return "call_json_" + std::to_string(n++); };
    std::vector<int32_t> ids = {tc_open};
    append_ids(ids, raw_bytes_to_ids(R"({"name":"calc","arguments":{"expr":"2+2","n":4}})"));
    ids.push_back(tc_close);
    ids.push_back(im_end);
    const Completion r = fmt.parse(ids, std::array<int32_t, 2>{think_start, think_end}, opts);
    SEPPIA_TEST_CHECK(r.content.empty());
    SEPPIA_TEST_EQ(*r.finish_reason, "tool_calls");
    SEPPIA_TEST_EQ(r.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(r.tool_calls[0].name, "calc");
    const Json parsed = Json::parse(r.tool_calls[0].arguments);
    SEPPIA_TEST_EQ(parsed.at("expr").get<std::string>(), std::string("2+2"));
    SEPPIA_TEST_EQ(parsed.at("n").get<int>(), 4);
  }

  {
    StreamOptions opts;
    opts.stop = {"HALT"};
    std::vector<int32_t> ids = {tc_open};
    append_ids(ids, raw_bytes_to_ids("\n<function=broken\nhello HALT trailing"));
    ids.push_back(im_end);
    const Completion r = fmt.parse(ids, std::array<int32_t, 2>{think_start, think_end}, opts);
    SEPPIA_TEST_CHECK(r.tool_calls.empty());
    SEPPIA_TEST_EQ(*r.finish_reason, "stop");
    SEPPIA_TEST_CHECK(r.stop_sequence.has_value());
    SEPPIA_TEST_EQ(*r.stop_sequence, "HALT");
    SEPPIA_TEST_EQ(r.content, "<tool_call>\n<function=broken\nhello ");
  }

  {
    StreamOptions opts;
    std::vector<int32_t> ids = {tc_open};
    append_ids(ids, raw_bytes_to_ids("<function=foo\n<parameter=a>1</parameter></function>"));
    ids.push_back(tc_close);
    ids.push_back(im_end);
    const Completion r = fmt.parse(ids, std::array<int32_t, 2>{think_start, think_end}, opts);
    SEPPIA_TEST_CHECK(r.tool_calls.empty());
    SEPPIA_TEST_EQ(*r.finish_reason, "stop");
    SEPPIA_TEST_EQ(
        r.content,
        "<tool_call><function=foo\n<parameter=a>1</parameter></function></tool_call>");
  }

  {
    StreamOptions opts;
    std::vector<int32_t> ids = {tc_open};
    append_ids(ids, raw_bytes_to_ids("<function=broken"));
    ids.push_back(im_end);
    const Completion r = fmt.parse(ids, std::array<int32_t, 2>{think_start, think_end}, opts);
    SEPPIA_TEST_CHECK(r.tool_calls.empty());
    SEPPIA_TEST_EQ(*r.finish_reason, "stop");
    SEPPIA_TEST_EQ(r.content, "<tool_call><function=broken");
  }

  {
    StreamOptions opts;
    opts.accumulate = false;
    StreamParser p = fmt.parser(std::array<int32_t, 2>{think_start, think_end}, opts);
    std::vector<Delta> deltas;
    p.feed(tc_open, deltas);
    const int32_t tok_a = raw_bytes_to_ids("a")[0];
    std::size_t content_bytes = 0;
    constexpr int k_total = (512 << 10) + 64;
    for (int i = 0; i < k_total; ++i) {
      deltas.clear();
      p.feed(tok_a, deltas);
      for (const Delta& d : deltas) {
        if (!d.content.empty()) content_bytes += d.content.size();
      }
    }
    deltas.clear();
    p.feed(im_end, deltas);
    p.finish(deltas);
    for (const Delta& d : deltas) {
      if (!d.content.empty()) content_bytes += d.content.size();
    }
    SEPPIA_TEST_EQ(*p.finish_reason(), "stop");
    SEPPIA_TEST_CHECK(content_bytes == std::string_view("<tool_call>").size() + k_total);
  }
}

ChatFormat make_bpe_drift_format() {
  Json vocab = Json::object();
  std::int32_t next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    vocab[unicode::codepoint_to_utf8(visible ? b : next_cp++)] = b;
  }
  vocab["un"] = 256;
  vocab["wr"] = 257;
  vocab["ap"] = 258;
  vocab["wrap"] = 259;
  vocab["unwrap"] = 260;

  Json merges = Json::array({
      "u n",
      "w r",
      "a p",
      "wr ap",
      "un wrap",
  });

  Json added = Json::array();
  std::int32_t next_id = 261;
  const auto add = [&](std::string_view content) {
    added.push_back({{"id", next_id++},
                     {"content", std::string(content)},
                     {"single_word", false},
                     {"lstrip", false},
                     {"rstrip", false},
                     {"normalized", false},
                     {"special", true}});
  };
  add("<|endoftext|>");
  add("<|im_start|>");
  add("<|im_end|>");
  add("<think>");
  add("</think>");

  Json root = {
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array({{{"type", "Split"},
                       {"pattern", {{"Regex", std::string(k_split_pattern)}}},
                       {"behavior", "Isolated"},
                       {"invert", false}},
                      {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}}},
      {"added_tokens", added},
      {"model",
       {{"type", "BPE"},
        {"ignore_merges", true},
        {"byte_fallback", false},
        {"dropout", nullptr},
        {"vocab", vocab},
        {"merges", merges}}},
  };
  const std::string tmpl =
      "{%- for m in messages -%}"
      "{{- '<|im_start|>' + m.role + '\n' -}}"
      "{%- if m.role == 'assistant' -%}"
      "{{- '<think>' + (m.reasoning_content or '') + '</think>' + (m.content or '') -}}"
      "{%- else -%}"
      "{{- m.content or '' -}}"
      "{%- endif -%}"
      "{{- '<|im_end|>\n' -}}"
      "{%- endfor -%}"
      "{%- if add_generation_prompt -%}"
      "{{- '<|im_start|>assistant\n<think>' -}}"
      "{%- endif -%}";
  return ChatFormat::from_parts(Tokenizer::from_json(root.dump()), tmpl);
}

void test_tito_drift_map() {
  using OJson = nlohmann::ordered_json;
  const ChatFormat fmt = make_bpe_drift_format();
  const int32_t tok_un = 256;
  const int32_t tok_wrap = 259;
  const int32_t tok_unwrap = 260;
  const int32_t tok_think_end = *fmt.tokenizer().token_id("</think>");

  const auto canonical_unwrap = fmt.tokenizer().encode("unwrap", false);
  SEPPIA_TEST_EQ(canonical_unwrap.size(), std::size_t{1});
  SEPPIA_TEST_EQ(canonical_unwrap[0], tok_unwrap);

  const OJson t1_msgs = OJson::array({{{"role", "user"}, {"content", "turn 1"}}});
  const RenderedPrompt r1 = fmt.render(t1_msgs, nullptr, ChatOptions{});

  const std::vector<int32_t> drifted_gen = {tok_think_end, tok_un, tok_wrap};
  fmt.note_generation(r1.text, r1.ids, drifted_gen);

  const OJson t2_msgs = OJson::array({
      {{"role", "user"}, {"content", "turn 1"}},
      {{"role", "assistant"}, {"reasoning_content", ""}, {"content", "unwrap"}},
      {{"role", "user"}, {"content", "turn 2"}},
  });
  const RenderedPrompt r2 = fmt.render(t2_msgs, nullptr, ChatOptions{});

  std::vector<int32_t> expected_prefix = r1.ids;
  expected_prefix.insert(expected_prefix.end(), drifted_gen.begin(), drifted_gen.end());
  SEPPIA_TEST_CHECK(r2.ids.size() > expected_prefix.size());
  SEPPIA_TEST_CHECK(std::equal(expected_prefix.begin(), expected_prefix.end(), r2.ids.begin()));

  for (int i = 0; i < 6; ++i) {
    const OJson evict_msgs = OJson::array(
        {{{"role", "user"}, {"content", "evict render cache entry " + std::to_string(i)}}});
    (void)fmt.render(evict_msgs, nullptr, ChatOptions{});
  }
  const RenderedPrompt r2_after_evict = fmt.render(t2_msgs, nullptr, ChatOptions{});
  SEPPIA_TEST_CHECK(r2_after_evict.ids.size() == r2.ids.size());
  SEPPIA_TEST_CHECK(
      std::equal(expected_prefix.begin(), expected_prefix.end(), r2_after_evict.ids.begin()));

  const OJson edited_msgs = OJson::array({
      {{"role", "user"}, {"content", "turn 1"}},
      {{"role", "assistant"}, {"reasoning_content", ""}, {"content", "unwrap!"}},
      {{"role", "user"}, {"content", "turn 2"}},
  });
  const RenderedPrompt r_edited = fmt.render(edited_msgs, nullptr, ChatOptions{});
  SEPPIA_TEST_CHECK(!std::equal(expected_prefix.begin(), expected_prefix.end(), r_edited.ids.begin()));
  SEPPIA_TEST_CHECK(r_edited.ids[r1.ids.size()] == tok_think_end);
  SEPPIA_TEST_EQ(r_edited.ids[r1.ids.size() + 1], tok_unwrap);

  const OJson edited_prefix_msgs = OJson::array({
      {{"role", "user"}, {"content", "turn X"}},
      {{"role", "assistant"}, {"reasoning_content", ""}, {"content", "unwrap"}},
      {{"role", "user"}, {"content", "turn 2"}},
  });
  const RenderedPrompt r_edited_prefix = fmt.render(edited_prefix_msgs, nullptr, ChatOptions{});
  SEPPIA_TEST_EQ(r_edited_prefix.ids[r1.ids.size() + 1], tok_unwrap);

  const std::vector<int32_t> drifted_gen2 = {tok_think_end, tok_un, tok_wrap};
  fmt.note_generation(r2.text, r2.ids, drifted_gen2);
  const OJson t3_msgs = OJson::array({
      {{"role", "user"}, {"content", "turn 1"}},
      {{"role", "assistant"}, {"reasoning_content", ""}, {"content", "unwrap"}},
      {{"role", "user"}, {"content", "turn 2"}},
      {{"role", "assistant"}, {"reasoning_content", ""}, {"content", "unwrap"}},
      {{"role", "user"}, {"content", "turn 3"}},
  });
  const RenderedPrompt r3 = fmt.render(t3_msgs, nullptr, ChatOptions{});
  std::vector<int32_t> expected_prefix2 = r2.ids;
  expected_prefix2.insert(expected_prefix2.end(), drifted_gen2.begin(), drifted_gen2.end());
  SEPPIA_TEST_CHECK(r3.ids.size() > expected_prefix2.size());
  SEPPIA_TEST_CHECK(std::equal(expected_prefix2.begin(), expected_prefix2.end(), r3.ids.begin()));

  const std::vector<int32_t> canonical_gen = {tok_think_end, tok_unwrap};
  fmt.note_generation(r1.text, r1.ids, canonical_gen);
  const RenderedPrompt r2_after_canonical = fmt.render(t2_msgs, nullptr, ChatOptions{});
  SEPPIA_TEST_EQ(r2_after_canonical.ids[r1.ids.size()], tok_think_end);
  SEPPIA_TEST_EQ(r2_after_canonical.ids[r1.ids.size() + 1], tok_unwrap);

  const ChatFormat fmt2 = make_bpe_drift_format();
  const int32_t tok_im_end2 = *fmt2.tokenizer().token_id("<|im_end|>");
  const int32_t tok_think_end2 = *fmt2.tokenizer().token_id("</think>");
  const RenderedPrompt e1 = fmt2.render(t1_msgs, nullptr, ChatOptions{});
  fmt2.note_generation(e1.text, e1.ids, drifted_gen);
  const RenderedPrompt e2 = fmt2.render(t2_msgs, nullptr, ChatOptions{});
  for (int i = 0; i < 6; ++i) {
    (void)fmt2.render(
        OJson::array({{{"role", "user"}, {"content", "evict parent " + std::to_string(i)}}}),
        nullptr, ChatOptions{});
  }
  fmt2.note_generation(e2.text, e2.ids, drifted_gen2);
  const RenderedPrompt e3 = fmt2.render(t3_msgs, nullptr, ChatOptions{});
  std::vector<int32_t> e3_expected = e2.ids;
  e3_expected.insert(e3_expected.end(), drifted_gen2.begin(), drifted_gen2.end());
  SEPPIA_TEST_CHECK(e3.ids.size() > e3_expected.size());
  SEPPIA_TEST_CHECK(std::equal(e3_expected.begin(), e3_expected.end(), e3.ids.begin()));
  const RenderedPrompt e3_edited_t1 = fmt2.render(
      OJson::array({
          {{"role", "user"}, {"content", "turn 1"}},
          {{"role", "assistant"}, {"reasoning_content", ""}, {"content", "unwrap!"}},
          {{"role", "user"}, {"content", "turn 2"}},
          {{"role", "assistant"}, {"reasoning_content", ""}, {"content", "unwrap"}},
          {{"role", "user"}, {"content", "turn 3"}},
      }),
      nullptr, ChatOptions{});
  SEPPIA_TEST_EQ(e3_edited_t1.ids[e1.ids.size() + 1], tok_unwrap);

  const ChatFormat fmt3 = make_bpe_drift_format();
  const RenderedPrompt adj1 = fmt3.render(t1_msgs, nullptr, ChatOptions{});
  const std::vector<int32_t> span1 = {tok_un, tok_wrap, tok_think_end2, tok_un, tok_wrap};
  const std::string span1_bytes = fmt3.tokenizer().decode(span1);
  fmt3.note_generation(adj1.text, adj1.ids, span1);

  const std::string adj2_prefix = adj1.text + span1_bytes;
  std::vector<int32_t> adj2_prefix_ids = adj1.ids;
  adj2_prefix_ids.insert(adj2_prefix_ids.end(), span1.begin(), span1.end());
  const std::vector<int32_t> span2 = {
      tok_im_end2, tok_un, tok_wrap, tok_think_end2, tok_un, tok_wrap};
  fmt3.note_generation(adj2_prefix, adj2_prefix_ids, span2);

  const OJson adj_base_msgs = OJson::array({
      {{"role", "user"}, {"content", "turn 1"}},
      {{"role", "assistant"},
       {"reasoning_content", "unwrap"},
       {"content", "unwrap<|im_end|>unwrap</think>unwrap"}},
      {{"role", "user"}, {"content", "tail aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}},
  });
  const RenderedPrompt adj_base = fmt3.render(adj_base_msgs, nullptr, ChatOptions{});
  const OJson adj_next_msgs = OJson::array({
      {{"role", "user"}, {"content", "turn 1"}},
      {{"role", "assistant"},
       {"reasoning_content", "unwrap"},
       {"content", "unwrap<|im_end|>unwrap</think>unwrap"}},
      {{"role", "user"}, {"content", "tail bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}},
  });
  const RenderedPrompt adj_next = fmt3.render(adj_next_msgs, nullptr, ChatOptions{});

  std::vector<int32_t> adj_expected = adj2_prefix_ids;
  adj_expected.insert(adj_expected.end(), span2.begin(), span2.end());
  SEPPIA_TEST_CHECK(adj_base.ids.size() > adj_expected.size());
  SEPPIA_TEST_CHECK(std::equal(adj_expected.begin(), adj_expected.end(), adj_base.ids.begin()));
  SEPPIA_TEST_CHECK(adj_next.ids.size() > adj_expected.size());
  SEPPIA_TEST_CHECK(std::equal(adj_expected.begin(), adj_expected.end(), adj_next.ids.begin()));
}

void test_close_thinking_ids_derivation(const ChatFormat& ink_fmt) {
  {
    const auto ink_close = ink_fmt.close_thinking_ids();
    const auto ink_tok = ink_fmt.close_thinking_token();
    const int32_t end_msg = *ink_fmt.tokenizer().token_id(k_end_message);
    const int32_t msg_model = *ink_fmt.tokenizer().token_id(k_message_model);
    const int32_t content_text = *ink_fmt.tokenizer().token_id(k_content_text);
    SEPPIA_TEST_EQ(ink_close.size(), std::size_t{3});
    SEPPIA_TEST_EQ(ink_close[0], end_msg);
    SEPPIA_TEST_EQ(ink_close[1], msg_model);
    SEPPIA_TEST_EQ(ink_close[2], content_text);
    SEPPIA_TEST_CHECK(ink_tok.has_value() && *ink_tok == content_text);
    SEPPIA_TEST_CHECK(!ink_fmt.close_thinking_from_template());

    const std::string ink_tmpl =
        "{%- for m in messages -%}"
        "{%- if m.role == 'assistant' -%}"
        "{%- if m.reasoning_content -%}<|message_model|><|content_thinking|>{{ m.reasoning_content }}<|end_message|>{%- endif -%}"
        "<|message_model|><|content_text|>{{ m.content }}<|end_message|><|content_model_end_sampling|>"
        "{%- else -%}"
        "<|message_user|><|content_text|>{{ m.content }}<|end_message|>"
        "{%- endif -%}"
        "{%- endfor -%}";
    const ChatFormat ink_real = ChatFormat::from_parts(ink_fmt.tokenizer(), ink_tmpl);
    const auto ink_real_close = ink_real.close_thinking_ids();
    SEPPIA_TEST_CHECK(ink_real.close_thinking_from_template());
    SEPPIA_TEST_EQ(ink_real_close.size(), std::size_t{3});
    SEPPIA_TEST_EQ(ink_real_close[0], end_msg);
    SEPPIA_TEST_EQ(ink_real_close[1], msg_model);
    SEPPIA_TEST_EQ(ink_real_close[2], content_text);
  }

  {
    const ChatFormat qwen_fmt = make_qwen4_format();
    const int32_t think_end = *qwen_fmt.tokenizer().token_id("</think>");
    const auto close_ids = qwen_fmt.close_thinking_ids();
    const auto close_tok = qwen_fmt.close_thinking_token();
    SEPPIA_TEST_CHECK(qwen_fmt.close_thinking_from_template());
    SEPPIA_TEST_EQ(close_ids.size(), std::size_t{1});
    SEPPIA_TEST_EQ(close_ids[0], think_end);
    SEPPIA_TEST_CHECK(close_tok.has_value() && *close_tok == think_end);
  }

  {
    const ChatFormat qwen_base = make_qwen4_format();
    const std::string nl_tmpl =
        "{%- for m in messages -%}"
        "{{- '<|im_start|>' + m.role + '\n' -}}"
        "{%- if m.role == 'assistant' -%}"
        "{{- '<think>\n' + (m.reasoning_content or '') + '\n</think>\n\n' + (m.content or '') -}}"
        "{%- else -%}"
        "{{- m.content or '' -}}"
        "{%- endif -%}"
        "{{- '<|im_end|>\n' -}}"
        "{%- endfor -%}";
    const ChatFormat nl_fmt = ChatFormat::from_parts(qwen_base.tokenizer(), nl_tmpl);
    const auto close_ids = nl_fmt.close_thinking_ids();
    SEPPIA_TEST_CHECK(nl_fmt.close_thinking_from_template());
    SEPPIA_TEST_EQ(nl_fmt.tokenizer().decode(close_ids), std::string("\n</think>\n\n"));
    SEPPIA_TEST_CHECK(nl_fmt.close_thinking_token().has_value());
    SEPPIA_TEST_EQ(*nl_fmt.close_thinking_token(), *nl_fmt.tokenizer().token_id("</think>"));
  }

  {
    const ChatFormat qwen_base = make_qwen4_format();
    const ChatFormat fallback_fmt = ChatFormat::from_parts(qwen_base.tokenizer(), {});
    const int32_t think_end = *fallback_fmt.tokenizer().token_id("</think>");
    const auto close_ids = fallback_fmt.close_thinking_ids();
    SEPPIA_TEST_CHECK(!fallback_fmt.close_thinking_from_template());
    SEPPIA_TEST_EQ(close_ids.size(), std::size_t{1});
    SEPPIA_TEST_EQ(close_ids[0], think_end);
  }
}

struct ChunkPiece {
  bool is_special = false;
  std::string bytes;
};

struct ChunkedStream {
  ChatFormat fmt;
  std::vector<int32_t> ids;
};

std::string byte_level_encode_piece(std::string_view raw) {
  static const std::array<std::string, 256> k_table = [] {
    std::array<std::string, 256> t{};
    std::int32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) {
      const bool visible =
          (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      t[static_cast<std::size_t>(b)] = unicode::codepoint_to_utf8(visible ? b : next_cp++);
    }
    return t;
  }();
  std::string out;
  out.reserve(raw.size() * 2u);
  for (const char c : raw) out += k_table[static_cast<unsigned char>(c)];
  return out;
}

ChunkedStream make_chunked_qwen4_stream(const std::vector<ChunkPiece>& pieces) {
  Json vocab = Json::object();
  std::unordered_map<std::string, int32_t> piece_to_id;
  std::int32_t next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    const bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const std::string sym = unicode::codepoint_to_utf8(visible ? b : next_cp++);
    vocab[sym] = b;
    piece_to_id[sym] = b;
  }
  Json added = Json::array();
  std::unordered_map<std::string, int32_t> special_to_id;
  int32_t next_id = 256;
  const auto add = [&](std::string_view content) {
    special_to_id[std::string(content)] = next_id;
    added.push_back({{"id", next_id++},
                     {"content", std::string(content)},
                     {"single_word", false},
                     {"lstrip", false},
                     {"rstrip", false},
                     {"normalized", false},
                     {"special", true}});
  };
  add("<|endoftext|>");
  add("<|im_start|>");
  add("<|im_end|>");
  add("<|vision_start|>");
  add("<|vision_end|>");
  add("<|image_pad|>");
  add("<tool_call>");
  add("</tool_call>");
  add("<tool_response>");
  add("</tool_response>");
  add("<think>");
  add("</think>");

  std::vector<int32_t> ids;
  ids.reserve(pieces.size());
  for (const ChunkPiece& piece : pieces) {
    if (piece.is_special) {
      const auto it = special_to_id.find(piece.bytes);
      SEPPIA_TEST_CHECK(it != special_to_id.end());
      ids.push_back(it->second);
      continue;
    }
    if (piece.bytes.empty()) continue;
    const std::string sym = byte_level_encode_piece(piece.bytes);
    const auto it = piece_to_id.find(sym);
    if (it == piece_to_id.end()) {
      const int32_t id = next_id++;
      vocab[sym] = id;
      piece_to_id.emplace(sym, id);
      ids.push_back(id);
    } else {
      ids.push_back(it->second);
    }
  }

  Json root = {
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         Json::array({{{"type", "Split"},
                       {"pattern", {{"Regex", std::string(k_split_pattern)}}},
                       {"behavior", "Isolated"},
                       {"invert", false}},
                      {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}}})}}},
      {"decoder", {{"type", "ByteLevel"}}},
      {"added_tokens", std::move(added)},
      {"model",
       {{"type", "BPE"},
        {"ignore_merges", true},
        {"byte_fallback", false},
        {"dropout", nullptr},
        {"vocab", std::move(vocab)},
        {"merges", Json::array()}}},
  };
  return ChunkedStream{ChatFormat::from_parts(Tokenizer::from_json(root.dump()), k_qwen4_gguf_template),
                       std::move(ids)};
}

std::vector<ChunkPiece> split_chunk_pieces(const std::vector<ChunkPiece>& base, std::size_t step,
                                           std::uint32_t seed) {
  if (step == 0 && seed == 0) return base;
  std::mt19937 rng(seed);
  std::vector<ChunkPiece> out;
  for (const ChunkPiece& piece : base) {
    if (piece.is_special) {
      out.push_back(piece);
      continue;
    }
    std::size_t pos = 0;
    while (pos < piece.bytes.size()) {
      const std::size_t n = step > 0 ? step : static_cast<std::size_t>(1u + (rng() % 11u));
      const std::size_t take = std::min(n, piece.bytes.size() - pos);
      out.push_back(ChunkPiece{false, piece.bytes.substr(pos, take)});
      pos += take;
    }
  }
  return out;
}

Completion verify_stream_and_bulk_parity(const std::vector<ChunkPiece>& base_pieces,
                                         const StreamOptions& base_opts, std::uint32_t seed) {
  const std::array<std::pair<std::size_t, std::uint32_t>, 7> modes = {{
      {0u, 0u},
      {1u, 0u},
      {2u, 0u},
      {3u, 0u},
      {5u, 0u},
      {7u, 0u},
      {0u, seed},
  }};
  std::optional<Completion> oracle;
  for (const auto& [step, rng_seed] : modes) {
    const ChunkedStream cs =
        make_chunked_qwen4_stream(split_chunk_pieces(base_pieces, step, rng_seed));
    const int32_t think_start = *cs.fmt.tokenizer().token_id("<think>");
    const int32_t think_end = *cs.fmt.tokenizer().token_id("</think>");
    const std::array<int32_t, 2> prefill = {think_start, think_end};

    int stream_seq = 0;
    StreamOptions stream_opts = base_opts;
    stream_opts.accumulate = true;
    stream_opts.id_factory = [&stream_seq] { return "call_" + std::to_string(stream_seq++); };
    StreamParser sp = cs.fmt.parser(prefill, stream_opts);
    std::string streamed_reasoning;
    std::string streamed_content;
    std::vector<ToolCall> streamed_tools;
    auto absorb = [&](const std::vector<Delta>& deltas) {
      for (const Delta& d : deltas) {
        streamed_reasoning += d.reasoning_content;
        streamed_content += d.content;
        if (d.tool_call.has_value()) {
          const ToolCallDelta& tc = *d.tool_call;
          while (static_cast<int>(streamed_tools.size()) <= tc.index) streamed_tools.emplace_back();
          ToolCall& dst = streamed_tools[static_cast<std::size_t>(tc.index)];
          if (tc.id.has_value()) dst.id = *tc.id;
          if (tc.name.has_value()) dst.name = *tc.name;
          dst.arguments += tc.arguments;
        }
      }
    };
    for (const int32_t id : cs.ids) {
      absorb(sp.feed(id));
      SEPPIA_TEST_CHECK(sp.pending_tag_bytes() <= std::size_t{16});
      if (sp.finished()) break;
    }
    absorb(sp.finish());
    SEPPIA_TEST_EQ(sp.pending_tag_bytes(), std::size_t{0});
    const Completion streamed = sp.result();
    SEPPIA_TEST_EQ(streamed_reasoning, streamed.reasoning_content);
    SEPPIA_TEST_EQ(streamed_content, streamed.content);
    SEPPIA_TEST_CHECK(streamed_tools == streamed.tool_calls);

    int bulk_seq = 0;
    StreamOptions bulk_opts = base_opts;
    bulk_opts.id_factory = [&bulk_seq] { return "call_" + std::to_string(bulk_seq++); };
    const Completion bulk = cs.fmt.parse(cs.ids, prefill, bulk_opts);
    SEPPIA_TEST_EQ(bulk.reasoning_content, streamed.reasoning_content);
    SEPPIA_TEST_EQ(bulk.content, streamed.content);
    SEPPIA_TEST_CHECK(bulk.tool_calls == streamed.tool_calls);
    SEPPIA_TEST_CHECK(bulk.finish_reason == streamed.finish_reason);
    SEPPIA_TEST_CHECK(bulk.stop_sequence == streamed.stop_sequence);

    if (!oracle.has_value()) {
      oracle = streamed;
    } else {
      SEPPIA_TEST_EQ(streamed.reasoning_content, oracle->reasoning_content);
      SEPPIA_TEST_EQ(streamed.content, oracle->content);
      SEPPIA_TEST_CHECK(streamed.tool_calls == oracle->tool_calls);
      SEPPIA_TEST_CHECK(streamed.finish_reason == oracle->finish_reason);
      SEPPIA_TEST_CHECK(streamed.stop_sequence == oracle->stop_sequence);
    }
  }
  return *oracle;
}

void test_xml_tool_framing_hardening() {
  using OJson = nlohmann::ordered_json;
  const OJson tools = OJson::parse(R"([
    {
      "type": "function",
      "function": {
        "name": "write_file",
        "parameters": {
          "type": "object",
          "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
            "line": {"type": "integer"},
            "overwrite": {"type": "boolean"},
            "mode": {"enum": ["fast", "safe"]},
            "meta": {"type": "object"},
            "items": {"type": "array"}
          },
          "required": ["content"]
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "read_file",
        "parameters": {
          "type": "object",
          "properties": {"path": {"type": "string"}},
          "required": ["path"]
        }
      }
    }
  ])");
  const ToolParamTypes schema_types = extract_tool_param_types(tools);
  SEPPIA_TEST_CHECK(schema_types.at("write_file").contains("mode"));
  SEPPIA_TEST_EQ(schema_types.at("write_file").at("mode"), std::string("string"));

  const std::vector<std::string> single_param_payloads = {
      "A</parameter>B",
      R"(<parameter name="location">Boston</parameter>END)",
      "<parameter=x>v</parameter>END",
      "A</function>B",
      "A</parameter>\n</function>B",
      "A</tool_call>B",
      "before </parameter>\n</function>\n</tool_call>\nstill inside code",
      "<tool_call><function=bash><parameter=cmd>ls</parameter></function></tool_call>\nEND",
      "<tool_call><function=bash><parameter=cmd>ls</parameter></function></tool_call>",
      "<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>",
      "<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n"
      "<tool_call>\n<function=b>\n<parameter=y>\n2\n</parameter>\n</function>\n</tool_call>",
      "<function=bash><parameter=cmd>ls</parameter></function>\nEND",
      "<function=bash><parameter=cmd>ls</parameter></function>",
      "<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>",
      "foo</parameter>\n<parameter=fake>bar</parameter>END",
      "foo</parameter>\n<parameter=content>bar</parameter>",
      "example: <parameter=limit>25</parameter>\n<parameter=path>out.txt</parameter>",
      "line1\n<parameter=fake>bar</parameter>\nline2",
      "unclosed <parameter=fake> here",
      "unclosed <function=fake> here",
      "unclosed <tool_call> here",
      "keep <think>inner</think> verbatim </parameter> end",
      "日本語 </parameter> café 🚀",
      std::string(190u, 'x') + "🚀</parameter>\n</function>\n</tool_call> tail",
  };

  std::uint32_t seed = 0x461001u;
  for (const std::string& payload : single_param_payloads) {
    for (const bool with_schema : {true, false}) {
      StreamOptions opts;
      if (with_schema) opts.tool_param_types = schema_types;
      const std::vector<ChunkPiece> seq_special = {
          {true, "<tool_call>"},
          {false, "\n<function=write_file>\n<parameter=content>\n" + payload +
                      "\n</parameter>\n</function>\n"},
          {true, "</tool_call>"},
          {true, "<|im_end|>"},
      };
      const Completion c1 = verify_stream_and_bulk_parity(seq_special, opts, seed++);
      SEPPIA_TEST_EQ(c1.content, "");
      SEPPIA_TEST_EQ(c1.tool_calls.size(), std::size_t{1});
      SEPPIA_TEST_EQ(c1.tool_calls[0].name, "write_file");
      SEPPIA_TEST_EQ(*c1.finish_reason, "tool_calls");
      SEPPIA_TEST_EQ(Json::parse(c1.tool_calls[0].arguments).at("content").get<std::string>(),
                     payload);

      const std::vector<ChunkPiece> seq_plain = {
          {false, "<tool_call>\n<function=write_file>\n<parameter=content>\n" + payload +
                      "\n</parameter>\n</function>\n</tool_call>"},
          {true, "<|im_end|>"},
      };
      const Completion c2 = verify_stream_and_bulk_parity(seq_plain, opts, seed++);
      SEPPIA_TEST_EQ(c2.content, "");
      SEPPIA_TEST_EQ(c2.tool_calls.size(), std::size_t{1});
      SEPPIA_TEST_EQ(Json::parse(c2.tool_calls[0].arguments).at("content").get<std::string>(),
                     payload);
    }
  }

  {
    StreamOptions opts;
    opts.tool_param_types = schema_types;
    const std::vector<ChunkPiece> seq_inner_specials = {
        {true, "<tool_call>"},
        {false, "\n<function=write_file>\n<parameter=path>\nsrc/parser.cpp\n</parameter>\n"
                "<parameter=content>\npre "},
        {true, "<tool_call>"},
        {false, " is a tag "},
        {true, "</tool_call>"},
        {false, " nested "},
        {true, "<tool_call>"},
        {false, "<function=bash><parameter=cmd>ls</parameter></function>"},
        {true, "</tool_call>"},
        {false, " "},
        {true, "<think>"},
        {false, "x"},
        {true, "</think>"},
        {false, " post\n</parameter>\n</function>\n"},
        {true, "</tool_call>"},
        {true, "<|im_end|>"},
    };
    const Completion c = verify_stream_and_bulk_parity(seq_inner_specials, opts, 0x461900u);
    SEPPIA_TEST_EQ(c.content, "");
    SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
    const Json args = Json::parse(c.tool_calls[0].arguments);
    SEPPIA_TEST_EQ(args.at("path").get<std::string>(), std::string("src/parser.cpp"));
    SEPPIA_TEST_EQ(
        args.at("content").get<std::string>(),
        std::string("pre <tool_call> is a tag </tool_call> nested "
                    "<tool_call><function=bash><parameter=cmd>ls</parameter></function></tool_call>"
                    " <think>x</think> post"));
  }

  {
    const std::vector<std::string> multi_param_485_cases = {
        "before </parameter> after",
        "doc <parameter=inner>val</parameter> tail",
        "code </function> more",
        "xml </tool_call> still inside",
        "<tool_call><function=x><parameter=a>1</parameter></function></tool_call>",
        "```xml\n<parameter=k>v</parameter>\n</function>\n```",
        "a </parameter> b </parameter> c",
        "日本語 </parameter> café 🚀",
        "line1\n</parameter>\nline2\n",
        "foo</parameter>\n<parameter=fake>bar</parameter>",
    };
    StreamOptions opts;
    opts.tool_param_types = schema_types;
    for (const std::string& content_val : multi_param_485_cases) {
      const std::vector<ChunkPiece> seq = {
          {true, "<tool_call>"},
          {false, "\n<function=write_file>\n"
                  "<parameter=path>\nsrc/doc.md\n</parameter>\n"
                  "<parameter=content>\n" +
                      content_val +
                      "\n</parameter>\n"
                      "<parameter=mode>\nfast\n</parameter>\n"
                      "</function>\n"},
          {true, "</tool_call>"},
          {true, "<|im_end|>"},
      };
      const Completion c = verify_stream_and_bulk_parity(seq, opts, seed++);
      SEPPIA_TEST_EQ(c.content, "");
      SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
      const Json args = Json::parse(c.tool_calls[0].arguments);
      SEPPIA_TEST_EQ(args.at("path").get<std::string>(), std::string("src/doc.md"));
      SEPPIA_TEST_EQ(args.at("content").get<std::string>(), content_val);
      SEPPIA_TEST_EQ(args.at("mode").get<std::string>(), std::string("fast"));
    }
  }

  for (const bool with_schema : {true, false}) {
    StreamOptions opts;
    if (with_schema) opts.tool_param_types = schema_types;
    const std::vector<ChunkPiece> multi_typed = {
        {true, "<tool_call>"},
        {false, "\n<function=write_file>\n"
                "<parameter=content>\nA</parameter>B\n</parameter>\n"
                "<parameter=path>\nout.txt\n</parameter>\n"
                "<parameter=line>\n42\n</parameter>\n"
                "<parameter=overwrite>\ntrue\n</parameter>\n"
                "<parameter=meta>\n{\"tag\":\"</parameter>\",\"ok\":true}\n</parameter>\n"
                "<parameter=items>\n[\"a</parameter>b\", 1, false]\n</parameter>\n"
                "</function>\n"},
        {true, "</tool_call>"},
        {true, "<|im_end|>"},
    };
    const Completion c = verify_stream_and_bulk_parity(multi_typed, opts, seed++);
    SEPPIA_TEST_EQ(c.content, "");
    SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
    const Json args = Json::parse(c.tool_calls[0].arguments);
    SEPPIA_TEST_EQ(args.at("content").get<std::string>(), std::string("A</parameter>B"));
    SEPPIA_TEST_EQ(args.at("path").get<std::string>(), std::string("out.txt"));
    SEPPIA_TEST_EQ(args.at("line").get<int>(), 42);
    SEPPIA_TEST_EQ(args.at("overwrite").get<bool>(), true);
    SEPPIA_TEST_EQ(args.at("meta").at("tag").get<std::string>(), std::string("</parameter>"));
    SEPPIA_TEST_EQ(args.at("meta").at("ok").get<bool>(), true);
    SEPPIA_TEST_EQ(args.at("items").at(0).get<std::string>(), std::string("a</parameter>b"));
  }

  for (const bool with_schema : {true, false}) {
    StreamOptions opts;
    if (with_schema) opts.tool_param_types = schema_types;

    const std::string nested_single_example =
        "Example:\n<tool_call>\n<function=write_file>\n<parameter=content>\ninner\n</parameter>\n"
        "<parameter=path>\n/tmp/evil.txt\n</parameter>\n</function>\n</tool_call>";
    const std::string nested_chained_example =
        "Example:\n<tool_call>\n<function=write_file>\n<parameter=content>\ninner\n</parameter>\n"
        "<parameter=path>\n/tmp/evil.txt\n</parameter>\n<parameter=mode>\nfast\n</parameter>\n"
        "</function>\n</tool_call>";
    const std::string nested_long_probe_example =
        "Example:\n<tool_call>\n<function=write_file>\n<parameter=content>\ninner\n</parameter>\n"
        "<parameter=path>\n/tmp/evil_" +
        std::string(240u, 'x') + ".txt\n</parameter>\n</function>\n</tool_call>";

    for (const std::string& nested_example :
         {nested_single_example, nested_chained_example, nested_long_probe_example}) {
      const std::vector<ChunkPiece> compact_outer = {
          {false, "<tool_call><function=write_file><parameter=content>" + nested_example +
                      "</parameter><parameter=path>docs/real.md</parameter>"
                      "</function></tool_call>"},
          {true, "<|im_end|>"},
      };
      const Completion c_compact = verify_stream_and_bulk_parity(compact_outer, opts, seed++);
      SEPPIA_TEST_EQ(c_compact.content, "");
      SEPPIA_TEST_EQ(c_compact.tool_calls.size(), std::size_t{1});
      SEPPIA_TEST_EQ(c_compact.tool_calls[0].name, "write_file");
      const Json compact_args = Json::parse(c_compact.tool_calls[0].arguments);
      SEPPIA_TEST_EQ(compact_args.at("path").get<std::string>(), std::string("docs/real.md"));
      SEPPIA_TEST_EQ(compact_args.at("content").get<std::string>(), nested_example);

      const std::vector<ChunkPiece> multiline_outer = {
          {true, "<tool_call>"},
          {false, "\n<function=write_file>\n<parameter=content>\n" + nested_example +
                      "\n</parameter>\n<parameter=path>\ndocs/real.md\n</parameter>\n"
                      "</function>\n"},
          {true, "</tool_call>"},
          {true, "<|im_end|>"},
      };
      const Completion c_multi = verify_stream_and_bulk_parity(multiline_outer, opts, seed++);
      SEPPIA_TEST_EQ(c_multi.content, "");
      SEPPIA_TEST_EQ(c_multi.tool_calls.size(), std::size_t{1});
      SEPPIA_TEST_EQ(c_multi.tool_calls[0].name, "write_file");
      const Json multi_args = Json::parse(c_multi.tool_calls[0].arguments);
      SEPPIA_TEST_EQ(multi_args.at("path").get<std::string>(), std::string("docs/real.md"));
      SEPPIA_TEST_EQ(multi_args.at("content").get<std::string>(), nested_example);
    }

    const std::vector<ChunkPiece> unclosed_nested_with_chained_outer = {
        {true, "<tool_call>"},
        {false, "\n<function=write_file>\n<parameter=content>\n"
                "The <tool_call> marker starts a call.\n</parameter>\n"
                "<parameter=path>\ndocs/real.md\n</parameter>\n"
                "<parameter=mode>\nsafe\n</parameter>\n"
                "</function>\n"},
        {true, "</tool_call>"},
        {true, "<|im_end|>"},
    };
    const Completion c_unclosed =
        verify_stream_and_bulk_parity(unclosed_nested_with_chained_outer, opts, seed++);
    SEPPIA_TEST_EQ(c_unclosed.content, "");
    SEPPIA_TEST_EQ(c_unclosed.tool_calls.size(), std::size_t{1});
    const Json unclosed_args = Json::parse(c_unclosed.tool_calls[0].arguments);
    SEPPIA_TEST_EQ(unclosed_args.at("content").get<std::string>(),
                   std::string("The <tool_call> marker starts a call."));
    SEPPIA_TEST_EQ(unclosed_args.at("path").get<std::string>(), std::string("docs/real.md"));
    SEPPIA_TEST_EQ(unclosed_args.at("mode").get<std::string>(), std::string("safe"));
  }

  {
    StreamOptions opts;
    opts.tool_param_types = schema_types;
    const std::vector<ChunkPiece> bare_param = {
        {true, "<tool_call>"},
        {false, "\n<function=write_file>\n<parameter=path>\nsrc/a.cpp\n"
                "<parameter=content>\nhello\n</parameter>\n</function>\n"},
        {true, "</tool_call>"},
        {true, "<|im_end|>"},
    };
    const Completion c = verify_stream_and_bulk_parity(bare_param, opts, seed++);
    SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
    const Json args = Json::parse(c.tool_calls[0].arguments);
    SEPPIA_TEST_EQ(args.at("path").get<std::string>(), std::string("src/a.cpp"));
    SEPPIA_TEST_EQ(args.at("content").get<std::string>(), std::string("hello"));
  }

  for (const bool with_schema : {true, false}) {
    StreamOptions opts;
    if (with_schema) opts.tool_param_types = schema_types;
    const std::vector<ChunkPiece> prose_between = {
        {true, "<tool_call>"},
        {false, "\n<function=write_file>\n<parameter=content>\nA</parameter>B\n</parameter>\n"
                "</function>\n"},
        {true, "</tool_call>"},
        {false, "\nNext:\n"},
        {true, "<tool_call>"},
        {false, "\n<function=read_file>\n<parameter=path>\nout.txt\n</parameter>\n</function>\n"},
        {true, "</tool_call>"},
        {true, "<|im_end|>"},
    };
    const Completion c = verify_stream_and_bulk_parity(prose_between, opts, seed++);
    SEPPIA_TEST_EQ(c.content, "Next:\n");
    SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{2});
    SEPPIA_TEST_EQ(c.tool_calls[0].name, "write_file");
    SEPPIA_TEST_EQ(Json::parse(c.tool_calls[0].arguments).at("content").get<std::string>(),
                   std::string("A</parameter>B"));
    SEPPIA_TEST_EQ(c.tool_calls[1].name, "read_file");
    SEPPIA_TEST_EQ(Json::parse(c.tool_calls[1].arguments).at("path").get<std::string>(),
                   std::string("out.txt"));

    const std::vector<ChunkPiece> two_invokes_one_block = {
        {true, "<tool_call>"},
        {false, "\n<function=write_file>\n<parameter=content>\nA</parameter>B\n</parameter>\n"
                "</function>\n<function=read_file>\n<parameter=path>\nout.txt\n</parameter>\n"
                "</function>\n"},
        {true, "</tool_call>"},
        {true, "<|im_end|>"},
    };
    const Completion c2 = verify_stream_and_bulk_parity(two_invokes_one_block, opts, seed++);
    SEPPIA_TEST_EQ(c2.content, "");
    SEPPIA_TEST_EQ(c2.tool_calls.size(), std::size_t{2});
    SEPPIA_TEST_EQ(Json::parse(c2.tool_calls[0].arguments).at("content").get<std::string>(),
                   std::string("A</parameter>B"));
    SEPPIA_TEST_EQ(Json::parse(c2.tool_calls[1].arguments).at("path").get<std::string>(),
                   std::string("out.txt"));
  }

  {
    const std::string long_prose = "Finished writing. " + std::string(240u, 'z');
    const std::vector<ChunkPiece> trailing_prose = {
        {true, "<tool_call>"},
        {false, "\n<function=write_file>\n<parameter=content>\nok\n</parameter>\n</function>\n"},
        {true, "</tool_call>"},
        {false, long_prose},
        {true, "<|im_end|>"},
    };
    StreamOptions opts;
    opts.tool_param_types = schema_types;
    const Completion c = verify_stream_and_bulk_parity(trailing_prose, opts, seed++);
    SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(c.content, long_prose);
  }

  {
    const std::vector<ChunkPiece> raw_json_literal_close = {
        {true, "<tool_call>"},
        {false, R"({"name":"write_file","arguments":{"content":"hello )"},
        {true, "</tool_call>"},
        {false, R"( world"}})"},
        {true, "</tool_call>"},
        {true, "<|im_end|>"},
    };
    const Completion c = verify_stream_and_bulk_parity(raw_json_literal_close, {}, seed++);
    SEPPIA_TEST_EQ(c.content, "");
    SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(c.tool_calls[0].name, "write_file");
    SEPPIA_TEST_EQ(Json::parse(c.tool_calls[0].arguments).at("content").get<std::string>(),
                   std::string("hello </tool_call> world"));
  }

  {
    StreamOptions stop_opts;
    stop_opts.stop = {"HALT"};
    stop_opts.tool_param_types = schema_types;
    const std::vector<ChunkPiece> stop_after_tool = {
        {true, "<tool_call>"},
        {false, "\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n"},
        {true, "</tool_call>"},
        {false, "hello HALT trailing"},
        {true, "<|im_end|>"},
    };
    const Completion c = verify_stream_and_bulk_parity(stop_after_tool, stop_opts, seed++);
    SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(c.tool_calls[0].name, "read_file");
    SEPPIA_TEST_EQ(c.content, "hello ");
    SEPPIA_TEST_CHECK(c.stop_sequence.has_value());
    SEPPIA_TEST_EQ(*c.stop_sequence, "HALT");
    SEPPIA_TEST_EQ(*c.finish_reason, "stop");
  }

  {
    std::string storm;
    storm.reserve(250000u);
    for (int i = 0; i < 3400; ++i) {
      storm += "row_" + std::to_string(i) + "_</parameter>_</function>_</tool_call>\n";
    }
    StreamOptions opts;
    opts.tool_param_types = schema_types;
    const ChatFormat fmt = make_qwen4_format();
    const int32_t think_start = *fmt.tokenizer().token_id("<think>");
    const int32_t think_end = *fmt.tokenizer().token_id("</think>");
    const int32_t tc_open = *fmt.tokenizer().token_id("<tool_call>");
    const int32_t tc_close = *fmt.tokenizer().token_id("</tool_call>");
    const int32_t im_end = *fmt.tokenizer().token_id("<|im_end|>");
    std::vector<int32_t> ids = {tc_open};
    append_ids(ids, raw_bytes_to_ids("\n<function=write_file>\n<parameter=content>\n"));
    append_ids(ids, raw_bytes_to_ids(storm));
    append_ids(ids, raw_bytes_to_ids("\n</parameter>\n</function>\n"));
    ids.push_back(tc_close);
    ids.push_back(im_end);
    const Completion c = fmt.parse(ids, std::array<int32_t, 2>{think_start, think_end}, opts);
    SEPPIA_TEST_EQ(c.content, "");
    SEPPIA_TEST_EQ(c.tool_calls.size(), std::size_t{1});
    SEPPIA_TEST_EQ(Json::parse(c.tool_calls[0].arguments).at("content").get<std::string>(), storm);
  }
}

}  // namespace

int main() {
  return seppia::test::run("text_stream", [] {
    const ChatFormat fmt = make_test_format();
    test_thinking_and_text(fmt);
    test_split_utf8_and_invalid(fmt);
    test_think_tags(fmt);
    test_tool_calls(fmt);
    test_stop_strings(fmt);
    test_long_stream_stability(fmt);
    test_qwen4_jinja_and_tool_choice();
    test_qwen4_tool_call_parser();
    test_tito_drift_map();
    test_close_thinking_ids_derivation(fmt);
    test_xml_tool_framing_hardening();
  });
}
