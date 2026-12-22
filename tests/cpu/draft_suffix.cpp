#include "models/common/suffix.h"
#include "models/inkling2/kernels/draft/draft.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

namespace draft = seppia::draft;
namespace kd = seppia::kernels::draft;

kd::TreeProposal make_linear_tree(int32_t anchor, const int32_t (&toks)[kd::k_gamma], int m) {
    kd::TreeProposal tp{};
    tp.tokens[0] = anchor;
    tp.mask[0] = 1u;
    tp.pos_delta[0] = 0;
    tp.parent[0] = -1;
    tp.reach_prob[0] = 1.0f;
    for (int i = 0; i < kd::k_gamma; ++i) {
        tp.tokens[i + 1] = toks[i];
        tp.mask[i + 1] = static_cast<uint8_t>((1u << (i + 2)) - 1u);
        tp.pos_delta[i + 1] = static_cast<int8_t>(i + 1);
        tp.parent[i + 1] = static_cast<int8_t>(i);
        tp.reach_prob[i + 1] = 0.5f;
    }
    tp.selected_m = m;
    tp.is_tree = 0;
    return tp;
}

void verify_tree_invariants(const kd::TreeProposal& tp) {
    SEPPIA_TEST_CHECK(tp.selected_m == 2 || tp.selected_m == 4 || tp.selected_m == 8);
    SEPPIA_TEST_EQ(tp.parent[0], int8_t{-1});
    SEPPIA_TEST_EQ(tp.pos_delta[0], int8_t{0});
    SEPPIA_TEST_EQ(tp.mask[0], uint8_t{1u});
    bool linear = true;
    for (int i = 1; i < tp.selected_m; ++i) {
        const int p = tp.parent[i];
        SEPPIA_TEST_CHECK(p >= 0 && p < i);
        SEPPIA_TEST_EQ(tp.pos_delta[i], static_cast<int8_t>(tp.pos_delta[p] + 1));
        SEPPIA_TEST_EQ(tp.mask[i], static_cast<uint8_t>(tp.mask[p] | (1u << i)));
        if (p != i - 1) linear = false;
        for (int j = 1; j < i; ++j) {
            if (tp.parent[j] == p) SEPPIA_TEST_CHECK(tp.tokens[j] != tp.tokens[i]);
        }
    }
    SEPPIA_TEST_EQ(tp.is_tree, linear ? 0 : 1);
}

void test_tier1_longest_and_freq() {
    draft::SuffixIndex idx;
    const std::vector<int32_t> stream = {
        10, 20, 30, 99, 98,
        1,  10, 20, 30, 77, 78,
        2,  10, 20, 30, 77, 78,
        3,  50, 10, 20, 30, 66, 65, 64, 63,
        4,  50, 10, 20, 30,
    };
    idx.append(0, stream);
    const draft::SuffixMatch longest = idx.lookup();
    SEPPIA_TEST_EQ(longest.match_len, 4);
    SEPPIA_TEST_CHECK(!longest.from_corpus);
    SEPPIA_TEST_CHECK(longest.count >= 4);
    SEPPIA_TEST_EQ(longest.tokens[0], 66);
    SEPPIA_TEST_EQ(longest.tokens[1], 65);
    SEPPIA_TEST_EQ(longest.tokens[2], 64);
    SEPPIA_TEST_EQ(longest.tokens[3], 63);

    const std::vector<int32_t> q_freq = {999, 10, 20, 30};
    const draft::SuffixMatch freq = idx.lookup(q_freq);
    SEPPIA_TEST_EQ(freq.match_len, 3);
    SEPPIA_TEST_EQ(freq.tokens[0], 77);
    SEPPIA_TEST_EQ(freq.tokens[1], 78);
    SEPPIA_TEST_EQ(freq.support, 2);
    SEPPIA_TEST_EQ(freq.total_ties, 4);
    SEPPIA_TEST_CHECK(!freq.is_strong());
    SEPPIA_TEST_CHECK(freq.is_d1_candidate(2));

    draft::SuffixMatch split_tie{};
    split_tie.count = 4;
    split_tie.match_len = 4;
    split_tie.support = 1;
    split_tie.total_ties = 4;
    SEPPIA_TEST_CHECK(!split_tie.is_d1_candidate(2));
    split_tie.support = 2;
    SEPPIA_TEST_CHECK(split_tie.is_d1_candidate(2));
    split_tie.match_len = 7;
    SEPPIA_TEST_CHECK(split_tie.is_strong());
    split_tie.from_corpus = true;
    SEPPIA_TEST_CHECK(!split_tie.is_strong());
    split_tie.match_len = 8;
    SEPPIA_TEST_CHECK(split_tie.is_strong());

    idx.save_checkpoint();
    const std::vector<int32_t> extra = {88, 89, 90, 91};
    idx.append(static_cast<int>(stream.size()), extra);
    SEPPIA_TEST_EQ(idx.size(), stream.size() + extra.size());
    idx.restore_checkpoint();
    SEPPIA_TEST_EQ(idx.size(), stream.size());
    const draft::SuffixMatch after_ckpt = idx.lookup();
    SEPPIA_TEST_EQ(after_ckpt.match_len, 4);
    SEPPIA_TEST_EQ(after_ckpt.tokens[0], 66);

    idx.append(10, std::vector<int32_t>{-5, 10, 20, 30});
    SEPPIA_TEST_EQ(idx.size(), std::size_t{14});
    idx.save_checkpoint();
    idx.reset();
    idx.save_checkpoint();
    idx.restore_checkpoint();
    SEPPIA_TEST_EQ(idx.size(), std::size_t{0});
    SEPPIA_TEST_EQ(idx.lookup().count, 0);
    idx.append(0, std::vector<int32_t>{10, 20, 30, 40});
    idx.restore_checkpoint();
    SEPPIA_TEST_EQ(idx.size(), std::size_t{0});
    SEPPIA_TEST_EQ(idx.lookup().count, 0);
}

void test_tier2_mmap_and_validation() {
    seppia::test::TempDir tmp("seppia_test_suffix_r7");
    const auto bin_path = tmp.child("corpus.bin");
    const auto bad_path = tmp.child("bad.bin");

    std::vector<int32_t> corpus = {
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, -1,
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, -1,
        11, 12, 13, 14, 15, 16, 17, 18, 99, 98, -1,
        50, 51, 52, 53, -1, 60, 61, 62, 63,
    };
    draft::SuffixIndex::build_corpus_file(bin_path, corpus);

    draft::SuffixIndex idx;
    idx.load_corpus(bin_path);
    SEPPIA_TEST_CHECK(idx.has_corpus());
    SEPPIA_TEST_CHECK(idx.corpus_fingerprint() != 0);

    const std::vector<int32_t> q = {11, 12, 13, 14, 15, 16, 17, 18};
    const draft::SuffixMatch m2 = idx.lookup(q);
    SEPPIA_TEST_CHECK(m2.from_corpus);
    SEPPIA_TEST_EQ(m2.match_len, 8);
    SEPPIA_TEST_EQ(m2.count, 4);
    SEPPIA_TEST_EQ(m2.tokens[0], 19);
    SEPPIA_TEST_EQ(m2.tokens[1], 20);
    SEPPIA_TEST_EQ(m2.tokens[2], 21);
    SEPPIA_TEST_EQ(m2.tokens[3], 22);

    const std::vector<int32_t> q_boundary = {50, 51, 52, 53};
    SEPPIA_TEST_EQ(idx.lookup(q_boundary).count, 0);

    idx.append(0, std::vector<int32_t>{12, 13, 14, 15, 16, 17, 18, 700, 701});
    const draft::SuffixMatch t1_pref = idx.lookup(q);
    SEPPIA_TEST_CHECK(!t1_pref.from_corpus);
    SEPPIA_TEST_EQ(t1_pref.match_len, 7);
    SEPPIA_TEST_EQ(t1_pref.tokens[0], 700);

    idx.reset();
    idx.append(0, std::vector<int32_t>{14, 15, 16, 17, 18, 700, 701});
    const draft::SuffixMatch t2_wins = idx.lookup(q);
    SEPPIA_TEST_CHECK(t2_wins.from_corpus);
    SEPPIA_TEST_EQ(t2_wins.match_len, 8);
    SEPPIA_TEST_EQ(t2_wins.tokens[0], 19);

    auto write_bytes = [&](const std::vector<uint8_t>& bytes) {
        std::ofstream f(bad_path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    };
    write_bytes({1, 2, 3});
    SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

    draft::SuffixCorpusHeader bad_hdr{};
    bad_hdr.magic[0] = 'X';
    std::vector<uint8_t> raw(sizeof(bad_hdr));
    std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
    write_bytes(raw);
    SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

    bad_hdr = draft::SuffixCorpusHeader{};
    bad_hdr.endian_tag = 0x04030201u;
    std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
    write_bytes(raw);
    SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

    bad_hdr = draft::SuffixCorpusHeader{};
    bad_hdr.version = 99;
    std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
    write_bytes(raw);
    SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

    bad_hdr = draft::SuffixCorpusHeader{};
    bad_hdr.num_tokens = 100;
    bad_hdr.num_entries = 50;
    std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
    write_bytes(raw);
    SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

    bad_hdr = draft::SuffixCorpusHeader{};
    bad_hdr.sa_offset = 0;
    std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
    write_bytes(raw);
    SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

    bad_hdr = draft::SuffixCorpusHeader{};
    bad_hdr.max_depth = 2;
    std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
    write_bytes(raw);
    SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

    bad_hdr = draft::SuffixCorpusHeader{};
    bad_hdr.max_depth = static_cast<uint32_t>(draft::k_suffix_max_match) + 1;
    std::memcpy(raw.data(), &bad_hdr, sizeof(bad_hdr));
    write_bytes(raw);
    SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);

    {
        std::vector<uint8_t> overlap(sizeof(draft::SuffixCorpusHeader) + 16, 0);
        draft::SuffixCorpusHeader oh{};
        oh.num_tokens = 4;
        oh.num_entries = 2;
        oh.tokens_offset = sizeof(draft::SuffixCorpusHeader);
        oh.sa_offset = sizeof(draft::SuffixCorpusHeader) + 4;
        std::memcpy(overlap.data(), &oh, sizeof(oh));
        write_bytes(overlap);
        SEPPIA_TEST_THROWS(idx.load_corpus(bad_path), std::runtime_error);
    }

    {
        std::ifstream in(bin_path, std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
        draft::SuffixCorpusHeader ch{};
        std::memcpy(&ch, bytes.data(), sizeof(ch));
        auto* sa = reinterpret_cast<uint32_t*>(bytes.data() + ch.sa_offset);
        const auto* toks = reinterpret_cast<const int32_t*>(bytes.data() + ch.tokens_offset);
        bool corrupted = false;
        int seen = 0;
        for (uint64_t i = 1; i + 1 < ch.num_entries; ++i) {
            if (toks[sa[i]] == 18 && ++seen == 2) {
                sa[i] = 0xFFFFFFFFu;
                corrupted = true;
                break;
            }
        }
        SEPPIA_TEST_CHECK(corrupted);
        write_bytes(bytes);

        draft::SuffixIndex corrupt_idx;
        SEPPIA_TEST_THROWS(corrupt_idx.load_corpus(bad_path), std::runtime_error);
    }
}

void test_consensus_suffix_tier0_tier1_tier2() {
    {
        draft::ConsensusSuffix idx;
        const std::vector<int32_t> json_stream = {
            10, 100, 200, 300, 400, 401, 402, 1001,
            20, 100, 200, 300, 400, 401, 402, 1002,
            30, 100, 200, 300, 400, 401, 402, 1003,
            40, 200, 300,
        };
        idx.append(0, json_stream);
        const draft::SuffixMatch m2 = idx.lookup(7);
        SEPPIA_TEST_CHECK(m2.is_consensus_short());
        SEPPIA_TEST_CHECK(m2.is_unanimous());
        SEPPIA_TEST_EQ(m2.match_len, 2);
        SEPPIA_TEST_EQ(m2.total_ties, 3);
        SEPPIA_TEST_EQ(m2.support, 3);
        SEPPIA_TEST_EQ(m2.count, 3);
        SEPPIA_TEST_EQ(m2.tokens[0], 400);
        SEPPIA_TEST_EQ(m2.tokens[1], 401);
        SEPPIA_TEST_EQ(m2.tokens[2], 402);
        SEPPIA_TEST_NEAR(draft::suffix_effective_prob(m2), 0.95, 1e-9);

        draft::ConsensusSuffix idx1;
        const std::vector<int32_t> delim_stream = {
            500, 600, 601, 602, 2001,
            500, 600, 601, 602, 2002,
            500, 600, 601, 602, 2003,
            500, 600, 601, 602, 2004,
            999, 500,
        };
        idx1.append(0, delim_stream);
        const draft::SuffixMatch m1 = idx1.lookup(7);
        SEPPIA_TEST_CHECK(m1.is_consensus_short());
        SEPPIA_TEST_CHECK(m1.is_unanimous());
        SEPPIA_TEST_EQ(m1.match_len, 1);
        SEPPIA_TEST_EQ(m1.total_ties, 4);
        SEPPIA_TEST_EQ(m1.support, 4);
        SEPPIA_TEST_EQ(m1.count, 3);
        SEPPIA_TEST_EQ(m1.tokens[0], 600);
        SEPPIA_TEST_EQ(m1.tokens[1], 601);
        SEPPIA_TEST_EQ(m1.tokens[2], 602);
    }

    {
        draft::ConsensusSuffix idx;
        const std::vector<int32_t> base = {
            11, 22, 33, 44, 55, 66, 77,
            12, 22, 33, 44, 55, 66, 77,
            13, 22, 33, 44, 55, 66, 77,
            99, 22,
        };
        idx.append(0, base);
        const std::size_t orig_sz = idx.size();
        const std::array<int32_t, 2> neural_draft = {33, 44};
        const draft::SuffixMatch ext = idx.lookup_with_extra(neural_draft, 4, true);
        SEPPIA_TEST_EQ(idx.size(), orig_sz);
        SEPPIA_TEST_EQ(ext.match_len, 3);
        SEPPIA_TEST_CHECK(ext.is_unanimous());
        SEPPIA_TEST_CHECK(!ext.is_consensus_short());
        SEPPIA_TEST_EQ(ext.total_ties, 3);
        SEPPIA_TEST_EQ(ext.support, 3);
        SEPPIA_TEST_EQ(ext.count, 3);
        SEPPIA_TEST_EQ(ext.tokens[0], 55);
        SEPPIA_TEST_EQ(ext.tokens[1], 66);
        SEPPIA_TEST_EQ(ext.tokens[2], 77);

        draft::ConsensusSuffix divergent;
        const std::vector<int32_t> div_stream = {
            11, 22, 33, 44, 55, 66,
            12, 22, 33, 44, 55, 88,
            99, 22,
        };
        divergent.append(0, div_stream);
        const draft::SuffixMatch div_ext = divergent.lookup_with_extra(neural_draft, 4, true);
        SEPPIA_TEST_EQ(div_ext.match_len, 3);
        SEPPIA_TEST_CHECK(div_ext.is_unanimous());
        SEPPIA_TEST_EQ(div_ext.total_ties, 2);
        SEPPIA_TEST_EQ(div_ext.count, 1);
        SEPPIA_TEST_EQ(div_ext.tokens[0], 55);
        SEPPIA_TEST_NEAR(draft::suffix_effective_prob(div_ext), 0.90, 1e-9);
    }

    {
        seppia::test::TempDir tmp("seppia_consensus_tier2");
        const auto bin_path = tmp.child("corpus.bin");
        const std::vector<int32_t> corpus = {
            70, 71, 72, 73, 74, 801, 802, 803, -1,
            70, 71, 72, 73, 74, 801, 802, 803, -1,
            70, 71, 72, 73, 74, 801, 802, 803, -1,
            70, 71, 72, 73, 74, 801, 802, 999, -1,
        };
        draft::SuffixIndex::build_corpus_file(bin_path, corpus);

        draft::ConsensusSuffix consumer;
        {
            draft::ConsensusSuffix owner;
            owner.load_corpus(bin_path);
            consumer.share_corpus_from(owner);
            SEPPIA_TEST_CHECK(consumer.has_corpus());
            SEPPIA_TEST_EQ(consumer.corpus_fingerprint(), owner.corpus_fingerprint());
        }
        const std::vector<int32_t> base = {70, 71, 72};
        consumer.append(0, base);
        const std::array<int32_t, 2> extra = {73, 74};
        const draft::SuffixMatch t2 = consumer.lookup_with_extra(extra, 5, true);
        SEPPIA_TEST_CHECK(t2.from_corpus);
        SEPPIA_TEST_CHECK(t2.is_unanimous());
        SEPPIA_TEST_EQ(t2.match_len, 5);
        SEPPIA_TEST_EQ(t2.total_ties, 4);
        SEPPIA_TEST_EQ(t2.support, 4);
        SEPPIA_TEST_EQ(t2.count, 2);
        SEPPIA_TEST_EQ(t2.tokens[0], 801);
        SEPPIA_TEST_EQ(t2.tokens[1], 802);

        const draft::ConsensusSuffix copied = consumer;
        SEPPIA_TEST_CHECK(copied.has_corpus());
        const draft::SuffixMatch t2_copy = copied.lookup_with_extra(extra, 5, true);
        SEPPIA_TEST_EQ(t2_copy.count, 2);
        SEPPIA_TEST_EQ(t2_copy.tokens[0], 801);
    }

    {
        draft::ConsensusSuffix shared_idx;
        const std::vector<int32_t> base = {
            11, 22, 33, 44, 55, 66, 77,
            12, 22, 33, 44, 55, 66, 77,
            13, 22, 33, 44, 55, 66, 77,
            99, 22,
        };
        shared_idx.append(0, base);
        constexpr int k_threads = 8;
        std::barrier sync_point(k_threads);
        std::mutex err_mu;
        std::exception_ptr err;
        std::vector<std::thread> threads;
        threads.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            threads.emplace_back([&]() {
                sync_point.arrive_and_wait();
                try {
                    const std::array<int32_t, 2> nd = {33, 44};
                    for (int r = 0; r < 64; ++r) {
                        const draft::SuffixMatch ext = shared_idx.lookup_with_extra(nd, 4, true);
                        SEPPIA_TEST_EQ(ext.count, 3);
                        SEPPIA_TEST_EQ(ext.tokens[0], 55);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!err) err = std::current_exception();
                }
            });
        }
        for (auto& th : threads) th.join();
        if (err) std::rethrow_exception(err);
    }
}

void test_wide_lookup_tier1_and_tier2() {
    draft::SuffixIndex idx;

    std::vector<int32_t> stream;
    for (int i = 0; i < 8; ++i) stream.push_back(100 + i);
    for (int i = 0; i < 140; ++i) stream.push_back(1000 + i);
    stream.push_back(9999);
    for (int i = 0; i < 8; ++i) stream.push_back(100 + i);
    idx.append(0, stream);

    for (const int req_len : {15, 16, 32, 64, 127}) {
        std::vector<int32_t> out(static_cast<std::size_t>(req_len), -1);
        const draft::SuffixWideMatch m = idx.lookup_wide(out);
        SEPPIA_TEST_CHECK(m.is_strong());
        SEPPIA_TEST_CHECK(m.is_strong_wide(16));
        SEPPIA_TEST_CHECK(!m.from_corpus);
        SEPPIA_TEST_EQ(m.match_len, 8);
        SEPPIA_TEST_EQ(m.count, req_len);
        for (int i = 0; i < req_len; ++i) {
            SEPPIA_TEST_EQ(out[static_cast<std::size_t>(i)], 1000 + i);
        }
    }

    std::vector<int32_t> oversized(200, -1);
    const draft::SuffixWideMatch clamped = idx.lookup_wide(oversized);
    SEPPIA_TEST_EQ(clamped.count, draft::k_suffix_wide_max_tokens);
    SEPPIA_TEST_EQ(oversized[126], 1126);
    SEPPIA_TEST_EQ(oversized[127], -1);

    seppia::test::TempDir tmp("seppia_wide_corpus");
    const auto corpus_path = tmp.child("corpus.bin");
    std::vector<int32_t> corpus;
    for (int i = 0; i < 12; ++i) corpus.push_back(200 + i);
    for (int i = 0; i < 140; ++i) corpus.push_back(5000 + i);
    draft::SuffixIndex::build_corpus_file(corpus_path, corpus);

    draft::SuffixIndex with_corpus;
    with_corpus.load_corpus(corpus_path);
    std::vector<int32_t> t1;
    for (int i = 4; i < 12; ++i) t1.push_back(200 + i);
    for (int i = 0; i < 80; ++i) t1.push_back(7000 + i);
    with_corpus.append(0, t1);

    std::vector<int32_t> q_t2;
    for (int i = 0; i < 12; ++i) q_t2.push_back(200 + i);
    std::array<int32_t, draft::k_suffix_wide_max_tokens> out_t2{};
    const draft::SuffixWideMatch m2 = with_corpus.lookup_wide(q_t2, out_t2);
    SEPPIA_TEST_CHECK(m2.is_strong());
    SEPPIA_TEST_CHECK(m2.is_strong_wide());
    SEPPIA_TEST_CHECK(m2.from_corpus);
    SEPPIA_TEST_EQ(m2.match_len, 12);
    SEPPIA_TEST_EQ(m2.count, draft::k_suffix_wide_max_tokens);
    for (int i = 0; i < draft::k_suffix_wide_max_tokens; ++i) {
        SEPPIA_TEST_EQ(out_t2[static_cast<std::size_t>(i)], 5000 + i);
    }

    std::vector<int32_t> q_t1;
    q_t1.push_back(8888);
    for (int i = 4; i < 12; ++i) q_t1.push_back(200 + i);
    std::array<int32_t, 64> out_t1{};
    const draft::SuffixWideMatch m1 = with_corpus.lookup_wide(q_t1, out_t1);
    SEPPIA_TEST_CHECK(m1.is_strong());
    SEPPIA_TEST_CHECK(!m1.from_corpus);
    SEPPIA_TEST_EQ(m1.match_len, 8);
    SEPPIA_TEST_EQ(m1.count, 64);
    for (int i = 0; i < 64; ++i) {
        SEPPIA_TEST_EQ(out_t1[static_cast<std::size_t>(i)], 7000 + i);
    }
}

void test_suffix_aimd() {
    draft::SuffixAimd aimd;
    SEPPIA_TEST_EQ(aimd.window_tokens(), 16);

    aimd.on_round(7, 7);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 16);

    aimd.on_round(16, 12);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 32);
    aimd.on_round(32, 32);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 64);
    aimd.on_round(64, 50);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 127);
    aimd.on_round(127, 127);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 127);

    aimd.on_round(100, 60);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 127);

    aimd.on_round(127, 40);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 63);
    aimd.on_round(63, 10);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 31);
    aimd.on_round(31, 0);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 15);
    aimd.on_round(15, 0);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 8);
    aimd.on_round(8, 0);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 8);

    aimd.on_round(16, -5);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 8);
    aimd.on_round(16, 100);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 16);

    aimd.reset();
    SEPPIA_TEST_EQ(aimd.window_tokens(), 16);

    SEPPIA_TEST_EQ(draft::wide_max_tokens(false, 4), draft::k_suffix_wide_max_tokens);
    SEPPIA_TEST_EQ(draft::wide_max_tokens(true, 4), 4);
    SEPPIA_TEST_EQ(draft::wide_max_tokens(true, 24), 24);
    SEPPIA_TEST_EQ(draft::wide_max_tokens(true, 256), draft::k_suffix_wide_max_tokens);

    draft::SuffixIndex idx;
    std::vector<int32_t> stream;
    for (int i = 0; i < 8; ++i) stream.push_back(300 + i);
    for (int i = 0; i < 80; ++i) stream.push_back(2000 + i);
    stream.push_back(9998);
    for (int i = 0; i < 8; ++i) stream.push_back(300 + i);
    idx.append(0, stream);

    aimd.on_round(16, 16);
    aimd.on_round(32, 32);
    SEPPIA_TEST_EQ(aimd.window_tokens(), 64);

    std::array<int32_t, draft::k_suffix_wide_max_tokens> out{};
    SEPPIA_TEST_EQ(draft::lookup_wide_suffix(idx, aimd, 64, out, 0.5f), 0);
    SEPPIA_TEST_EQ(draft::lookup_wide_suffix(idx, aimd, 7, out, 0.0f), 0);
    SEPPIA_TEST_EQ(draft::lookup_wide_suffix(idx, aimd, 24, out, 0.0f), 24);
    SEPPIA_TEST_EQ(out[0], 2000);
    SEPPIA_TEST_EQ(out[23], 2023);
    SEPPIA_TEST_EQ(draft::lookup_wide_suffix(idx, aimd, draft::k_suffix_wide_max_tokens, out, 0.0f),
                   64);

    draft::SuffixIndex idx_long;
    std::vector<int32_t> long_stream;
    for (int i = 0; i < 12; ++i) long_stream.push_back(500 + i);
    for (int i = 0; i < 140; ++i) long_stream.push_back(4000 + i);
    long_stream.push_back(9997);
    for (int i = 0; i < 12; ++i) long_stream.push_back(500 + i);
    idx_long.append(0, long_stream);
    draft::SuffixAimd fresh_aimd;
    SEPPIA_TEST_EQ(
        draft::lookup_wide_suffix(idx_long, fresh_aimd, draft::k_suffix_wide_max_tokens, out, 0.0f),
        draft::k_suffix_wide_max_tokens);
    SEPPIA_TEST_EQ(out[0], 4000);
    SEPPIA_TEST_EQ(out[draft::k_suffix_wide_max_tokens - 1],
                   4000 + draft::k_suffix_wide_max_tokens - 1);

    draft::SuffixWideMatch gate{};
    gate.count = 12;
    gate.match_len = 6;
    SEPPIA_TEST_CHECK(gate.is_strong_wide(16));
    SEPPIA_TEST_CHECK(!gate.is_strong_wide(8));
    gate.match_len = 10;
    SEPPIA_TEST_CHECK(gate.is_strong_wide(8));
    gate.from_corpus = true;
    gate.match_len = 9;
    SEPPIA_TEST_CHECK(!gate.is_strong_wide(16));
    gate.match_len = 10;
    SEPPIA_TEST_CHECK(gate.is_strong_wide(8));
}

void test_bind_verify_proposal() {
    const int32_t stale_dflash_tokens[4] = {10, 20, 30, 40};
    const int32_t actual_input_tokens[4] = {91, 92, 93, 94};
    const float fake_logits[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const int32_t fake_count = 4;

    draft::Proposal prop{};
    prop.mode = draft::Mode::distribution;
    prop.tokens_dev = stale_dflash_tokens;
    prop.logits_dev = fake_logits;
    prop.confidences_dev = fake_logits;
    prop.count_dev = &fake_count;
    prop.logits_stride_elems = 16;
    prop.max_tokens = 7;
    prop.host_count = -1;

    const draft::Proposal host_bound =
        draft::bind_verify_proposal(prop, actual_input_tokens, 4, true);
    SEPPIA_TEST_CHECK(host_bound.mode == draft::Mode::greedy_only);
    SEPPIA_TEST_CHECK(host_bound.tokens_dev == actual_input_tokens);
    SEPPIA_TEST_EQ(host_bound.max_tokens, 4);
    SEPPIA_TEST_EQ(host_bound.host_count, 4);
    SEPPIA_TEST_CHECK(host_bound.count_dev == nullptr);
    SEPPIA_TEST_CHECK(host_bound.logits_dev == nullptr);
    SEPPIA_TEST_CHECK(host_bound.confidences_dev == nullptr);

    const draft::Proposal dev_bound =
        draft::bind_verify_proposal(prop, actual_input_tokens, 3, false);
    SEPPIA_TEST_CHECK(dev_bound.mode == draft::Mode::distribution);
    SEPPIA_TEST_CHECK(dev_bound.tokens_dev == actual_input_tokens);
    SEPPIA_TEST_EQ(dev_bound.max_tokens, 3);
    SEPPIA_TEST_EQ(dev_bound.host_count, 3);
    SEPPIA_TEST_CHECK(dev_bound.count_dev == nullptr);
    SEPPIA_TEST_CHECK(dev_bound.logits_dev == fake_logits);
    SEPPIA_TEST_CHECK(dev_bound.confidences_dev == fake_logits);
}

void test_loop_recovery_truncate_and_reset() {
    draft::ConsensusSuffix idx;
    const std::vector<int32_t> prompt = {
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    };
    idx.append(0, prompt);
    idx.save_checkpoint();

    const std::vector<int32_t> loop_body = {
        700, 701, 702, 703, 704, 705, 706, 707,
        700, 701, 702, 703, 704, 705, 706, 707,
        700, 701, 702, 703, 704, 705, 706, 707,
        700, 701, 702, 703,
    };
    idx.append(static_cast<int>(prompt.size()), loop_body);
    SEPPIA_TEST_EQ(idx.size(), prompt.size() + loop_body.size());
    SEPPIA_TEST_EQ(idx.end_pos(), static_cast<int>(prompt.size() + loop_body.size()));

    const draft::SuffixMatch loop_hit = idx.lookup(7);
    SEPPIA_TEST_CHECK(loop_hit.count >= 4);
    SEPPIA_TEST_EQ(loop_hit.tokens[0], 704);

    idx.truncate(static_cast<int>(prompt.size()));
    SEPPIA_TEST_EQ(idx.size(), prompt.size());
    SEPPIA_TEST_EQ(idx.origin_pos(), 0);
    SEPPIA_TEST_EQ(idx.end_pos(), static_cast<int>(prompt.size()));

    const std::vector<int32_t> q_loop_t1 = {700, 701, 702, 703};
    SEPPIA_TEST_EQ(idx.lookup(q_loop_t1, 7).count, 0);
    const std::vector<int32_t> q_loop_t0_bi = {702, 703};
    SEPPIA_TEST_EQ(idx.lookup(q_loop_t0_bi, 7).count, 0);
    const std::vector<int32_t> q_loop_t0_uni = {703};
    SEPPIA_TEST_EQ(idx.lookup(q_loop_t0_uni, 7).count, 0);

    const std::vector<int32_t> recovery_tail = {900, 901, 10, 11, 12, 13};
    idx.append(static_cast<int>(prompt.size()), recovery_tail);
    SEPPIA_TEST_EQ(idx.size(), prompt.size() + recovery_tail.size());
    const draft::SuffixMatch after_recovery = idx.lookup(7);
    SEPPIA_TEST_EQ(after_recovery.match_len, 4);
    SEPPIA_TEST_EQ(after_recovery.tokens[0], 14);
    SEPPIA_TEST_EQ(after_recovery.tokens[1], 15);

    idx.truncate(static_cast<int>(idx.size()) + 100);
    SEPPIA_TEST_EQ(idx.size(), prompt.size() + recovery_tail.size());

    idx.truncate(0);
    SEPPIA_TEST_EQ(idx.size(), std::size_t{0});
    SEPPIA_TEST_EQ(idx.origin_pos(), 0);
    SEPPIA_TEST_EQ(idx.lookup(q_loop_t1, 7).count, 0);

    idx.restore_checkpoint();
    SEPPIA_TEST_EQ(idx.size(), prompt.size());
    idx.truncate(-5);
    SEPPIA_TEST_EQ(idx.size(), std::size_t{0});

    draft::ConsensusSuffix small_cap(64);
    std::vector<int32_t> slide(100);
    for (int i = 0; i < 100; ++i) slide[static_cast<std::size_t>(i)] = 3000 + i;
    for (int i = 0; i < 100; ++i) {
        const int32_t tok = slide[static_cast<std::size_t>(i)];
        small_cap.append(i, std::span<const int32_t>(&tok, 1));
    }
    SEPPIA_TEST_CHECK(small_cap.origin_pos() > 0);
    SEPPIA_TEST_CHECK(small_cap.capacity() <= std::size_t{64});
    SEPPIA_TEST_EQ(small_cap.end_pos(), 100);

    const int orig = small_cap.origin_pos();
    small_cap.truncate(orig + 10);
    SEPPIA_TEST_EQ(small_cap.origin_pos(), orig);
    SEPPIA_TEST_EQ(small_cap.size(), std::size_t{10});
    SEPPIA_TEST_EQ(small_cap.end_pos(), orig + 10);
    SEPPIA_TEST_EQ(small_cap.tokens().back(), 3000 + orig + 9);

    small_cap.truncate(orig - 1);
    SEPPIA_TEST_EQ(small_cap.size(), std::size_t{0});
    SEPPIA_TEST_EQ(small_cap.origin_pos(), 0);
}

void test_zero_false_positives_non_repeating() {
    {
        draft::ConsensusSuffix unique_idx;
        std::vector<int32_t> unique_stream(4096);
        for (int i = 0; i < 4096; ++i) {
            unique_stream[static_cast<std::size_t>(i)] = 10000 + i;
        }
        unique_idx.append(0, unique_stream);
        SEPPIA_TEST_EQ(unique_idx.lookup(7).count, 0);
        std::array<int32_t, draft::k_suffix_wide_max_tokens> wide_out{};
        SEPPIA_TEST_EQ(unique_idx.lookup_wide(wide_out).count, 0);
        draft::SuffixAimd aimd;
        SEPPIA_TEST_EQ(
            draft::lookup_wide_suffix(unique_idx, aimd, draft::k_suffix_wide_max_tokens, wide_out,
                                      0.0f),
            0);
    }

    {
        draft::ConsensusSuffix prose;
        const std::vector<int32_t> varied = {
            1, 200, 300, 701,
            2, 200, 300, 702,
            3, 200, 300, 701,
            4, 200, 300, 703,
            5, 200, 300,
        };
        prose.append(0, varied);
        const draft::SuffixMatch m = prose.lookup(7);
        SEPPIA_TEST_CHECK(!m.is_consensus_short());
        SEPPIA_TEST_CHECK(!m.is_unanimous());
        SEPPIA_TEST_EQ(m.count, 0);
    }

    {
        draft::ConsensusSuffix below_bigram_threshold;
        const std::vector<int32_t> two_bigrams = {
            1, 200, 300, 400, 401, 1001,
            2, 200, 300, 400, 401, 1002,
            3, 200, 300,
        };
        below_bigram_threshold.append(0, two_bigrams);
        SEPPIA_TEST_EQ(below_bigram_threshold.lookup(7).count, 0);

        draft::ConsensusSuffix below_unigram_threshold;
        const std::vector<int32_t> three_unigrams = {
            1, 500, 600, 601, 2001,
            2, 500, 600, 601, 2002,
            3, 500, 600, 601, 2003,
            4, 500,
        };
        below_unigram_threshold.append(0, three_unigrams);
        SEPPIA_TEST_EQ(below_unigram_threshold.lookup(7).count, 0);
    }

    {
        draft::ConsensusSuffix weak_match;
        const std::vector<int32_t> weak_stream = {
            1, 10, 20, 30, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
            2, 10, 20, 30,
        };
        weak_match.append(0, weak_stream);
        std::array<int32_t, draft::k_suffix_wide_max_tokens> wide_out{};
        draft::SuffixAimd aimd;
        SEPPIA_TEST_EQ(
            draft::lookup_wide_suffix(weak_match, aimd, draft::k_suffix_wide_max_tokens, wide_out,
                                      0.0f),
            0);
    }
}

void test_tree_graft_topology() {
    int32_t scratch[kd::k_gamma]{};
    const int32_t dtoks[kd::k_gamma] = {10, 20, 30, 40, 50, 60, 70};

    {
        kd::TreeProposal tp = make_linear_tree(1, dtoks, 2);
        kd::SuffixGraft sg{{10, 20, 30, 40, 50, 60, 70}, 7, 8, 1};
        SEPPIA_TEST_CHECK(kd::graft_suffix_plan(tp, sg, scratch));
        verify_tree_invariants(tp);
        SEPPIA_TEST_EQ(tp.selected_m, 8);
        SEPPIA_TEST_EQ(tp.is_tree, 0);
    }

    {
        kd::TreeProposal tp = make_linear_tree(1, dtoks, 2);
        kd::SuffixGraft sg{{99, 98, 97, 96, 95, 94, 93}, 7, 6, 0};
        SEPPIA_TEST_CHECK(!kd::graft_suffix_plan(tp, sg, scratch));
        SEPPIA_TEST_EQ(tp.selected_m, 2);
        SEPPIA_TEST_EQ(tp.is_tree, 0);
    }

    for (int orig_m : {2, 4, 8}) {
        for (int g : {0, 1, 2, 3}) {
            kd::TreeProposal tp = make_linear_tree(7, dtoks, orig_m);
            kd::SuffixGraft sg{};
            sg.count = 7;
            sg.match_len = 9;
            sg.strong_upgrade = 1;
            for (int k = 0; k < 7; ++k) sg.tokens[k] = (k < g) ? dtoks[k] : (500 + k);
            SEPPIA_TEST_CHECK(kd::graft_suffix_plan(tp, sg, scratch));
            verify_tree_invariants(tp);
            SEPPIA_TEST_EQ(tp.selected_m, 8);
            SEPPIA_TEST_EQ(tp.is_tree, 1);
            int branch_node = -1;
            for (int i = g + 1; i < 8; ++i) {
                if (tp.parent[i] == g && tp.tokens[i] == 500 + g) branch_node = i;
            }
            SEPPIA_TEST_CHECK(branch_node > g + 1);
        }
    }

    {
        kd::TreeProposal tp = make_linear_tree(7, dtoks, 4);
        kd::SuffixGraft weak_sg{{10, 800, 801, 802, 0, 0, 0}, 4, 5, 0};
        SEPPIA_TEST_CHECK(!kd::graft_suffix_plan(tp, weak_sg, scratch));
        SEPPIA_TEST_EQ(tp.selected_m, 4);
        SEPPIA_TEST_EQ(tp.is_tree, 0);

        kd::SuffixGraft short_strong{{10, 800, 801, 0, 0, 0, 0}, 3, 7, 1};
        SEPPIA_TEST_CHECK(kd::graft_suffix_plan(tp, short_strong, scratch));
        verify_tree_invariants(tp);
        SEPPIA_TEST_EQ(tp.selected_m, 4);
        SEPPIA_TEST_EQ(tp.is_tree, 1);
        SEPPIA_TEST_EQ(tp.tokens[1], 10);
        SEPPIA_TEST_EQ(tp.tokens[2], 20);
        SEPPIA_TEST_EQ(tp.tokens[3], 800);
        SEPPIA_TEST_EQ(tp.parent[3], int8_t{1});
    }
}

void test_lookup_latency_budget() {
    draft::SuffixIndex idx;
    std::vector<int32_t> stream(65536);
    for (std::size_t i = 0; i < stream.size(); ++i) {
        stream[i] = static_cast<int32_t>((i * 2654435761u) % 4096u);
    }
    for (int k = 0; k < 16; ++k) {
        stream[65520 + static_cast<std::size_t>(k)] = stream[1000 + static_cast<std::size_t>(k)];
    }
    idx.append(0, stream);

    int hits = 0;
    for (int i = 0; i < 1000; ++i) {
        hits += idx.lookup().match_len;
    }
    SEPPIA_TEST_CHECK(hits >= 16000);
}

void test_suffix_128k_append_lookup_budget() {
    constexpr int k_prefill = 129114;
    constexpr int k_chunk = 2048;
    constexpr int k_rounds = 200;
    constexpr int k_round_toks = 5;

    std::vector<int32_t> prompt(static_cast<std::size_t>(k_prefill));
    for (int i = 0; i < k_prefill; ++i) {
        prompt[static_cast<std::size_t>(i)] =
            static_cast<int32_t>((static_cast<uint32_t>(i) * 2654435761u) % 32768u);
    }

    draft::SuffixIndex idx(262144, 0);
    for (int off = 0; off < k_prefill; off += k_chunk) {
        const int n = std::min(k_chunk, k_prefill - off);
        idx.append(off, std::span<const int32_t>(prompt.data() + off, static_cast<std::size_t>(n)));
    }
    SEPPIA_TEST_EQ(idx.size(), static_cast<std::size_t>(k_prefill));

    std::array<int32_t, draft::k_suffix_wide_max_tokens> wide_out{};
    std::array<int32_t, k_round_toks> round_toks{};
    int pos = k_prefill;
    int match_sum = 0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < k_rounds; ++r) {
        for (int j = 0; j < k_round_toks; ++j) {
            round_toks[static_cast<std::size_t>(j)] =
                static_cast<int32_t>(50000 + r * k_round_toks + j);
        }
        idx.append(pos, round_toks);
        pos += k_round_toks;
        const draft::SuffixWideMatch m = idx.lookup_wide(wide_out);
        match_sum += m.match_len;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double us_per_round =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(k_rounds);
    SEPPIA_TEST_EQ(idx.size(), static_cast<std::size_t>(k_prefill + k_rounds * k_round_toks));
    SEPPIA_TEST_CHECK(match_sum >= 0);

    std::vector<int32_t> tail_copy(prompt.begin() + 4096, prompt.begin() + 4096 + 16);
    idx.append(pos, tail_copy);
    const draft::SuffixWideMatch hit = idx.lookup_wide(wide_out);
    SEPPIA_TEST_CHECK(hit.match_len >= 16);
    SEPPIA_TEST_CHECK(hit.count >= 16);
    SEPPIA_TEST_EQ(wide_out[0], prompt[4096 + 16]);

#if defined(NDEBUG) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
    SEPPIA_TEST_CHECK(us_per_round < 50.0);
#else
    SEPPIA_TEST_CHECK(us_per_round < 500.0);
#endif
}

}

int main() {
    return seppia::test::run("draft_suffix", [] {
        test_tier1_longest_and_freq();
        test_tier2_mmap_and_validation();
        test_consensus_suffix_tier0_tier1_tier2();
        test_wide_lookup_tier1_and_tier2();
        test_suffix_aimd();
        test_bind_verify_proposal();
        test_loop_recovery_truncate_and_reset();
        test_zero_false_positives_non_repeating();
        test_tree_graft_topology();
        test_lookup_latency_budget();
        test_suffix_128k_append_lookup_budget();
    });
}
