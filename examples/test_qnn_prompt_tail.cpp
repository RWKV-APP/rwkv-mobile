#include "backends/qnn/prompt_tail.h"
#include <iostream>

struct Chunk {
    std::vector<int> tokens;
    bool is_image = false;
};

int main() {
    using rwkvmobile::merge_qnn_prompt_tail;
    for (size_t width : {0, 1, 8, 16, 32}) {
        for (size_t left = 0; left <= 512; ++left) {
            for (size_t right : {0, 1, 2, 7, 16, 32}) {
                std::vector<int> first(left, 1), last(right, 2), all(first);
                all.insert(all.end(), last.begin(), last.end());
                std::vector<Chunk> chunks{{first}, {last}};
                bool want = width > 1 && right < width &&
                            all.size() / width > left / width;
                if (merge_qnn_prompt_tail(chunks, all, last, width, 512) != want) return 1;
                if (want) {
                    std::vector<int> packed;
                    for (const auto& chunk : chunks) {
                        if (chunk.tokens.empty() || chunk.tokens.size() > 512) return 2;
                        packed.insert(packed.end(), chunk.tokens.begin(), chunk.tokens.end());
                    }
                    if (packed != all || chunks.size() != (all.size() + 511) / 512) return 2;
                }
                if (!want && (chunks.size() != 2 || chunks[0].tokens != first ||
                              chunks[1].tokens != last)) return 3;
            }
        }
    }
    const std::vector<int> pending{1,2,3,4}, marker{4};
    for (auto chunks : std::vector<std::vector<Chunk>>{
             {}, {{{1,2,3,4}}}, {{{1}}, {{2,3},true}, {{4}}},
             {{{1,2,3},true}, {{4}}}, {{{1,2,3}}, {{4},true}},
             {{{1,2,0}}, {{4}}}, {{{1,2,3}}, {{0}}}}) {
        if (merge_qnn_prompt_tail(chunks, pending, marker, 4, 4)) return 4;
    }
    for (size_t prefix : {0, 16, 512}) {
        for (size_t step : {1, 3, 7, 13, 16, 17, 255, 511, 512}) {
            std::vector<int> ids;
            std::vector<Chunk> chunks;
            size_t blocks = 0;
            auto add = [&](size_t size) {
                auto first = ids.size();
                for (size_t j = 0; j < size; ++j) ids.push_back((int)ids.size());
                chunks.push_back({{ids.begin() + first, ids.end()}});
                blocks += size / 16;
            };
            if (prefix) add(prefix);
            for (int i = 0; i < 8; ++i) add(step);
            add(7);
            const auto last = chunks.back().tokens;
            bool changed = merge_qnn_prompt_tail(chunks, ids, last, 16, 512);
            if (changed != (blocks < ids.size() / 16)) return 5;
            if (prefix && chunks.front().tokens.size() != prefix) return 6;
            size_t offset = 0, actual = 0;
            for (const auto& chunk : chunks) {
                if (chunk.tokens.empty() || chunk.tokens.size() > 512 ||
                    !std::equal(chunk.tokens.begin(), chunk.tokens.end(), ids.begin() + offset)) return 7;
                offset += chunk.tokens.size();
                actual += chunk.tokens.size() / 16;
            }
            if (offset != ids.size() || actual != ids.size() / 16) return 8;
        }
    }
    std::cout << "PASS: QNN prompt block boundaries, images and token identity\n";
}
