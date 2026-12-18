#include "prompt_tail.h"
#include <cstdio>

struct Chunk {
    std::vector<int> tokens;
    bool is_image = false;
};

int main() {
    using rwkvmobile::gguf_fast_prefill;
    if (gguf_fast_prefill(nullptr) || gguf_fast_prefill("") || gguf_fast_prefill("0") ||
        gguf_fast_prefill("10") || !gguf_fast_prefill("1")) return 10;
    using rwkvmobile::merge_prompt_tail;
    for (size_t width : {0, 1, 8, 16, 32}) {
        for (size_t left = 0; left <= 513; ++left) {
            for (size_t right : {0, 1, 2, 7, 16, 32}) {
                std::vector<int> first(left, 1), last(right, 2), pending{3, 4};
                pending.insert(pending.end(), first.begin(), first.end());
                pending.insert(pending.end(), last.begin(), last.end());
                std::vector<Chunk> chunks{{{3, 4}}, {first}, {last}};
                const bool want = left && right && left + right <= 512 && width &&
                    (width == 1 || (left + right) / width > left / width + right / width);
                if (merge_prompt_tail(chunks, pending, last, width, 512) != want) return 1;
                if (chunks.size() != (want ? 2 : 3) || chunks[0].tokens.size() != 2) return 2;
                std::vector<int> actual;
                for (const auto& chunk : chunks)
                    actual.insert(actual.end(), chunk.tokens.begin(), chunk.tokens.end());
                if (actual != pending) return 3;
                if (!want && (chunks[1].tokens != first || chunks.back().tokens != last)) return 4;
            }
        }
    }
    for (auto chunks : std::vector<std::vector<Chunk>>{
            {}, {{{1,2,3,4}}}, {{{1}}, {{2,3},true}, {{4}}}, {{{1,2,3}}, {{4},true}},
            {{{1,2,0}}, {{4}}}, {{{1,2,3}}, {{5}}}, {{{1,2,3,4,5,6,7}}, {{4}}}}) {
        if (merge_prompt_tail(chunks, {1,2,3,4}, {4}, 4, 512)) return 5;
    }
    std::puts("PASS prompt packing: token identity, block boundaries, images, fallback");
}
