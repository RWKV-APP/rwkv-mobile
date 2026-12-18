#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <vector>

namespace rwkvmobile {

// These two changes affect numerical grouping. Use the original grouping
// unless an operator explicitly opts into the throughput experiment.
inline bool gguf_fast_prefill(const char *value = std::getenv("RWKV_GGUF_FAST_PREFILL")) {
    return value && value[0] == '1' && value[1] == '\0';
}

// The splitter isolates the final generation marker to make it cacheable.
// Merge only the last two text spans, leaving all earlier checkpoints intact.
// A fixed-width graph is worthwhile only if it replaces serial decode calls.
// A width of one denotes a variable-length batch on desktop.
template<class Chunk>
bool merge_prompt_tail(std::vector<Chunk>& chunks, const std::vector<int>& pending,
                       const std::vector<int>& marker, size_t width, size_t limit) {
    if (!width || chunks.size() < 2 || marker.empty() || chunks.back().tokens != marker)
        return false;
    auto& left = chunks[chunks.size() - 2].tokens;
    if (marker.size() > limit || left.size() > limit - marker.size()) return false;
    if (width > 1 && left.size() % width + marker.size() % width < width) return false;

    // Tokenizing substrings can differ at boundaries. Never change the input
    // or attempt to merge across an image or a partially matched prefix.
    size_t offset = 0;
    for (const auto& chunk : chunks) {
        if (chunk.is_image || chunk.tokens.empty() || chunk.tokens.size() > pending.size() - offset ||
            !std::equal(chunk.tokens.begin(), chunk.tokens.end(), pending.begin() + offset))
            return false;
        offset += chunk.tokens.size();
    }
    if (offset != pending.size()) return false;
    left.insert(left.end(), marker.begin(), marker.end());
    chunks.pop_back();
    return true;
}

} // namespace rwkvmobile
