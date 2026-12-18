#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace rwkvmobile {

// Keep aligned history checkpoints. Pack the remaining text only when it
// replaces serial calls with a full QNN block. Never pad or retokenize.
template<class Chunk>
bool merge_qnn_prompt_tail(std::vector<Chunk>& chunks, const std::vector<int>& pending,
                           const std::vector<int>& marker, size_t width, size_t limit) {
    if (width < 2 || limit < width || chunks.size() < 2 || marker.empty() ||
        marker.size() >= width || chunks.back().tokens != marker ||
        pending.size() < width) return false;

    size_t offset = 0, blocks = 0, prefix = 0;
    for (const auto& chunk : chunks) {
        const auto& ids = chunk.tokens;
        if (chunk.is_image || ids.empty() || ids.size() > limit ||
            ids.size() > pending.size() - offset ||
            !std::equal(ids.begin(), ids.end(), pending.begin() + offset)) return false;
        offset += ids.size();
        blocks += ids.size() / width;
        if (blocks * width == offset) ++prefix;
    }
    if (offset != pending.size() || blocks >= offset / width) return false;

    size_t start = 0;
    for (size_t i = 0; i < prefix; ++i) start += chunks[i].tokens.size();
    // Keep the original cache size bound even if a marker straddles it.
    if (offset - start > limit && limit % width != 0) return false;
    size_t out = prefix;
    while (start < offset) {
        const size_t count = std::min(offset - start, limit);
        chunks[out++].tokens.assign(pending.begin() + start, pending.begin() + start + count);
        start += count;
    }
    chunks.erase(chunks.begin() + out, chunks.end());
    return true;
}

} // namespace rwkvmobile
