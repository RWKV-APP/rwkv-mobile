#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace rwkvmobile {

// Calibrate once per loaded CPU model, on real single-token evaluations only.
// Compare high / low / low / high so a steady change in clock rate does not
// always favor the second candidate. Discard the first call of each block.
class DecodeThreadChoice {
public:
    void start(int upper, int conservative, int batch) {
        *this = {};
        if (upper < 4 || batch < 1) return;
        high_ = upper;
        low_ = conservative > 0 && conservative < upper ? conservative : upper * 3 / 4;
        batch_ = batch;
        current_ = high_;
    }
    bool sampling() const { return current_ && block_ < 4; }
    int current() const { return current_; }
    int batch() const { return batch_; }
    int low() const { return low_; }
    int high() const { return high_; }

    // Return true only when the caller must update the llama context.
    bool record(int64_t micros) {
        if (!sampling() || micros <= 0) return false;
        if (warmup_ > 0) { --warmup_; return false; }
        if (used_++ == 0) return false;
        samples_[used_ - 2] = micros;
        if (used_ != 6) return false;
        std::sort(samples_.begin(), samples_.end());
        medians_[block_++] = samples_[2];
        used_ = 0;
        const int previous = current_;
        if (block_ == 4) {
            // Require at least 5% higher throughput in both comparisons.
            current_ = medians_[0] * 1.05 <= medians_[1] &&
                       medians_[3] * 1.05 <= medians_[2] ? high_ : low_;
        } else {
            current_ = block_ == 3 ? high_ : low_;
        }
        return previous != current_;
    }

private:
    int current_ = 0, high_ = 0, low_ = 0, batch_ = 0;
    int warmup_ = 2, block_ = 0, used_ = 0;
    std::array<int64_t, 5> samples_{};
    std::array<int64_t, 4> medians_{};
};

constexpr bool desktop_llama_cpu_only(int requested_gpu_layers, bool has_gpu_devices) {
    return requested_gpu_layers == 0 || !has_gpu_devices;
}

constexpr int desktop_llama_cpu_threads(unsigned int logical_cpus) {
    return static_cast<int>(std::max(4u, logical_cpus / 2));
}

constexpr int macos_llama_cpu_threads(unsigned int logical_cpus) {
    return static_cast<int>(logical_cpus == 0 ? 8u : std::min(8u, logical_cpus));
}

constexpr int android_llama_cpu_threads(unsigned int performance_cpus, unsigned int uid) {
    // Leave room for App UI work; shell and system diagnostics keep their full budget.
    const bool app_process = uid % 100000u >= 10000u;
    return static_cast<int>(app_process ? std::min(4u, performance_cpus) : performance_cpus);
}

inline std::vector<int> android_llama_performance_cpus(
    const std::vector<std::pair<int, unsigned int>> & capacities) {
    unsigned int maximum = 0;
    for (const auto & cpu : capacities) {
        if (cpu.first < 0 || cpu.second == 0) return {};
        maximum = std::max(maximum, cpu.second);
    }
    std::vector<int> selected;
    for (const auto & cpu : capacities) {
        if (cpu.second >= maximum / 2 + maximum % 2) selected.push_back(cpu.first);
    }
    return selected;
}

} // namespace rwkvmobile
