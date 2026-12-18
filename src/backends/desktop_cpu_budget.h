#pragma once

#include <algorithm>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <vector>
#elif defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__)
#include <fstream>
#include <sched.h>
#include <string>
#endif

namespace rwkvmobile {

struct DesktopCpuBudget {
    unsigned available;
    bool single_thread_per_core;
    bool wsl2 = false;
};

constexpr unsigned cap_cpu_quota(unsigned available, long long quota, long long period) {
    if (quota <= 0 || period <= 0) return available;
    const auto cores = (std::max)(1LL, quota / period);
    return cores < available ? static_cast<unsigned>(cores) : available;
}

inline DesktopCpuBudget desktop_cpu_budget() {
    unsigned count = (std::max)(1u, std::thread::hardware_concurrency());
    bool physical = false;
    bool wsl2 = false;
#if defined(_WIN32)
    DWORD_PTR allowed = 0, system = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system) && allowed) {
        unsigned n = 0;
        for (auto mask = allowed; mask; mask &= mask - 1) ++n;
        count = (std::min)(count, n);

        DWORD bytes = 0;
        GetLogicalProcessorInformation(nullptr, &bytes);
        if (bytes && GetActiveProcessorGroupCount() == 1) {
            std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(bytes / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
            if (GetLogicalProcessorInformation(info.data(), &bytes)) {
                unsigned cores = 0;
                for (const auto& entry : info)
                    if (entry.Relationship == RelationProcessorCore && (entry.ProcessorMask & allowed)) ++cores;
                physical = cores == n;
            }
        }
    }
#elif defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__)
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0 && CPU_COUNT(&mask) > 0)
        count = std::min(count, static_cast<unsigned>(CPU_COUNT(&mask)));
    int smt = -1;
    if (std::ifstream("/sys/devices/system/cpu/smt/active") >> smt) physical = smt == 0;

    // A child may have an unlimited quota under a restricted ancestor.
    std::ifstream groups("/proc/self/cgroup");
    std::string line;
    while (std::getline(groups, line)) {
        if (line.compare(0, 4, "0::/") != 0 || line.find("..") != std::string::npos) continue;
        std::string suffix = line.substr(3);
        for (;;) {
            long long quota, period;
            if (std::ifstream("/sys/fs/cgroup" + suffix + "/cpu.max") >> quota >> period)
                count = cap_cpu_quota(count, quota, period);
            if (suffix.empty()) break;
            suffix.resize(suffix.rfind('/'));
        }
    }
    long long quota, period;
    if ((std::ifstream("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") >> quota) &&
        (std::ifstream("/sys/fs/cgroup/cpu/cpu.cfs_period_us") >> period))
        count = cap_cpu_quota(count, quota, period);
    std::string release;
    std::getline(std::ifstream("/proc/sys/kernel/osrelease"), release);
    wsl2 = release.find("WSL2") != std::string::npos || release.find("wsl2") != std::string::npos;
#endif
    return {count, physical, wsl2};
}

// Only expand the worker pool on high-core-count, non-SMT desktops. Leave
// more headroom for memory-bound generation than for prompt matrix products.
constexpr int desktop_workers(DesktopCpuBudget cpu, int fallback, bool prefill) {
    const unsigned n = cpu.available;
    // On WSL2 the host may deschedule workers between graph barriers.
    // A wide pool can stall even a tiny prompt. Keep the four-worker
    // baseline as a candidate, and only probe wider graphs during decode.
    if (cpu.wsl2)
        return (std::min)(static_cast<int>(n), prefill ? 4 : (std::min)(12, fallback));
    if (!cpu.single_thread_per_core || n < 16 || n > 32)
        return (std::min)(static_cast<int>(n), fallback);
    return static_cast<int>(prefill ? n - 2 : n * 4 / 5);
}

constexpr int conservative_decode_workers(DesktopCpuBudget cpu, int fallback) {
    if (cpu.wsl2) return (std::min)(4, static_cast<int>(cpu.available));
    return fallback;
}

} // namespace rwkvmobile
