#include "../src/backends/llama_cpp/cpu_thread_policy.h"
#include "../src/backends/desktop_cpu_budget.h"
#include <cstdio>

using rwkvmobile::desktop_llama_cpu_threads;
using rwkvmobile::macos_llama_cpu_threads;
using rwkvmobile::desktop_workers;
using rwkvmobile::cap_cpu_quota;

static_assert(cap_cpu_quota(24, -1, 100000) == 24);
static_assert(cap_cpu_quota(24, 50000, 100000) == 1);
static_assert(cap_cpu_quota(24, 400000, 100000) == 4);
static_assert(cap_cpu_quota(2, 400000, 100000) == 2);
static_assert(desktop_workers({24, true}, 12, false) == 19);
static_assert(desktop_workers({24, true}, 12, true) == 22);
static_assert(desktop_workers({24, false}, 12, true) == 12);
static_assert(desktop_workers({8, true}, 4, false) == 4);
static_assert(desktop_workers({2, false}, 4, true) == 2);
static_assert(desktop_workers({24, true, true}, 12, true) == 4);
static_assert(desktop_workers({24, true, true}, 12, false) == 12);
static_assert(desktop_workers({64, true, true}, 32, false) == 12);
static_assert(desktop_workers({2, false, true}, 4, false) == 2);
static_assert(rwkvmobile::conservative_decode_workers({24, true, true}, 12) == 4);
static_assert(rwkvmobile::conservative_decode_workers({24, true, false}, 12) == 12);

static_assert(rwkvmobile::desktop_llama_cpu_only(0, false));
static_assert(rwkvmobile::desktop_llama_cpu_only(0, true));
static_assert(rwkvmobile::desktop_llama_cpu_only(99, false));
static_assert(!rwkvmobile::desktop_llama_cpu_only(99, true));

static_assert(desktop_llama_cpu_threads(0) == 4);
static_assert(desktop_llama_cpu_threads(1) == 4);
static_assert(desktop_llama_cpu_threads(4) == 4);
static_assert(desktop_llama_cpu_threads(7) == 4);
static_assert(desktop_llama_cpu_threads(8) == 4);
static_assert(desktop_llama_cpu_threads(9) == 4);
static_assert(desktop_llama_cpu_threads(12) == 6);
static_assert(desktop_llama_cpu_threads(24) == 12);
static_assert(desktop_llama_cpu_threads(64) == 32);
static_assert(macos_llama_cpu_threads(0) == 8);
static_assert(macos_llama_cpu_threads(4) == 4);
static_assert(macos_llama_cpu_threads(8) == 8);
static_assert(macos_llama_cpu_threads(14) == 8);
static_assert(rwkvmobile::android_llama_cpu_threads(0, 10862) == 0);
static_assert(rwkvmobile::android_llama_cpu_threads(1, 10862) == 1);
static_assert(rwkvmobile::android_llama_cpu_threads(2, 10862) == 2);
static_assert(rwkvmobile::android_llama_cpu_threads(4, 10862) == 4);
static_assert(rwkvmobile::android_llama_cpu_threads(6, 10862) == 4);
static_assert(rwkvmobile::android_llama_cpu_threads(8, 10862) == 4);
static_assert(rwkvmobile::android_llama_cpu_threads(6, 110862) == 4);
static_assert(rwkvmobile::android_llama_cpu_threads(6, 99000) == 4);
static_assert(rwkvmobile::android_llama_cpu_threads(6, 2000) == 6);
static_assert(rwkvmobile::android_llama_cpu_threads(6, 102000) == 6);
static_assert(rwkvmobile::android_llama_cpu_threads(8, 0) == 8);
static_assert(rwkvmobile::android_llama_cpu_threads(8, 1000) == 8);

int main() {
    for (unsigned n = 1; n <= 128; ++n) {
        for (const bool physical : {true, false}) {
            for (const bool wsl2 : {false, true}) {
                const rwkvmobile::DesktopCpuBudget cpu{n, physical, wsl2};
                const int fallback = desktop_llama_cpu_threads(n);
                const int upper = desktop_workers(cpu, fallback, false);
                const int batch = desktop_workers(cpu, fallback, true);
                if (upper < 1 || upper > (int)n || batch < 1 || batch > (int)n) return 2;
                rwkvmobile::DecodeThreadChoice policy;
                policy.start(upper, rwkvmobile::conservative_decode_workers(cpu, fallback), batch);
                if (wsl2 && (batch > 4 || upper > 12 || policy.low() > 4)) return 11;
                if (policy.sampling() != (upper >= 4)) return 3;
                if (!policy.sampling()) continue;
                if (policy.low() < 1 || policy.low() >= upper || policy.batch() != batch) return 4;
                if (n == 4 && (upper != 4 || policy.low() != 3 || batch != 4)) return 5;
                for (int i = 0; i < 26; ++i) policy.record(100);
                if (policy.sampling() || policy.current() != policy.low()) return 6;
            }
        }
    }
    rwkvmobile::DecodeThreadChoice choice;
    for (int scenario = 0; scenario < 3; ++scenario) {
        choice.start(19, 12, 22);
        for (int i = 0; i < 26; ++i) {
            const bool high = i < 8 || i >= 20;
            if (choice.current() != (high ? 19 : 12)) return 7;
            const int low_time = scenario == 0 ? 105 : scenario == 1 ? 104 : i < 14 ? 150 : 95;
            choice.record(i % 6 == 4 ? 30000 : high ? 100 : low_time);
        }
        if (choice.sampling() || choice.current() != (scenario == 0 ? 19 : 12)) return 8;
        if (choice.record(100)) return 9;
    }
    choice.start(2, 4, 2);
    if (choice.sampling() || choice.record(100)) return 10;
    using rwkvmobile::android_llama_performance_cpus;
    using CpuList = std::vector<int>;
    if (android_llama_performance_cpus({{0,379},{1,379},{2,923},{3,923},{4,923},{5,867},{6,867},{7,1024}}) != CpuList({2,3,4,5,6,7})) return 1;
    if (android_llama_performance_cpus({{0,640},{1,640},{2,640},{3,640},{4,1024},{5,1024},{6,1024},{7,1024}}) != CpuList({0,1,2,3,4,5,6,7})) return 1;
    if (android_llama_performance_cpus({{2,512},{5,512}}) != CpuList({2,5})) return 1;
    if (android_llama_performance_cpus({{0,379},{1,379}}) != CpuList({0,1})) return 1;
    if (!android_llama_performance_cpus({{0,0},{1,1024}}).empty()) return 1;
    if (!android_llama_performance_cpus({}).empty()) return 1;
    std::puts("CPU_THREAD_POLICY_TESTS_PASSED");
}
