#include <fstream>
#include <filesystem>
#include <thread>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif
#if defined(__ANDROID__) || defined(__OHOS__)
#include <unistd.h>
#endif
#if defined(__ANDROID__)
#include <sched.h>
#endif
#if defined(__OHOS__)
#include <hilog/log.h>
#endif

#include "backend.h"
#include "llama_cpp_backend.h"
#include "prompt_tail.h"
#include "cpu_thread_policy.h"
#include "../desktop_cpu_budget.h"
#include "c_api.h"
#include "llama.h"
#include "llama-model.h"
#include "llama-memory-recurrent.h"
#include "commondef.h"
#include "logger.h"

namespace rwkvmobile {

static constexpr uint32_t kReplayableStateMagic = 0x5350524c; // "LRPS"
static constexpr uint32_t kReplayableStateVersion = 1;

#if defined(__ANDROID__)
static std::vector<int> android_performance_cpu_mask() {
    cpu_set_t allowed = {};
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return {};
    std::vector<std::pair<int, unsigned int>> capacities;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        if (cpu >= GGML_MAX_N_THREADS) return {};
        unsigned int capacity = 0;
        std::ifstream input("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpu_capacity");
        if (!(input >> capacity) || capacity == 0 || capacity > 1048576) return {};
        capacities.emplace_back(cpu, capacity);
    }
    return android_llama_performance_cpus(capacities);
}

class ScopedAndroidCpuAffinity {
    cpu_set_t original = {};
    bool changed = false;
public:
    explicit ScopedAndroidCpuAffinity(const std::vector<int> & cpus) {
        if (cpus.empty() || sched_getaffinity(0, sizeof(original), &original) != 0) return;
        cpu_set_t selected = {};
        bool any = false;
        for (int cpu : cpus) {
            if (CPU_ISSET(cpu, &original)) { CPU_SET(cpu, &selected); any = true; }
        }
        if (any && std::memcmp(&selected, &original, sizeof(selected)) != 0) {
            changed = sched_setaffinity(0, sizeof(selected), &selected) == 0;
        }
    }
    ~ScopedAndroidCpuAffinity() {
        if (changed && sched_setaffinity(0, sizeof(original), &original) != 0) {
            LOGW("Could not restore Android decode caller affinity: %s", std::strerror(errno));
        }
    }
};
#endif

#if defined(__ANDROID__) || defined(__OHOS__)
static bool configure_threadpool_cpuset(
    ggml_threadpool_params & params,
    int n_threads,
    const char * value
) {
    if (!value || !*value || n_threads <= 0) {
        return false;
    }

    bool parsed_mask[GGML_MAX_N_THREADS] = {};
    int parsed_count = 0;
    const char * cursor = value;
    while (*cursor) {
        errno = 0;
        char * end = nullptr;
        const long cpu = std::strtol(cursor, &end, 10);
        if (errno != 0 || end == cursor || cpu < 0 ||
            cpu >= GGML_MAX_N_THREADS || parsed_mask[cpu]) {
            return false;
        }
        parsed_mask[cpu] = true;
        ++parsed_count;

        if (*end == '\0') {
            cursor = end;
            break;
        }
        if (*end != ',' || end[1] == '\0') {
            return false;
        }
        cursor = end + 1;
    }

    if (parsed_count != n_threads) {
        return false;
    }
    std::memcpy(params.cpumask, parsed_mask, sizeof(parsed_mask));
    params.strict_cpu = true;
    return true;
}
#endif

static int make_logits_tensor_view(float * logits_out, size_t count, Tensor1D &logits) {
    if (!logits_out) {
        return RWKV_ERROR_EVAL;
    }
    logits = Tensor1D::make(logits_out, TensorDType::F32, count);
    return RWKV_SUCCESS;
}

int llama_cpp_backend::decode(llama_batch batch) {
#if defined(__ANDROID__)
    ScopedAndroidCpuAffinity restore_affinity(automatic_cpu_mask);
#endif
#ifdef RWKV_MOBILE_CPU_PAIR
    PrefixRows::Scope scope(cpu_capture ? &cache : nullptr);
#endif
    return llama_decode(ctx, batch);
}

void llama_cpp_backend::initialize_supported_batch_sizes() {
#if defined(__ANDROID__) || defined(__OHOS__)
    supported_batch_sizes = {1};
#else
    supported_batch_sizes.clear();
    supported_batch_sizes.reserve(kMaxBatchSlots);
    for (int i = 1; i <= kMaxBatchSlots; ++i) {
        supported_batch_sizes.push_back(i);
    }
#endif
}

int llama_cpp_backend::init(void * extra) {
    llama_log_set([](enum ggml_log_level level, const char * text, void * /* user_data */) {
        std::string log_msg = std::string(text);
        if (log_msg.empty()) {
            return;
        }
        while (log_msg.size() > 0 && log_msg[log_msg.size() - 1] == '\n') {
            log_msg = log_msg.substr(0, log_msg.size() - 1);
        }
#if defined(__OHOS__)
        // Harmony application stdout is not a reliable runtime evidence
        // surface. Mirror llama.cpp placement and offload messages into
        // HiLog so a device run can prove the selected backend.
        OH_LOG_Print(
            LOG_APP,
            LOG_INFO,
            0x0D11,
            "RwkvLlamaBackend",
            "%{public}s",
            log_msg.c_str()
        );
#endif
        switch (level) {
            case GGML_LOG_LEVEL_ERROR:
                LOGE("%s", log_msg.c_str());
                break;
            case GGML_LOG_LEVEL_WARN:
                LOGW("%s", log_msg.c_str());
                break;
            case GGML_LOG_LEVEL_INFO:
                LOGI("%s", log_msg.c_str());
                break;
            case GGML_LOG_LEVEL_DEBUG:
                LOGD("%s", log_msg.c_str());
                break;
            default:
                break;
        }
    }, nullptr);

    return RWKV_SUCCESS;
}

int llama_cpp_backend::load_model(std::string model_path, void * extra) {
    llama_model_params model_params = llama_model_default_params();

#if defined(__APPLE__) || defined(__MACH__) || defined(GGML_USE_VULKAN)
    model_params.n_gpu_layers = 99;
#else
    model_params.n_gpu_layers = 0;
#endif
    model_params.progress_callback = nullptr;

    llama_cpp_args *args = nullptr;
    if (extra) {
        args = reinterpret_cast<llama_cpp_args*>(extra);
    }
    if (args) {
        model_params.n_gpu_layers = args->n_gpu_layers;
    }

#ifdef RWKV_MOBILE_CPU_PAIR
    if (draft_only) model_params.n_gpu_layers = 0;
#endif
    LOGI("n_gpu_layers: %d", model_params.n_gpu_layers);
    model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model) {
        return RWKV_ERROR_MODEL | RWKV_ERROR_IO;
    }

    llama_context_params ctx_params = llama_context_default_params();
#if defined(__ANDROID__)
    automatic_cpu_mask.clear();
#ifdef RWKV_MOBILE_CPU_PAIR
    if (!draft_only && (model_params.n_gpu_layers == 0 || model->devices.empty()) && model->arch == LLM_ARCH_RWKV7 &&
#else
    if ((model_params.n_gpu_layers == 0 || model->devices.empty()) && model->arch == LLM_ARCH_RWKV7 &&
#endif
        !std::getenv("RWKV_LLAMACPP_THREADS") && !std::getenv("RWKV_LLAMACPP_CPUSET")) {
        automatic_cpu_mask = android_performance_cpu_mask();
        if (!automatic_cpu_mask.empty()) {
            ctx_params.n_threads = ctx_params.n_threads_batch = android_llama_cpu_threads(automatic_cpu_mask.size(), getuid());
        }
    }
    ScopedAndroidCpuAffinity restore_affinity(automatic_cpu_mask);
#endif
    const uint32_t n_ctx_train = std::max<uint32_t>(1u, (uint32_t) llama_model_n_ctx_train(model));
    // RWKV mobile models can advertise very large metadata contexts; keep the
    // per-sequence working window aligned with the common 8k runtime target.
    const uint32_t n_ctx_per_seq = std::min<uint32_t>(n_ctx_train, 8192u);
    ctx_params.n_ctx = n_ctx_per_seq * (uint32_t) kMaxBatchSlots;
    ctx_params.n_seq_max = kMaxBatchSlots;
    ctx_params.kv_unified = false;
#ifdef RWKV_MOBILE_CPU_PAIR
    if (draft_only) {
        // This context only runs a single stream and consumes at most 128
        // actual tokens at a time. Keep the target's batch settings intact.
        ctx_params.n_ctx = n_ctx_per_seq;
        ctx_params.n_seq_max = 1;
        ctx_params.n_batch = ctx_params.n_ubatch = 128;
    }
#endif
#if defined(__APPLE__) && TARGET_OS_OSX
    if (model_params.n_gpu_layers == 0) {
        ctx_params.n_threads = ctx_params.n_threads_batch =
            macos_llama_cpu_threads(std::thread::hardware_concurrency());
        LOGI("llama.cpp CPU threads: %d", ctx_params.n_threads);
    }
#endif
#if defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__))
#if defined(__x86_64__) || defined(_M_X64)
    DesktopCpuBudget cpu{};
#endif
    if (desktop_llama_cpu_only(model_params.n_gpu_layers, !model->devices.empty())) {
#if defined(__x86_64__) || defined(_M_X64)
        cpu = desktop_cpu_budget();
        const int fallback = desktop_llama_cpu_threads(cpu.available);
        ctx_params.n_threads = desktop_workers(cpu, fallback, false);
        ctx_params.n_threads_batch = desktop_workers(cpu, fallback, true);
#else
        const unsigned int available = std::max(1u, std::thread::hardware_concurrency());
        ctx_params.n_threads = ctx_params.n_threads_batch = static_cast<int>(std::min(12u, available));
#endif
    }
#endif
    bool explicit_decode = false;
    if (const char *value = std::getenv("RWKV_LLAMACPP_THREADS")) {
        errno = 0;
        char *end = nullptr;
        const long requested = std::strtol(value, &end, 10);
        if (errno == 0 && end != value && *end == '\0' && requested > 0 && requested <= GGML_MAX_N_THREADS) {
            ctx_params.n_threads = ctx_params.n_threads_batch = static_cast<int>(requested);
            explicit_decode = true;
        }
    }
#if defined(_WIN32) || defined(__ANDROID__) || defined(__OHOS__)
    if (const char * value = std::getenv("RWKV_LLAMACPP_UBATCH")) {
        errno = 0;
        char * end = nullptr;
        const long requested = std::strtol(value, &end, 10);
        if (errno == 0 && end != value && *end == '\0' &&
            requested > 0 && requested <= 2048) {
            ctx_params.n_ubatch = (uint32_t) requested;
        } else {
            LOGW("ignored invalid RWKV_LLAMACPP_UBATCH: %s", value);
        }
    }
#endif
#if defined(_WIN32) || (defined(__APPLE__) && TARGET_OS_OSX) || (defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__))
    // Explicit desktop CPU profiles must reach the actual context, not only the environment.
    auto requested_threads = [](const char *name, int fallback) {
        const char *value = std::getenv(name);
        if (!value || !*value) return fallback;
        errno = 0;
        char *end = nullptr;
        const long requested = std::strtol(value, &end, 10);
        if (errno == 0 && end != value && *end == '\0' &&
            requested > 0 && requested <= GGML_MAX_N_THREADS) return (int)requested;
        LOGW("ignored invalid %s: %s", name, value);
        return fallback;
    };
    ctx_params.n_threads = requested_threads("RWKV_LLAMACPP_THREADS", ctx_params.n_threads);
    ctx_params.n_threads_batch = requested_threads("RWKV_LLAMACPP_THREADS_BATCH", ctx_params.n_threads_batch);
#ifdef RWKV_MOBILE_CPU_PAIR
    if (draft_only) ctx_params.n_threads = ctx_params.n_threads_batch = std::min(std::getenv("RWKV_SPEC_SINGLE") ? 1 : 4,ctx_params.n_threads);
#endif
    LOGI("llama.cpp effective CPU threads: decode=%d batch=%d", ctx_params.n_threads, ctx_params.n_threads_batch);
#endif
    decode_choice = {};
#if (defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__))) && (defined(__x86_64__) || defined(_M_X64))
#ifdef RWKV_MOBILE_CPU_PAIR
    if (!draft_only && !explicit_decode && cpu.available > 0 && model->arch == LLM_ARCH_RWKV7) {
#else
    if (!explicit_decode && cpu.available > 0 && model->arch == LLM_ARCH_RWKV7) {
#endif
        const int low = conservative_decode_workers(cpu, desktop_llama_cpu_threads(cpu.available));
        decode_choice.start(ctx_params.n_threads, low, ctx_params.n_threads_batch);
        LOGI("llama.cpp automatic CPU budget=%u single_thread_per_core=%d low=%d high=%d batch=%d",
             cpu.available, (int)cpu.single_thread_per_core, decode_choice.low(),
             decode_choice.high(), ctx_params.n_threads_batch);
    }
#else
    (void)explicit_decode;
#endif
#ifdef RWKV_MOBILE_CPU_PAIR
    if (draft_only) ctx_params.n_threads = ctx_params.n_threads_batch = std::min(std::getenv("RWKV_SPEC_SINGLE") ? 1 : 4,ctx_params.n_threads);
    cpu_capture = !draft_only && (model_params.n_gpu_layers == 0 || model->devices.empty()) && model->arch == LLM_ARCH_RWKV7;
#endif
    ctx = llama_init_from_model(model, ctx_params);
#if defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__))
    if (desktop_llama_cpu_only(model_params.n_gpu_layers, !model->devices.empty())) {
        LOGI("llama.cpp CPU threads: %d", ctx_params.n_threads);
    }
#endif
    if (!ctx) {
        return RWKV_ERROR_MODEL | RWKV_ERROR_IO;
    }
#if defined(__ANDROID__) || defined(__OHOS__)
    LOGI(
        "llama.cpp context: n_ctx=%u n_batch=%u n_ubatch=%u",
        llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx)
    );
#if defined(__OHOS__)
    OH_LOG_Print(
        LOG_APP,
        LOG_INFO,
        0x0D11,
        "RwkvLlamaBackend",
        "llama.cpp context: n_ctx=%{public}u n_batch=%{public}u n_ubatch=%{public}u",
        llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx)
    );
#endif
#endif

#if defined(RWKV_LINUX_GGML_POOL)
    // The context borrows this pool for both generation and prompt batches.
    // Keep the worker count per graph, but allocate for the larger of the two.
    if (desktop_llama_cpu_only(model_params.n_gpu_layers, !model->devices.empty())) {
        const int workers = std::max(ctx_params.n_threads, ctx_params.n_threads_batch);
        auto params = ggml_threadpool_params_default(workers);
        threadpool = ggml_threadpool_new(&params);
        if (threadpool) {
            llama_attach_threadpool(ctx, threadpool, threadpool);
            LOGI("llama.cpp shared CPU worker pool: %d", workers);
        }
    }
#elif defined(__ANDROID__) || defined(__OHOS__)
    const long online_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    int n_threads = online_cpus > 0 ? (int) online_cpus : (int) std::thread::hardware_concurrency();
#if defined(__ANDROID__)
    if (!automatic_cpu_mask.empty()) n_threads = android_llama_cpu_threads(automatic_cpu_mask.size(), getuid());
#endif
    if (const char *value = std::getenv("RWKV_LLAMACPP_THREADS")) {
        const int requested = std::atoi(value);
        if (requested > 0) {
            n_threads = requested;
        }
    }
#ifdef RWKV_MOBILE_CPU_PAIR
    if (draft_only) n_threads = std::min(std::getenv("RWKV_SPEC_SINGLE") ? 1 : 4,n_threads);
#endif
    if (n_threads > 0) {
        llama_set_n_threads(ctx, n_threads, n_threads);
        ggml_threadpool_params threadpool_params = ggml_threadpool_params_default(n_threads);
#if defined(__ANDROID__)
        if (!automatic_cpu_mask.empty()) {
            std::string cpu_list;
            for (int cpu : automatic_cpu_mask) {
                threadpool_params.cpumask[cpu] = true;
                if (!cpu_list.empty()) cpu_list += ',';
                cpu_list += std::to_string(cpu);
            }
            // Callers can change between load and decode; allow the workers to share this set.
            threadpool_params.strict_cpu = false;
            LOGI("Android RWKV7 CPU capacity mask: %s; threads: %d", cpu_list.c_str(), n_threads);
        }
#endif
        if (const char *cpu_set = std::getenv("RWKV_LLAMACPP_CPUSET")) {
            if (configure_threadpool_cpuset(threadpool_params, n_threads, cpu_set)) {
                LOGI("strict threadpool CPU set: %s", cpu_set);
#if defined(__OHOS__)
                OH_LOG_Print(
                    LOG_APP,
                    LOG_INFO,
                    0x0D11,
                    "RwkvLlamaBackend",
                    "strict threadpool CPU set: %{public}s",
                    cpu_set
                );
#endif
            } else {
                LOGW("ignored invalid RWKV_LLAMACPP_CPUSET for %d threads", n_threads);
#if defined(__OHOS__)
                OH_LOG_Print(
                    LOG_APP,
                    LOG_WARN,
                    0x0D11,
                    "RwkvLlamaBackend",
                    "ignored invalid RWKV_LLAMACPP_CPUSET for %{public}d threads",
                    n_threads
                );
#endif
            }
        }
        threadpool = ggml_threadpool_new(&threadpool_params);
        if (threadpool) {
            llama_attach_threadpool(ctx, threadpool, nullptr);
        }
        LOGI("n_threads: %d", n_threads);
    }
#endif

    vocab_size = model->vocab.n_tokens();
    hidden_size = llama_model_n_embd(model);
    num_heads = hidden_size / 64;
    n_layers = llama_model_n_layer(model);
    initialize_supported_batch_sizes();

    if (batch_decode_initialized) {
        llama_batch_free(batch_decode);
        batch_decode = {};
        batch_decode_initialized = false;
    }
    batch_decode = llama_batch_init(kMaxBatchSlots, 0, kMaxBatchSlots);
    batch_decode_initialized = true;
    pending_checkpoint_states.assign((size_t) kMaxBatchSlots, replayable_state{});
    return RWKV_SUCCESS;
}

int llama_cpp_backend::eval(int id, Tensor1D & logits) {
    const bool sample = decode_choice.sampling();
    using Clock = std::chrono::steady_clock;
    const auto start = sample ? Clock::now() : Clock::time_point{};
    const int ret = eval_deferred(id);
    const int result = ret == RWKV_SUCCESS ? finish_deferred(logits) : ret;
    if (sample && result == RWKV_SUCCESS) {
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start);
        const bool changed = decode_choice.record(us.count());
        if (changed) llama_set_n_threads(ctx, decode_choice.current(), decode_choice.batch());
        if (changed || !decode_choice.sampling()) {
            LOGI("llama.cpp auto decode=%d batch=%d settled=%d", decode_choice.current(),
                 decode_choice.batch(), (int)!decode_choice.sampling());
        }
    }
    return result;
}

#ifdef RWKV_MOBILE_CPU_PAIR
// Keep the states after rows 1 .. width-1. llama.cpp already owns the final state.

#ifdef RWKV_CPU_HAS_Q4K_VERIFY4
extern "C" bool rwkv_q4k_has_four();
#endif

bool llama_cpp_backend::can_verify_four() const {
#ifdef RWKV_CPU_HAS_Q4K_VERIFY4
    // Limit the optional packed path to the tested RWKV7 Q4_K_M shape.
    // Smaller models and non-VNNI hosts stay on ordered two/three-row GEMVs.
    if (!cpu_capture || !model || hidden_size!=2560 || vocab_size!=65536 ||
        llama_model_n_layer(model)!=32 || !rwkv_q4k_has_four())return false;
    char type[16]={};
    return llama_model_meta_val_str(model,"general.file_type",type,sizeof(type))>0 &&
        std::strcmp(type,std::to_string(int(LLAMA_FTYPE_MOSTLY_Q4_K_M)).c_str())==0;
#else
    return false;
#endif
}

int llama_cpp_backend::verify_rows(const std::vector<int> & ids, std::vector<Tensor1D> & output) {
    const int n = int(ids.size());
    if (!ctx || !cpu_capture || model->arch != LLM_ARCH_RWKV7 || (n!=2 && n!=3 && n!=4) ||
        llama_n_batch(ctx) < unsigned(n) || llama_n_ubatch(ctx) < unsigned(n)) return RWKV_ERROR_UNSUPPORTED;
    auto mem = static_cast<llama_memory_recurrent *>(llama_get_memory(ctx));
    if (!mem || mem->cells.empty() || mem->r_l.size()!=mem->s_l.size() || mem->r_l.empty()) return RWKV_ERROR_UNSUPPORTED;
    cache.layers.resize(mem->r_l.size());
    for (size_t i=0; i<mem->r_l.size(); ++i) {
        auto r = mem->r_l[i], s = mem->s_l[i];
        if (!r || !s || r->type!=GGML_TYPE_F32 || s->type!=GGML_TYPE_F32 ||
            !ggml_backend_buffer_is_host(r->buffer) || !ggml_backend_buffer_is_host(s->buffer) ||
            r->ne[0]!=2*hidden_size || s->ne[0]!=64*hidden_size) return RWKV_ERROR_UNSUPPORTED;
        auto & c=cache.layers[i];
        if (c.shift.size() < size_t((n-1)*r->ne[0])) c.shift.resize((n-1)*r->ne[0]);
        if (c.recurrent.size() < size_t((n-1)*s->ne[0])) c.recurrent.resize((n-1)*s->ne[0]);
        c.seen_recurrent=c.seen_shift=0;
    }
    llama_token input[4];
    std::copy(ids.begin(),ids.end(),input);
    int8_t rows[4]={1,1,1,1};
    auto batch = llama_batch_get_one(input,n);
    batch.logits = rows;
    cache.width = n;
    int status = decode(batch);
    llama_synchronize(ctx);
    cache.width = 0;
    if (status != 0) return RWKV_ERROR_EVAL;
    for (auto & c : cache.layers) if (c.seen_recurrent != n || c.seen_shift != n) {
        LOGE("RWKV25 capture missing %d %d expected %d",c.seen_recurrent,c.seen_shift,n);
        return RWKV_ERROR_EVAL;
    }
    pending_checkpoint_states[0] = replayable_state{};
    output.resize(n);
    for(int j=0;j<n;++j)
        if(make_logits_tensor_view(llama_get_logits_ith(ctx,j),vocab_size,output[j]))return RWKV_ERROR_EVAL;
    return RWKV_SUCCESS;
}

int llama_cpp_backend::retain_prefix(int accepted, int width) {
    if (accepted==width) return RWKV_SUCCESS;
    if (accepted<1 || (width!=2 && width!=3 && width!=4) || accepted>width) return RWKV_ERROR_EVAL;
    auto mem=static_cast<llama_memory_recurrent *>(llama_get_memory(ctx));
    const int tail=mem->cells.at(0).tail;
    if(tail<0 || size_t(tail)>=mem->cells.size() || mem->cells[tail].seq_id.size()!=1 ||
       !mem->cells[tail].has_seq_id(0)) return RWKV_ERROR_EVAL;
    for (size_t i=0; i<cache.layers.size(); ++i) {
        auto & c=cache.layers[i];
        if(c.seen_recurrent!=width || c.seen_shift!=width)return RWKV_ERROR_EVAL;
        auto r=mem->r_l[i],s=mem->s_l[i];
        std::memcpy((char*)r->data + tail*r->nb[1], c.shift.data()+(accepted-1)*r->ne[0], r->ne[0]*sizeof(float));
        std::memcpy((char*)s->data + tail*s->nb[1], c.recurrent.data()+(accepted-1)*s->ne[0], s->ne[0]*sizeof(float));
    }
    mem->seq_add(0,0,-1,accepted-width);
    return RWKV_SUCCESS;
}

// The small model always uses one recurrent cell. Preserve it only while
// trying a second guess. No main-model state is ever borrowed by the draft.
bool llama_cpp_backend::draft_prefix(bool restore,int steps) {
    if(!draft_only || !ctx || !model || model->arch!=LLM_ARCH_RWKV7)return false;
    const auto mem=static_cast<llama_memory_recurrent *>(llama_get_memory(ctx));
    if(!mem || mem->cells.size()!=1 || !mem->cells[0].has_seq_id(0) ||
       mem->r_l.size()!=mem->s_l.size() || mem->r_l.empty())return false;
    if(restore && cache.layers.size()!=mem->r_l.size())return false;
    if(!restore)cache.layers.resize(mem->r_l.size());
    for(size_t i=0;i<mem->r_l.size();++i){
        auto r=mem->r_l[i], s=mem->s_l[i];
        auto & row=cache.layers[i];
        if(!r || !s || r->type!=GGML_TYPE_F32 || s->type!=GGML_TYPE_F32 ||
           !ggml_backend_buffer_is_host(r->buffer) || !ggml_backend_buffer_is_host(s->buffer) ||
           !ggml_is_contiguous(r) || !ggml_is_contiguous(s))return false;
        if(restore){
            if(row.shift.size()!=size_t(r->ne[0]) || row.recurrent.size()!=size_t(s->ne[0]))return false;
            std::memcpy(r->data,row.shift.data(),row.shift.size()*sizeof(float));
            std::memcpy(s->data,row.recurrent.data(),row.recurrent.size()*sizeof(float));
        }else{
            row.shift.resize(r->ne[0]); row.recurrent.resize(s->ne[0]);
            std::memcpy(row.shift.data(),r->data,row.shift.size()*sizeof(float));
            std::memcpy(row.recurrent.data(),s->data,row.recurrent.size()*sizeof(float));
        }
    }
    if(restore)mem->seq_add(0,0,-1,-steps);
    return true;
}

int llama_cpp_backend::draft_forward(const int *tokens,int n, Tensor1D & scores) {
    if(!draft_only || !ctx || n<=0 || n>int(llama_n_batch(ctx)))return RWKV_ERROR_EVAL;
    auto batch=llama_batch_get_one(const_cast<int *>(tokens),n);
    if(decode(batch)!=0)return RWKV_ERROR_EVAL;
    return finish_deferred(scores);
}

#endif
int llama_cpp_backend::eval_deferred(int id) {
    if (!ctx) return RWKV_ERROR_EVAL;
    llama_batch batch = llama_batch_get_one(&id, 1);
    if (decode(batch) != 0) return RWKV_ERROR_EVAL;
    if (!pending_checkpoint_states.empty()) pending_checkpoint_states[0] = replayable_state{};
    return RWKV_SUCCESS;
}

int llama_cpp_backend::finish_deferred(Tensor1D & logits) {
    if (!ctx) return RWKV_ERROR_EVAL;
    return make_logits_tensor_view(llama_get_logits_ith(ctx, -1), (size_t)vocab_size, logits);
}

int llama_cpp_backend::eval(std::vector<int> ids, Tensor1D & logits) {
    if (ids.empty()) {
        return RWKV_ERROR_BACKEND | RWKV_ERROR_INVALID_PARAMETERS;
    }

#if (defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__) && !defined(__OHOS__))) && (defined(__x86_64__) || defined(_M_X64))
    // RWKV7 needs the final logits only. Avoid a second graph launch and
    // switching to the single-token graph at the end of every prompt chunk.
    // Multi-token kernels can round differently from the final single-token step.
    if (ctx && model->arch == LLM_ARCH_RWKV7 && ids.size() > 1 &&
        gguf_fast_prefill() && !std::getenv("RWKV_DISABLE_BATCH_LAST")) {
        auto batch = llama_batch_get_one(ids.data(), static_cast<int32_t>(ids.size()));
        if (decode(batch) != 0) return RWKV_ERROR_EVAL;
        if (!pending_checkpoint_states.empty()) pending_checkpoint_states[0] = replayable_state{};
        return finish_deferred(logits);
    }
#endif

    if (ids.size() > 1) {
        std::vector<int> prefix(ids.begin(), ids.end() - 1);
        llama_batch prefix_batch = llama_batch_get_one(prefix.data(), prefix.size());
        std::vector<int8_t> prefix_logits(prefix.size(), 0);
        prefix_batch.logits = prefix_logits.data();
        if (decode(prefix_batch) != 0) {
            return RWKV_ERROR_EVAL;
        }
    }

    // Exclude the prompt tail from the decode calibration windows.
    const int ret = eval_deferred(ids.back());
    return ret == RWKV_SUCCESS ? finish_deferred(logits) : ret;
}

int llama_cpp_backend::eval_batch(std::vector<std::vector<int>> ids, Tensor1D & logits) {
    std::vector<int> flat_ids;
    flat_ids.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i].size() != 1) {
            LOGE("llama_cpp_backend::eval_batch only supports single-token decode per slot");
            return RWKV_ERROR_UNSUPPORTED;
        }
        flat_ids.push_back(ids[i][0]);
    }
    return eval_batch_tokens(flat_ids, logits);
}

int llama_cpp_backend::eval_batch_tokens(const std::vector<int> &ids, Tensor1D & logits) {
    if (!ctx || !batch_decode_initialized) {
        return RWKV_ERROR_EVAL;
    }

    const int batch_size = (int) ids.size();
    if (batch_size <= 0 || batch_size > kMaxBatchSlots) {
        return RWKV_ERROR_UNSUPPORTED;
    }

    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) {
        return RWKV_ERROR_EVAL;
    }

    batch_decode.n_tokens = 0;
    for (int i = 0; i < batch_size; ++i) {
        const llama_seq_id seq_id = (llama_seq_id) i;
        llama_pos pos = llama_memory_seq_pos_max(mem, seq_id) + 1;
        if (pos < 0) {
            pos = 0;
        }

        batch_decode.token[i] = ids[(size_t) i];
        batch_decode.pos[i] = pos;
        batch_decode.n_seq_id[i] = 1;
        batch_decode.seq_id[i][0] = seq_id;
        batch_decode.logits[i] = 1;
        batch_decode.n_tokens++;
    }

    if (decode(batch_decode) != 0) {
        return RWKV_ERROR_EVAL;
    }

    for (int i = 0; i < batch_size; ++i) {
        pending_checkpoint_states[(size_t) i] = replayable_state{};
    }

    float * logits_out = llama_get_logits(ctx);
    return make_logits_tensor_view(logits_out, (size_t) batch_size * (size_t) vocab_size, logits);
}

int llama_cpp_backend::eval_with_embeddings(const float *embeddings, int n_tokens, Tensor1D & logits) {
    int n_embd = llama_model_n_embd(model);

    llama_batch batch = {
        /*n_tokens       =*/ n_tokens,
        /*tokens         =*/ nullptr,
        /*embd           =*/ (float *)embeddings,
        /*pos            =*/ nullptr,
        /*n_seq_id       =*/ nullptr,
        /*seq_id         =*/ nullptr,
        /*logits         =*/ nullptr,
    };
    if (decode(batch) != 0) {
        return RWKV_ERROR_EVAL;
    }
    float * logits_out = llama_get_logits_ith(ctx, -1);
    int ret = make_logits_tensor_view(logits_out, (size_t) vocab_size, logits);
    if (ret != RWKV_SUCCESS) {
        return ret;
    }
    if (!pending_checkpoint_states.empty()) {
        pending_checkpoint_states[0] = replayable_state{};
    }
    return RWKV_SUCCESS;
}

bool llama_cpp_backend::is_available() {
    return true;
}

int llama_cpp_backend::zero_state() {
    llama_memory_clear(llama_get_memory(ctx), true);
    pending_checkpoint_states.assign((size_t) kMaxBatchSlots, replayable_state{});
    return RWKV_SUCCESS;
}

int llama_cpp_backend::get_state(std::any &state) {
    return get_state_on_batch_slot(0, state);
}

int llama_cpp_backend::set_state(std::any state) {
    return set_state_on_batch_slot(0, state);
}

int llama_cpp_backend::free_state(std::any state) {
    if (!state.has_value()) {
        return RWKV_SUCCESS;
    }
    try {
        replayable_state & state_data = std::any_cast<replayable_state &>(state);
        state_data.pre_last_token_state.clear();
        state_data.seq_state.clear();
        state.reset();
    } catch (const std::bad_any_cast &) {
        try {
            std::vector<uint8_t> & state_mem = std::any_cast<std::vector<uint8_t> &>(state);
            state_mem.clear();
            state.reset();
        } catch (const std::bad_any_cast &) {
            return RWKV_ERROR_BACKEND | RWKV_ERROR_INVALID_PARAMETERS;
        }
    }
    return RWKV_SUCCESS;
}

int llama_cpp_backend::restore_replayable_state_on_slot(int slot, const replayable_state &state_data) {
    int ret = set_state_bytes_for_slot(slot, state_data.pre_last_token_state);
    if (ret != RWKV_SUCCESS) {
        return ret;
    }

    if (!state_data.has_last_token) {
        return RWKV_SUCCESS;
    }

    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) {
        return RWKV_ERROR_EVAL;
    }

    llama_token token = (llama_token) state_data.last_token;
    llama_pos pos = llama_memory_seq_pos_max(mem, (llama_seq_id) slot) + 1;
    if (pos < 0) {
        pos = 0;
    }
    int32_t n_seq_id = 1;
    llama_seq_id seq_id_storage[1] = { (llama_seq_id) slot };
    llama_seq_id * seq_id_ptrs[1] = { seq_id_storage };
    int8_t logits_flag = 1;
    llama_batch replay_batch = {
        /*n_tokens       =*/ 1,
        /*tokens         =*/ &token,
        /*embd           =*/ nullptr,
        /*pos            =*/ &pos,
        /*n_seq_id       =*/ &n_seq_id,
        /*seq_id         =*/ seq_id_ptrs,
        /*logits         =*/ &logits_flag,
    };

    if (decode(replay_batch) != 0) {
        return RWKV_ERROR_EVAL;
    }

    return RWKV_SUCCESS;
}

int llama_cpp_backend::parse_runtime_state(std::any state, replayable_state &state_data) {
    state_data = replayable_state{};
    if (!state.has_value()) {
        return RWKV_SUCCESS;
    }

    try {
        state_data = std::any_cast<const replayable_state &>(state);
        return RWKV_SUCCESS;
    } catch (const std::bad_any_cast &) {
    }

    try {
        state_data.seq_state = std::any_cast<const std::vector<uint8_t> &>(state);
        return RWKV_SUCCESS;
    } catch (const std::bad_any_cast &) {
    }

    return RWKV_ERROR_BACKEND | RWKV_ERROR_INVALID_PARAMETERS;
}

int llama_cpp_backend::get_state_bytes_for_slot(int slot, std::vector<uint8_t> &state_bytes) {
    if (!ctx || slot < 0 || slot >= kMaxBatchSlots) {
        return RWKV_ERROR_BACKEND | RWKV_ERROR_INVALID_PARAMETERS;
    }

    const size_t state_size = llama_state_seq_get_size(ctx, (llama_seq_id) slot);
    state_bytes.resize(state_size);
    if (state_size == 0) {
        return RWKV_SUCCESS;
    }

    const size_t copied = llama_state_seq_get_data(ctx, state_bytes.data(), state_bytes.size(), (llama_seq_id) slot);
    if (copied != state_size) {
        LOGE("llama_cpp_backend::get_state_bytes_for_slot: copied %zu bytes, expected %zu", copied, state_size);
        state_bytes.clear();
        return RWKV_ERROR_EVAL;
    }

    return RWKV_SUCCESS;
}

int llama_cpp_backend::set_state_bytes_for_slot(int slot, const std::vector<uint8_t> &state_bytes) {
    if (!ctx || slot < 0 || slot >= kMaxBatchSlots) {
        return RWKV_ERROR_BACKEND | RWKV_ERROR_INVALID_PARAMETERS;
    }

    int ret = zero_state_on_batch_slot(slot);
    if (ret != RWKV_SUCCESS) {
        return ret;
    }

    if (state_bytes.empty()) {
        return RWKV_SUCCESS;
    }

    const size_t restored = llama_state_seq_set_data(ctx, state_bytes.data(), state_bytes.size(), (llama_seq_id) slot);
    if (restored != state_bytes.size()) {
        LOGE("llama_cpp_backend::set_state_bytes_for_slot: restored %zu bytes, expected %zu", restored, state_bytes.size());
        return RWKV_ERROR_EVAL;
    }

    return RWKV_SUCCESS;
}

int llama_cpp_backend::get_state_on_batch_slot(int slot, std::any &state) {
    replayable_state state_data;
    if ((size_t) slot < pending_checkpoint_states.size()) {
        state_data = pending_checkpoint_states[(size_t) slot];
    }
    if (!state_data.has_last_token && state_data.pre_last_token_state.empty()) {
        int ret = get_state_bytes_for_slot(slot, state_data.pre_last_token_state);
        if (ret != RWKV_SUCCESS) {
            return ret;
        }
    }
    state = std::move(state_data);
    return RWKV_SUCCESS;
}

int llama_cpp_backend::set_state_on_batch_slot(int slot, std::any state) {
    if (!state.has_value()) {
        return zero_state_on_batch_slot(slot);
    }
    replayable_state state_data;
    int ret = parse_runtime_state(state, state_data);
    if (ret != RWKV_SUCCESS) {
        return ret;
    }
    if (!state_data.seq_state.empty()) {
        ret = set_state_bytes_for_slot(slot, state_data.seq_state);
    } else {
        ret = restore_replayable_state_on_slot(slot, state_data);
    }
    if (ret != RWKV_SUCCESS) {
        return ret;
    }
    pending_checkpoint_states[(size_t) slot] = std::move(state_data);
    return RWKV_SUCCESS;
}

int llama_cpp_backend::zero_state_on_batch_slot(int slot) {
    if (!ctx || slot < 0 || slot >= kMaxBatchSlots) {
        return RWKV_ERROR_BACKEND | RWKV_ERROR_INVALID_PARAMETERS;
    }

    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) {
        return RWKV_ERROR_EVAL;
    }

    if (!llama_memory_seq_rm(mem, (llama_seq_id) slot, -1, -1)) {
        LOGW("llama_cpp_backend::zero_state_on_batch_slot: failed to fully clear seq %d", slot);
    }
    if ((size_t) slot < pending_checkpoint_states.size()) {
        pending_checkpoint_states[(size_t) slot] = replayable_state{};
    }
    return RWKV_SUCCESS;
}

int llama_cpp_backend::copy_state_between_batch_slots(int src_slot, int dst_slot) {
    if (!ctx || src_slot < 0 || src_slot >= kMaxBatchSlots || dst_slot < 0 || dst_slot >= kMaxBatchSlots) {
        return RWKV_ERROR_BACKEND | RWKV_ERROR_INVALID_PARAMETERS;
    }

    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) {
        return RWKV_ERROR_EVAL;
    }

    int ret = zero_state_on_batch_slot(dst_slot);
    if (ret != RWKV_SUCCESS) {
        return ret;
    }

    llama_memory_seq_cp(mem, (llama_seq_id) src_slot, (llama_seq_id) dst_slot, -1, -1);
    pending_checkpoint_states[(size_t) dst_slot] = pending_checkpoint_states[(size_t) src_slot];
    return RWKV_SUCCESS;
}

int llama_cpp_backend::load_raw_states(std::vector<std::vector<half_float::half>> states) {
    zero_state();
    Tensor1D logits;
    eval(0, logits);
    llama_memory_recurrent * mem = (llama_memory_recurrent *)llama_get_memory(ctx);
    for (int i = 0; i < n_layers; i++) {
        ggml_tensor * r = mem->r_l[i];
        ggml_tensor * s = mem->s_l[i];
        const int slot_count = std::max(1u, llama_n_seq_max(ctx));
        const int s_state_elems = (int)(s->ne[0] / slot_count);
        const int r_state_elems = (int)(r->ne[0] / slot_count);

        if (s_state_elems != hidden_size * (hidden_size / num_heads)) {
            LOGE("state size mismatch, expected %d, got %d", hidden_size * (hidden_size / num_heads), s_state_elems);
            return RWKV_ERROR_BACKEND | RWKV_ERROR_INVALID_PARAMETERS;
        }

        std::vector<float> state_f32((size_t) s_state_elems);
        for (int j = 0; j < s_state_elems; j++) {
            state_f32[j] = states[i][j];
        }
        ggml_backend_tensor_set(s, state_f32.data(), 0, state_f32.size() * sizeof(float));
        ggml_backend_tensor_memset(r, 0, 0, (size_t) r_state_elems * sizeof(float));
    }

    return RWKV_SUCCESS;
}

int llama_cpp_backend::serialize_runtime_state(std::any state, std::vector<uint8_t> &data) {
    replayable_state state_data;
    int ret = parse_runtime_state(state, state_data);
    if (ret != RWKV_SUCCESS) {
        return ret;
    }

    data.clear();
    const uint64_t state_size = (uint64_t) state_data.pre_last_token_state.size();
    const uint64_t seq_state_size = (uint64_t) state_data.seq_state.size();
    const uint8_t has_last_token = state_data.has_last_token ? 1 : 0;

    auto append_bytes = [&](const void * ptr, size_t size) {
        const auto * begin = (const uint8_t *) ptr;
        data.insert(data.end(), begin, begin + size);
    };

    append_bytes(&kReplayableStateMagic, sizeof(kReplayableStateMagic));
    append_bytes(&kReplayableStateVersion, sizeof(kReplayableStateVersion));
    append_bytes(&has_last_token, sizeof(has_last_token));
    append_bytes(&state_data.last_token, sizeof(state_data.last_token));
    append_bytes(&state_size, sizeof(state_size));
    append_bytes(&seq_state_size, sizeof(seq_state_size));
    if (state_size > 0) {
        append_bytes(state_data.pre_last_token_state.data(), (size_t) state_size);
    }
    if (seq_state_size > 0) {
        append_bytes(state_data.seq_state.data(), (size_t) seq_state_size);
    }
    return RWKV_SUCCESS;
}

int llama_cpp_backend::deserialize_runtime_state(std::vector<uint8_t> &data, std::any &state) {
    if (data.size() >= sizeof(uint32_t) * 2 + sizeof(uint8_t) + sizeof(int32_t) + sizeof(uint64_t) * 2) {
        size_t offset = 0;
        auto read_bytes = [&](void * ptr, size_t size) {
            memcpy(ptr, data.data() + offset, size);
            offset += size;
        };

        uint32_t magic = 0;
        uint32_t version = 0;
        uint8_t has_last_token = 0;
        int32_t last_token = 0;
        uint64_t state_size = 0;
        uint64_t seq_state_size = 0;
        read_bytes(&magic, sizeof(magic));
        read_bytes(&version, sizeof(version));
        read_bytes(&has_last_token, sizeof(has_last_token));
        read_bytes(&last_token, sizeof(last_token));
        read_bytes(&state_size, sizeof(state_size));
        read_bytes(&seq_state_size, sizeof(seq_state_size));

        if (magic == kReplayableStateMagic && version == kReplayableStateVersion &&
            offset + state_size + seq_state_size <= data.size()) {
            replayable_state state_data;
            state_data.has_last_token = has_last_token != 0;
            state_data.last_token = (int) last_token;
            state_data.pre_last_token_state.resize((size_t) state_size);
            if (state_size > 0) {
                memcpy(state_data.pre_last_token_state.data(), data.data() + offset, (size_t) state_size);
                offset += (size_t) state_size;
            }
            state_data.seq_state.resize((size_t) seq_state_size);
            if (seq_state_size > 0) {
                memcpy(state_data.seq_state.data(), data.data() + offset, (size_t) seq_state_size);
            }
            state = std::any(std::move(state_data));
            return RWKV_SUCCESS;
        }
    }

    state = std::any(std::vector<uint8_t>(data));
    return RWKV_SUCCESS;
}

int llama_cpp_backend::release_model() {
    if (batch_decode_initialized) {
        llama_batch_free(batch_decode);
        batch_decode = {};
        batch_decode_initialized = false;
    }
    if (ctx) {
        llama_free(ctx);
        ctx = nullptr;
    }
    if (threadpool) {
        ggml_threadpool_free(threadpool);
        threadpool = nullptr;
    }
    if (model) {
        llama_model_free(model);
        model = nullptr;
    }
    pending_checkpoint_states.clear();
    return RWKV_SUCCESS;
}

int llama_cpp_backend::release() {
    return RWKV_SUCCESS;
}

} // namespace rwkvmobile
