#import <TargetConditionals.h>
#include "../metal_backend.h"
#include "metal_core.hpp"
#include "logger.h"
#include <mutex>
#include <unordered_map>
#include <filesystem>

#include <mach/mach.h>
#include "metal_policy.hpp"
#if TARGET_OS_IOS
#include <os/proc.h>
#endif
namespace {
Buffer borrowMatrix(void *owner, const char *key, int64_t rows, int64_t columns, bool packed) {
    return (__bridge_transfer id<MTLBuffer>)rwkv_mlx_matrix_view_v1(owner, key, rows, columns, packed);
}
struct ActiveMode { const void *owner; int mode; };
mutex modeMutex;
unordered_map<int, ActiveMode> modes;
constexpr char shader[] =
#include "metal_shader.inc"
;

namespace fs = std::filesystem;

// The Flutter installer and both Apple providers must use the same sandbox
// even when the data container moves. Querying the path never creates it.
const std::string &draftCacheRoot() {
    static const std::string root = []() -> std::string {
        @autoreleasepool {
            NSURL *base = [NSFileManager.defaultManager URLsForDirectory:NSCachesDirectory
                                                              inDomains:NSUserDomainMask].firstObject;
            if (!base.fileSystemRepresentation) return {};
            return (fs::path(base.fileSystemRepresentation) / "RWKVChat" / "AppleDraft-v1").string();
        }
    }();
    return root;
}
bool matchesFile(const fs::path &path, const char *expected) {
    std::error_code error;
    if (!fs::is_regular_file(fs::symlink_status(path, error)) || fs::file_size(path, error) > 8 * 1024 * 1024)
        return false;
    NSData *bytes = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    return bytes && digest(bytes.bytes, bytes.length) == expected;
}

using namespace rwkvmobile;

// Runtime owns sampling and penalties. Rows after the first are speculative.
// Only a new call with the same accepted ID can commit the next ring slot.
class MetalBackend final : public execution_provider {
    using Snapshot = vector<__fp16>;
    // Destruction is in reverse order. The decoder's buffer views must
    // expire before MLX can recycle the pages containing the weights.
    unique_ptr<void, decltype(&rwkv_air_mlx_model_release)> prefill{nullptr, rwkv_air_mlx_model_release};
    static constexpr int maxSlots = 4;
    Snapshot slots[maxSlots];
    unique_ptr<Decoder> model;
    unique_ptr<DraftModel> draft;
    const bool automatic, hybrid, useDraft;
    // The committed Metal ring slot is authoritative. A matching MLX cache
    // can be reused across consecutive prompt chunks and the assistant suffix.
    bool inSync = false;
    vector<float> scores;
    vector<int> history;
    ProposalPlanner planner;
    Chain pending{};
    int rows = 0, accepted = 0;
    double cost = 0;

    int64_t pairStart = 0;
    double loadMs=0;
    size_t promptTokens=0, prefillPasses=0;
    double promptMs=0;
    void recordLab(int arm, int calls, int hits, int steps, double draftMs) const {
        #if defined(RWKV_IOS_HYBRID_TRACE)
        task_vm_info_data_t mem = {};
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        const bool ok = task_info(mach_task_self(), TASK_VM_INFO,
            reinterpret_cast<task_info_t>(&mem), &count) == KERN_SUCCESS && count >= TASK_VM_INFO_REV3_COUNT;
        const auto &w = model->weights;
        NSDictionary *row = @{
            @"draftReplay":@(draft && draft->hasReplay()),
            @"icb":@(model->enableReplay), @"packed":@(w.blocked), @"metalDraft":@(draft && draft->metalDraft()),
            @"passes":@(prefillPasses), @"input":@(promptTokens), @"prefillMs":@(promptMs),
            @"loadMs":@(loadMs), @"time":@(NSDate.date.timeIntervalSince1970), @"arm":@(arm),
            @"calls":@(calls), @"hits":@(hits), @"steps":@(steps), @"draftMs":@(draftMs),
            @"graph":@(draft && draft->pairGraph),
            @"pairCalls":@(calls>0 && draft ? draft->pairCalls : 0),
            @"compiledPairs":@(calls>0 && draft ? draft->compiledPairs()-pairStart : 0),
            @"shared":@(w.sharedBytes), @"owned":@(w.ownedBytes), @"matrices":@(w.sharedCount),
            @"thermal":@(NSProcessInfo.processInfo.thermalState),
            @"footprint":@(ok ? mem.phys_footprint : 0),
            @"processPeak":@(ok ? mem.ledger_phys_footprint_peak : 0)
        };
        NSData *data = [NSJSONSerialization dataWithJSONObject:row options:0 error:nil];
        NSString *file = [NSTemporaryDirectory() stringByAppendingPathComponent:@"rwkv-air-shared17.jsonl"];
        if (data) if (FILE *out = fopen(file.fileSystemRepresentation, "a")) {
            fwrite(data.bytes,1,data.length,out);
            fputc('\n',out);
            fclose(out);
        }
#else
        (void)arm; (void)calls; (void)hits; (void)steps; (void)draftMs;
#endif
    }
    void disableDraft() {
        draft.reset();
        lock_guard<mutex> lock(modeMutex);
        auto it=modes.find(registeredId);
        if (it!=modes.end() && it->second.owner==this) it->second.mode=1;
    }
    void discard() {
        rows = accepted = 0;
        history.clear();
    }
    void observe() {
        if (rows) planner.observe(rows, accepted, cost, history.size());
        rows = accepted = 0;
    }
    int step(int id) {
        inSync = false;
        if (history.empty() || !draft) {
            if (!history.empty()) ++planner.steps;
            model->run(id);
            model->commit(1);
            return 0;
        }
        // Commit one row per runtime call, even on a multi-row hit. If
        // sampling diverges, the rejected states are simply overwritten.
        if (accepted == rows || pending[accepted] != id) observe();
        history.push_back(id);
        if (draft) draft->emitted(id);
        if (!rows) {
            double start = now();
            try {
                rows = planner.plan(history, pending, model->width, draft.get());
            } catch (const exception &error) {
                LOGI("METAL_DRAFT disabled: %s\n", error.what());
                disableDraft();
                rows = 1;
                pending[0] = id;
            }
            model->run(pending.data(), rows);
            cost = now() - start;
        }
        model->commit(1);
        return accepted++;
    }

    template<class F> int guarded(F fn) {
        @autoreleasepool {
            try {
                fn();
                return RWKV_SUCCESS;
            } catch (const exception &error) {
                discard();
                LOGE("METAL_ERROR %s\n", error.what());
                return RWKV_ERROR_BACKEND | RWKV_ERROR_EVAL;
            }
        }
    }
    void publish(int pos, Tensor1D &logits) {
        scores = model->read(pos);
        logits = Tensor1D::make(scores.data(), TensorDType::F32, scores.size());
    }
    void loadPrefill(const string &path) {
        check(rwkv_air_mlx_initialize() == 0, "MLX initialization failed");
        prefill.reset(rwkv_air_mlx_model_load(path.c_str()));
        int32_t n, width, head, depth;
        check(prefill && rwkv_air_mlx_model_get_config(prefill.get(), &n, &width, &head, &depth) == 0 &&
              n == vocab && width == D && head == 64 && depth == layers &&
              rwkv_air_mlx_cache_get_size(prefill.get()) == stateBytes, "incompatible MLX prefill cache");
        inSync = false;
    }

    void prefillMLX(const vector<int> &ids, Tensor1D &logits) {
        // Each layer is FP16 [attention shift, WKV matrix, FFN shift].
        // Import once after a restore or decode. Export directly into the
        // next ring slot so a failed read never clobbers committed state.
        auto handle = prefill.get();
        const bool importing = !inSync;
        if (importing)
            check(rwkv_air_mlx_cache_write_slot(handle, 0, model->state[model->current].contents, stateBytes) == 0,
                  "MLX state import failed");
        inSync = false;
        scores.resize(vocab);
        double start = now();
        // Let the FFI bound activation memory per prompt window. The
        // runtime can submit more than 512 IDs when the context is long.
        check(ids.size() <= INT32_MAX &&
              rwkv_air_mlx_model_eval(handle, ids.data(), int32_t(ids.size()), scores.data()) == 0,
              "MLX prefill failed");
        double evaluated = now();
        auto next = model->state[(model->current + 1) % model->state.size()];
        check(rwkv_air_mlx_cache_read_slot(handle, 0, next.contents, stateBytes) == stateBytes,
              "MLX state export failed");
        model->commit(1);
        inSync = true;
        logits = Tensor1D::make(scores.data(), TensorDType::F32, scores.size());
        LOGI("METAL_HANDOFF n=%zu imported=%d eval_ms=%.3f export_ms=%.3f\n",
             ids.size(), int(importing), (evaluated-start)*1000, (now()-evaluated)*1000);
    }

    void loadDraft(const fs::path &root) {
        auto path = root / "rwkv7-0.1B-g1d-20260129-ctx8192-mlx-8bit";
        error_code error;
        if (!fs::is_directory(fs::symlink_status(path, error)) ||
            !matchesFile(path / "vocab.txt", "b6c67ac7567311a6bbe2b3fe9c65f219f9f62f35154fa6806e1807144733655d") ||
            !matchesFile(path / "config.json", "bebd25d3a9ee00e313508b3c0248f101dc59cfb5d811da98a8240b5e812508ca") ||
            !matchesFile(path / "model.safetensors.index.json", "d4b492cd1791306561acf22049ede152037076cbd1497398150570959c8c5749") ||
            !fs::is_regular_file(fs::symlink_status(path / "model.safetensors", error)) ||
            fs::file_size(path / "model.safetensors", error) != 180506930) return;
        try {
            auto candidate = make_unique<DraftModel>();
            candidate->load(path.c_str());
            draft = std::move(candidate);
        } catch (const exception &error) {
            LOGI("METAL_DRAFT unavailable: %s\n", error.what());
        }
    }
public:
    const bool speculative;
    int registeredId = -1;
    explicit MetalBackend(bool enabled) : automatic(true), hybrid(enabled || !TARGET_OS_IPHONE), useDraft(enabled), speculative(enabled) {}
    ~MetalBackend() {
        lock_guard<mutex> lock(modeMutex);
        auto it = modes.find(registeredId);
        if (it != modes.end() && it->second.owner == this) modes.erase(it);
    }
    bool is_available() override { return true; }
    int load_model(string path, void *) override {
        return guarded([&] {
            double started = now();
            check(!model && !prefill, "model already loaded");
            if (hybrid) loadPrefill(path);
            model = make_unique<Decoder>([NSString stringWithUTF8String:path.c_str()],
                [NSString stringWithUTF8String:shader], true, useDraft ? Decoder::maxWidth : 1, true,
                prefill.get(), borrowMatrix);
            if (hybrid) {
                const auto &w = model->weights;
                check(w.sharedBytes >= (2ULL << 30), "insufficient G1m weight sharing");
                LOGI("METAL_WEIGHTS shared=%zu owned=%zu matrices=%zu\n", w.sharedBytes, w.ownedBytes, w.sharedCount);
            }
            supported_batch_sizes.clear();
            for (int n = 1; n <= maxSlots; ++n) supported_batch_sizes.push_back(n);
            n_layers = layers;
            num_heads = 64;
            hidden_size = D;
            vocab_size = vocab;
            version = 7;
            if (automatic) {
                if (useDraft) {
                    const auto &root = draftCacheRoot();
                    check(!root.empty(), "Apple draft cache unavailable");
                    loadDraft(root);
                    check(bool(draft), "0.1B draft not available");
                }
                loadMs=(now()-started)*1000;
                recordLab(useDraft?2:1, -1, 0, 0, 0);
            }
            LOGI("METAL_LOAD auto=%d draft=%d hybrid=%d seconds=%.4f\n", int(automatic), int(bool(draft)), int(hybrid), now()-started);
        });
    }
    int release_model() override {
        discard();
        draft.reset();
        model.reset();
        prefill.reset();
        for (auto &slot : slots) Snapshot().swap(slot);
        inSync = false;
        return RWKV_SUCCESS;
    }
    int release() override { return release_model(); }

    void begin_generation(const vector<int> &ids) {
        discard();
        planner = {};
        if (!automatic || ids.empty()) return;
        guarded([&] {
            history = ids; pairStart = draft ? draft->compiledPairs() : 0; recordLab(useDraft?2:1,-2,0,0,0); promptTokens=0; promptMs=0; prefillPasses=0;
            if (draft) {
                try {
                    draft->reset(history, true);
                } catch (const exception &error) {
                    LOGI("METAL_DRAFT reset failed: %s\n", error.what());
                    disableDraft();
                }
            }
        });
    }
    void end_generation() {
        if (!history.empty()) {
            observe();
            recordLab(useDraft?2:1,draft?draft->calls:(useDraft?-3:0),planner.hits,planner.steps,draft?draft->decodeSeconds*1000:0);
            if (draft) {
                LOGI("METAL_DRAFT pairs=%d graph=%d calls=%d ms=%.3f\n",
                     draft->pairCalls, int(draft->pairGraph), draft->calls, draft->decodeSeconds*1000);
            }
            LOGI("METAL_AUTO steps=%d proposals=%d accepted=%d draft=%d\n",
                 planner.steps, planner.attempts, planner.hits, planner.predictions);
        }
        discard();
    }
    int eval(int id, Tensor1D &logits) override {
        return guarded([&] {
            check(model && id >= 0 && id < int(vocab), "invalid eval");
            publish(step(id), logits);
        });
    }
    int eval(vector<int> ids, Tensor1D &logits) override {
        return guarded([&] {
            discard();
            check(model && !ids.empty() && all_of(ids.begin(), ids.end(),
                [](int id) { return id >= 0 && id < int(vocab); }), "invalid prefill");
            double started = now();
            // Single-token cache priming also warms the actual decode path.
            ++prefillPasses; promptTokens+=ids.size();
            // Short turns run in one Metal command buffer. Long prompts use
            // the bounded MLX path, sharing the same immutable matrices.
            if (prefill && ids.size() > 256) {
                prefillMLX(ids, logits);
                promptMs+=(now()-started)*1000;
                return;
            }
            inSync = false;
            for (size_t i = 0; i < ids.size(); i += chunk)
                model->consume(ids.data() + i, min(chunk, ids.size() - i));
            publish(0, logits);
            promptMs+=(now()-started)*1000;
            LOGI("METAL_PREFILL n=%zu seconds=%.6f\n", ids.size(), now()-started);
        });
    }
    void consumePrompt(const vector<int> &ids) {
        check(model && !ids.empty() && all_of(ids.begin(), ids.end(),
              [](int id) { return id >= 0 && id < int(vocab); }), "invalid prefill");
        for (size_t i = 0; i < ids.size(); i += chunk)
            model->consume(ids.data() + i, min(chunk, ids.size() - i));
    }
    void save(Snapshot &to) {
        auto ptr = static_cast<const __fp16 *>(model->state[model->current].contents);
        to.assign(ptr, ptr + stateBytes / sizeof(__fp16));
    }
    void restore(const Snapshot &from) {
        inSync = false;
        if (from.empty()) model->reset();
        else memcpy(model->state[model->current].contents, from.data(), stateBytes);
    }
    // Preserve slot semantics if the user switches to multiple answers after
    // load. Use the scalar plan serially, with no draft or second weight copy.
    int eval_batch(vector<vector<int>> ids, Tensor1D &out) override {
        return guarded([&] {
            check(model && !ids.empty() && ids.size() <= maxSlots, "invalid batch");
            discard();
            inSync = false;
            scores.resize(ids.size() * vocab);
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i) restore(slots[i]);
                consumePrompt(ids[i]);
                auto ptr = static_cast<const __fp16 *>(model->logits.contents);
                copy_n(ptr, vocab, scores.begin() + i * vocab);
                if (ids.size() > 1) save(slots[i]);
            }
            if (ids.size() > 1) restore(slots[0]);
            out = Tensor1D::make(scores.data(), TensorDType::F32, scores.size());
        });
    }
    int get_state(any &value) override {
        return guarded([&] {
            check(bool(model), "missing model");
            auto ptr = static_cast<const __fp16 *>(model->state[model->current].contents);
            value = Snapshot(ptr, ptr + stateBytes / sizeof(__fp16));
        });
    }
    int set_state(any value) override {
        if (!value.has_value()) return zero_state();
        auto state = any_cast<Snapshot>(&value);
        if (!model || !state || state->size() * sizeof(__fp16) != stateBytes)
            return RWKV_ERROR_INVALID_PARAMETERS;
        discard();
        inSync = false;
        memcpy(model->state[model->current].contents, state->data(), stateBytes);
        return RWKV_SUCCESS;
    }
    int zero_state() override {
        if (!model) return RWKV_ERROR_MODEL;
        discard();
        inSync = false;
        model->reset();
        return RWKV_SUCCESS;
    }
    int get_state_on_batch_slot(int slot, any &value) override {
        if (slot == 0) return get_state(value);
        if (slot < 0 || slot >= maxSlots) return RWKV_ERROR_INVALID_PARAMETERS;
        return guarded([&] {
            if (slots[slot].empty()) value = Snapshot(stateBytes / sizeof(__fp16), 0);
            else value = slots[slot];
        });
    }
    int set_state_on_batch_slot(int slot, any value) override {
        if (slot == 0) return set_state(std::move(value));
        if (slot < 0 || slot >= maxSlots) return RWKV_ERROR_INVALID_PARAMETERS;
        if (!value.has_value()) return zero_state_on_batch_slot(slot);
        auto data = any_cast<Snapshot>(&value);
        if (!data || (!data->empty() && data->size() * sizeof(__fp16) != stateBytes))
            return RWKV_ERROR_INVALID_PARAMETERS;
        slots[slot] = std::move(*data);
        return RWKV_SUCCESS;
    }
    int zero_state_on_batch_slot(int slot) override {
        if (slot == 0) return zero_state();
        if (slot < 0 || slot >= maxSlots) return RWKV_ERROR_INVALID_PARAMETERS;
        slots[slot].clear();
        return RWKV_SUCCESS;
    }
};
} // namespace


namespace rwkvmobile {
void hybrid_begin(execution_provider *provider, const std::vector<int> &ids) {
    static_cast<MetalBackend *>(provider)->begin_generation(ids);
}
void hybrid_end(execution_provider *provider) {
    static_cast<MetalBackend *>(provider)->end_generation();
}
void register_metal_backend(execution_provider *provider, int model_id) {
    auto *metal = static_cast<MetalBackend *>(provider);
    lock_guard<mutex> lock(modeMutex);
    metal->registeredId = model_id;
    modes[model_id] = {metal, metal->speculative ? 2 : 1};
}
MetalProvider try_metal_backend(const std::string &path, bool speculative) {
    if (path.empty() || path.find('\0') != std::string::npos) return {};
    std::filesystem::path root(path);
    if (root.filename().empty()) root = root.parent_path();
    try {
        @autoreleasepool {
            bool modern = apple_w6::validate(root);
            if (!modern && (speculative || !TARGET_OS_IPHONE)) return {};
        }
    } catch (const std::exception &) {
        return {};
    }
    return MetalProvider(new MetalBackend(speculative),
        [](execution_provider *p) { delete static_cast<MetalBackend *>(p); });
}
} // namespace rwkvmobile

extern "C" __attribute__((used, visibility("default")))
int rwkvmobile_apple_q6_mode_v1(int model_id) {
    std::lock_guard<std::mutex> lock(modeMutex);
    auto it = modes.find(model_id);
    return it == modes.end() ? 0 : it->second.mode;
}

extern "C" __attribute__((used, visibility("default")))
const char *rwkvmobile_apple_q6_draft_cache_v1() {
    return draftCacheRoot().c_str();
}

namespace rwkvmobile::apple_metal {
namespace {
NSURL *loadMarker(bool create) {
    NSFileManager *manager = NSFileManager.defaultManager;
    NSURL *support = [manager URLForDirectory:NSApplicationSupportDirectory
                                    inDomain:NSUserDomainMask appropriateForURL:nil
                                      create:create error:nullptr];
    NSURL *folder = [support URLByAppendingPathComponent:@"RWKVChat" isDirectory:YES];
    if (!folder) return nil;
    if (create && ![manager createDirectoryAtURL:folder withIntermediateDirectories:YES
                                       attributes:nil error:nullptr]) return nil;
    return [folder URLByAppendingPathComponent:@"metal-load-v1"];
}

bool compatible(bool speculative) {
#if defined(__arm64__) && !TARGET_OS_SIMULATOR && !TARGET_OS_MACCATALYST && (TARGET_OS_IOS || TARGET_OS_OSX)
    if (std::getenv("RWKV_DISABLE_METAL_Q6")) return false;
    if (@available(iOS 18.0, macOS 15.0, *)) {
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        // The prefill kernels use SIMD-group matrix instructions.
        bool apple7 = [gpu supportsFamily:MTLGPUFamilyApple7];
#if TARGET_OS_IOS
        uint64_t available = os_proc_available_memory();
#else
        // macOS has no per-app iOS footprint limit. Respect the smaller of
        // the GPU's remaining working set and free + reclaimable host pages.
        vm_statistics64_data_t vm{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        mach_port_t host = mach_host_self();
        kern_return_t result = host_statistics64(host, HOST_VM_INFO64,
            reinterpret_cast<host_info64_t>(&vm), &count);
        mach_port_deallocate(mach_task_self(), host);
        if (result != KERN_SUCCESS) return false;
        uint64_t budget = gpu.recommendedMaxWorkingSetSize, used = gpu.currentAllocatedSize;
        if (used >= budget) return false;
        uint64_t pages = uint64_t(vm.free_count) + vm.inactive_count;
        uint64_t available = std::min<uint64_t>(budget - used, pages * vm_page_size);
#endif
        return eligible(apple7, available, speculative);
    }
#endif
    return false;
}
} // namespace

bool beginLoad(LoadGuard &guard, bool speculative) {
    @autoreleasepool {
        return compatible(speculative) && guard.begin(loadMarker(true).fileSystemRepresentation);
    }
}
} // namespace rwkvmobile::apple_metal

// Only the default respects an interrupted load. An explicit retry still
// needs to pass the same hardware, memory and model checks.
extern "C" __attribute__((used, visibility("default")))
int rwkvmobile_apple_q6_default_v1() {
    using namespace rwkvmobile::apple_metal;
    @autoreleasepool {
        return compatible(false) && LoadGuard::canStartAutomatically(loadMarker(false).fileSystemRepresentation);
    }
}
