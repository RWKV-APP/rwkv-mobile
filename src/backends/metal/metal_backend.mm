#include "metal_backend.h"
#include "metal_core.hpp"
#include "logger.h"
#include <filesystem>
#include <mutex>
#include <unordered_map>
#include <CommonCrypto/CommonDigest.h>

namespace {
constexpr char shader[] =
#include "metal_shader.inc"
;
using namespace rwkvmobile;

// The UI reads actual loaded modes, including MLX fallback. Never enable
// speculation process-wide. Different models can have different policies.
struct ActiveMode { const void *owner; int mode; };
mutex modeMutex;
unordered_map<int, ActiveMode> modes;

class MetalBackend final : public execution_provider {
    using Snapshot = vector<__fp16>;
    unique_ptr<Decoder> model;
    vector<float> scores;
    vector<int> history;
    int pending = -1;
    int cooldown = 0;
    static constexpr int maxSlots = phone ? 4 : 16;
    Snapshot slots[maxSlots];
    void invalidate() {
        history.clear();
        pending = -1;
        cooldown = 0;
    }
    // Exact suffix lookup from this stream only. Bound both memory and search.
    // Skip weak matches: on a miss a paired projection costs more than one row.
    int propose() {
        if (cooldown > 0) { --cooldown; return -1; }
        constexpr size_t context = 4;
        if (history.size() <= context) return -1;
        auto end = history.end();
        for (auto it = end - 1; it >= history.begin() + context; --it) {
            if (equal(it - context, it, end - context)) return *it;
        }
        return -1;
    }
    void remember(int id) {
        if (history.size() == 1024) history.erase(history.begin(), history.begin() + 256);
        history.push_back(id);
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
        if (from.empty()) model->reset();
        else memcpy(model->state[model->current].contents, from.data(), stateBytes);
    }
    template<class F> int guarded(F op) {
        @autoreleasepool {
            try {
                op();
                return RWKV_SUCCESS;
            } catch (const exception &e) {
                LOGE("RWKV Metal: %s\n", e.what());
                return RWKV_ERROR_EVAL;
            }
        }
    }
    void publish(Tensor1D &out, size_t row = 0) {
        auto first = static_cast<const __fp16 *>(model->logits.contents);
        first += row * vocab;
        scores.assign(first, first + vocab);
        out = Tensor1D::make(scores.data(), TensorDType::F32, vocab);
    }
public:
    const bool speculative;
    int registeredId = -1;
    explicit MetalBackend(bool enabled) : speculative(enabled) {}
    ~MetalBackend() {
        lock_guard<mutex> lock(modeMutex);
        auto it = modes.find(registeredId);
        if (it != modes.end() && it->second.owner == this) modes.erase(it);
    }
    // Preserve slot semantics if the user switches to multiple answers after
    // load. Use the scalar plan serially, with no draft or second weight copy.
    int eval_batch(vector<vector<int>> ids, Tensor1D &out) override {
        return guarded([&] {
            check(model && !ids.empty() && ids.size() <= maxSlots, "invalid batch");
            invalidate();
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
    bool is_available() override { return true; }
    int load_model(string path, void *) override {
        return guarded([&] {
            check(!model, "already loaded");
            model = make_unique<Decoder>([NSString stringWithUTF8String:path.c_str()],
                                         [NSString stringWithUTF8String:shader], speculative);
            supported_batch_sizes.clear();
            for (int n = 1; n <= maxSlots; ++n) supported_batch_sizes.push_back(n);
            n_layers = layers;
            num_heads = 64;
            hidden_size = D;
            vocab_size = vocab;
            version = 7;
            LOGI("Apple Metal Q6 active (speculative=%d)\n", int(speculative));
        });
    }
    int release_model() override {
        model.reset();
        invalidate();
        for (auto &slot : slots) Snapshot().swap(slot);
        return RWKV_SUCCESS;
    }
    int eval(int id, Tensor1D &out) override {
        return guarded([&] {
            check(model && id >= 0 && id < int(vocab), "invalid token or unloaded model");
            // The runtime has already sampled id from the target distribution.
            // Never sample from a draft, change penalties or consume extra RNG.
            if (speculative) {
                remember(id);
                const int predicted = exchange(pending, -1);
                if (predicted == id) {
                    model->advance();
                    publish(out, 1);
                    return;
                }
                if (predicted != -1) cooldown = 6;
                const int next = propose();
                if (next >= 0) {
                    model->verifyPair(id, next);
                    pending = next;
                    publish(out);
                    return;
                }
            }
            model->consume(&id, 1);
            publish(out);
        });
    }
    int eval(vector<int> ids, Tensor1D &out) override {
        return guarded([&] {
            pending = -1;
            consumePrompt(ids);
            if (speculative)
                for (auto id : ids) remember(id);
            publish(out);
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
        invalidate();
        restore(*state);
        return RWKV_SUCCESS;
    }
    int zero_state() override {
        if (!model) return RWKV_ERROR_MODEL;
        invalidate();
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
            apple_w6::validate(root);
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
