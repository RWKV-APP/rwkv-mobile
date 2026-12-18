#include "sampler.h"
#include <mutex>
#include <cmath>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(_M_ARM64) || defined(__aarch64__)
#include <arm_neon.h>
#define RWKV_MOBILE_USE_NEON_TOPK_PREFILTER 1
#elif defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#define RWKV_MOBILE_USE_SSE_TOPK_PREFILTER 1
#endif

namespace rwkvmobile {

namespace {
#if defined(__ANDROID__) && defined(__aarch64__)
inline float32x4_t load_scores(const float* data) {
    return vld1q_f32(data);
}

inline float32x4_t load_scores(const half_float::half* data) {
    uint16x4_t bits;
    std::memcpy(&bits, data, sizeof(bits));
    return vcvt_f32_f16(vreinterpret_f16_u16(bits));
}

// One horizontal reduction per 32 scores. Inspect winning groups in order,
// keeping the first maximum, including ties, signed zero and a leading NaN.
template<class T>
int greedy_index(const T* data, size_t size) {
    size_t best = 0;
    float threshold = static_cast<float>(data[0]);
    size_t i = 0;
    for (; i + 32 <= size; i += 32) {
        const auto* p = data + i;
        const auto a = vmaxnmq_f32(load_scores(p),      load_scores(p + 4));
        const auto b = vmaxnmq_f32(load_scores(p + 8),  load_scores(p + 12));
        const auto c = vmaxnmq_f32(load_scores(p + 16), load_scores(p + 20));
        const auto d = vmaxnmq_f32(load_scores(p + 24), load_scores(p + 28));
        const auto values = vmaxnmq_f32(vmaxnmq_f32(a, b), vmaxnmq_f32(c, d));
        if (!(vmaxnmvq_f32(values) > threshold)) continue;
        for (size_t j = i; j < i + 32; ++j) {
            const float value = static_cast<float>(data[j]);
            if (value > threshold) {
                threshold = value;
                best = j;
            }
        }
    }
    for (; i < size; ++i) {
        const float value = static_cast<float>(data[i]);
        if (value > threshold) {
            threshold = value;
            best = i;
        }
    }
    return static_cast<int>(best);
}
#endif

#ifdef ANDROID
constexpr int kMaxSamplerThreads = 4;
#else
constexpr int kMaxSamplerThreads = 8;
#endif

inline void swap_sampler_heap_item(std::vector<int> &indices, std::vector<float> &values, int a, int b) {
    std::swap(indices[(size_t)a], indices[(size_t)b]);
    std::swap(values[(size_t)a], values[(size_t)b]);
}

void sift_up_min_heap(std::vector<int> &indices, std::vector<float> &values, int pos) {
    while (pos > 0) {
        int parent = (pos - 1) / 2;
        if (values[(size_t)parent] <= values[(size_t)pos]) {
            break;
        }
        swap_sampler_heap_item(indices, values, parent, pos);
        pos = parent;
    }
}

void sift_down_min_heap(std::vector<int> &indices, std::vector<float> &values, int pos, int count) {
    while (true) {
        int smallest = pos;
        int left = pos * 2 + 1;
        int right = left + 1;
        if (left < count && values[(size_t)left] < values[(size_t)smallest]) {
            smallest = left;
        }
        if (right < count && values[(size_t)right] < values[(size_t)smallest]) {
            smallest = right;
        }
        if (smallest == pos) {
            break;
        }
        swap_sampler_heap_item(indices, values, pos, smallest);
        pos = smallest;
    }
}

void sort_min_heap_desc(std::vector<int> &indices, std::vector<float> &values, int count) {
    for (int end = count - 1; end > 0; --end) {
        swap_sampler_heap_item(indices, values, 0, end);
        sift_down_min_heap(indices, values, 0, end);
    }
}
}

NucleusSampler::NucleusSampler() {
    _seed = std::random_device()();
    _generator.seed(_seed);

    _temperature = std::vector<float>(_max_batch_size, 1.0f);
    _top_k = std::vector<int>(_max_batch_size, 128);
    _top_p = std::vector<float>(_max_batch_size, 0.5f);
    _presence_penalty = std::vector<float>(_max_batch_size, 2.0f);
    _frequency_penalty = std::vector<float>(_max_batch_size, 0.2f);
    _penalty_decay = std::vector<float>(_max_batch_size, 0.996f);
}

void NucleusSampler::ensure_batch_capacity(int batch_size) {
    if (batch_size <= _max_batch_size) {
        return;
    }

    auto resize_with_last = [batch_size](auto &values, auto default_value) {
        const auto fill_value = values.empty() ? default_value : values.back();
        values.resize(batch_size, fill_value);
    };

    resize_with_last(_temperature, 1.0f);
    resize_with_last(_top_k, 128);
    resize_with_last(_top_p, 0.5f);
    resize_with_last(_presence_penalty, 2.0f);
    resize_with_last(_frequency_penalty, 0.2f);
    resize_with_last(_penalty_decay, 0.996f);

    _batch_index_buffer.resize(batch_size);
    _batch_probs_buffer.resize(batch_size);
    _max_batch_size = batch_size;
}

int NucleusSampler::sample(const Tensor1D & logits, const size_t size) {
    return sample(logits, size, _temperature[0], _top_k[0], _top_p[0], _index_buffer, _probs_buffer);
}

int NucleusSampler::sample(const Tensor1D & logits, const size_t size, float temperature, int top_k, float top_p) {
    return sample(logits, size, temperature, top_k, top_p, _index_buffer, _probs_buffer);
}

int NucleusSampler::sample(const Tensor1D & logits, const size_t size, float temperature, int top_k, float top_p, std::vector<int> &index_buffer, std::vector<float> &probs_buffer) {
    if (!logits.data_ptr) {
        return 0;
    }
    temperature = std::clamp(temperature, 0.1f, 5.f);
    if (size == 0) return 0;
    if (top_k <= 0 || (size_t)top_k > size) top_k = (int)size;

    if (top_k == 1 || std::fabs(top_p - 0.f) < 1e-4f) {
        if (logits.dtype == TensorDType::F16) {
            const auto* data = static_cast<const half_float::half*>(logits.data_ptr);
#if defined(__ANDROID__) && defined(__aarch64__)
            return greedy_index(data, size);
#elif defined(__aarch64__) || defined(_M_ARM64)
            float best = float(data[0]);
            size_t index = 0;
            size_t i = 1;
            for (; i + 4 <= size; i += 4) {
                uint16x4_t bits;
                std::memcpy(&bits, data + i, sizeof(bits));
                const float32x4_t values = vcvt_f32_f16(vreinterpret_f16_u16(bits));
                if (vmaxvq_u32(vcgtq_f32(values, vdupq_n_f32(best))) == 0) continue;
                float lanes[4];
                vst1q_f32(lanes, values);
                // Visit candidates in order to preserve the first maximum, including ties.
                for (size_t lane = 0; lane < 4; ++lane) {
                    if (lanes[lane] > best) {
                        best = lanes[lane];
                        index = i + lane;
                    }
                }
            }
            for (; i < size; ++i) {
                if (float(data[i]) > best) {
                    best = float(data[i]);
                    index = i;
                }
            }
            return static_cast<int>(index);
#else
            return std::max_element(data, data + size) - data;
#endif
        } else if (logits.dtype == TensorDType::F32) {
            const auto* data = static_cast<const float*>(logits.data_ptr);
#if defined(__ANDROID__) && defined(__aarch64__)
            return greedy_index(data, size);
#else
            size_t best = 0, i = 1;
#if defined(RWKV_MOBILE_USE_SSE_TOPK_PREFILTER) && (defined(_WIN32) || defined(__linux__))
            for (; i + 8 <= size; i += 8) {
                const auto threshold = _mm_set1_ps(data[best]);
                const auto lo = _mm_cmpgt_ps(_mm_loadu_ps(data + i), threshold);
                const auto hi = _mm_cmpgt_ps(_mm_loadu_ps(data + i + 4), threshold);
                if (!_mm_movemask_ps(_mm_or_ps(lo, hi))) continue;
                for (size_t j = i; j < i + 8; ++j) if (data[j] > data[best]) best = j;
            }
#endif
            for (; i < size; ++i) if (data[i] > data[best]) best = i;
            return static_cast<int>(best);
#endif
        } else {
            // TODO
            return 0;
        }
    }

    if ((int)index_buffer.size() < top_k) index_buffer.resize((size_t)top_k);
    if ((int)probs_buffer.size() < top_k) probs_buffer.resize((size_t)top_k);

    // Keep only top-k indices using reusable min-heap buffers.
    int heap_size = 0;
    auto push_logit = [&](float v, int index) {
        if (heap_size < top_k) {
            index_buffer[(size_t)heap_size] = index;
            probs_buffer[(size_t)heap_size] = v;
            sift_up_min_heap(index_buffer, probs_buffer, heap_size);
            heap_size++;
        } else if (v > probs_buffer[0]) {
            index_buffer[0] = index;
            probs_buffer[0] = v;
            sift_down_min_heap(index_buffer, probs_buffer, 0, heap_size);
        }
    };

    if (logits.dtype == TensorDType::F32) {
        const float *data = static_cast<const float*>(logits.data_ptr);
        size_t i = 0;
        for (; i < size && heap_size < top_k; ++i) {
            push_logit(data[i], (int)i);
        }
#if defined(RWKV_MOBILE_USE_NEON_TOPK_PREFILTER)
#if defined(__ANDROID__) && defined(__aarch64__)
        // The minimum of a full heap never decreases. Preselect lanes
        // against the old minimum, then visit candidates in original order.
        for (; i + 16 <= size; i += 16) {
            const auto floor = vdupq_n_f32(probs_buffer[0]);
            const auto a = vcgtq_f32(vld1q_f32(data + i), floor);
            const auto b = vcgtq_f32(vld1q_f32(data + i + 4), floor);
            const auto c = vcgtq_f32(vld1q_f32(data + i + 8), floor);
            const auto d = vcgtq_f32(vld1q_f32(data + i + 12), floor);
            const auto ab = vcombine_u16(vmovn_u32(a), vmovn_u32(b));
            const auto cd = vcombine_u16(vmovn_u32(c), vmovn_u32(d));
            const auto lanes = vcombine_u8(vmovn_u16(ab), vmovn_u16(cd));
            uint64_t hits = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(
                vreinterpretq_u16_u8(lanes), 4)), 0) & 0x1111111111111111ULL;
            while (hits) {
                const int offset = __builtin_ctzll(hits) / 4;
                push_logit(data[i + offset], int(i + offset));
                hits &= hits - 1;
            }
        }
#endif
        for (; i + 4 <= size; i += 4) {
            float32x4_t values = vld1q_f32(data + i);
            uint32x4_t mask = vcgtq_f32(values, vdupq_n_f32(probs_buffer[0]));
            if (vmaxvq_u32(mask) == 0) {
                continue;
            }
            const float v0 = vgetq_lane_f32(values, 0);
            const float v1 = vgetq_lane_f32(values, 1);
            const float v2 = vgetq_lane_f32(values, 2);
            const float v3 = vgetq_lane_f32(values, 3);
            if (v0 > probs_buffer[0]) push_logit(v0, (int)i);
            if (v1 > probs_buffer[0]) push_logit(v1, (int)i + 1);
            if (v2 > probs_buffer[0]) push_logit(v2, (int)i + 2);
            if (v3 > probs_buffer[0]) push_logit(v3, (int)i + 3);
        }
#elif defined(RWKV_MOBILE_USE_SSE_TOPK_PREFILTER)
        for (; i + 4 <= size; i += 4) {
            __m128 values = _mm_loadu_ps(data + i);
            __m128 threshold = _mm_set1_ps(probs_buffer[0]);
            int mask = _mm_movemask_ps(_mm_cmpgt_ps(values, threshold));
            if (mask == 0) {
                continue;
            }
            alignas(16) float lanes[4];
            _mm_store_ps(lanes, values);
            if (lanes[0] > probs_buffer[0]) push_logit(lanes[0], (int)i);
            if (lanes[1] > probs_buffer[0]) push_logit(lanes[1], (int)i + 1);
            if (lanes[2] > probs_buffer[0]) push_logit(lanes[2], (int)i + 2);
            if (lanes[3] > probs_buffer[0]) push_logit(lanes[3], (int)i + 3);
        }
#endif
        for (; i < size; ++i) {
            push_logit(data[i], (int)i);
        }
    } else if (logits.dtype == TensorDType::F16) {
        const half_float::half *data = static_cast<const half_float::half*>(logits.data_ptr);
        size_t i = 0;
#if defined(__ANDROID__) && defined(__aarch64__)
        for (; i < size && heap_size < top_k; ++i) push_logit(float(data[i]), int(i));
        // Compare in FP32 to match the heap. The minimum cannot decrease once
        // the heap is full, so a group with no contenders is safe to skip.
        for (; i + 8 <= size; i += 8) {
            uint16x8_t bits;
            std::memcpy(&bits, data + i, sizeof(bits));
            const auto lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(bits)));
            const auto hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(bits)));
            const auto floor = vdupq_n_f32(probs_buffer[0]);
            if (!vmaxvq_u32(vorrq_u32(vcgtq_f32(lo, floor), vcgtq_f32(hi, floor)))) continue;
            for (size_t j = i; j < i + 8; ++j) push_logit(float(data[j]), int(j));
        }
#endif
        for (; i < size; ++i) {
            push_logit((float)data[i], (int)i);
        }
    } else {
        for (size_t i = 0; i < size; ++i) {
            push_logit(tensor1d_get_f32(logits, i), (int)i);
        }
    }
    sort_min_heap_desc(index_buffer, probs_buffer, heap_size);

    // softmax on top-k only
    float sum = 0.0f;
    const float max_logit = probs_buffer[0];
    for (int k = 0; k < heap_size; ++k) {
        probs_buffer[k] = std::exp((probs_buffer[k] - max_logit) / temperature);
        sum += probs_buffer[k];
    }

    // top-p
    float cumsum = 0.0f;
    int len = heap_size;
    for (int k = 0; k < heap_size; ++k) {
        probs_buffer[k] /= sum;
        cumsum += probs_buffer[k];
        if (cumsum >= top_p) {
            len = k + 1;
            break;
        }
    }

    // random choice
    float random_value;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        random_value = cumsum * (_generator() - _generator.min()) / (_generator.max() - _generator.min());
    }

    int ret = index_buffer[0];
    cumsum = 0;
    for (int i = 0; i < len; i++) {
        cumsum += probs_buffer[i];
        if (cumsum >= random_value) {
            ret = index_buffer[i];
            break;
        }
    }
    return ret;
}

std::vector<int> NucleusSampler::sample_batch(const Tensor1D & logits, const size_t sampling_size, const size_t hstep, int batch_size) {
    return sample_batch(logits, sampling_size, hstep, batch_size, _temperature, _top_k, _top_p);
}

std::vector<int> NucleusSampler::sample_batch(const Tensor1D & logits, const size_t sampling_size, const size_t hstep, int batch_size, std::vector<float> temperature, std::vector<int> top_k, std::vector<float> top_p) {
    ensure_batch_capacity(batch_size);

    std::vector<int> ret(batch_size);

    if ((int)temperature.size() < batch_size) {
        temperature.resize(batch_size, temperature.empty() ? 1.0f : temperature.back());
    }

    if ((int)top_k.size() < batch_size) {
        top_k.resize(batch_size, top_k.empty() ? 128 : top_k.back());
    }

    if ((int)top_p.size() < batch_size) {
        top_p.resize(batch_size, top_p.empty() ? 0.5f : top_p.back());
    }

    if (_batch_index_buffer.size() < batch_size) {
        _batch_index_buffer.resize(batch_size);
    }
    if (_batch_probs_buffer.size() < batch_size) {
        _batch_probs_buffer.resize(batch_size);
    }

    int sampler_threads = batch_size;
#ifdef _OPENMP
    sampler_threads = std::max(1, std::min({batch_size, kMaxSamplerThreads, omp_get_max_threads()}));
#endif

    #pragma omp parallel for num_threads(sampler_threads)
    for (int i = 0; i < batch_size; i++) {
        Tensor1D view = tensor1d_subview(logits, (size_t)i * hstep, sampling_size);
        ret[i] = sample(view, sampling_size, temperature[i], top_k[i], top_p[i], _batch_index_buffer[i], _batch_probs_buffer[i]);
    }
    return ret;
}

void NucleusSampler::set_seed(int32_t seed) {
    _seed = seed;
    _generator.seed(_seed);
}

int NucleusSampler::get_seed() {
    return _seed;
}

void NucleusSampler::update_occurences(int token) {
    if (_occurences.find(token) == _occurences.end()) {
        _occurences[token] = 0;
    }
    _occurences[token] += 1.0f;
}

bool NucleusSampler::prepare_device_sample(size_t size, DeviceSampleParameters &parameters) {
    if (!_token_banned.empty() || size <= 1 || _top_k[0] <= 1 || _top_k[0] > 256 ||
        (size_t)_top_k[0] > size || !std::isfinite(_temperature[0]) ||
        !std::isfinite(_top_p[0]) || _top_p[0] <= 0.0001f || _top_p[0] > 1.0f) return false;
    parameters.temperature = _temperature[0];
    parameters.top_k = _top_k[0];
    parameters.top_p = _top_p[0];
    parameters.bias_ids.clear();
    parameters.biases.clear();
    if (_presence_penalty[0] > 0 && _frequency_penalty[0] > 0 && _penalty_decay[0] > 0) {
        for (const auto &[id, count] : _occurences) {
            if (id < 0 || (size_t)id >= size) continue;
            const float bias = -(_frequency_penalty[0] * count + _presence_penalty[0]);
            if (!std::isfinite(bias)) return false;
            parameters.bias_ids.push_back(id);
            parameters.biases.push_back(bias);
        }
    }
    // Only the unchanged CPU sampler consumes the real random generator.
    std::lock_guard<std::mutex> lock(_mutex);
    auto peek = _generator;
    parameters.random_draw = static_cast<uint32_t>(peek());
    return true;
}

void NucleusSampler::apply_penalties(Tensor1D & logits, const size_t size, std::map<int, float> &occurences, std::vector<int> token_banned, float presence_penalty, float frequency_penalty, float penalty_decay) {
    if (!logits.data_ptr) {
        return;
    }
    for (auto &[id, occurence] : occurences) {
        if (id >= size) {
            continue;
        }
        tensor1d_add_bias(logits, (size_t)id, -(frequency_penalty * occurence + presence_penalty));
        occurences[id] *= penalty_decay;
    }

    for (auto &token : token_banned) {
        if (token >= size) {
            continue;
        }
        tensor1d_set_f32(logits, (size_t)token, -std::numeric_limits<float>::infinity());
    }
}

void NucleusSampler::apply_penalties(Tensor1D & logits, const size_t size) {
    if (_presence_penalty[0] > 0.0f && _frequency_penalty[0] > 0.0f && _penalty_decay[0] > 0.0f) {
        apply_penalties(logits, size, _occurences, _token_banned, _presence_penalty[0], _frequency_penalty[0], _penalty_decay[0]);
    }
}

std::vector<int> NucleusSampler::sample_topk_greedy(const Tensor1D & logits, const size_t size, int top_k) {
    if (!logits.data_ptr) {
        return std::vector<int>();
    }
    if (size == 0) return std::vector<int>();
    if (top_k <= 0 || (size_t)top_k > size) top_k = (int)size;

    // Keep only top-k indices using a min-heap (convert only scalars as needed).
    struct Item { float v; int i; };
    std::vector<Item> heap;
    heap.reserve((size_t)top_k);
    for (size_t i = 0; i < size; ++i) {
        const float v = tensor1d_get_f32(logits, i);
        if ((int)heap.size() < top_k) {
            heap.push_back({v, (int)i});
            if ((int)heap.size() == top_k) {
                std::make_heap(heap.begin(), heap.end(), [](const Item& a, const Item& b){ return a.v > b.v; }); // min-heap
            }
        } else if (v > heap.front().v) {
            std::pop_heap(heap.begin(), heap.end(), [](const Item& a, const Item& b){ return a.v > b.v; });
            heap.back() = {v, (int)i};
            std::push_heap(heap.begin(), heap.end(), [](const Item& a, const Item& b){ return a.v > b.v; });
        }
    }
    std::sort(heap.begin(), heap.end(), [](const Item& a, const Item& b){ return a.v > b.v; }); // desc by logit

    std::vector<int> ret;
    ret.reserve((size_t)top_k);
    for (int i = 0; i < top_k; i++) {
        ret.push_back(heap[i].i);
    }
    return ret;
}

}
