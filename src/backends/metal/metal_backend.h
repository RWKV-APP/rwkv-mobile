#pragma once
#include "backend.h"
#include <functional>

namespace rwkvmobile {
using MetalProvider = std::unique_ptr<execution_provider, std::function<void(execution_provider *)>>;
MetalProvider try_metal_backend(const std::string &path, bool speculative = false);
#ifdef RWKV_IOS_HYBRID
void hybrid_begin(execution_provider *provider, const std::vector<int> &ids);
void hybrid_end(execution_provider *provider);
#endif
void register_metal_backend(execution_provider *provider, int model_id);
} // namespace rwkvmobile
