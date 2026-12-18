#pragma once
#include "ggml.h"
#include <cstring>
#include <vector>

// CPU RWKV7 only. Bind at graph construction, then use the stable, context-owned
// descriptor even if llama.cpp reuses a graph. A request can deactivate it.
struct PrefixRows {
    struct Layer {
        std::vector<float> shift, recurrent;
        int seen_shift = 0, seen_recurrent = 0;
    };
    std::vector<Layer> layers;
    int width = 0;
    static PrefixRows *& binding() {
        static thread_local PrefixRows * instance = nullptr;
        return instance;
    }
    struct Scope {
        PrefixRows * old;
        explicit Scope(PrefixRows * b) : old(binding()) { binding() = b; }
        ~Scope() { binding() = old; }
    };
    static void mark(ggml_tensor * op, int layer, int width, int seqs) {
        auto * self = binding();
        if (!self || seqs != 1 || width < 2 || width > 4) return;
        static_assert(sizeof(op->op_params) >= 24, "descriptor too small");
        op->op_params[2] = 0x25524b56;
        op->op_params[3] = layer;
        std::memcpy(op->op_params+4,&self,sizeof(self));
    }
    static Layer * get(const ggml_tensor * op, int width) {
        if (op->op_params[2] != 0x25524b56) return nullptr;
        PrefixRows * self = nullptr;
        std::memcpy(&self,op->op_params+4,sizeof(self));
        size_t layer = (size_t)op->op_params[3];
        if (!self || self->width != width || width < 2 || layer >= self->layers.size()) return nullptr;
        return &self->layers[layer];
    }
};
