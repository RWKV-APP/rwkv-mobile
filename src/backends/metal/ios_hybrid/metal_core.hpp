#pragma once
#include <unordered_set>
#include "weight_layout.hpp"
#import <TargetConditionals.h>
// Shared by the standalone verifier and the opt-in Apple runtime provider.
#ifdef RWKV_METAL_MLX_DRAFT
#include "hybrid_ffi.h"
#include <memory>
#endif
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <sys/resource.h>
#include <vector>

namespace {
using namespace std;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
constexpr size_t chunk = 512;
// Narrow output tiles leave room for more input rows in registers.
// Capacities bound scratch memory independently of the maximum input length.
struct PromptShape { size_t rows, capacity; };
constexpr array<PromptShape, 5> promptShapes{{
    {32, 32}, {48, 48}, {80, 160}, {112, 224}, {128, chunk}
}};
constexpr size_t D = 2560, layers = 32, vocab = 65536, stateBytes = 2 * layers * D * 66;

void check(bool ok, const string &msg) {
    if (!ok)
        throw runtime_error(msg);
}
double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
string digest(const void *p, size_t bytes) {
    unsigned char hash[32];
    CC_SHA256(p, static_cast<CC_LONG>(bytes), hash);
    char hex[65];
    for (size_t i = 0; i < sizeof(hash); ++i)
        snprintf(hex + i * 2, 3, "%02x", hash[i]);
    return hex;
}

// A provider can supply an immutable matrix backed by its live MLX model.
// Never alter a borrowed tensor during layout conversion.
using MatrixView = Buffer (*)(void *, const char *, int64_t, int64_t, bool);
struct Weights {
    size_t sharedBytes = 0, ownedBytes = 0, sharedCount = 0;
    map<string, Buffer> buffers;
    map<string, vector<size_t>> shapes;

    Buffer get(const string &name, vector<size_t> shape = {D}, bool packed = false) const {
        auto it = shapes.find(name);
        check(it != shapes.end() && it->second == shape, "unexpected tensor " + name);
        auto buf = buffers.at(name);
        size_t count = 1;
        for (auto dim : shape)
            count *= dim;
        check(buf.length == (packed ? 4 : 2) * count, "incorrect tensor width " + name);
        return buf;
    }

    // Each 6-byte packet encodes eight adjacent input channels. Interleave
    // 32 output rows within a slab, leaving the original files and all
    // scale/bias tensors untouched. One 240 KiB scratch slab per conversion.
    static constexpr size_t blockRows = 32;
    bool blocked = false;
    double packSeconds = 0;
    int converted = 0;
    void interleave(Buffer w) {
        constexpr size_t rows = blockRows, bytes = 6, width = 4 * D / 8;
        check(w.length == D * width * bytes, "bad FFN layout");
        double start = now();
        vector<uint8_t> slab(rows * bytes * width);
        auto data = static_cast<uint8_t *>(w.contents);
        for (size_t row = 0; row < D; row += rows) {
            auto dst = data + row * width * bytes;
            memcpy(slab.data(), dst, slab.size());
            for (size_t k = 0; k < width; ++k)
                for (size_t r = 0; r < rows; ++r)
                    memcpy(dst + (k * rows + r) * bytes, slab.data() + (r * width + k) * bytes, bytes);
        }
        ++converted;
        packSeconds += now() - start;
    }

    void read(id<MTLDevice> device, NSString *root, void *owner, MatrixView view, bool proposal=false) {
        const std::filesystem::path dir(root.fileSystemRepresentation);
        const auto files = proposal ? std::set<string>{"model.safetensors"}
                                    : apple_w6::shards(dir, apple_w6::index(dir));
        for (const auto &name : files)
            @autoreleasepool {
                NSString *file = [root stringByAppendingPathComponent:[NSString stringWithUTF8String:name.c_str()]];
                // Read each tensor directly into its final shared allocation. Mapping
                // an entire shard while copying the weights doubles that shard's RSS.
                ifstream input(file.fileSystemRepresentation, ios::binary | ios::ate);
                check(input && input.tellg() >= 8, "missing or truncated shard");
                const uint64_t bytes = input.tellg();
                input.seekg(0);
                uint64_t header = 0;
                input.read(reinterpret_cast<char *>(&header), sizeof(header));
                check(input && header <= bytes - 8 && header <= 32 * 1024 * 1024, "bad header length");
                NSMutableData *metadata = [NSMutableData dataWithLength:header];
                input.read(reinterpret_cast<char *>(metadata.mutableBytes), header);
                check(input.good(), "truncated metadata");
                NSDictionary *spec = [NSJSONSerialization JSONObjectWithData:metadata options:0 error:nil];
                check([spec isKindOfClass:NSDictionary.class], "invalid header");
                for (NSString *key in spec) {
                    if ([key isEqualToString:@"__metadata__"])
                        continue;
                    string name(key.UTF8String);
                    NSDictionary *desc = spec[key];
                    check([desc isKindOfClass:NSDictionary.class], "not a tensor " + name);
                    NSArray *range = desc[@"data_offsets"];
                    NSArray *shape = desc[@"shape"];
                    check([range isKindOfClass:NSArray.class] && [shape isKindOfClass:NSArray.class],
                          "bad tensor metadata " + name);
                    bool packed = [desc[@"dtype"] isEqual:@"U32"];
                    check(packed || [desc[@"dtype"] isEqual:(proposal ? @"F16" : @"BF16")], "bad type " + name);
                    check(name.size() == [key lengthOfBytesUsingEncoding:NSUTF8StringEncoding],
                          "invalid tensor name");
                    if (packed)
                        check([key hasSuffix:@".weight"], "unexpected packed vector");
                    check(shape.count && range.count == 2 && !buffers.count(name), "bad entry " + name);
                    size_t start = [range[0] unsignedLongLongValue], end = [range[1] unsignedLongLongValue];
                    check(end > start && end <= bytes - 8 - header, "bad bounds " + name);
                    size_t size = packed ? 4 : 2;
                    for (NSNumber *dim in shape) {
                        size_t value = dim.unsignedLongLongValue;
                        check(value && size <= (end - start) / value, "bad shape " + name);
                        shapes[name].push_back(value);
                        size *= value;
                    }
                    check(size == end - start, "size mismatch " + name);
                    if (view && owner && !blocked && shape.count == 2) {
                        Buffer alias = view(owner, name.c_str(), shapes[name][0], shapes[name][1], packed);
                        if (alias && alias.device.registryID == device.registryID && alias.length == size &&
                            alias.storageMode == MTLStorageModeShared) {
                            buffers.emplace(name, alias);
                            sharedBytes += size;
                            ++sharedCount;
                            continue;
                        }
                    }
                    // Fail before allocating a second large weight set when sharing is unavailable.
                    constexpr size_t privateBudget = 384ULL << 20;
                    // An unshared single-token target is the sole owner of its weights.
                    const size_t limit = (owner || proposal) ? privateBudget : (2600ULL << 20);
                    check(ownedBytes <= limit && size <= limit - ownedBytes, "excess private model storage");
                    ownedBytes += size;
                    Buffer buf = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
                    check(buf != nil, "allocation failed " + name);
                    input.seekg(8 + header + start);
                    input.read(static_cast<char *>(buf.contents), size);
                    check(input.good(), "incomplete tensor " + name);
                    if (!packed && !proposal) {
                        auto dst = static_cast<uint8_t *>(buf.contents);
                        for (size_t j = 0; j < size; j += 2) {
                            uint32_t bits = (uint32_t(dst[j]) << 16) | (uint32_t(dst[j + 1]) << 24);
                            float value;
                            memcpy(&value, &bits, 4);
                            __fp16 half = value;
                            memcpy(dst + j, &half, sizeof(half));
                        }
                    }
                    if (blocked && packed && [key hasSuffix:@".ffn.value.weight"])
                        interleave(buf);
                    buffers.emplace(name, buf);
                }
            }
    }
};

// Bind all non-state buffers and projection dimensions before the timed loop.
struct Binding {
    Buffer fixed;
    size_t offset;
    // Nonzero only on the final block's last tile, in bytes per row.
    size_t tailStride = 0;
    int slot;
    Binding(Buffer b) : fixed(b), offset(0), slot(-1) {}
    Binding(int slot, size_t offset) : fixed(nil), offset(offset), slot(slot) {}
};
struct Dispatch {
    Pipeline pipeline;
    vector<Binding> bindings;
    size_t groups, width;
    bool tiled;
#ifdef RWKV_PROFILE_KERNELS
    string name;
#endif
};

struct DecodeReplay {
    // schedule, state and weights own these resources until the GPU finishes.
    using ResourceList = vector<__unsafe_unretained id<MTLResource>>;
    id<MTLIndirectCommandBuffer> replay[2][5] = {};
    ResourceList readers[2], readWrite[2];
    bool enableReplay = getenv("RWKV_DISABLE_METAL_REPLAY") == nullptr;

    template<class Slots>
    void prepareReplay(id<MTLDevice> device, const Weights &weights, const Slots &state,
                       const vector<Dispatch> &ops, int program) {
        check(state.size() <= 5 && unsigned(program) < 2 && !ops.empty(), "invalid replay schedule");
        const int lane = program;
        auto descriptor = [MTLIndirectCommandBufferDescriptor new];
        descriptor.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        descriptor.inheritBuffers = NO;
        descriptor.inheritPipelineState = NO;
        descriptor.maxKernelBufferBindCount = 16;
        unordered_set<void *> immutable, seen;
        for (const auto &entry : weights.buffers)
            immutable.insert((__bridge void *)entry.second);
        // Each program declares only the resources it binds, once across all state slots.
        for (size_t stateSlot = 0; stateSlot < state.size(); ++stateSlot) {
            auto buf = [device newIndirectCommandBufferWithDescriptor:descriptor
                                                  maxCommandCount:ops.size()
                                                          options:MTLResourceStorageModeShared];
            if (!buf) {
                replay[lane][0] = nil;
                enableReplay = false;
                return;
            }
            replay[lane][stateSlot] = buf;
            NSUInteger command = 0;
            for (const auto &op : ops) {
                check(op.bindings.size() <= descriptor.maxKernelBufferBindCount, "too many replay bindings");
                auto step = [buf indirectComputeCommandAtIndex:command++];
                // The indirect command type is concurrent. Each projection
                // must finish before the next consumer reads its buffers.
                [step setBarrier];
                [step setComputePipelineState:op.pipeline];
                NSUInteger index = 0;
                for (const auto &b : op.bindings) {
                    Buffer mem = b.slot < 0 ? b.fixed : state[(stateSlot + b.slot) % state.size()];
                    auto ptr = (__bridge void *)mem;
                    if (seen.insert(ptr).second)
                        (immutable.count(ptr) ? readers[lane] : readWrite[lane]).push_back(mem);
                    [step setKernelBuffer:mem offset:b.offset atIndex:index++];
                }
                [step concurrentDispatchThreadgroups:MTLSizeMake(op.groups, 1, 1)
                               threadsPerThreadgroup:MTLSizeMake(op.width, 1, 1)];
            }
        }
    }

    Pipeline indirectPipeline(id<MTLDevice> device, id<MTLFunction> fn) {
        NSError *error = nil;
        auto descriptor = [MTLComputePipelineDescriptor new];
        descriptor.computeFunction = fn;
        descriptor.supportIndirectCommandBuffers = YES;
        auto p = [device newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone
                                                   reflection:nullptr error:&error];
        if (!p) enableReplay = false;
        return p;
    }
    void replayProgram(id<MTLComputeCommandEncoder> encoder, size_t lane, size_t slot, size_t count) {
        [encoder useResources:readers[lane].data() count:readers[lane].size() usage:MTLResourceUsageRead];
        [encoder useResources:readWrite[lane].data() count:readWrite[lane].size()
                        usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [encoder executeCommandsInBuffer:replay[lane][slot] withRange:NSMakeRange(0, count)];
    }
};

struct Decoder : DecodeReplay {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    Weights weights;
    bool mlxMath = false;
    static constexpr int maxWidth = 4, prefillProgram = maxWidth;
    vector<Dispatch> schedule[maxWidth + promptShapes.size()];
    Buffer tokens, logits;
    vector<Buffer> state;
    int width;
    int current = 0;
    double gpuSeconds = 0;

    Buffer alloc(size_t count) {
        Buffer b = [device newBufferWithLength:count * 2 options:MTLResourceStorageModeShared];
        check(b != nil, "scratch allocation failed");
        return b;
    }

    Decoder(NSString *dir, NSString *source, bool prefill, int requestedWidth, bool embedded = false,
            void *owner = nullptr, MatrixView view = nullptr) : width(requestedWidth) {
        check(queue != nil && device.hasUnifiedMemory, "unified memory Metal GPU required");
        cout << "GPU " << device.name.UTF8String << endl;
        NSData *cfg = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"config.json"]];
        check(cfg != nil, "missing model configuration");
        NSDictionary *config = [NSJSONSerialization JSONObjectWithData:cfg options:0 error:nil];
        check([config isKindOfClass:NSDictionary.class] && [config[@"model_type"] isEqual:@"rwkv7"] &&
                  [config[@"hidden_size"] intValue] == D &&
                  [config[@"num_hidden_layers"] intValue] == layers && [config[@"head_dim"] intValue] == 64 &&
                  [config[@"vocab_size"] intValue] == vocab &&
                  [config[@"intermediate_size"] intValue] == 4 * D &&
                  [config[@"quantization"][@"bits"] intValue] == 6 &&
                  [config[@"quantization"][@"group_size"] intValue] == 64 &&
                  [config[@"quantization"][@"mode"] isEqual:@"affine"],
              "unsupported model configuration");
        const char *layout = getenv("RWKV_METAL_INTERLEAVE");
        weights.blocked = embedded ? !owner : layout && string(layout) == "1";
        enableReplay = enableReplay && [device supportsFamily:MTLGPUFamilyApple7];
        if (embedded) mlxMath = true;
        else if (const char *math = getenv("RWKV_METAL_MLX_MATH")) {
            check(string(math) == "0" || string(math) == "1", "MLX math must be 0 or 1");
            mlxMath = string(math) == "1";
        }
        if (mlxMath) cout << "MLX_MATH 1" << endl;
        weights.read(device, dir, owner, view);
        if (weights.blocked) {
            check(weights.converted == layers, "incomplete FFN conversion");
            cout << "PACK " << weights.packSeconds << " " << weights.converted << endl;
        }
        tokens = alloc(2 * chunk);
        check(width >= 1 && width <= maxWidth, "invalid verification width");
        // The optional tiled language head broadcasts the final hidden row
        // into one 8-row SIMD matrix. Only the first row is read.
        logits = alloc(vocab * (prefill && mlxMath ? 8 : width));
        // Single-row kernels still bind the second shift and WKV pointers.
        state.resize(width > 2 ? maxWidth + 1 : 3);
        for (auto &s : state)
            s = alloc(stateBytes / 2);
        reset();
        NSString *code = embedded ? source : [NSString stringWithContentsOfFile:source encoding:NSUTF8StringEncoding error:nil];
        check(code != nil, "shader source missing");
        for (int i = 1; i <= width; ++i)
            build(code, i);
        if (enableReplay) prepareReplay(device, weights, state, schedule[0], 0);
        if (enableReplay && width >= 2) prepareReplay(device, weights, state, schedule[1], 1);
        if (prefill) {
            for (size_t i = 0; i < promptShapes.size(); ++i)
                build(code, promptShapes[i].capacity, prefillProgram + i);
        }
    }

    void build(NSString *code, size_t nt, size_t plan = 0) {
        const bool batch = plan >= prefillProgram;
        const size_t tileRows = batch ? promptShapes[plan - prefillProgram].rows : 32;
        auto &program = schedule[batch ? plan : nt - 1];
        constexpr size_t ffnRows = TARGET_OS_IPHONE ? 8 : 4;
        constexpr size_t ffnGroup = TARGET_OS_IPHONE ? 64 : 32;
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        // Fast math can reassociate reductions differently for different NT values.
        // A rejected draft must not perturb the next step.
        if (@available(iOS 18, *)) { opts.mathMode = MTLMathModeSafe; } else { throw runtime_error("iOS 18 required"); }
        opts.preprocessorMacros = @{@"MLX_MATH" : @(mlxMath ? 1 : 0),
                                    @"NT" : @(batch ? 1 : nt), @"PREFILL" : @(batch ? 1 : 0), @"TILE" : @(tileRows),
                                    @"FFN_ROWS" : @(ffnRows), @"INTERLEAVE" : @(weights.blocked ? Weights::blockRows : 0)};
        auto lib = [device newLibraryWithSource:code options:opts error:&err];
        if (!lib)
            throw runtime_error(err.localizedDescription.UTF8String);
        map<string, Pipeline> pipelines;
        auto emit = [&](string name, size_t threads, initializer_list<Binding> args, size_t width = 128) {
            auto &p = pipelines[name];
            if (!p) {
                auto fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
                check(fn != nil, "missing kernel " + name);
                NSError *error = nil;
                if (!batch && nt <= 2 && enableReplay) {
                    p = indirectPipeline(device, fn);
                }
                if (!p) {
                    p = [device newComputePipelineStateWithFunction:fn error:&error];
                }
                if (!p)
                    throw runtime_error(error.localizedDescription.UTF8String);
                check(p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= width,
                      "unsupported SIMD shape " + name);
            }
            check(threads % width == 0, "invalid dispatch " + name);
            bool tiled = batch && name != "recurrent" && name != "lastNorm" && name != "project";
            size_t divisor = tiled ? nt / tileRows : 1;
            check((threads / width) % divisor == 0, "invalid tile " + name);
            program.push_back({p, args, threads / width / divisor, width, tiled});
#ifdef RWKV_PROFILE_KERNELS
            program.back().name = name;
#endif
            if (!batch && nt > 2 && (name == "recurrent" || name == "timeMix" || name == "channelMix")) {
                auto &bindings = program.back().bindings;
                const auto offset = bindings.at(name == "recurrent" ? 6 : 1).offset;
                bindings.emplace_back(3, offset);
                bindings.emplace_back(4, offset);
            }
        };
        enum Finish : uint32_t { Store, Add, SquareRelu };
        bool finalBlock = false;
        auto emitMatrix = [&](Buffer x, Buffer w, Buffer scale, Buffer bias, Buffer y,
                              size_t k, size_t n, Finish op) {
            check(k % 32 == 0 && n % 32 == 0, "matrix tile shape");
            size_t tileCols = n == vocab ? 64 : 32;
            string fn = "mm_" + to_string(k) + "_" + to_string(n) + "_" + to_string(op);
            emit(fn, (nt / tileRows) * (n / tileCols) * 128, {x, w, scale, bias, y});
            if (n == vocab)
                program.back().tiled = false;
            // Attention still sees every row. Once the last WKV is complete
            // we need only the final output and its FFN token-shift predecessor.
            if (finalBlock && op != Store) {
                auto &last = program.back();
                last.tiled = false;
                last.bindings[0].tailStride = 2 * k;
                last.bindings[4].tailStride = 2 * n;
            }
        };
        auto q = [&](string name, Buffer x, Buffer y, size_t k, size_t n, Finish finish = Store) {
            bool eight = k == 64 || k == 320;
            bool sparse = k == 10240;
            auto w = weights.get(name + ".weight", {n, k * (eight ? 8 : 6) / 32}, true);
            auto s = weights.get(name + ".scales", {n, k / 64});
            auto b = weights.get(name + ".biases", {n, k / 64});
            if (batch && (n != vocab || mlxMath))
                emitMatrix(x, w, s, b, y, k, n, finish);
            else if (eight)
                emit(k == 64 ? "up64" : "up320", n * (mlxMath && k == 64 ? 4 : 32), {x, w, s, b, y});
            else if (sparse) {
                check(finish == Add, "FFN value projection needs the residual");
                emit("contractAdd", n * (32 / ffnRows), {x, w, s, b, y}, ffnGroup);
            } else {
                string fn = finish == SquareRelu ? "expandSquared" : finish == Add ? "outputAdd" : "project";
                emit(fn, n * 16, {x, w, s, b, y}, 64);
            }
        };
        auto norm = [&](string name, Buffer x, Buffer y) {
            emit(name == "model.layers.0.pre_norm" ? "preNorm" : "norm", nt * 320,
                 {x, weights.get(name + ".weight"), weights.get(name + ".bias"), y}, 320);
        };
        size_t count = D * nt;
        Buffer x = alloc(count), z = alloc(count), tmp = alloc(count), h = alloc(count);
        Buffer xr = alloc(count), xk = alloc(count), xv = alloc(count), xa = alloc(count);
        Buffer xw = alloc(count), xg = alloc(count), ffn = alloc(4 * count);
        Buffer r = alloc(count), k = alloc(count), v = alloc(count), v0 = alloc(count);
        Buffer a = alloc(2 * count), b = alloc(2 * count), key = alloc(count), w = alloc(count);
        Buffer ratios = batch ? alloc(count / 64) : nil;
        Buffer gate = alloc(count), alpha = alloc(count), decay = alloc(count), vs = alloc(count);
        Buffer lw = alloc(96 * nt), la = alloc(96 * nt), lg = alloc(320 * nt), lv = alloc(64 * nt);

        emit("embed", count,
             {weights.get("model.embeddings.weight", {vocab, 640}, true),
              weights.get("model.embeddings.scales", {vocab, 40}),
              weights.get("model.embeddings.biases", {vocab, 40}), tokens, z});
        norm("model.layers.0.pre_norm", z, x);
        for (size_t l = 0; l < layers; ++l) {
            finalBlock = l + 1 == layers;
            string block = "model.layers." + to_string(l) + ".", att = block + "attn.";
            auto head = [&](string name) { return weights.get(att + name, {40, 64}); };
            auto mix = [&](string name) { return weights.get(att + "x_" + name, {1, 1, D}); };
            size_t start = stateBytes / layers * l, matrix = start + 2 * D, tail = matrix + 2 * 64 * D;
            norm(block + "attn_norm", x, z);
            emit("timeMix", count,
                 {z,
                  {0, start},
                  {1, start},
                  {2, start},
                  mix("r"),
                  mix("k"),
                  mix("v"),
                  mix("a"),
                  mix("w"),
                  mix("g"),
                  xr,
                  xk,
                  xv,
                  xa,
                  xw,
                  xg});
            Buffer value = l ? v : v0;
            auto triple = [&](string u, Buffer a0, Buffer b0, string v, Buffer a1, Buffer b1,
                              string w, Buffer a2, Buffer b2, size_t n, size_t last) {
                if (batch) {
                    q(att + u, a0, b0, D, n);
                    q(att + v, a1, b1, D, n);
                    q(att + w, a2, b2, D, last);
                    return;
                }
                u = att + u;
                v = att + v;
                w = att + w;
                emit("triple", (2 * n + last) * 16,
                     {a0, weights.get(u + ".weight", {n, D * 6 / 32}, true),
                      weights.get(u + ".scales", {n, D / 64}), weights.get(u + ".biases", {n, D / 64}), b0,
                      a1, weights.get(v + ".weight", {n, D * 6 / 32}, true),
                      weights.get(v + ".scales", {n, D / 64}), weights.get(v + ".biases", {n, D / 64}), b1,
                      a2, weights.get(w + ".weight", {last, D * 6 / 32}, true),
                      weights.get(w + ".scales", {last, D / 64}), weights.get(w + ".biases", {last, D / 64}), b2},
                     64);
            };
            triple("r_proj", xr, r, "k_proj", xk, k, "v_proj", xv, value, D, D);
            triple("a_lora.lora.0", xa, la, "w_lora.lora.0", xw, lw, "g_lora.lora.0", xg, lg, 96, 320);
            emit("activate", nt * 320, {lw, lg}, 64);
            q(att + "g_lora.lora.2", lg, gate, 320, D);
            auto up = [&](string kind, Buffer down, Buffer dst) {
                string name = att + kind + "_lora.lora.2";
                Buffer weight = weights.get(name + ".weight", {D, 96}), bias = weights.get(name + ".bias");
                if (batch)
                    emitMatrix(down, weight, bias, bias, dst, 96, D, Store);
                else
                    emit("up96", D * 32, {down, weight, bias, dst});
            };
            up("w", lw, decay);
            up("a", la, alpha);
            if (l) {
                q(att + "v_lora.lora.0", xv, lv, D, 64);
                q(att + "v_lora.lora.2", lv, vs, 64, D);
                emit("blend", count, {v, v0, vs, weights.get(att + "v_lora.lora.2.bias")});
            }
            emit("prepare", count / 2, {k, head("k_k"), head("k_a"), alpha, decay, key, a, b, w});
            emit("recurrent", D * 4, {r, w, key, value, a, b, {0, matrix}, {1, matrix}, {2, matrix}, h});
            if (batch)
                emit("ratios", count / 64, {r, key, head("r_k"), ratios}, 64);
            emit("post", count / 2,
                 {h, r, key, batch ? ratios : head("r_k"), value, gate, head("g_norm.weight"), head("g_norm.bias"), z});
            q(att + "o_proj", z, x, D, D, Add);
            norm(block + "ffn_norm", x, z);
            emit("channelMix", count,
                 {z, {0, tail}, {1, tail}, {2, tail}, weights.get(block + "ffn.x_k"), tmp});
            q(block + "ffn.key", tmp, ffn, D, 4 * D, SquareRelu);
            q(block + "ffn.value", ffn, x, 4 * D, D, Add);
        }
        if (batch)
            emit("lastNorm", 320, {x, weights.get("model.norm.weight"), weights.get("model.norm.bias"), z}, 320);
        else
            norm("model.norm", x, z);
        q("lm_head", z, logits, D, vocab);
    }

    void reset() {
        current = 0;
        memset(state[0].contents, 0, stateBytes);
    }
    // The current state is immutable until the verifier commits a prefix.
    void run(const int *input, int count) {
        check(count > 0 && count <= width, "invalid draft length");
        auto ids = static_cast<uint32_t *>(tokens.contents);
        for (int i = 0; i < count; ++i) {
            check(input[i] >= 0 && input[i] < int(vocab), "invalid token");
            ids[i] = input[i];
        }
        execute(count - 1, 0);
    }
    void run(int token) { run(&token, 1); }
    void prefillChunk(const int *input, size_t count, uint32_t padding) {
        check(count > 1 && count <= chunk && !schedule[prefillProgram].empty(), "invalid prefill length");
        auto dst = static_cast<uint32_t *>(tokens.contents);
        copy_n(input, count, dst);
        fill(dst + count, dst + chunk, padding);
        // Prefer a single pass over weights, then the least padding.
        size_t plan = 0, bestPasses = chunk + 1, bestRows = chunk + 1;
        for (size_t i = 0; i < promptShapes.size(); ++i) {
            const auto shape = promptShapes[i];
            if (count > shape.capacity) continue;
            size_t passes = (count + shape.rows - 1) / shape.rows;
            if (passes < bestPasses || (passes == bestPasses && passes * shape.rows < bestRows)) {
                bestPasses = passes;
                bestRows = passes * shape.rows;
                plan = i;
            }
        }
        execute(prefillProgram + plan, uint32_t(count));
    }
    // Keep a one-token tail on the same path as decode. Chunk boundaries
    // are part of the arithmetic contract because the matrix is stored in FP16.
    void consume(const int *input, size_t count, uint32_t padding = 0) {
        if (count == 1)
            run(input[0]);
        else
            prefillChunk(input, count, padding);
        commit(1);
    }
    void encode(id<MTLComputeCommandEncoder> encoder, const Dispatch &op, size_t baseRow,
                size_t rowTiles) {
        [encoder setComputePipelineState:op.pipeline];
        NSUInteger index = 0;
        for (const auto &b : op.bindings) {
            Buffer mem = b.slot < 0 ? b.fixed : state[(current + b.slot) % state.size()];
            [encoder setBuffer:mem offset:b.offset + baseRow * b.tailStride atIndex:index++];
        }
        size_t groups = op.groups * (op.tiled ? rowTiles : 1);
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(op.width, 1, 1)];
    }
    void execute(size_t program, uint32_t length) {
        check(!schedule[program].empty(), "requested program was not built");
        @autoreleasepool {
            // Use bounded submissions for a prompt. The serial queue preserves
            // the dependencies between layers without one CPU wait per slice.
            // Keep decode in one submission, including accepted draft rows.
            auto &programOps = schedule[program];
            size_t span = length ? 64 : programOps.size();
            size_t tileRows = length ? promptShapes[program - prefillProgram].rows : 1;
            size_t baseRow = length > tileRows ? length - tileRows : 0;
            size_t tiles = (length + tileRows - 1) / tileRows;
            vector<id<MTLCommandBuffer>> commands;
            commands.reserve((programOps.size() + span - 1) / span);
            for (size_t start = 0; start < programOps.size(); start += span) {
                auto command = [queue commandBuffer];
                auto encoder = [command computeCommandEncoder];
                if (!encoder) {
                    if (!commands.empty()) [commands.back() waitUntilCompleted];
                    throw runtime_error("no compute encoder");
                }
                if (length)
                    [encoder setBytes:&length length:sizeof(length) atIndex:16];
                if (!length && program < 2 && enableReplay) {
                    replayProgram(encoder, program, current, programOps.size());
                } else {
                    for (size_t j = start; j < min(programOps.size(), start + span); ++j)
                        encode(encoder, programOps[j], baseRow, tiles);
                }
                [encoder endEncoding];
                [command commit];
                commands.push_back(command);
            }
            [commands.back() waitUntilCompleted];
            for (auto command : commands) {
                if (command.status != MTLCommandBufferStatusCompleted) {
                    NSString *reason = command.error.localizedDescription;
                    throw runtime_error(reason ? reason.UTF8String : "GPU request failed");
                }
                gpuSeconds += command.GPUEndTime - command.GPUStartTime;
            }
        }
    }
    void commit(int count) {
        check(count >= 1 && count <= width, "invalid commit length");
        current = (current + count) % state.size();
    }
    vector<float> read(int pos) const {
        check(pos >= 0 && pos < width, "invalid logits row");
        auto ptr = (const __fp16 *)logits.contents + pos * vocab;
        return vector<float>(ptr, ptr + vocab);
    }
    string fingerprint() const { return digest(state[current].contents, stateBytes); }
};
// Search only the prefix known at this step. A trailing match must have an
// observed successor. Never consult the held-out continuation or any logits.
using Chain = array<int, Decoder::maxWidth>;
int propose(const vector<int> &history, Chain &ids, int limit) {
    const size_t n = history.size();
    ids[0] = history.back();
    if (n < 3 || limit == 1)
        return 1;
    for (size_t length = min<size_t>(8, n); length >= 2; --length) {
        for (size_t end = n - 1; end >= length && n - end <= 2048; --end) {
            if (!equal(history.end() - length, history.end(), history.begin() + end - length))
                continue;
            // Two matching tokens give weak evidence for a long run.
            if (length == 2)
                limit = min(limit, 2);
            int count = 1;
            for (size_t j = end; j < n && count < limit && history[j] != 0; ++j)
                ids[count++] = history[j];
            return count;
        }
    }
    return 1;
}

int greedy(const vector<float> &v) {
    check(all_of(v.begin(), v.end(), [](float x) { return isfinite(x); }), "non-finite logits");
    return int(max_element(v.begin(), v.end()) - v.begin());
}

// The width includes the last confirmed token. Widen only after consecutive
// complete hits. A partial hit immediately drops back to a single proposal.
// After repeated misses, run four single steps before probing again.
struct AdaptiveWidth {
    int streak = 0, misses = 0, cooldown = 0;
    int limit(int cap) const {
        if (cooldown) return 1;
        return min(cap, 2 + streak);
    }
    void observe(int rows, int emitted) {
        if (rows == 1) {
            if (cooldown) --cooldown;
            streak = 0;
            return;
        }
        if (rows == emitted) {
            streak = min(2, streak + 1);
            misses = 0;
        } else {
            streak = 0;
            if (emitted > 1) misses = 0;
            else if (++misses == 3) {
                cooldown = 4;
                misses = 0;
            }
        }
    }
};

#ifdef RWKV_METAL_MLX_DRAFT
// The draft consumes confirmed history only. Predict one successor, then
// leave it out of the cache until the target has verified it. A rejection
// needs no rollback. After a hit, consume both committed IDs on the next call.
#include "air_draft.hpp"
class DraftModel {
    unique_ptr<void, decltype(&rwkv_air_mlx_model_release)> handle{nullptr, rwkv_air_mlx_model_release};
    vector<float> scores = vector<float>(vocab);
    size_t cursor = 0;
    map<int, float> penalties;
    unique_ptr<AirDraft> fast;
    bool seeded=false;

    void consume(const vector<int> &ids, size_t end) {
        check(cursor <= end && end <= ids.size(), "draft history moved backwards");
        while (cursor < end) {
            size_t count = min(chunk, end - cursor);
            if (fast && (seeded || count <= 2)) {
                count=min<size_t>(2,count);
                fast->run(ids.data()+cursor,count,scores);
                seeded=true;
            } else {
            check(rwkv_air_mlx_model_eval(handle.get(), ids.data() + cursor, int(count), scores.data()) == 0,
                  "draft forward failed");
                if (fast) {
                    check(rwkv_air_mlx_cache_read_slot(handle.get(),0,fast->state[0].contents,AirDraft::bytes)
                           == AirDraft::bytes,"draft handoff");
                    seeded=true;
                }
            }
            if (count == 2) ++pairCalls;
            cursor += count;
        }
    }

public:
    int calls = 0, pairCalls = 0;
    bool metalDraft() const { return bool(fast); }
    bool hasReplay() const { return fast && fast->enableReplay; }
    bool pairGraph = false;
    int64_t compiledPairs() const { return fast ? fast->pairs : rwkv_air_pair_count(handle.get()); }
    double promptSeconds = 0;
    double decodeSeconds = 0;

    void load(const char *dir = getenv("RWKV_METAL_DRAFT_PATH")) {
        check(dir && *dir, "set RWKV_METAL_DRAFT_PATH to the verified draft model");
        check(rwkv_air_mlx_initialize() == 0, "MLX initialization failed");
        handle.reset(rwkv_air_mlx_model_load(dir));
        check(handle != nullptr, "cannot load MLX draft");
        int32_t n, width, head, depth;
        check(rwkv_air_mlx_model_get_config(handle.get(), &n, &width, &head, &depth) == 0 &&
                  n == vocab && width == 768 && head == 64 && depth == 12,
              "expected the 0.1B draft with the same vocabulary");
        pairGraph = rwkv_mlx_draft_pairs_v1(handle.get()) == 1;
        check(pairGraph, "draft pair graph unavailable");
        check(rwkv_air_mlx_cache_get_size(handle.get())==AirDraft::bytes, "unexpected draft state");
        fast = make_unique<AirDraft>([NSString stringWithUTF8String:dir],handle.get(),
            [](void *owner,const char *name,int64_t r,int64_t c,bool p) -> Buffer {
                return (__bridge_transfer id<MTLBuffer>)rwkv_mlx_matrix_view_v1(owner,name,r,c,p);
            });
    }
    void reset(const vector<int> &ids, bool lazy = false) {
        double start = now();
        seeded=false;
        if (fast) fast->reset();
        if (cursor) check(rwkv_air_mlx_cache_zero_slot(handle.get(), 0) == 0, "draft reset failed");
        // Only the proposal model may skip context. Delay the first
        // forward until the target has emitted a token and lookup fails.
        constexpr size_t promptTail = 128;
        cursor = lazy && ids.size() > promptTail ? ids.size() - promptTail : 0;
        pairCalls = calls = 0;
        decodeSeconds = 0;
        penalties.clear();
        if (!lazy) consume(ids, ids.size() - 1);
        promptSeconds = now() - start;
    }
    int predict(const vector<int> &ids) {
        double start = now();
        // A run of successful lookups may have advanced the target by
        // multiple IDs. Catch up using precisely that committed prefix.
        check(cursor < ids.size(), "draft lost synchronization");
        consume(ids, ids.size());
        for (auto [id, count] : penalties)
            scores[id] -= 2.f + .2f * count;
        int token = greedy(scores);
        decodeSeconds += now() - start;
        ++calls;
        return token;
    }
    void emitted(int id) {
        for (auto &entry : penalties) entry.second *= .99f;
        penalties[id] += 1.f;
    }
};

// One planner per generation. All times include CPU submission and the GPU wait.
// Keep lookup and draft estimates separate so a cheap copy streak cannot make
// an expensive draft look profitable on unrelated text.
struct ProposalPlanner {
    struct Estimate {
        double seconds = 0, yield = 0;
        int observations = 0, cooldown = 0;
        void update(double cost, int rows, double single, int delay) {
            seconds = observations ? .75 * seconds + .25 * cost : cost;
            yield = observations ? .75 * yield + .25 * rows : rows;
            ++observations;
            if (observations >= 6 && single > 0 && seconds > .98 * yield * single) {
                cooldown = delay;
                observations = 0;
            }
        }
    };
    AdaptiveWidth width;
    Estimate lookup, neural;
    double single = 0;
    bool usedModel = false;
    int steps = 0, hits = 0, attempts = 0, predictions = 0;
    int plan(const vector<int> &ids, Chain &input, int cap, DraftModel *draft) {
        input[0] = ids.back();
        usedModel = false;
        if (!steps || cap < 2) return 1; // No draft synchronization on the first step.
        int matches = propose(ids, input, cap);
        if (lookup.cooldown) --lookup.cooldown;
        if (neural.cooldown) --neural.cooldown;
        // Weak two-token matches were less reliable than a model guess.
        // Stronger matches can supply two successors without a draft sync.
        if (matches >= 3 && !lookup.cooldown)
            return min(matches, max(3, width.limit(cap)));
        if (!draft || neural.cooldown)
            return matches > 1 && !lookup.cooldown && !width.cooldown ? 2 : 1;
        usedModel = true;
        input[1] = draft->predict(ids);
        ++predictions;
        return 2;
    }
    void observe(int rows, int accepted, double seconds, size_t context) {
        ++steps;
        hits += accepted - 1;
        attempts += rows - 1;
        width.observe(rows, accepted);
        if (rows == 1) {
            single = single ? .8 * single + .2 * seconds : seconds;
            return;
        }
        // The first prediction pays once to consume the prompt tail. It
        // counts in elapsed time but should not bias steady-state routing.
        if (usedModel && predictions == 1) return;
        auto &estimate = usedModel ? neural : lookup;
        estimate.update(seconds, accepted, single, context >= 1024 ? 8 : 5);
    }
};

#else
struct DraftModel {};
#endif
} // namespace
