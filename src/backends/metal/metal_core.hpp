#pragma once
#include "ios_hybrid/weight_layout.hpp"
// Single-stream Apple GPU execution plan. Use with the paired rwkv7.metal.
#include <memory>
#if defined(RWKV_METAL_TIMINGS)
extern "C" void rwkv_test_time(double, double, double);
#endif
#include <utility>
#include <unordered_set>
#import <Foundation/Foundation.h>
#import <TargetConditionals.h>
#include <cstdlib>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <cerrno>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dispatch/dispatch.h>
#include <map>
#include <stdexcept>
#include <vector>

namespace {
using namespace std;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
constexpr size_t chunk = 512, largeRows = 64, smallRows = 32, smallCapacity = 160, tinyRows = 16;
constexpr size_t D = 2560, layers = 32, vocab = 65536, stateBytes = 2 * layers * D * 66;

// The two targets share the quantizer and accumulation order. Choose the
// FFN layout and launch geometry together, before binding any buffers.
constexpr bool phone = TARGET_OS_IOS && !TARGET_OS_MACCATALYST;
// Only the tiny Q6 prompt kernel shares weights across these positions.
// Keep the two-position iPhone path independent of the Mac tuning.
constexpr size_t promptVectors = phone ? 2 : 3;
static_assert(((11 + promptVectors - 1) / promptVectors) * promptVectors <= tinyRows);
constexpr size_t interleave = phone ? 32 : 16;
constexpr size_t ffnRows = phone ? 8 : 4;
constexpr size_t ffnGroup = phone ? 64 : 32;
constexpr size_t promptStateRows = phone ? 4 : 8;
static_assert(D % interleave == 0 && interleave % ffnRows == 0);

void check(bool ok, const string &msg) {
    if (!ok)
        throw runtime_error(msg);
}

// Move intact packets of eight INT6 codes. Only the resident weight buffer
// changes. Scales, biases, and the model file stay in their original order.
// packetIndex() uses the same mapping in vector and tiled programs.
void interleaveFFN(Buffer buf) {
    constexpr size_t packets = (4 * D) / 8, bytes = 6;
    constexpr size_t block = interleave * packets * bytes;
    check(buf.length == D * packets * bytes, "invalid FFN payload size");
    vector<uint8_t> tmp(block);
    auto data = static_cast<uint8_t *>(buf.contents);
    for (size_t offset = 0; offset < buf.length; offset += block) {
        memcpy(tmp.data(), data + offset, block);
        for (size_t k = 0; k < packets; ++k) {
            for (size_t r = 0; r < interleave; ++r) {
                memcpy(data + offset + (k * interleave + r) * bytes,
                       tmp.data() + (r * packets + k) * bytes, bytes);
            }
        }
    }
}

// Keep header validation and tensor reads on the same descriptor. Large
// tensors have disjoint destinations, and all reads finish before conversion.
struct TensorFile {
    int fd;
    explicit TensorFile(NSString *path)
        : fd(open(path.fileSystemRepresentation, O_RDONLY | O_CLOEXEC | O_NOFOLLOW)) {
        check(fd >= 0, "cannot open tensor file");
    }
    TensorFile(const TensorFile &) = delete;
    TensorFile &operator=(const TensorFile &) = delete;
    ~TensorFile() { close(fd); }

    uint64_t length() const {
        struct stat info{};
        check(fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size >= 8, "bad shard");
        return uint64_t(info.st_size);
    }

    bool readAt(void *ptr, size_t count, off_t offset) const {
        auto dst = static_cast<uint8_t *>(ptr);
        while (count) {
            ssize_t n = pread(fd, dst, count, offset);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            dst += n;
            count -= size_t(n);
            offset += n;
        }
        return true;
    }

    bool readTensor(void *ptr, size_t count, off_t offset) const {
        if (count <= 1024 * 1024) return readAt(ptr, count, offset);
        constexpr size_t tasks = 4;
        size_t part = (count + tasks - 1) / tasks;
        bool ok[tasks]{};
        auto results = ok;
        auto dst = static_cast<uint8_t *>(ptr);
        dispatch_apply(tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            const size_t begin = i * part;
            results[i] = readAt(dst + begin, min(part, count - begin), offset + begin);
        });
        return all_of(begin(ok), end(ok), [](bool value) { return value; });
    }
};

struct Weights {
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

    void read(id<MTLDevice> device, NSString *root) {
        constexpr size_t maxTensorBytes = 2500000000ULL;
        size_t allocated = 0;
        const std::filesystem::path dir(root.fileSystemRepresentation);
        for (const auto &shard : apple_w6::shards(dir, apple_w6::index(dir)))
            @autoreleasepool {
                NSString *name = [NSString stringWithUTF8String:shard.c_str()];
                NSString *file = [root stringByAppendingPathComponent:name];
                NSDictionary *info = [[NSFileManager defaultManager] attributesOfItemAtPath:file error:nullptr];
                check([info.fileType isEqual:NSFileTypeRegular], "expected local tensor file");
                // Read each tensor directly into its final shared allocation. Mapping
                // an entire shard while copying the weights doubles that shard's RSS.
                TensorFile input(file);
                const uint64_t bytes = input.length();
                uint64_t header = 0;
                check(input.readAt(&header, sizeof(header), 0), "missing shard header");
                check(header <= bytes - 8 && header <= 32 * 1024 * 1024, "bad header length");
                NSMutableData *metadata = [NSMutableData dataWithLength:header];
                check(input.readAt(metadata.mutableBytes, header, 8), "truncated metadata");
                NSDictionary *spec = [NSJSONSerialization JSONObjectWithData:metadata options:0 error:nullptr];
                check([spec isKindOfClass:NSDictionary.class], "invalid header");
                NSMutableArray *tensors = [NSMutableArray array];
                for (NSString *key in spec) {
                    if ([key isEqual:@"__metadata__"]) continue;
                    check([spec[key] isKindOfClass:NSDictionary.class], "invalid descriptor");
                    NSArray *offsets = spec[key][@"data_offsets"];
                    check([offsets isKindOfClass:NSArray.class] && offsets.count == 2 &&
                          [offsets[0] isKindOfClass:NSNumber.class] && [offsets[1] isKindOfClass:NSNumber.class],
                          "invalid tensor offsets");
                    [tensors addObject:key];
                }
                // Keep disk reads sequential on iPhone. Metadata order is arbitrary.
                NSArray *keys = [tensors sortedArrayUsingComparator:^NSComparisonResult(NSString *a, NSString *b) {
                    id first = spec[a][@"data_offsets"], second = spec[b][@"data_offsets"];
                    return [[first firstObject] compare:[second firstObject]];
                }];
                uint64_t previous = 0;
                for (NSString *key in keys) {
                    string name(key.UTF8String);
                    NSDictionary *desc = spec[key];
                    check([desc isKindOfClass:NSDictionary.class], "not a tensor " + name);
                    NSArray *range = desc[@"data_offsets"];
                    NSArray *shape = desc[@"shape"];
                    check([range isKindOfClass:NSArray.class] && [shape isKindOfClass:NSArray.class],
                          "bad tensor metadata " + name);
                    bool packed = [desc[@"dtype"] isEqual:@"U32"];
                    check(packed || [desc[@"dtype"] isEqual:@"BF16"], "bad type " + name);
                    check(name.size() == [key lengthOfBytesUsingEncoding:NSUTF8StringEncoding],
                          "invalid tensor name");
                    if (packed)
                        check([key hasSuffix:@".weight"], "unexpected packed vector");
                    check(shape.count && range.count == 2 && !buffers.count(name), "bad entry " + name);
                    size_t start = [range[0] unsignedLongLongValue], end = [range[1] unsignedLongLongValue];
                    check(start == previous && end > start && end <= bytes - 8 - header, "bad bounds " + name);
                    previous = end;
                    size_t size = packed ? 4 : 2;
                    for (NSNumber *dim in shape) {
                        check([dim isKindOfClass:NSNumber.class], "invalid dimension");
                        size_t value = dim.unsignedLongLongValue;
                        check(value && size <= (end - start) / value, "bad shape " + name);
                        shapes[name].push_back(value);
                        size *= value;
                    }
                    check(size == end - start, "size mismatch " + name);
                    // Largest supported matrix is the packed 8-bit embedding.
                    check(size <= D * vocab && buffers.size() < 1827 && size <= maxTensorBytes - allocated,
                          "unexpected tensor allocation");
                    allocated += size;
                    Buffer buf = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
                    check(buf != nil, "allocation failed " + name);
                    check(input.readTensor(buf.contents, size, off_t(8 + header + start)), "incomplete tensor " + name);
                if (!packed) {
                        auto dst = static_cast<uint8_t *>(buf.contents);
                        size_t j = 0;
#if defined(__aarch64__)
                        for (; j + 16 <= size; j += 16) {
                            // BF16 is the high half of an IEEE single. Expand
                            // its bits, then narrow once, as in the scalar tail.
                            auto u = vreinterpretq_u16_u8(vld1q_u8(dst + j));
                            auto lo = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(u)), 16));
                            auto hi = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_high_u16(u), 16));
                            auto out = vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi));
                            vst1q_u8(dst + j, vreinterpretq_u8_f16(out));
                        }
#endif
                        for (; j < size; j += 2) {
                            uint32_t bits = (uint32_t(dst[j]) << 16) | (uint32_t(dst[j + 1]) << 24);
                            float value;
                            memcpy(&value, &bits, 4);
                            __fp16 half = value;
                            memcpy(dst + j, &half, sizeof(half));
                        }
                    }
                    if ([key hasSuffix:@".ffn.value.weight"]) {
                        check(packed && shapes[name] == vector<size_t>{D, 4 * D * 6 / 32}, "invalid FFN shape");
                        interleaveFFN(buf);
                    }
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
    size_t vectorGroups = 0;
    size_t vectorLimit = 0;
    bool head = false;
    Pipeline wide = nil;
};

struct Decoder {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    Weights weights;
    static constexpr int prefillProgram = 1, shortProgram = 2, tinyProgram = 3;
    static constexpr int pairProgram = 4;
    vector<Dispatch> schedule[pairProgram + 1];
    Buffer tokens, logits;
    vector<Buffer> state;
    int current = 0;
    // schedule, state and weights own these resources until the GPU finishes.
    using ResourceList = vector<__unsafe_unretained id<MTLResource>>;
    id<MTLIndirectCommandBuffer> replay[2][3] = {};
    ResourceList readers[2], readWrite[2];
    bool enableReplay = getenv("RWKV_DISABLE_METAL_REPLAY") == nullptr;

    void prepareReplay(int program = 0) {
        const int lane = program == pairProgram;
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
                                                  maxCommandCount:schedule[program].size()
                                                          options:MTLResourceStorageModeShared];
            if (!buf) {
                replay[lane][0] = nil;
                enableReplay = false;
                return;
            }
            replay[lane][stateSlot] = buf;
            NSUInteger command = 0;
            for (const auto &op : schedule[program]) {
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

    Buffer alloc(size_t count) {
        Buffer b = [device newBufferWithLength:count * 2 options:MTLResourceStorageModeShared];
        check(b != nil, "scratch allocation failed");
        return b;
    }

    Decoder(NSString *dir, NSString *source, bool paired = false) {
        // Fall back before reading gigabytes of weights on older systems.
        if (@available(iOS 18, macOS 15, *)) {
            check(queue != nil && device.hasUnifiedMemory && [device supportsFamily:MTLGPUFamilyApple7],
                  "requires Apple family 7 or later");
        } else {
            throw runtime_error("Metal Q6 requires iOS 18 or macOS 15");
        }

        NSData *cfg = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@"config.json"]];
        check(cfg != nil, "missing model configuration");
        NSDictionary *config = [NSJSONSerialization JSONObjectWithData:cfg options:0 error:nullptr];
        check([config isKindOfClass:NSDictionary.class] &&
              [config[@"quantization"] isKindOfClass:NSDictionary.class], "missing configuration");
        check([config[@"model_type"] isEqual:@"rwkv7"] &&
                  [config[@"hidden_size"] intValue] == D &&
                  [config[@"num_hidden_layers"] intValue] == layers && [config[@"head_dim"] intValue] == 64 &&
                  [config[@"vocab_size"] intValue] == vocab &&
                  [config[@"intermediate_size"] intValue] == 4 * D &&
                  [config[@"quantization"][@"bits"] intValue] == 6 &&
                  [config[@"quantization"][@"group_size"] intValue] == 64 &&
                  [config[@"quantization"][@"mode"] isEqual:@"affine"],
              "unsupported model configuration");
        weights.read(device, dir);
        check(weights.buffers.size() == 1827, "incomplete tensor set");
        tokens = alloc(2 * chunk);
        // The tiled language head broadcasts the final hidden row
        // into one 8-row SIMD matrix. Only the first row is read.
        logits = alloc(vocab * 8);
        // The optional third slot holds the uncommitted second verification row.
        state.resize(paired ? 3 : 2);
        for (auto &s : state) s = alloc(stateBytes / 2);
        reset();
        build(source, 1);
        build(source, chunk);
        build(source, smallCapacity);
        build(source, tinyRows);
        if (paired) build(source, 2);
        if (enableReplay) prepareReplay();
        if (paired && enableReplay) prepareReplay(pairProgram);
    }

    // The sub-16 and mid-length prompt plans start with 32 output columns per
    // threadgroup to expose parallel work at small token counts. Larger
    // prompts use a 64x64 tile for reuse. The head always produces one row.
    void build(NSString *code, size_t nt) {
        const bool tiny = nt == tinyRows;
        const bool small = nt == smallCapacity || tiny;
        const bool batch = small || nt == chunk;
        const size_t tileRows = tiny ? tinyRows : small ? smallRows : largeRows;
        auto &program = schedule[tiny ? tinyProgram : small ? shortProgram : batch ? prefillProgram : nt == 2 ? pairProgram : 0];
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        // Match the reference reduction order across decode and prompt kernels.
        if (@available(iOS 18, macOS 15, *)) {
            opts.mathMode = MTLMathModeSafe;
        } else {
            throw runtime_error("Metal Q6 requires iOS 18 or macOS 15");
        }
        opts.preprocessorMacros = @{@"MLX_MATH" : @1,
                                    @"NT" : @(batch ? 1 : nt), @"PREFILL" : @(batch ? 1 : 0), @"TILE" : @(tileRows),
                                    @"INTERLEAVE" : @(interleave), @"FFN_ROWS" : @(ffnRows),
                                    @"STATE_ROWS" : @(batch ? promptStateRows : 8),
                                    @"MID_WIDE" : @(!phone && tileRows == smallRows),
                                    @"PROMPT_VECTORS" : @(promptVectors),
                                    @"PROMPT_STEP" : @(phone ? 64 : 32)};
        auto lib = [device newLibraryWithSource:code options:opts error:&err];
        if (!lib)
            throw runtime_error(err.localizedDescription.UTF8String);
        map<string, Pipeline> pipelines;
        auto pipeline = [&](const string &name, size_t width) -> Pipeline {
            auto &p = pipelines[name];
            if (!p) {
                auto fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
                check(fn != nil, "missing kernel " + name);
                NSError *error = nil;
                if (!batch && enableReplay) {
                    MTLComputePipelineDescriptor *descriptor = [MTLComputePipelineDescriptor new];
                    descriptor.computeFunction = fn;
                    descriptor.supportIndirectCommandBuffers = YES;
                    p = [device newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone
                                                          reflection:nullptr error:&error];
                    if (!p) enableReplay = false;
                }
                if (!p) {
                    p = [device newComputePipelineStateWithFunction:fn error:&error];
                }
                if (!p)
                    throw runtime_error(error.localizedDescription.UTF8String);
                check(p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= width,
                      "unsupported SIMD shape " + name);
            }
            return p;
        };
        auto emit = [&](string name, size_t threads, initializer_list<Binding> args, size_t width = 128) {
            auto p = pipeline(name, width);
            check(threads % width == 0, "invalid dispatch " + name);
            bool tiled = batch && name != "recurrent" && name != "lastNorm" && name != "project";
            size_t divisor = tiled ? nt / tileRows : 1;
            check((threads / width) % divisor == 0, "invalid tile " + name);
            program.push_back({p, args, threads / width / divisor, width, tiled});
        };
        enum Finish : uint32_t { Store, Add, SquareRelu };
        bool finalBlock = false;
        auto emitMatrix = [&](Buffer x, Buffer w, Buffer scale, Buffer bias, Buffer y,
                              size_t k, size_t n, Finish op) {
            check(k % 32 == 0 && n % 32 == 0, "matrix tile shape");
            size_t tileCols = (small && n != vocab && n % 32 == 0) ? 32 : (n % 64 == 0 ? 64 : 32);
            string fn = "mm_" + to_string(k) + "_" + to_string(n) + "_" + to_string(op);
            emit(fn, (nt / tileRows) * (n / tileCols) * 128, {x, w, scale, bias, y});
            // On Mac a second 32-row tile exposes enough parallel work
            // to use 64 output columns for the full-width projections.
            if (!phone && tileRows == smallRows && n >= D && n != vocab) {
                check(tileCols == 32 && n % 64 == 0, "invalid wide projection");
                program.back().wide = pipeline("wide_" + fn, 128);
            }
            if (k == D || k == 4 * D) {
                auto &op = program.back();
                // Match the short Q6 branch of mm: four SIMD groups each produce
                // two output channels per group of two tokens. The head has one row.
                op.vectorGroups = n / 8;
                op.vectorLimit = (n >= 10240 || k == 10240) ? 10 : 12;
                op.head = n == vocab;
            }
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
            if (batch)
                emitMatrix(x, w, s, b, y, k, n, finish);
            else if (eight)
                emit(k == 64 ? "up64" : "up320", n * (k == 64 ? 4 : 32), {x, w, s, b, y});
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
            emit("recurrent", D * 32 / (batch ? promptStateRows : 8), {r, w, key, value, a, b, {0, matrix}, {1, matrix}, {2, matrix}, h});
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
    // The shader consumes real tokens only. Padding rows may be evaluated
    // by projection tiles, but never advance the WKV or token-shift state.
    void consume(const int *input, size_t count) {
        check(count > 0 && count <= chunk, "invalid prompt length");
        auto dst = static_cast<uint32_t *>(tokens.contents);
        copy_n(input, count, dst);
        if (count == 1) {
            execute(0, 0);
        } else {
            const bool small = count <= 96 || (count > 128 && count <= smallCapacity);
            const bool tiny = count <= tinyRows;
            const auto rows = tiny ? tinyRows : small ? smallRows : largeRows;
            fill(dst + count, dst + ((count + rows - 1) / rows) * rows, 0);
            execute(tiny ? tinyProgram : small ? shortProgram : prefillProgram, uint32_t(count));
        }
        advance();
    }
    void advance() { current = (current + 1) % state.size(); }

    // Only commit the known input. A later target sample matching the proposal
    // can adopt its precomputed logits and recurrent state without another pass.
    void verifyPair(int known, int proposed) {
        check(state.size() == 3, "missing speculative state");
        auto dst = static_cast<uint32_t *>(tokens.contents);
        dst[0] = known;
        dst[1] = proposed;
        execute(pairProgram, 0);
        advance();
    }
    void encode(id<MTLComputeCommandEncoder> encoder, const Dispatch &op, size_t baseRow,
                size_t rowTiles, size_t length) {
        // Benchmarked on M4 Pro. Two and five 32-row tiles benefit from
        // wider projections. Keep the narrower kernel for one and three.
        bool wide = (rowTiles == 2 || rowTiles == 5) && op.wide != nil;
        [encoder setComputePipelineState:wide ? op.wide : op.pipeline];
        NSUInteger index = 0;
        for (const auto &b : op.bindings) {
            Buffer mem = b.slot < 0 ? b.fixed : state[(current + b.slot) % state.size()];
            [encoder setBuffer:mem offset:b.offset + baseRow * b.tailStride atIndex:index++];
        }
        size_t groups = op.groups / (wide ? 2 : 1) * (op.tiled ? rowTiles : 1);
        if (length < op.vectorLimit)
            groups = op.vectorGroups * (op.head ? 1 : (length + promptVectors - 1) / promptVectors);
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(op.width, 1, 1)];
    }
    void execute(size_t program, uint32_t length) {
        check(!schedule[program].empty(), "requested program was not built");
        @autoreleasepool {
#if defined(RWKV_METAL_TIMINGS)
            double start = NSProcessInfo.processInfo.systemUptime;
#endif
            auto command = [queue commandBuffer];
            auto encoder = [command computeCommandEncoder];
            check(encoder != nil, "no compute encoder");
            if (length)
                [encoder setBytes:&length length:sizeof(length) atIndex:16];
            const size_t tileRows = program == tinyProgram ? tinyRows : program == shortProgram ? smallRows : largeRows;
            size_t baseRow = length > tileRows ? length - tileRows : 0;
            if ((program == 0 || program == pairProgram) && enableReplay) {
                const int lane = program == pairProgram;
                [encoder useResources:readers[lane].data() count:readers[lane].size() usage:MTLResourceUsageRead];
                [encoder useResources:readWrite[lane].data() count:readWrite[lane].size()
                         usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [encoder executeCommandsInBuffer:replay[lane][current] withRange:NSMakeRange(0, schedule[program].size())];
            } else {
                for (const auto &op : schedule[program]) {
                    encode(encoder, op, baseRow, (length + tileRows - 1) / tileRows, length);
                }
            }
            [encoder endEncoding];
#if defined(RWKV_METAL_TIMINGS)
            double encoded = NSProcessInfo.processInfo.systemUptime;
#endif
            [command commit];
#if defined(RWKV_METAL_TIMINGS)
            double submitted = NSProcessInfo.processInfo.systemUptime;
#endif
            [command waitUntilCompleted];
#if defined(RWKV_METAL_TIMINGS)
            rwkv_test_time(encoded - start, command.GPUEndTime - command.GPUStartTime, submitted - encoded);
#endif
            check(command.status == MTLCommandBufferStatusCompleted, "GPU evaluation failed");

        }
    }
};
} // namespace
