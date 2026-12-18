#pragma once

#import <Foundation/Foundation.h>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// Validate before MLX loads or allocates any matrices. The catalog owns file
// integrity. This check only decides whether the fixed-shape kernels can run.
namespace apple_w6 {
namespace fs = std::filesystem;
using std::string;
using Shape = std::vector<size_t>;
struct Tensor {
    Shape shape;
    bool packed;
};
using Layout = std::map<string, Tensor>;

inline void require(bool condition) {
    if (!condition) throw std::runtime_error("incompatible RWKV7 W6 bundle");
}

inline Layout layout() {
    Layout tensors;
    auto fp = [&](string key, Shape shape) { tensors.emplace(key, Tensor{shape, false}); };
    auto matrix = [&](string key, size_t rows, size_t cols, size_t bits = 6) {
        tensors.emplace(key + ".weight", Tensor{{rows, cols * bits / 32}, true});
        fp(key + ".scales", {rows, cols / 64});
        fp(key + ".biases", {rows, cols / 64});
    };
    matrix("lm_head", 65536, 2560);
    matrix("model.embeddings", 65536, 2560, 8);
    for (auto tail : {".bias", ".weight"}) {
        fp(string("model.norm") + tail, {2560});
        fp(string("model.layers.0.pre_norm") + tail, {2560});
    }
    for (size_t i = 0; i < 32; ++i) {
        string p = "model.layers." + std::to_string(i) + ".";
        for (auto key : {"attn_norm.bias", "attn_norm.weight", "ffn_norm.bias", "ffn_norm.weight", "ffn.x_k"})
            fp(p + key, {2560});
        matrix(p + "ffn.key", 10240, 2560);
        matrix(p + "ffn.value", 2560, 10240);
        p += "attn.";
        for (auto key : {"g_norm.bias", "g_norm.weight", "k_a", "k_k", "r_k"}) fp(p + key, {40, 64});
        for (auto key : {"x_a", "x_g", "x_k", "x_r", "x_v", "x_w"}) fp(p + key, {1, 1, 2560});
        for (auto key : {"k_proj", "o_proj", "r_proj", "v_proj"}) matrix(p + key, 2560, 2560);
        for (auto key : {"a_lora", "w_lora"}) {
            matrix(p + key + ".lora.0", 96, 2560);
            fp(p + key + ".lora.2.weight", {2560, 96});
            fp(p + key + ".lora.2.bias", {2560});
        }
        matrix(p + "g_lora.lora.0", 320, 2560);
        matrix(p + "g_lora.lora.2", 2560, 320, 8);
        if (i) {
            matrix(p + "v_lora.lora.0", 64, 2560);
            matrix(p + "v_lora.lora.2", 2560, 64, 8);
            fp(p + "v_lora.lora.2.bias", {2560});
        }
    }
    return tensors;
}

inline NSDictionary *dictionary(NSData *data) {
    require(data != nil);
    id object = [NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr];
    require([object isKindOfClass:NSDictionary.class]);
    return object;
}
inline NSDictionary *readJSON(const fs::path &path) {
    require(fs::is_regular_file(fs::symlink_status(path)) && fs::file_size(path) <= (1u << 20));
    return dictionary([NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]]);
}
inline size_t integer(id value) {
    require([value isKindOfClass:NSNumber.class] && CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID() &&
            !CFNumberIsFloatType((__bridge CFNumberRef)value) && [value longLongValue] >= 0);
    return [value unsignedLongLongValue];
}

inline bool modernConfig(NSDictionary *c) {
    NSDictionary *expected = @{
        @"model_type":@"rwkv7", @"dtype":@"bfloat16", @"hidden_size":@2560, @"intermediate_size":@10240,
        @"num_hidden_layers":@32, @"num_heads":@40, @"head_dim":@64, @"vocab_size":@65536,
        @"a_low_rank_dim":@96, @"v_low_rank_dim":@64, @"gate_low_rank_dim":@320, @"decay_low_rank_dim":@96,
        @"norm_bias":@YES, @"norm_eps":@1e-5, @"tie_word_embeddings":@NO
    };
    for (NSString *key in expected) require([c[key] isEqual:expected[key]]);
    NSDictionary *optional = @{
        @"architecture_version":@"rwkv7", @"head_size":@64, @"num_attention_heads":@40, @"mtp_depth":@0,
        @"train_mtp":@NO, @"group_norm_epsilon":@0.00064, @"layer_norm_epsilon":@1e-5, @"wkv_mode":@"fp32io16"
    };
    for (NSString *key in optional) require(!c[key] || [c[key] isEqual:optional[key]]);
    NSDictionary *q = c[@"quantization"];
    require([q isKindOfClass:NSDictionary.class] && [q[@"mode"] isEqual:@"affine"] &&
            integer(q[@"bits"]) == 6 && integer(q[@"group_size"]) == 64 &&
            (!c[@"quantization_config"] || [q isEqual:c[@"quantization_config"]]));
    NSMutableSet *eight = [NSMutableSet setWithObject:@"model.embeddings"];
    for (int i = 0; i < 32; ++i) {
        for (NSString *suffix in @[@"lora.2", @"up_proj"]) {
            [eight addObject:[NSString stringWithFormat:@"model.layers.%d.attn.g_lora.%@", i, suffix]];
            if (i) [eight addObject:[NSString stringWithFormat:@"model.layers.%d.attn.v_lora.%@", i, suffix]];
        }
    }
    for (NSString *key in q) {
        if ([@[@"mode", @"group_size", @"bits"] containsObject:key]) continue;
        NSDictionary *entry = q[key];
        require([eight containsObject:key] && [entry isKindOfClass:NSDictionary.class] &&
                integer(entry[@"bits"]) == 8 && integer(entry[@"group_size"]) == 64 &&
                (!entry[@"mode"] || [entry[@"mode"] isEqual:@"affine"]));
    }
    for (NSString *key in eight)
        if (![key hasSuffix:@".up_proj"]) require(q[key] != nil);
    return c[@"architecture_version"] != nil && c[@"wkv_mode"] != nil;
}

inline std::set<string> shards(const fs::path &root, NSDictionary *mapping) {
    require(fs::is_directory(fs::symlink_status(root)));
    std::set<string> files;
    for (auto &entry : fs::directory_iterator(root)) {
        if (entry.path().extension() != ".safetensors") continue;
        require(fs::is_regular_file(entry.symlink_status()) && files.size() < 64);
        files.insert(entry.path().filename().string());
    }
    if (!mapping) {
        require(files.size() == 1 && files.count("model.safetensors"));
        return files;
    }
    require([mapping isKindOfClass:NSDictionary.class] && mapping.count && mapping.count <= 4096);
    std::set<string> indexed;
    for (NSString *filename in mapping.allValues) {
        require([filename isKindOfClass:NSString.class] && filename.UTF8String != nullptr);
        string name(filename.UTF8String);
        require(name.size() == [filename lengthOfBytesUsingEncoding:NSUTF8StringEncoding] &&
                name.find_first_of("/\\") == string::npos && files.count(name));
        indexed.insert(name);
    }
    require(files == indexed);
    return files;
}

inline NSDictionary *index(const fs::path &root) {
    auto path = root / "model.safetensors.index.json";
    if (!fs::exists(fs::symlink_status(path))) return nil;
    NSDictionary *mapping = readJSON(path)[@"weight_map"];
    require([mapping isKindOfClass:NSDictionary.class]);
    return mapping;
}

inline void validateShard(const fs::path &file, NSDictionary *mapping, Layout &remaining) {
    std::ifstream stream(file, std::ios::binary | std::ios::ate);
    require(stream && stream.tellg() >= 8);
    uint64_t bytes = stream.tellg(), length = 0;
    stream.seekg(0);
    stream.read(reinterpret_cast<char *>(&length), 8);
    require(stream && length <= bytes - 8 && length <= (4u << 20));
    NSMutableData *data = [NSMutableData dataWithLength:length];
    stream.read(static_cast<char *>(data.mutableBytes), length);
    require(stream.good());
    NSDictionary *header = dictionary(data);
    std::vector<std::pair<size_t, size_t>> ranges;
    for (NSString *key in header) {
        if ([key isEqual:@"__metadata__"]) continue;
        require(key.UTF8String && strlen(key.UTF8String) == [key lengthOfBytesUsingEncoding:NSUTF8StringEncoding]);
        auto it = remaining.find(key.UTF8String);
        require(it != remaining.end());
        if (mapping) require([mapping[key] isEqual:[NSString stringWithUTF8String:file.filename().c_str()]]);
        const auto &tensor = it->second;
        NSDictionary *entry = header[key];
        require([entry isKindOfClass:NSDictionary.class] && [entry[@"dtype"] isEqual:(tensor.packed ? @"U32" : @"BF16")]);
        NSArray *shape = entry[@"shape"], *range = entry[@"data_offsets"];
        require([shape isKindOfClass:NSArray.class] && shape.count == tensor.shape.size() &&
                [range isKindOfClass:NSArray.class] && range.count == 2);
        size_t size = tensor.packed ? 4 : 2;
        for (size_t i = 0; i < shape.count; ++i) {
            require(integer(shape[i]) == tensor.shape[i]);
            size *= tensor.shape[i];
        }
        auto start = integer(range[0]), end = integer(range[1]);
        require(end > start && end <= bytes - 8 - length && end - start == size);
        ranges.emplace_back(start, end);
        remaining.erase(it);
    }
    std::sort(ranges.begin(), ranges.end());
    size_t cursor = 0;
    for (auto &range : ranges) {
        require(range.first == cursor);
        cursor = range.second;
    }
    require(cursor && cursor == bytes - 8 - length);
}

inline bool validate(const fs::path &root) {
    require(fs::is_directory(fs::symlink_status(root)));
    bool modern = modernConfig(readJSON(root / "config.json"));
    auto remaining = layout();
    auto mapping = index(root);
    require(!mapping || mapping.count == remaining.size());
    for (const auto &name : shards(root, mapping))
        @autoreleasepool { validateShard(root / name, mapping, remaining); }
    require(remaining.empty());
    return modern;
}
} // namespace apple_w6

