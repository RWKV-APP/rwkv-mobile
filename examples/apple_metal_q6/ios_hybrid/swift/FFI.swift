//
//  MLXModelFFI.swift
//  MLXModelFFI
//
//  Created by molly on 2025/11/4.
//

import Foundation


import MLX
#if os(iOS) && arch(arm64)
import Metal
#endif

// MLX keeps its free list across inference calls. Bound unused pages while
// any hybrid handle is alive. A draft usually has a shorter lifetime than
// the target. Do not restore an old limit over another client's change.
private final class CacheLease {
    static let lock = NSLock()
    static var users = 0
    static var previous = 0
    static let limit = 192 * 1024 * 1024
    init() {
        Self.lock.lock()
        defer { Self.lock.unlock() }
        if Self.users == 0 {
            Self.previous = GPU.cacheLimit
            if Self.previous > Self.limit { GPU.set(cacheLimit: Self.limit) }
        }
        Self.users += 1
    }
    deinit {
        Self.lock.lock()
        defer { Self.lock.unlock() }
        Self.users -= 1
        if Self.users == 0 && Self.previous > Self.limit && GPU.cacheLimit == Self.limit {
            GPU.set(cacheLimit: Self.previous)
        }
    }
}

private final class ModelContext {
    private let cacheLease = CacheLease()
    let modelDirectory: URL
    let model: Rwkv7Model
    let config: FFIModelConfig
    var cache: [KVCache]
    #if os(iOS) && arch(arm64)
    lazy var matrixViews = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    #endif
    var greedyLogits: MLXArray?
    var greedyToken: MLXArray?
    var greedyRollbackState: [[MLXArray]]?
    var greedyRollbackLogits: MLXArray?
    var deferredEvalPending = false

    func invalidateGreedy() {
        greedyLogits = nil
        greedyToken = nil
        greedyRollbackState = nil
        greedyRollbackLogits = nil
        deferredEvalPending = false
    }

    init(modelDirectory: URL, model: Rwkv7Model, config: FFIModelConfig) {
        self.modelDirectory = modelDirectory
        self.model = model
        self.config = config
        self.cache = model.newCache(parameters: nil)
    }
}

private struct FFIModelConfig {
    let vocabSize: Int
    let hiddenSize: Int
    let headDim: Int
    let numLayers: Int

    var numHeads: Int {
        hiddenSize / headDim
    }
}

private func intValue(_ value: Any?) -> Int? {
    guard let value else { return nil }
    if let intValue = value as? Int {
        return intValue
    }
    if let int64Value = value as? Int64 {
        return Int(int64Value)
    }
    if let doubleValue = value as? Double {
        return Int(doubleValue)
    }
    return nil
}

private func readFFIModelConfig(from configurationURL: URL) throws -> FFIModelConfig {
    let configData = try Data(contentsOf: configurationURL)
    guard let configDict = try JSONSerialization.jsonObject(with: configData) as? [String: Any] else {
        throw NSError(domain: "MLXModelFFI", code: 1, userInfo: [NSLocalizedDescriptionKey: "config.json is not a valid JSON object"])
    }

    guard let vocabSize = intValue(configDict["vocab_size"]), vocabSize > 0 else {
        throw NSError(domain: "MLXModelFFI", code: 2, userInfo: [NSLocalizedDescriptionKey: "could not determine vocab_size from config"])
    }
    guard let hiddenSize = intValue(configDict["hidden_size"]), hiddenSize > 0 else {
        throw NSError(domain: "MLXModelFFI", code: 3, userInfo: [NSLocalizedDescriptionKey: "could not determine hidden_size from config"])
    }
    let headDim = intValue(configDict["head_dim"]) ??
        intValue(configDict["num_attention_heads"]).map { $0 > 0 ? hiddenSize / $0 : 0 } ?? 0
    guard headDim > 0 else {
        throw NSError(domain: "MLXModelFFI", code: 4, userInfo: [NSLocalizedDescriptionKey: "could not determine head_dim from config"])
    }
    guard let numLayers = intValue(configDict["num_hidden_layers"]), numLayers > 0 else {
        throw NSError(domain: "MLXModelFFI", code: 5, userInfo: [NSLocalizedDescriptionKey: "could not determine num_hidden_layers from config"])
    }

    return FFIModelConfig(vocabSize: vocabSize, hiddenSize: hiddenSize, headDim: headDim, numLayers: numLayers)
}

// MARK: - Error handling

nonisolated(unsafe) private var errorMessageBuffer: UnsafeMutablePointer<CChar>? = nil
private let errorQueue = DispatchQueue(label: "mlx_model_ffi.error.queue")

@inline(__always)
private func setFFIError(_ message: String) {
    errorQueue.sync {
        if let old = errorMessageBuffer {
            free(old)
            errorMessageBuffer = nil
        }
        errorMessageBuffer = strdup(message)
    }
}

@_cdecl("rwkv_air_mlx_last_error_message")
public func mlx_last_error_message() -> UnsafePointer<CChar>? {
    return UnsafePointer(errorMessageBuffer)
}

// MARK: - FFI API

@_cdecl("rwkv_air_mlx_initialize")
public func mlx_initialize() -> Int32 {
    // Force initialization by creating a dummy array and evaluating it
    // This triggers MLX's internal initialization and loads the metallib
    let _ = MLXArray(0.0).eval()
    return 0 // Success
}

@_cdecl("rwkv_air_mlx_model_load")
public func mlx_model_load(_ cPath: UnsafePointer<CChar>?) -> UnsafeMutableRawPointer? {
    guard let cPath else {
        setFFIError("path is null")
        return nil
    }

    let path = String(cString: cPath)

    // Resolve model directory
    let modelDirectory = URL(filePath: path)
    guard FileManager.default.fileExists(atPath: modelDirectory.path) else {
        setFFIError("file or directory not found: \(path)")
        return nil
    }

    do {
        // 1) Read base config to get model type and quantization
        let configurationURL = modelDirectory.appending(component: "config.json")
        let baseConfig = try JSONDecoder().decode(
            BaseConfiguration.self, from: Data(contentsOf: configurationURL))
        let ffiConfig = try readFFIModelConfig(from: configurationURL)

        // 2) Instantiate model from registry by model type
        let model = Rwkv7Model(try JSONDecoder().decode(Rwkv7Configuration.self, from: Data(contentsOf: configurationURL)))
        
        // 3) Load and apply weights (handles optional per-layer quantization)
        try loadWeights(
            modelDirectory: modelDirectory,
            model: model,
            perLayerQuantization: baseConfig.perLayerQuantization)

        // 4) Return opaque handle retaining the context
        let context = ModelContext(modelDirectory: modelDirectory, model: model, config: ffiConfig)
        guard model.preparePromptPipelines() else {
            setFFIError("non-finite projection on initialization")
            return nil
        }
        return Unmanaged.passRetained(context).toOpaque()

    } catch {
        setFFIError("load failed: \(error)")
        return nil
    }
}

// Return a retained, read-only view. The caller releases all views before
// releasing the model. Only expose dense matrices on whole VM pages.
#if os(iOS) && arch(arm64)
@_cdecl("rwkv_mlx_matrix_view_v1")
public func rwkv_mlx_matrix_view_v1(
    _ handle: UnsafeMutableRawPointer?, _ name: UnsafePointer<CChar>?,
    _ rows: Int64, _ columns: Int64, _ packed: Int32
) -> UnsafeMutableRawPointer? {
    guard let handle, let name, rows > 0, columns > 0, packed == 0 || packed == 1 else { return nil }
    let context = Unmanaged<ModelContext>.fromOpaque(handle).takeUnretainedValue()
    let key = String(cString: name)
        .replacingOccurrences(of: "lora.0", with: "down_proj")
        .replacingOccurrences(of: "lora.2", with: "up_proj")
    guard let tensor = context.matrixViews[key],
        tensor.shape == [Int(rows), Int(columns)],
        tensor.dtype == (packed == 1 ? .uint32 : .float16),
        tensor.nbytes % Int(getpagesize()) == 0,
        let device = MTLCreateSystemDefaultDevice()
    else { return nil }

    tensor.eval()
    let view = tensor.asData(access: .noCopy)
    guard view.strides == [Int(columns), 1] else { return nil }
    return view.data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
        guard let address = bytes.baseAddress, Int(bitPattern: address) % Int(getpagesize()) == 0,
            let buffer = tensor.asMTLBuffer(device: device, noCopy: true),
            UnsafeRawPointer(buffer.contents()) == address, buffer.length == tensor.nbytes
        else { return nil }
        return Unmanaged.passRetained(buffer as AnyObject).toOpaque()
    }
}
#endif


#if os(iOS) && arch(arm64)
@_cdecl("rwkv_mlx_draft_pairs_v1")
public func rwkv_mlx_draft_pairs_v1(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guard let handle else { return 0 }
    let context = Unmanaged<ModelContext>.fromOpaque(handle).takeUnretainedValue()
    let draft = context.model
    return draft.enableDraftPairs() ? 1 : 0
}
#endif

@_cdecl("rwkv_air_mlx_model_release")
public func mlx_model_release(_ handle: UnsafeMutableRawPointer?) {
    guard let handle else { return }
    Unmanaged<ModelContext>.fromOpaque(handle).release()
    GPU.clearCache()
}

// MARK: - Configuration API

@_cdecl("rwkv_air_mlx_model_get_config")
public func mlx_model_get_config(
    _ handle: UnsafeMutableRawPointer?,
    _ vocabSize: UnsafeMutablePointer<Int32>?,
    _ hiddenSize: UnsafeMutablePointer<Int32>?,
    _ headDim: UnsafeMutablePointer<Int32>?,
    _ numLayers: UnsafeMutablePointer<Int32>?
) -> Int32 {
    guard let handle else {
        setFFIError("handle is null")
        return -1
    }

    guard let vocabSize, let hiddenSize, let headDim, let numLayers else {
        setFFIError("output pointers are null")
        return -1
    }

    let context = Unmanaged<ModelContext>.fromOpaque(handle).takeUnretainedValue()

    vocabSize.pointee = Int32(context.config.vocabSize)
    hiddenSize.pointee = Int32(context.config.hiddenSize)
    headDim.pointee = Int32(context.config.headDim)
    numLayers.pointee = Int32(context.config.numLayers)

    return 0 // Success
}

// MARK: - Eval API

private func resizeArrayBatch(_ array: MLXArray, batchSize: Int) -> MLXArray {
    let currentBatchSize = array.dim(0)
    if currentBatchSize == batchSize {
        return array
    }
    if currentBatchSize > batchSize {
        return array[0 ..< batchSize, 0...]
    }

    var extraShape = array.shape
    extraShape[0] = batchSize - currentBatchSize
    let zeros = MLXArray.zeros(extraShape, dtype: array.dtype)
    return concatenated([array, zeros], axis: 0)
}

private func ensureCacheBatchSize(_ context: ModelContext, batchSize: Int) -> Bool {
    guard batchSize > 0 else {
        setFFIError("batch size must be greater than 0")
        return false
    }

    for cacheIndex in 0..<context.cache.count {
        let state = context.cache[cacheIndex].state
        if state.isEmpty || state.allSatisfy({ $0.dim(0) == batchSize }) {
            continue
        }
        context.cache[cacheIndex].state = state.map { resizeArrayBatch($0, batchSize: batchSize) }
    }
    return true
}

private func evaluateModel(_ context: ModelContext, input: LMInput) throws -> MLXArray {
    let tokens = input.tokens
    var batch = tokens.ndim == 1 ? tokens[.newAxis] : tokens
    let cache = context.cache.isEmpty ? nil : context.cache
    // Limit live activations for 2.9B on phones. Preserve a 33+ token
    // tail so the last chunk can use GEMM even near a window boundary.
    let main = context.model.args.hiddenSize == 2560
    let tile = main ? 128 : 512
    while batch.dim(1) > (main ? tile + 32 : tile) {
        _ = context.model.lastLogits(batch[0..., ..<tile], cache: cache)
        eval(context.cache.flatMap { $0.state })
        batch = batch[0..., tile...]
    }
    return context.model.lastLogits(batch, cache: cache)
}

private func copyLastLogits(_ result: MLXArray, expectedBatchSize: Int, to logits: UnsafeMutablePointer<Float>) -> Int32 {
    let lastLogits: MLXArray
    if result.ndim == 3 {
        let batchSize = result.dim(0)
        let seqLen = result.dim(1)
        guard batchSize == expectedBatchSize, seqLen > 0 else {
            setFFIError("invalid logits shape: \(result.shape), expected batch \(expectedBatchSize)")
            return -1
        }
        if expectedBatchSize == 1 {
            lastLogits = result[0, -1, 0...]
        } else {
            lastLogits = result[0..., -1, 0...]
        }
    } else if result.ndim == 2 && expectedBatchSize == 1 {
        let seqLen = result.dim(0)
        guard seqLen > 0 else {
            setFFIError("invalid logits shape: \(result.shape)")
            return -1
        }
        lastLogits = result[-1, 0...]
    } else {
        setFFIError("unsupported logits shape: \(result.shape)")
        return -1
    }

    let logitsArray = lastLogits.dtype == .float32 ? lastLogits : lastLogits.asType(.float32)
    let logitsCount = logitsArray.size
    guard logitsCount > 0 else {
        setFFIError("invalid logits size: \(logitsCount)")
        return -1
    }

    withExtendedLifetime(logitsArray) {
        let logitsData = logitsArray.asData(access: .copy)
        logitsData.data.withUnsafeBytes { bytes in
            let floatBytes = bytes.bindMemory(to: Float.self)
            logits.initialize(from: floatBytes.baseAddress!, count: logitsCount)
        }
    }

    return 0
}

@_cdecl("rwkv_air_mlx_model_eval")
public func mlx_model_eval(
    _ handle: UnsafeMutableRawPointer?,
    _ ids: UnsafePointer<Int32>?,
    _ idsLength: Int32,
    _ logits: UnsafeMutablePointer<Float>?
) -> Int32 {
    guard let handle else {
        setFFIError("handle is null")
        return -1
    }

    guard let ids else {
        setFFIError("ids is null")
        return -1
    }

    guard let logits else {
        setFFIError("logits output pointer is null")
        return -1
    }

    guard idsLength > 0 else {
        setFFIError("ids length must be greater than 0")
        return -1
    }

    let context = Unmanaged<ModelContext>.fromOpaque(handle).takeUnretainedValue()
    context.invalidateGreedy()
    do {
        guard ensureCacheBatchSize(context, batchSize: 1) else {
            return -1
        }

        let idsArray = Array(UnsafeBufferPointer(start: ids, count: Int(idsLength)))
        let inputTokens = MLXArray(idsArray)
        let input = LMInput(tokens: inputTokens)
        let result = try evaluateModel(context, input: input)
        context.greedyLogits = result
        return copyLastLogits(result, expectedBatchSize: 1, to: logits)

    } catch {
        setFFIError("eval failed: \(error)")
        return -1
    }
}

@_cdecl("rwkv_air_mlx_model_eval_batch_tokens")
public func mlx_model_eval_batch_tokens(
    _ handle: UnsafeMutableRawPointer?,
    _ ids: UnsafePointer<Int32>?,
    _ batchSize: Int32,
    _ logits: UnsafeMutablePointer<Float>?
) -> Int32 {
    guard let handle else {
        setFFIError("handle is null")
        return -1
    }

    guard let ids else {
        setFFIError("ids is null")
        return -1
    }

    guard let logits else {
        setFFIError("logits output pointer is null")
        return -1
    }

    guard batchSize > 0 else {
        setFFIError("batch size must be greater than 0")
        return -1
    }

    let context = Unmanaged<ModelContext>.fromOpaque(handle).takeUnretainedValue()
    context.invalidateGreedy()
    let batchCount = Int(batchSize)
    do {
        guard ensureCacheBatchSize(context, batchSize: batchCount) else {
            return -1
        }

        let idsArray = Array(UnsafeBufferPointer(start: ids, count: batchCount))
        let inputTokens = MLXArray(idsArray).reshaped(batchCount, 1)
        let input = LMInput(tokens: inputTokens)
        let result = try evaluateModel(context, input: input)
        if batchCount == 1 { context.greedyLogits = result }
        return copyLastLogits(result, expectedBatchSize: batchCount, to: logits)
    } catch {
        setFFIError("batch eval failed: \(error)")
        return -1
    }
}

// MARK: - Cache I/O API

private func defaultSlotShapes(_ context: ModelContext) -> [[Int]] {
    [
        [1, 1, context.config.hiddenSize],
        [1, context.config.numHeads, context.config.headDim, context.config.headDim],
        [1, 1, context.config.hiddenSize],
    ]
}

private func slotShape(for shape: [Int]) -> [Int] {
    guard !shape.isEmpty else {
        return shape
    }
    return [1] + Array(shape.dropFirst())
}

private func slotShapes(for cache: KVCache, context: ModelContext) -> [[Int]] {
    let state = cache.state
    if state.isEmpty {
        return defaultSlotShapes(context)
    }
    return state.map { slotShape(for: $0.shape) }
}

private func elementCount(_ shape: [Int]) -> Int {
    shape.reduce(1, *)
}

private func cacheSlotSize(_ context: ModelContext, slot: Int) -> Int? {
    guard slot >= 0 else {
        setFFIError("slot must be non-negative")
        return nil
    }

    var totalSize = 0
    for cache in context.cache {
        for shape in slotShapes(for: cache, context: context) {
            totalSize += elementCount(shape) * 2
        }
    }
    return totalSize
}

private func installSlotArray(current: MLXArray?, slot: Int, slotArray: MLXArray) -> MLXArray {
    if let current {
        let target = resizeArrayBatch(current, batchSize: max(current.dim(0), slot + 1))
        target[slot ..< (slot + 1), 0...] = slotArray.asType(target.dtype)
        return target
    }

    var shape = slotArray.shape
    shape[0] = slot + 1
    let target = MLXArray.zeros(shape, dtype: slotArray.dtype)
    target[slot ..< (slot + 1), 0...] = slotArray
    return target
}

private func readCacheSlot(_ context: ModelContext, slot: Int, buffer: UnsafeMutableRawPointer?, bufferSize: Int32) -> Int32 {
    guard slot >= 0 else {
        setFFIError("slot must be non-negative")
        return -1
    }

    guard let buffer else {
        setFFIError("buffer is null")
        return -1
    }

    var slotArrays: [MLXArray] = []
    for cache in context.cache {
        let state = cache.state
        let arrays = state.isEmpty
            ? defaultSlotShapes(context).map { MLXArray.zeros($0, dtype: .float16) }
            : state

        for array in arrays {
            let slotArray: MLXArray
            if state.isEmpty {
                slotArray = array
            } else {
                guard slot < array.dim(0) else {
                    setFFIError("slot \(slot) out of range for cache batch size \(array.dim(0))")
                    return -1
                }
                slotArray = array[slot ..< (slot + 1), 0...]
            }

            slotArrays.append(slotArray.dtype == .float16 ? slotArray : slotArray.asType(.float16))
        }
    }

    guard slotArrays.reduce(0, { $0 + $1.nbytes }) <= Int(bufferSize) else {
        setFFIError("buffer too small for cache data")
        return -1
    }

    eval(slotArrays)
    var offset = 0
    let bufferPtr = buffer.assumingMemoryBound(to: UInt8.self)
    for array in slotArrays {
        withExtendedLifetime(array) {
            let arrayData = array.asData(access: .noCopyIfContiguous)
            let arraySize = arrayData.data.count
            _ = arrayData.data.withUnsafeBytes { bytes in
                memcpy(bufferPtr.advanced(by: offset), bytes.baseAddress!, arraySize)
            }
            offset += arraySize
        }
    }

    return Int32(offset)
}

private func writeCacheSlot(_ context: ModelContext, slot: Int, buffer: UnsafeRawPointer?, bufferSize: Int32) -> Int32 {
    guard slot >= 0 else {
        setFFIError("slot must be non-negative")
        return -1
    }

    guard let buffer else {
        setFFIError("buffer is null")
        return -1
    }

    let maybeExpectedSize = cacheSlotSize(context, slot: slot)
    guard let expectedSize = maybeExpectedSize, expectedSize == Int(bufferSize) else {
        setFFIError("buffer size mismatch: expected \(maybeExpectedSize ?? -1), got \(bufferSize)")
        return -1
    }

    var offset = 0
    let bufferPtr = buffer.assumingMemoryBound(to: UInt8.self)

    context.invalidateGreedy()
    for cacheIndex in 0..<context.cache.count {
        let state = context.cache[cacheIndex].state
        let shapes = slotShapes(for: context.cache[cacheIndex], context: context)
        let currentArrays: [MLXArray?] = state.isEmpty ? Array(repeating: nil, count: shapes.count) : state.map { Optional($0) }
        var cacheState: [MLXArray] = []

        for (arrayIndex, shape) in shapes.enumerated() {
            let expectedArraySize = elementCount(shape) * 2
            guard offset + expectedArraySize <= Int(bufferSize) else {
                setFFIError("buffer too small for cache data")
                return -1
            }

            let data = Data(bytes: bufferPtr.advanced(by: offset), count: expectedArraySize)
            let restoredSlot = MLXArray(data, shape, type: Float16.self)
            cacheState.append(installSlotArray(current: currentArrays[arrayIndex], slot: slot, slotArray: restoredSlot))
            offset += expectedArraySize
        }

        context.cache[cacheIndex].state = cacheState
    }

    guard offset == Int(bufferSize) else {
        setFFIError("buffer size mismatch: expected \(bufferSize), read \(offset)")
        return -1
    }

    return 0
}

private func zeroCacheSlot(_ context: ModelContext, slot: Int) -> Int32 {
    guard slot >= 0 else {
        setFFIError("slot must be non-negative")
        return -1
    }

    context.invalidateGreedy()
    for cacheIndex in 0..<context.cache.count {
        let state = context.cache[cacheIndex].state
        let shapes = slotShapes(for: context.cache[cacheIndex], context: context)
        let currentArrays: [MLXArray?] = state.isEmpty ? Array(repeating: nil, count: shapes.count) : state.map { Optional($0) }
        var cacheState: [MLXArray] = []

        for (arrayIndex, shape) in shapes.enumerated() {
            let dtype = currentArrays[arrayIndex]?.dtype ?? .float16
            let zeroSlot = MLXArray.zeros(shape, dtype: dtype)
            cacheState.append(installSlotArray(current: currentArrays[arrayIndex], slot: slot, slotArray: zeroSlot))
        }

        context.cache[cacheIndex].state = cacheState
    }

    return 0
}

@_cdecl("rwkv_air_mlx_cache_get_size")
public func mlx_cache_get_size(_ handle: UnsafeMutableRawPointer?) -> Int32 {
    guard let handle else {
        setFFIError("handle is null")
        return -1
    }

    let context = Unmanaged<ModelContext>.fromOpaque(handle).takeUnretainedValue()
    guard let totalSize = cacheSlotSize(context, slot: 0) else {
        return -1
    }
    return Int32(totalSize)
}

@_cdecl("rwkv_air_mlx_cache_read")
public func mlx_cache_read(
    _ handle: UnsafeMutableRawPointer?,
    _ buffer: UnsafeMutableRawPointer?,
    _ bufferSize: Int32
) -> Int32 {
    guard let handle else {
        setFFIError("handle is null")
        return -1
    }

    let context = Unmanaged<ModelContext>.fromOpaque(handle).takeUnretainedValue()
    return readCacheSlot(context, slot: 0, buffer: buffer, bufferSize: bufferSize)
}

@_cdecl("rwkv_air_mlx_cache_write")
public func mlx_cache_write(
    _ handle: UnsafeMutableRawPointer?,
    _ buffer: UnsafeRawPointer?,
    _ bufferSize: Int32
) -> Int32 {
    guard let handle else {
        setFFIError("handle is null")
        return -1
    }

    let context = Unmanaged<ModelContext>.fromOpaque(handle).takeUnretainedValue()
    return writeCacheSlot(context, slot: 0, buffer: buffer, bufferSize: bufferSize)
}

@_cdecl("rwkv_air_mlx_cache_read_slot")
public func mlx_cache_read_slot(
    _ handle: UnsafeMutableRawPointer?,
    _ slot: Int32,
    _ buffer: UnsafeMutableRawPointer?,
    _ bufferSize: Int32
) -> Int32 {
    guard let handle else {
        setFFIError("handle is null")
        return -1
    }

    let context = Unmanaged<ModelContext>.fromOpaque(handle).takeUnretainedValue()
    return readCacheSlot(context, slot: Int(slot), buffer: buffer, bufferSize: bufferSize)
}

@_cdecl("rwkv_air_mlx_cache_write_slot")
public func mlx_cache_write_slot(
    _ handle: UnsafeMutableRawPointer?,
    _ slot: Int32,
    _ buffer: UnsafeRawPointer?,
    _ bufferSize: Int32
) -> Int32 {
    guard let handle else {
        setFFIError("handle is null")
        return -1
    }

    let context = Unmanaged<ModelContext>.fromOpaque(handle).takeUnretainedValue()
    return writeCacheSlot(context, slot: Int(slot), buffer: buffer, bufferSize: bufferSize)
}

@_cdecl("rwkv_air_mlx_cache_zero_slot")
public func mlx_cache_zero_slot(
    _ handle: UnsafeMutableRawPointer?,
    _ slot: Int32
) -> Int32 {
    guard let handle else {
        setFFIError("handle is null")
        return -1
    }

    let context = Unmanaged<ModelContext>.fromOpaque(handle).takeUnretainedValue()
    return zeroCacheSlot(context, slot: Int(slot))
}


@_cdecl("rwkv_air_pair_count")
public func rwkv_air_pair_count(_ handle: UnsafeMutableRawPointer?) -> Int64 {
    guard let handle else { return -1 }
    return Unmanaged<ModelContext>.fromOpaque(handle).takeUnretainedValue().model.compiledPairs
}
