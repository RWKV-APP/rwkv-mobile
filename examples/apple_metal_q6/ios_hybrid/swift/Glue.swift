import Foundation
import MLX
import MLXNN
struct LMInput { let tokens: MLXArray }
public protocol KVCache:AnyObject { var state:[MLXArray] {get set} }
public final class RwkvCache:KVCache {
    var cache:[MLXArray?] = [nil,nil,nil]
    public var state:[MLXArray] { get {cache.compactMap{$0}} set {cache=newValue.map{$0 as MLXArray?}} }
    public subscript(i:Int)->MLXArray? {get{cache[i]} set{cache[i]=newValue}}
}
public func loadWeights(
    modelDirectory: URL, model: Rwkv7Model,
    quantization: BaseConfiguration.Quantization? = nil,
    perLayerQuantization: BaseConfiguration.PerLayerQuantization? = nil
) throws {
    // load the weights
    var weights = [String: MLXArray]()
    // Only load regular top-level shards, as validated by the native provider.
    let files = try FileManager.default.contentsOfDirectory(
        at: modelDirectory, includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey])
    for url in files {
        if url.pathExtension == "safetensors" {
            let attrs = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            guard attrs.isRegularFile == true, attrs.isSymbolicLink != true else {
                throw CocoaError(.fileReadCorruptFile)
            }
            let w = try loadArrays(url: url)
            for (key, value) in w {
                guard weights[key] == nil else { throw CocoaError(.fileReadCorruptFile) }
                weights[key] = value
            }
        }
    }

    // per-model cleanup
    weights = model.sanitize(weights: weights)

    // quantize if needed
    if quantization != nil || perLayerQuantization != nil {
        quantize(model: model) { path, module in
            if weights["\(path).scales"] != nil {
                if let perLayerQuantization {
                    return perLayerQuantization.quantization(layer: path)?.asTuple
                } else {
                    return quantization?.asTuple
                }
            } else {
                return nil
            }
        }
    }

    // apply the loaded weights
    let parameters = ModuleParameters.unflattened(weights)
    try model.update(parameters: parameters, verify: [.all])

    eval(model)
}
