//
//  Rwkv7.swift
//  mlx-swift-examples
//
//  Created by Molly Sophia on 2025/10/29.
//

import Foundation
import MLX
import MLXFast

import MLXNN
import MLXRandom
import Metal

public struct Rwkv7Configuration: Codable, Sendable {
    var modelType: String
    var vocabularySize: Int
    var hiddenSize: Int
    var intermediateSize: Int
    var normEps: Float
    var headDim: Int
    var numHiddenLayers: Int
    var aLowRankDim: Int
    var vLowRankDim: Int
    var gateLowRankDim: Int
    var decayLowRankDim: Int
    private let _tieWordEmbeddings: Bool?
    public var tieWordEmbeddings: Bool { _tieWordEmbeddings ?? false }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabularySize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case normEps = "norm_eps"
        case headDim = "head_dim"
        case numHiddenLayers = "num_hidden_layers"
        case aLowRankDim = "a_low_rank_dim"
        case vLowRankDim = "v_low_rank_dim"
        case gateLowRankDim = "gate_low_rank_dim"
        case decayLowRankDim = "decay_low_rank_dim"
        case _tieWordEmbeddings = "tie_word_embeddings"
    }
}

private class LayerNormPerHead: Module, UnaryLayer {
    let weight: MLXArray
    let bias: MLXArray
    let eps: Float

    public init(headDim: Int, numHeads: Int, eps: Float = 64e-5) {
        self.weight = MLXArray.ones([numHeads, headDim])
        self.bias = MLXArray.zeros([numHeads, headDim])
        self.eps = eps
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        return self.weight * MLXFast.layerNorm(x, eps: eps) + self.bias
    }
}

private class TokenShift: Module {
    func callAsFunction(_ x: MLXArray, _ cache: MLXArray?) -> MLXArray {
        let (B, L, D) = (x.dim(0), x.dim(1), x.dim(2))

        let cache = cache ?? MLXArray.zeros([B, 1, D], dtype: x.dtype)

        if L > 1 {
            return concatenated([cache, x[0..., ..<(L - 1), 0...]], axis: 1)
        } else {
            return cache
        }
    }
}

private func compileAddCMul() -> @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray {
    compile(shapeless: true) { x, y, z in
        x + y * z
    }
}

private func compileL2Norm() -> @Sendable (MLXArray) -> MLXArray {
    compile(shapeless: true) { x in
        x / maximum(norm(x, axis: -1, keepDims: true), MLXArray(1e-7))
    }
}

private let rwkvAddCMul = compileAddCMul()
private let rwkvL2Norm = compileL2Norm()

private let rwkvValueRowsSupported = GPU.deviceInfo().architecture.hasPrefix("applegpu_g16")

// Automatic defaults are limited to the desktop GPU measured by the paired gates.
private let rwkvMeasuredDesktop: Bool = {
    #if os(macOS)
    return MTLCreateSystemDefaultDevice()?.name == "Apple M4 Pro"
        && rwkvValueRowsSupported
    #else
    return false
    #endif
}()
private let rwkvValueRowsEnabled = (ProcessInfo.processInfo.environment["RWKV_MLX_VALUE_ROWS"]
    ?? (rwkvMeasuredDesktop ? "8" : "1")) == "8"
private let rwkvTraceWkvLaunch = ProcessInfo.processInfo.environment["RWKV_MLX_TRACE_WKV"] == "1"

// Keep the original affine QMV reduction and half rounding. Merging the
// high/low pieces of a 6-bit coefficient changes recurrent state. Each lane
// reads eight coefficients as three aligned words for the seven-token tail.
private func makeQ6Projection(
    _ name: String, extra: [String] = [], triple: Bool = false, store: String
) -> MLXFast.MLXFastKernel {
    let names = ["act", "packedW", "scaleW", "biasW"]
    let select = triple ? """
        uint first = thread_position_in_grid.y * Rows;
        uint matrix = first < N ? 0 : (first < N + M ? 1 : 2);
        auto act = matrix == 0 ? act0 : (matrix == 1 ? act1 : act2);
        auto packedW = matrix == 0 ? packedW0 : (matrix == 1 ? packedW1 : packedW2);
        auto scaleW = matrix == 0 ? scaleW0 : (matrix == 1 ? scaleW1 : scaleW2);
        auto biasW = matrix == 0 ? biasW0 : (matrix == 1 ? biasW1 : biasW2);
        uint row0 = first - (matrix == 0 ? 0 : (matrix == 1 ? N : N + M));
        """ : "uint row0 = thread_position_in_grid.y * Rows;"
    return MLXFast.metalKernel(
        name: name,
        inputNames: triple ? (0..<3).flatMap { i in names.map { $0 + String(i) } } : names + extra,
        outputNames: triple ? ["y0", "y1", "y2"] : ["out"],
        source: """
        uint lane = thread_index_in_simdgroup;
        \(select)
        auto words = (const device ushort*)packedW;
        float sums[Rows][T] = {};
        for (uint block = 0; block < K; block += 256) {
            uint col = block + lane * 8;
            uint group = col / 64;
            for (int t = 0; t < T; ++t) {
                auto x = act + col + K*t;
                float total = 0;
                float values[8];
                for (uint j = 0; j < 8; j += 4) {
                    total += x[j] + x[j+1] + x[j+2] + x[j+3];
                    values[j] = x[j];
                    values[j+1] = x[j+1] / 64.f;
                    values[j+2] = x[j+2] / 16.f;
                    values[j+3] = x[j+3] / 4.f;
                }
                // Only the squared ReLU input is nonnegative. An exact zero
                // sum here means all eight weights can be left unread.
                if (SkipZeros && total == 0.f) continue;
                for (uint r = 0; r < Rows; ++r) {
                    uint row = row0 + r;
                    uint index = row * (K / 64) + group;
                    auto ptr = words + (row * K + col) / 8 * 3;
                    ushort a = ptr[0], b = ptr[1], c = ptr[2];
                    uchar bytes[6] = {uchar(a),uchar(a >> 8),uchar(b),uchar(b >> 8),uchar(c),uchar(c >> 8)};
                    float product = 0;
                    for (uint p = 0; p < 2; ++p) {
                        auto v = values + 4 * p;
                        auto w = bytes + 3 * p;
                        product += (w[0] & 63) * v[0];
                        product += (w[0] & 192) * v[1];
                        product += (w[1] & 15) * (256.f * v[1]);
                        product += (w[1] & 240) * v[2];
                        product += (w[2] & 3) * (256.f * v[2]);
                        product += (w[2] & 252) * v[3];
                    }
                    sums[r][t] += float(scaleW[index]) * product + total * float(biasW[index]);
                }
            }
        }
        for (int t = 0; t < T; ++t) for (uint r = 0; r < Rows; ++r) {
            float answer = simd_sum(sums[r][t]);
            if (lane == 0) {
                uint i = t * N + row0 + r;
                // Round the projection before any half-precision epilogue.
                half y = half(answer);
                \(store)
            }
        }
        """)
}

private let rwkvQ6Group = makeQ6Projection(
    "rwkv_q6_group", triple: true,
    store: "if (matrix == 0) y0[i] = y; else if (matrix == 1) y1[i] = y; else y2[i] = y;")

private func affineQ6(_ layer: Linear, width: Int) -> (QuantizedLinear, MLXArray)? {
    guard let q = layer as? QuantizedLinear, q.bits == 6, q.groupSize == 64,
        q.mode == .affine, q.bias == nil, let biases = q.biases,
        q.weight.dtype == .uint32, q.scales.dtype == .float16, biases.dtype == .float16,
        q.weight.ndim == 2, q.weight.dim(1) * 32 == width * 6,
        q.scales.shape == [q.weight.dim(0), width / 64], biases.shape == q.scales.shape
    else { return nil }
    return (q, biases)
}

// Each SIMD group owns two rows of one matrix. No concatenated weights,
// padding or cross-matrix reductions. The third projection may be wider.
private func rwkvGroup(_ projections: [(Linear, MLXArray)]) -> [MLXArray]? {
    guard rwkvFuse, projections.count == 3 else { return nil }
    var bindings = [MLXArray]()
    var rows = [Int]()
    for (layer, x) in projections {
        guard x.shape == [1, 1, 2560], x.dtype == .float16,
            let (q, biases) = affineQ6(layer, width: 2560)
        else { return nil }
        bindings += [x, q.weight, q.scales, biases]
        rows.append(q.weight.dim(0))
    }
    guard rows == [2560, 2560, 2560] || rows == [96, 96, 320] else { return nil }
    if rwkvTraceQ6 { print("RWKV_Q6 group \(rows)") }
    return rwkvQ6Group(bindings,
        template: [("K", 2560), ("T", 1), ("N", rows[0]), ("M", rows[1]), ("Rows", 2), ("SkipZeros", 0)],
        grid: (32, rows.reduce(0, +) / 2, 1), threadGroup: (32, 2, 1),
        outputShapes: rows.map { [1, 1, $0] }, outputDTypes: [.float16, .float16, .float16])
}

private let rwkvQ6Projection = makeQ6Projection("rwkv_q6_projection", store: "out[i] = y;")
private let rwkvQ6Add = makeQ6Projection(
    "rwkv_q6_add", extra: ["skipInput"], store: "out[i] = skipInput[i] + y;")
private let rwkvQ6Squared = makeQ6Projection(
    "rwkv_q6_squared", store: "half a = max(y, half(0)); out[i] = a * a;")

private enum Q6Epilogue {
    case plain, add(MLXArray), squaredReLU

    func apply(_ x: MLXArray) -> MLXArray {
        switch self {
        case .plain: return x
        case .add(let skip): return skip + x
        case .squaredReLU: return reluSquared(x)
        }
    }
}

private let rwkvTail = rwkvMeasuredDesktop &&
    ProcessInfo.processInfo.environment["RWKV_MLX_DISABLE_Q6_TAIL"] != "1"
private let rwkvVector = rwkvMeasuredDesktop &&
    ProcessInfo.processInfo.environment["RWKV_MLX_Q6_VECTOR"] == "1"
private let rwkvFuse = rwkvVector &&
    ProcessInfo.processInfo.environment["RWKV_MLX_Q6_FUSE"] == "1"
private let rwkvTraceQ6 = ProcessInfo.processInfo.environment["RWKV_MLX_TRACE_Q6"] == "1"

private func rwkvProjection(
    _ layer: Linear, _ input: MLXArray, afterSquaredReLU: Bool = false,
    then epilogue: Q6Epilogue = .plain
) -> MLXArray {
    guard input.ndim == 3, input.dim(0) == 1, input.dtype == .float16 else {
        return epilogue.apply(layer(input))
    }
    let t = input.dim(1), k = input.dim(2)
    guard (t == 7 && rwkvTail) || (t == 1 && rwkvVector),
        k == 2560 || k == 10240,
        let (q, biases) = affineQ6(layer, width: k)
    else { return epilogue.apply(layer(input)) }
    let n = q.weight.dim(0)
    guard n == 2560 || n == 10240 || n == 65536 else {
        return epilogue.apply(layer(input))
    }
    let sparse = afterSquaredReLU && t == 1 && k == 10240 && n == 2560
    let rows = t == 7 ? 1 : (sparse ? 8 : 2)
    let groups = sparse ? 1 : 2
    if rwkvTraceQ6 { print("RWKV_Q6 T=\(t) K=\(k) N=\(n) rows=\(rows) groups=\(groups)") }
    var kernel = rwkvQ6Projection
    var inputs = [input, q.weight, q.scales, biases]
    var remaining = epilogue
    if rwkvFuse {
        switch epilogue {
        case .add(let skip) where skip.dtype == .float16 && skip.shape == [1, t, n]:
            kernel = rwkvQ6Add
            inputs.append(skip)
            remaining = .plain
            if rwkvTraceQ6 { print("RWKV_Q6 add T=\(t) K=\(k)") }
        case .squaredReLU:
            kernel = rwkvQ6Squared
            remaining = .plain
            if rwkvTraceQ6 { print("RWKV_Q6 squared T=\(t) N=\(n)") }
        default: break
        }
    }
    let output = kernel(
        inputs,
        template: [("K", k), ("T", t), ("N", n), ("Rows", rows), ("SkipZeros", sparse ? 1 : 0)],
        grid: (32, n / rows, 1), threadGroup: (32, groups, 1),
        outputShapes: [[1, t, n]], outputDTypes: [.float16])[0]
    return remaining.apply(output)
}

private func makeWkv7Kernel() -> MLXFast.MLXFastKernel? {
    let source = """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / H;
        auto h_idx = n % H;
        constexpr int n_per_t = D / 32;

        // [B, T, H, D]
        auto r_ = r + b_idx * T * H * D + h_idx * D;
        auto w_ = w + b_idx * T * H * D + h_idx * D;
        auto k_ = k + b_idx * T * H * D + h_idx * D;
        auto v_ = v + b_idx * T * H * D + h_idx * D;
        auto a_ = a + b_idx * T * H * D + h_idx * D;
        auto b_ = b + b_idx * T * H * D + h_idx * D;
        y += b_idx * T * H * D + h_idx * D;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        // state_in, state_out: [B, H, D, D]
        auto i_state = state_in  + (n * D + dv_idx) * D;
        auto o_state = state_out + (n * D + dv_idx) * D;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {{
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }}

        for (int t = 0; t < T; ++t) {{
          float sa = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {{
            auto s_idx = n_per_t * dk_idx + i;
            sa += state[i] * a_[s_idx];
            state[i] = state[i] * w_[s_idx];
          }}
          sa = simd_sum(sa);

          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {{
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + k_[s_idx] * v_[dv_idx] + sa * b_[s_idx];
            out += state[i] * r_[s_idx];
          }}
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) {{
            y[dv_idx] = static_cast<InT>(out);
          }}

          // Increment data pointers to next time step
          r_ += H * D;
          w_ += H * D;
          k_ += H * D;
          v_ += H * D;
          a_ += H * D;
          b_ += H * D;
          y  += H * D;
        }}
        for (int i = 0; i < n_per_t; ++i) {{
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<InT>(state[i]);
        }}
    """

    return MLXFast.metalKernel(
        name: "wkv7_kernel",
        inputNames: ["r", "w", "k", "v", "a", "b", "state_in", "T"],
        outputNames: ["y", "state_out"],
        source: source
    )
}

private func makeWkv7ValueRowsKernel() -> MLXFast.MLXFastKernel? {
    let source = """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / H;
        auto h_idx = n % H;
        constexpr int n_per_t = D / 32;
        auto r_ = r + b_idx * T * H * D + h_idx * D;
        auto w_ = w + b_idx * T * H * D + h_idx * D;
        auto k_ = k + b_idx * T * H * D + h_idx * D;
        auto v_ = v + b_idx * T * H * D + h_idx * D;
        auto a_ = a + b_idx * T * H * D + h_idx * D;
        auto b_ = b + b_idx * T * H * D + h_idx * D;
        y += b_idx * T * H * D + h_idx * D;
        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_base = thread_position_in_grid.y * ValueRows;
        float state[ValueRows][n_per_t];
        for (int row = 0; row < ValueRows; ++row) {
          auto i_state = state_in + (n * D + dv_base + row) * D;
          for (int i = 0; i < n_per_t; ++i) {
            state[row][i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
          }
        }
        for (int t = 0; t < T; ++t) {
          float sa[ValueRows] = {};
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            auto ai = a_[s_idx];
            auto wi = w_[s_idx];
            for (int row = 0; row < ValueRows; ++row) {
              sa[row] += state[row][i] * ai;
              state[row][i] = state[row][i] * wi;
            }
          }
          for (int row = 0; row < ValueRows; ++row) sa[row] = simd_sum(sa[row]);
          float out[ValueRows] = {};
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            auto ki = k_[s_idx];
            auto bi = b_[s_idx];
            auto ri = r_[s_idx];
            for (int row = 0; row < ValueRows; ++row) {
              state[row][i] = state[row][i] + ki * v_[dv_base + row] + sa[row] * bi;
              out[row] += state[row][i] * ri;
            }
          }
          for (int row = 0; row < ValueRows; ++row) {
            out[row] = simd_sum(out[row]);
            if (thread_index_in_simdgroup == 0) y[dv_base + row] = static_cast<InT>(out[row]);
          }
          r_ += H * D;
          w_ += H * D;
          k_ += H * D;
          v_ += H * D;
          a_ += H * D;
          b_ += H * D;
          y += H * D;
        }
        for (int row = 0; row < ValueRows; ++row) {
          auto o_state = state_out + (n * D + dv_base + row) * D;
          for (int i = 0; i < n_per_t; ++i) o_state[n_per_t * dk_idx + i] = static_cast<InT>(state[row][i]);
        }
    """

    return MLXFast.metalKernel(
        name: "wkv7_value_rows_kernel",
        inputNames: ["r", "w", "k", "v", "a", "b", "state_in", "T"],
        outputNames: ["y", "state_out"],
        source: source
    )
}

private final class Wkv7KernelManager: @unchecked Sendable {
    static let shared = Wkv7KernelManager()

    let wkv7Kernel: MLXFast.MLXFastKernel?
    let valueRowsKernel: MLXFast.MLXFastKernel?

    private init() {
        wkv7Kernel = makeWkv7Kernel()
        valueRowsKernel = makeWkv7ValueRowsKernel()
    }
}

func wkv7Kernel(
    r: MLXArray,
    w: MLXArray,
    k: MLXArray,
    v: MLXArray,
    a: MLXArray,
    b: MLXArray,
    state: MLXArray,
) -> (MLXArray, MLXArray) {
    let (B, T, H, D) = (r.dim(0), r.dim(1), r.dim(2), r.dim(3))
    let inputType = r.dtype

    if inputType == .float16, D == 64, H == 40, T > 16,
        let kernel = Wkv7KernelManager.shared.valueRowsKernel {
        if rwkvTraceWkvLaunch {
            print("RWKV_WKV_LAUNCH valueRows=8 groupRows=4 B=\(B) T=\(T) H=\(H) D=\(D)")
        }
        let outputs = kernel(
            [r, w, k, v, a, b, state, T],
            template: [("InT", inputType), ("H", H), ("D", D), ("ValueRows", 8)],
            grid: (32, D / 8, B * H), threadGroup: (32, 4, 1),
            outputShapes: [[B, T, H, D], state.shape], outputDTypes: [inputType, inputType]
        )
        return (outputs[0], outputs[1])
    }
    if rwkvTraceWkvLaunch {
        print("RWKV_WKV_LAUNCH valueRows=1 groupRows=4 B=\(B) T=\(T) H=\(H) D=\(D)")
    }

    guard let kernel = Wkv7KernelManager.shared.wkv7Kernel else {
        fatalError("Wkv7 kernel not available")
    }

    let outputs = kernel(
        [r, w, k, v, a, b, state, T],
        template: [
            ("InT", inputType),
            ("H", H),
            ("D", D),
        ],
        grid: (32, D, B * H),
        threadGroup: (32, 4, 1),
        outputShapes: [[B, T, H, D], state.shape],
        outputDTypes: [inputType, inputType]
    )

    return (outputs[0], outputs[1])
}

private func Wkv7StepOps(r: MLXArray, w: MLXArray, k: MLXArray, v: MLXArray, a: MLXArray, b: MLXArray, state: MLXArray) -> (MLXArray, MLXArray) {
    let sab = matmul(matmul(state, a[.ellipsis, .newAxis]), b[.ellipsis, .newAxis, 0...])
    let updatedState = state * w[.ellipsis, .newAxis, 0...] +
        matmul(v[.ellipsis, .newAxis], k[.ellipsis, .newAxis, 0...]) +
        sab
    let y = matmul(updatedState, r[.ellipsis, .newAxis])
    return (y, updatedState)
}

private class LoRAMLP: Module, UnaryLayer {
    @ModuleInfo(key: "down_proj") var downProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    let activation: UnaryLayer

    public init(inputDim: Int, outputDim: Int, lowRankDim: Int, bias: Bool = true, activation: String) {
        if activation == "tanh" {
            self.activation = Tanh()
        } else if activation == "sigmoid" {
            self.activation = Sigmoid()
        } else if activation == "relu" {
            self.activation = ReLU()
        } else if activation == "identity" {
            self.activation = Identity()
        } else {
            fatalError("Invalid activation: \(activation)")
        }

        self._downProj.wrappedValue = Linear(inputDim, lowRankDim, bias: false)
        self._upProj.wrappedValue = Linear(lowRankDim, outputDim, bias: bias)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        self(x, down: nil)
    }

    func callAsFunction(_ x: MLXArray, down: MLXArray?) -> MLXArray {
        upProj(activation(down ?? downProj(x)))
    }
}

private let rwkvPrefill = true

// MLX normalizes each head independently. Fuse the remaining pointwise work
// without contracting half multiplications and additions into an FMA.
private let rwkvPostWkv = MLXFast.metalKernel(
    name: "rwkv_post_wkv",
    inputNames: ["x", "weight", "bias", "rk", "value", "gate"], outputNames: ["y"],
    source: """
        #pragma clang fp contract(off)
        uint i = thread_position_in_grid.x;
        uint d = i % D;
        half v = weight[d] * x[i] + bias[d];
        y[i] = (v + rk[i / 64] * value[i]) * gate[i];
        """)

private class Rwkv7TimeMixing: Module {
    let config: Rwkv7Configuration
    let layerIdx: Int
    let hiddenSize: Int
    let headDim: Int
    let numHeads: Int
    let aLowRankDim: Int
    let vLowRankDim: Int
    let gateLowRankDim: Int
    let decayLowRankDim: Int

    let tokenShift: TokenShift

    @ModuleInfo(key: "x_r") var xR: MLXArray
    @ModuleInfo(key: "x_w") var xW: MLXArray
    @ModuleInfo(key: "x_k") var xK: MLXArray
    @ModuleInfo(key: "x_v") var xV: MLXArray
    @ModuleInfo(key: "x_a") var xA: MLXArray
    @ModuleInfo(key: "x_g") var xG: MLXArray

    @ModuleInfo(key: "k_k") var kK: MLXArray
    @ModuleInfo(key: "k_a") var kA: MLXArray
    @ModuleInfo(key: "r_k") var rK: MLXArray

    @ModuleInfo(key: "r_proj") var rProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    @ModuleInfo(key: "g_norm") var gNorm: LayerNormPerHead
    @ModuleInfo(key: "w_lora") var wLora: LoRAMLP
    @ModuleInfo(key: "a_lora") var aLora: LoRAMLP
    @ModuleInfo(key: "g_lora") var gLora: LoRAMLP
    @ModuleInfo(key: "v_lora") var vLora: LoRAMLP?

    init(_ config: Rwkv7Configuration, layerIdx: Int) {
        self.config = config
        self.layerIdx = layerIdx

        self.hiddenSize = config.hiddenSize
        self.headDim = config.headDim
        self.numHeads = hiddenSize / headDim
        self.aLowRankDim = config.aLowRankDim
        self.vLowRankDim = config.vLowRankDim
        self.gateLowRankDim = config.gateLowRankDim
        self.decayLowRankDim = config.decayLowRankDim

        self._xR.wrappedValue = MLXArray.zeros([1, 1, hiddenSize])
        self._xW.wrappedValue = MLXArray.zeros([1, 1, hiddenSize])
        self._xK.wrappedValue = MLXArray.zeros([1, 1, hiddenSize])
        self._xV.wrappedValue = MLXArray.zeros([1, 1, hiddenSize])
        self._xA.wrappedValue = MLXArray.zeros([1, 1, hiddenSize])
        self._xG.wrappedValue = MLXArray.zeros([1, 1, hiddenSize])
        self._kK.wrappedValue = MLXArray.zeros([numHeads, headDim])
        self._kA.wrappedValue = MLXArray.zeros([numHeads, headDim])
        self._rK.wrappedValue = MLXArray.zeros([numHeads, headDim])

        self._rProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        self._kProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        self._vProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)
        self._oProj.wrappedValue = Linear(hiddenSize, hiddenSize, bias: false)

        self._wLora.wrappedValue = LoRAMLP(
            inputDim: hiddenSize, outputDim: hiddenSize, lowRankDim: decayLowRankDim, activation: "tanh"
        )
        self._aLora.wrappedValue = LoRAMLP(
            inputDim: hiddenSize, outputDim: hiddenSize, lowRankDim: aLowRankDim, activation: "identity"
        )
        self._gLora.wrappedValue = LoRAMLP(
            inputDim: hiddenSize, outputDim: hiddenSize, lowRankDim: gateLowRankDim, bias: false, activation: "sigmoid"
        )
        if layerIdx > 0 {
            self._vLora.wrappedValue = LoRAMLP(
                inputDim: hiddenSize, outputDim: hiddenSize, lowRankDim: vLowRankDim, activation: "identity"
            )
        } else {
            self._vLora.wrappedValue = nil
        }

        self.tokenShift = TokenShift()
        self._gNorm.wrappedValue = LayerNormPerHead(headDim: headDim, numHeads: numHeads)
    }

    func _wkv7(r: MLXArray, w: MLXArray, k: MLXArray, v: MLXArray, a: MLXArray, b: MLXArray, state: MLXArray?, useKernel: Bool = true) -> (MLXArray, MLXArray) {
        let (B, L) = (r.dim(0), r.dim(1))

        var state = state ?? MLXArray.zeros([B, self.numHeads, self.headDim, self.headDim], dtype: r.dtype)

        if !useKernel || Wkv7KernelManager.shared.wkv7Kernel == nil {
            var ys = Array<MLXArray>();
            for t in 0 ..< L {
                let (y, updatedState) = Wkv7StepOps(
                    r: r[0..., t, 0..., 0...],
                    w: w[0..., t, 0..., 0...],
                    k: k[0..., t, 0..., 0...],
                    v: v[0..., t, 0..., 0...],
                    a: a[0..., t, 0..., 0...],
                    b: b[0..., t, 0..., 0...],
                    state: state,
                )
                ys.append(y)
                state = updatedState
            }
            return (concatenated(ys, axis: 1).asType(r.dtype), state)
        } else {
            return wkv7Kernel(r: r, w: w, k: k, v: v, a: a, b: b, state: state)
        }
    }

    func callAsFunction(
        _ x: MLXArray, vFirst: MLXArray?, cache: KVCache?,
        fastPrefill: Bool, suffixOnly: Bool, residual: MLXArray
    ) -> (MLXArray, MLXArray?) {
        let (B, L, D) = (x.dim(0), x.dim(1), x.dim(2))

        var tokenShiftCache: MLXArray? = nil
        var stateCache: MLXArray? = nil
        if let cache = cache as? RwkvCache {
            tokenShiftCache = cache[0]
            stateCache = cache[1]
        }

        let xPrev = self.tokenShift(x, tokenShiftCache)
        let xDelta = xPrev - x

        let xR = rwkvAddCMul(x, xDelta, self.xR)
        let xW = rwkvAddCMul(x, xDelta, self.xW)
        let xK = rwkvAddCMul(x, xDelta, self.xK)
        let xV = rwkvAddCMul(x, xDelta, self.xV)
        let xA = rwkvAddCMul(x, xDelta, self.xA)
        let xG = rwkvAddCMul(x, xDelta, self.xG)

        let kvr = L == 1 && rwkvFuse ? rwkvGroup([(kProj, xK), (vProj, xV), (rProj, xR)]) : nil
        let key = (kvr?[0] ?? rwkvProjection(kProj, xK)).reshaped(B, L, numHeads, headDim)
        let value = (kvr?[1] ?? rwkvProjection(vProj, xV)).reshaped(B, L, numHeads, headDim)
        let receptance = (kvr?[2] ?? rwkvProjection(rProj, xR)).reshaped(B, L, numHeads, headDim)
        let awg = L == 1 && rwkvFuse
            ? rwkvGroup([(aLora.downProj, xA), (wLora.downProj, xW), (gLora.downProj, xG)]) : nil
        let iclr = sigmoid(aLora(xA, down: awg?[0])).reshaped(B, L, numHeads, headDim)
        let gate = gLora(xG, down: awg?[2])

        var vFirst: MLXArray? = vFirst
        var valueFinal: MLXArray? = nil

        if self.layerIdx == 0 {
            vFirst = value
            valueFinal = value
        } else {
            let vV = sigmoid(self.vLora!(xV)).reshaped(B, L, numHeads, headDim)
            valueFinal = rwkvAddCMul(value, vFirst! - value, vV)
        }

        var decay = sigmoid(wLora(xW, down: awg?[1]).reshaped(B, L, numHeads, headDim)).asType(.float32)
        decay = exp(-0.606531 * decay).asType(receptance.dtype)
        let kK: MLXArray = rwkvL2Norm(key * self.kK)
        let keyFinal = key * (1 + (iclr - 1) * self.kA)
        let a = -kK
        let b = kK * iclr

        var (out, updatedState) = _wkv7(r: receptance, w: decay, k: keyFinal, v: valueFinal!, a: a, b: b, state: stateCache)
        let rk = (receptance * keyFinal * self.rK).sum(axis: -1, keepDims: true)
        let heads = out.reshaped(B, L, numHeads, headDim)
        let fuseShort = rwkvFuse && B == 1 && D == 2560 && headDim == 64
            && (L == 1 || (L == 7 && rwkvTail))
        if fastPrefill || fuseShort, out.dtype == .float16, rk.dtype == .float16,
            self.gNorm.weight.shape == [numHeads, headDim],
            self.gNorm.bias.shape == [numHeads, headDim],
            self.gNorm.weight.dtype == .float16, self.gNorm.bias.dtype == .float16,
            gate.dtype == .float16, valueFinal!.dtype == .float16 {
            let norm = MLXFast.layerNorm(heads, eps: self.gNorm.eps)
            out = rwkvPostWkv(
                [norm, self.gNorm.weight, self.gNorm.bias, rk, valueFinal!, gate],
                template: [("D", D)], grid: (L * D, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[B, L, D]], outputDTypes: [.float16])[0]
            if rwkvTraceQ6 && layerIdx == 0 { print("RWKV_Q6 postWkv L=\(L)") }
        } else {
            out = (self.gNorm(heads) + rk * valueFinal!).reshaped(B, L, D) * gate
        }

        if let cache = cache as? RwkvCache {
            cache[0] = x[0..., (L - 1)..., 0...]
            cache[1] = updatedState
        }

        // All recurrent updates above need the complete prompt. Only the final
        // block can discard old rows after WKV. Keep a full 32-row tile so
        // the final 16 projected rows all see their real FFN shift predecessor.
        if suffixOnly { out = out[0..., (-32)..., 0...] }
        out = rwkvProjection(self.oProj, out, then: .add(residual))
        return (out, vFirst)
    }
}

private let rwkvFfnTiles = rwkvMeasuredDesktop &&
    ProcessInfo.processInfo.environment["RWKV_MLX_FFN_TILES"] == "1"
private let rwkvExpandTile = FfnTile(128, 32, 64, 4, 1, 0, 0)
private let rwkvContractTile = FfnTile(128, 32, 32, 4, 1, 0, 1)

private class Rwkv7ChannelMixing: Module {
    @ModuleInfo(key: "key") var key: Linear
    @ModuleInfo(key: "value") var value: Linear
    let tokenShift: TokenShift
    @ModuleInfo(key: "x_k") var xK: MLXArray

    init(_ config: Rwkv7Configuration) {
        self._key.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._value.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
        self._xK.wrappedValue = MLXArray.zeros([config.hiddenSize])
        self.tokenShift = TokenShift()
    }

    func callAsFunction(_ x: MLXArray, _ cache: KVCache?, residual: MLXArray) -> MLXArray {
        let (_, L, _) = (x.dim(0), x.dim(1), x.dim(2))
        var state: MLXArray? = nil
        if let cache = cache as? RwkvCache {
            state = cache[2]
            cache[2] = x[0..., (L - 1)..., 0...]
        }
        let xPrev = self.tokenShift(x, state)
        let xx = rwkvAddCMul(x, xPrev - x, self.xK)
        if rwkvFfnTiles, L == 512, xx.shape == [1, L, 2560], xx.dtype == .float16,
            residual.shape == xx.shape, residual.dtype == .float16,
            let (up, ub) = affineQ6(self.key, width: 2560), up.weight.dim(0) == 10240,
            let (down, db) = affineQ6(self.value, width: 10240), down.weight.dim(0) == 2560 {
            if rwkvTraceQ6 { print("RWKV_Q6 ffn tiled L=512") }
            let hidden = rwkvExpandTile.run(xx, up.weight, up.scales, ub, residual)
            return rwkvContractTile.run(hidden, down.weight, down.scales, db, residual)
        }
        let hidden = rwkvProjection(self.key, xx, then: .squaredReLU)
        return rwkvProjection(self.value, hidden, afterSquaredReLU: true, then: .add(residual))
    }
}

// Recurrent state remains explicit graph input/output in the measured decode scope.
private let rwkvCompileScopeOverride = ProcessInfo.processInfo.environment["RWKV_MLX_COMPILE_SCOPE"]
private let rwkvCompileScope = rwkvCompileScopeOverride ?? (rwkvMeasuredDesktop ? "step" : "baseline")

private class Rwkv7Layer: Module {
    let config: Rwkv7Configuration
    let attn: Rwkv7TimeMixing
    let ffn: Rwkv7ChannelMixing
    @ModuleInfo(key: "attn_norm") var attnNorm: LayerNorm
    @ModuleInfo(key: "ffn_norm") var ffnNorm: LayerNorm
    @ModuleInfo(key: "pre_norm") var preNorm: LayerNorm?

    let layerIdx: Int

    private lazy var compiledDecode = compile { [unowned self] (inputs: [MLXArray]) in
        precondition(inputs.count == 5)
        print("RWKV_MLX_TRACE layer=\(self.layerIdx) batch=\(inputs[0].dim(0))")
        let cache = RwkvCache()
        cache.state = Array(inputs[2...])
        let (x, vFirst) = self.forward(inputs[0], vFirst: self.layerIdx == 0 ? nil : inputs[1], cache: cache)
        return [x, vFirst!] + cache.state
    }

    init(_ config: Rwkv7Configuration, layerIdx: Int) {
        self.config = config
        self.layerIdx = layerIdx

        self.attn = Rwkv7TimeMixing(config, layerIdx: layerIdx)
        self.ffn = Rwkv7ChannelMixing(config)
        _attnNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps)
        _ffnNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps)
        if layerIdx == 0 {
            _preNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps)
        } else {
            _preNorm.wrappedValue = nil
        }
    }

    func callAsFunction(
        _ x: MLXArray, vFirst: MLXArray?, cache: KVCache?
    ) -> (MLXArray, MLXArray?) {
        if rwkvCompileScope == "layer", x.dim(1) == 1,
            let cache = cache as? RwkvCache, cache.state.count == 3 {
            let outputs = compiledDecode([x, vFirst ?? x] + cache.state)
            cache.state = Array(outputs[2...])
            return (outputs[0], outputs[1])
        }
        return forward(x, vFirst: vFirst, cache: cache)
    }

    fileprivate func forward(
        _ x: MLXArray, vFirst: MLXArray?, cache: KVCache?,
        fastPrefill: Bool = false, suffixOnly: Bool = false
    ) -> (MLXArray, MLXArray?) {
        let x = self.preNorm?(x).asType(.float16) ?? x
        let residual = suffixOnly ? x[0..., (-32)..., 0...] : x
        let (h, vFirst) = self.attn(
            self.attnNorm(x), vFirst: vFirst, cache: cache,
            fastPrefill: fastPrefill, suffixOnly: suffixOnly, residual: residual)
        let out = self.ffn(self.ffnNorm(h), cache, residual: h)
        return (out, vFirst)
    }
}

private class Rwkv7ModelInner: Module {
    let args: Rwkv7Configuration
    @ModuleInfo(key: "embeddings") var embeddings: Embedding

    fileprivate let layers: [Rwkv7Layer]
    let norm: LayerNorm

    init(_ config: Rwkv7Configuration) {
        self.args = config
        self._embeddings.wrappedValue = Embedding(
            embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
        self.layers = (0 ..< config.numHiddenLayers).map { Rwkv7Layer(config, layerIdx: $0) }
        self.norm = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps)
    }

    func callAsFunction(
        _ inputs: MLXArray, cache: [KVCache]?, lastTokenOnly: Bool = false
    ) -> MLXArray {
        var x = self.embeddings(inputs)
        var vFirst: MLXArray? = nil

        let fastPrefill = lastTokenOnly && rwkvPrefill && x.dim(0) == 1 && x.dim(1) >= 64
            && (x.dtype == .float16 || x.dtype == .bfloat16)
            && args.hiddenSize == 2560 && args.headDim == 64
            && args.intermediateSize == 10240 && args.numHiddenLayers == 32
            && args.vocabularySize == 65536 && layers.allSatisfy { layer in
                guard let projection = layer.attn.oProj as? QuantizedLinear else { return false }
                return projection.bits == 6 && projection.groupSize == 64 && projection.mode == .affine
            }
        if fastPrefill && rwkvTraceQ6 { print("RWKV_Q6 suffix L=\(x.dim(1)) kept=32") }
        for (i, layer) in layers.enumerated() {
            if fastPrefill, i == 0 || x.dtype == .float16 {
                (x, vFirst) = layer.forward(
                    x, vFirst: vFirst, cache: cache?[i],
                    fastPrefill: true, suffixOnly: i == layers.count - 1)
            } else {
                (x, vFirst) = layer(x, vFirst: vFirst, cache: cache?[i])
            }
        }

        return norm(x)
    }
}

public class Rwkv7Model: Module {
    private let model: Rwkv7ModelInner
    let args: Rwkv7Configuration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    // Only the optional proposal handle opts in. On a verified hit the
    // caller catches up with two confirmed tokens in a single compiled graph.
    private var draftPairs = false
    private(set) var compiledPairs: Int64 = 0
    public func enableDraftPairs() -> Bool {
        guard (rwkvCompileScopeOverride == nil || rwkvCompileScope == "step"),
            args.hiddenSize == 768, args.numHiddenLayers == 12,
            args.headDim == 64, args.vocabularySize == 65536 else { return false }
        draftPairs = true
        return true
    }

    private func decodeShape(_ inputs: MLXArray) -> Bool {
        inputs.dim(1) == 1 || (draftPairs && inputs.dim(0) == 1 && inputs.dim(1) == 2)
    }

    private lazy var compiledDecode = compile { [unowned self] (inputs: [MLXArray]) in
        precondition(inputs.count == 1 + self.model.layers.count * 3)
        print("RWKV_MLX_TRACE step batch=\(inputs[0].dim(0))")
        let caches = self.model.layers.indices.map { i in
            let cache = RwkvCache()
            cache.state = Array(inputs[(1 + i * 3)..<(4 + i * 3)])
            return cache
        }
        let logits = self.forward(inputs[0], cache: caches)
        return [logits] + caches.flatMap { $0.state }
    }

    public init(_ config: Rwkv7Configuration) {
        self.args = config
        self.model = Rwkv7ModelInner(config)

        if !config.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        if (draftPairs || rwkvCompileScope == "step"), decodeShape(inputs),
            let cache, cache.count == model.layers.count,
            cache.allSatisfy({ ($0 as? RwkvCache)?.state.count == 3 }),
            rwkvCompileScopeOverride != nil || (args.headDim == 64 && cache.first?.state[1].dtype == .float16) {
            let outputs = compiledDecode([inputs] + cache.flatMap { $0.state })
            if draftPairs && inputs.dim(1) == 2 { compiledPairs += 1 }
            for (i, layerCache) in cache.enumerated() {
                (layerCache as! RwkvCache).state = Array(outputs[(1 + i * 3)..<(4 + i * 3)])
            }
            return outputs[0]
        }
        return forward(inputs, cache: cache)
    }

    // Specialize the prompt pipelines at attach time on iOS. The first two
    // blocks exercise both value-mixing paths. They have no persistent cache,
    // run once per model load and never see prompts or produce tokens.
    func preparePromptPipelines() -> Bool {
        guard args.hiddenSize == 2560, args.headDim == 64, args.numHiddenLayers == 32,
              args.intermediateSize == 10240, args.vocabularySize == 65536 else { return true }
        let indices = MLXArray((0..<64).map { Int32($0) }).reshaped(1, 64)
        var h = model.embeddings(indices)
        var first: MLXArray?
        for layer in model.layers.prefix(2) {
            (h, first) = layer.forward(h, vFirst: first, cache: nil, fastPrefill: true)
        }
        let y = model.norm(h[0..., (-16)..., 0...])
        let logits = lmHead?(y) ?? model.embeddings.asLinear(y)
        return logits[0, -1, 0...].asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite }
    }

    /// Consume every token while projecting only the final rows to logits.
    public func lastLogits(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        if decodeShape(inputs) {
            return callAsFunction(inputs, cache: cache)
        }
        return forward(inputs, cache: cache, lastTokenOnly: true)
    }

    private func forward(_ inputs: MLXArray, cache: [KVCache]?, lastTokenOnly: Bool = false) -> MLXArray {
        var outputs = model(inputs, cache: cache, lastTokenOnly: lastTokenOnly)
        if lastTokenOnly && outputs.dim(1) > 16 {
            // Keep 16 rows to preserve the quantized GEMM reduction and bitwise logits.
            outputs = outputs[0..., (-16)..., 0...]
        }

        if let lmHead {
            outputs = rwkvProjection(lmHead, outputs)
        } else {
            outputs = model.embeddings.asLinear(outputs)
        }

        return outputs
    }

    public func newCache(parameters: Int?) -> [KVCache] {
        return model.layers.enumerated().map { (i, _) in
            return RwkvCache()
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitizedWeights = [String: MLXArray]()

        for (key, value) in weights {
            var new_value = value
            var new_key = key
            if value.dtype == .bfloat16 && !key.contains("embeddings") {
                new_value = value.asType(.float16)
            }

            if (key.contains("k_k") || key.contains("k_a") || key.contains("g_norm")) {
                new_value = new_value.reshaped(
                    self.args.hiddenSize / self.args.headDim, self.args.headDim
                )
            }

            if key.contains("lora.0") {
                new_key = key.replacingOccurrences(of: "lora.0", with: "down_proj")
            } else if key.contains("lora.2") {
                new_key = key.replacingOccurrences(of: "lora.2", with: "up_proj")
            }

            sanitizedWeights[new_key] = new_value
        }

        return sanitizedWeights
    }
}

