import MLX

// Fixed-size RWKV7 FFN tiles. Each group decodes consecutive groups of
// eight packed weights once, then reuses them across every activation row.
// The two buffers alternate so we never overwrite a live SIMD fragment.
struct FfnTile {
    let rows, columns, depth, groupsM, groupsN, padding, unpack: Int

    init(_ m: Int, _ n: Int, _ k: Int, _ gm: Int, _ gn: Int, _ pad: Int, _ kind: Int) {
        (rows, columns, depth) = (m, n, k)
        (groupsM, groupsN, padding, unpack) = (gm, gn, pad, kind)
        precondition(m % (gm * 8) == 0 && n % (gn * 8) == 0 && k % 8 == 0)
        precondition((k + pad) * n * 4 <= 32768 && n * k % (gm * gn * 256) == 0)
    }

    var label: String { "\(rows)x\(columns)x\(depth)-\(groupsM)x\(groupsN)-\(padding)-\(unpack)" }

    static let project = MLXFast.metalKernel(
        name: "rwkv7_affine6_ffn",
        inputNames: ["act", "weights", "scales", "biases", "skipRows"], outputNames: ["out"],
        source: """
        constexpr uint MR = BM / (WM * 8), NR = BN / (WN * 8);
        constexpr uint Stride = BK + Pad, Threads = 32 * WM * WN;
        uint tid = thread_index_in_threadgroup;
        uint simd = tid / 32;
        uint row = threadgroup_position_in_grid.y * BM + (simd / WN) * (BM / WM);
        uint col0 = threadgroup_position_in_grid.x * BN;
        uint col = (simd % WN) * (BN / WN);
        threadgroup half storage[2 * BN * Stride];
        simdgroup_float8x8 acc[MR][NR];
        for (uint i = 0; i < MR; ++i)
            for (uint j = 0; j < NR; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        auto words = reinterpret_cast<const device ushort *>(weights);
        for (uint k = 0; k < K; k += BK) {
            auto tile = storage + ((k / BK) % 2) * BN * Stride;
            for (uint p = tid; p < BN * BK / 8; p += Threads) {
                uint r = p / (BK / 8), c = (p % (BK / 8)) * 8;
                uint off = (col0 + r) * K + k + c;
                half s = scales[off / 64], b = biases[off / 64];
                auto w = words + (off / 8) * 3;
                auto dst = reinterpret_cast<threadgroup half4 *>(tile + r * Stride + c);
                if (Kind == 0) {
                    uint lo = uint(w[0]) | (uint(w[1]) << 16);
                    uint hi = (uint(w[1]) >> 8) | (uint(w[2]) << 8);
                    dst[0] = fma(half4((uint4(lo) >> uint4(0,6,12,18)) & 63u), half4(s), half4(b));
                    dst[1] = fma(half4((uint4(hi) >> uint4(0,6,12,18)) & 63u), half4(s), half4(b));
                } else {
                    ushort a = w[0], d = w[1], e = w[2];
                    ushort4 lo(a, a >> 6, (a >> 12) | (d << 4), d >> 2);
                    ushort4 hi(d >> 8, (d >> 14) | (e << 2), e >> 4, e >> 10);
                    dst[0] = fma(half4(lo & ushort(63)), half4(s), half4(b));
                    dst[1] = fma(half4(hi & ushort(63)), half4(s), half4(b));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t = 0; t < BK; t += 8) {
                simdgroup_half8x8 left[MR], right[NR];
                for (uint i = 0; i < MR; ++i)
                    simdgroup_load(left[i], act + (row + i * 8) * K + k + t, K);
                for (uint j = 0; j < NR; ++j)
                    simdgroup_load(right[j], tile + (col + j * 8) * Stride + t, Stride, ulong2(0), true);
                for (uint i = 0; i < MR; ++i)
                    for (uint j = 0; j < NR; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]);
            }
        }
        for (uint i = 0; i < MR; ++i)
            for (uint j = 0; j < NR; ++j) {
                uint off = (row + i * 8) * N + col0 + col + j * 8;
                simdgroup_half8x8 result;
                if (N == 2560) simdgroup_load(result, skipRows + off, N);
                for (uint e = 0; e < 2; ++e) {
                    half v = half(acc[i][j].thread_elements()[e]);
                    if (N == 2560) v += result.thread_elements()[e];
                    else { v = max(v, 0.h); v *= v; }
                    result.thread_elements()[e] = v;
                }
                simdgroup_store(result, out + off, N);
            }
        """)

    func run(_ x: MLXArray, _ w: MLXArray, _ s: MLXArray, _ b: MLXArray, _ residual: MLXArray) -> MLXArray {
        let t = x.dim(-2), k = x.dim(-1), n = w.dim(0), threads = 32 * groupsM * groupsN
        precondition(t % rows == 0 && n % columns == 0 && k % depth == 0)
        return Self.project([x,w,s,b,residual],
            template: [("K", k), ("N", n), ("BM", rows), ("BN", columns), ("BK", depth),
                       ("WM", groupsM), ("WN", groupsN), ("Pad", padding), ("Kind", unpack)],
            grid: (threads * n / columns, t / rows, 1), threadGroup: (threads, 1, 1),
            outputShapes: [[1,t,n]], outputDTypes: [.float16])[0]
    }
}
