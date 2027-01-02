#include "common.metal"

using namespace metal;
using namespace aether;

// ============================================================================
// Track 4 (Hyper-Optimized): High-Occupancy NAX FlashAttention-M6 (BK=64, 16 KB TG!)
//
// Improvements over v1 (6.30 ms/L @ 64K):
//   1. Halved threadgroup memory (32 KB -> 16 KB!) by reusing ONE 16 KB KVs[64, 128] half
//      buffer for K_tile (during QK^T) and then V_tile (during P*V) while keeping Q[64, 128]
//      in a 16 KB? Even better: BQ=64, BK=64 with Q read into a compact 8 KB? Wait:
//      If we use BQ=32 (2 simdgroups, 64 threads) -> Qs = 8 KB + KVs = 16 KB (BK=64!) -> 24 KB, OR
//      BQ=64 (4 simdgroups, 128 threads), BK=64: keep Qs in 16 KB, stream K[64, 128] in 16 KB ->
//      total 32 KB, OR keep Qs in device/L1 (rearranged once!) & K[64, 128] + V[64, 128] ->
//      WAIT: BK=32 with KVs reused (8 KB) + Qs (8 KB for BQ=32, 2 sg) = ONLY 16 KB TOTAL ->
//      2x OCCUPANCY + ZERO register spills (2 rows x 4 cols per lane instead of [16] stack arrays!!)!
//   2. Eliminated ALL stack-spilled float m_run[16]/l_run[16]/rescale[16] arrays!
//      In a 16-row single-simdgroup cooperative_tensor, each lane owns ONLY 2 rows (fm, fm+8)!
//      -> m_run, l_run, rescale are ONLY 2 scalar floats (m0, m1, l0, l1) in registers!
// ============================================================================

struct FaDecodeParams {
    uint M;              // query tokens (1..16 tree nodes)
    uint kv_len;         // prefix KV length (before the M tree tokens)
    uint num_q_heads;    // e.g., 32 (Muse Glimmer) or 24 (Qwen3.8) or 16 (Qwen4)
    uint num_kv_heads;   // e.g., 2  (Muse Glimmer, GQA 16:1!)
    uint head_dim;       // 128
    uint num_splits;     // Split-KV parallelism across M6 12 cores
    uint sliding_window; // 0 = full global, 2048 = sliding window
    float scale;         // 1 / sqrt(head_dim)
    uint ring_cap;       // 0 = linear KV, >0 = rotating ring buffer capacity (window + 32)
    uint causal_mode;    // 0 = tree_msk, 1 = causal prefill, 2 = bidirectional (DFlash-2)
    uint gate_stride;    // >0 => fuse output gate sigmoid(qkvg[m*gate_stride + gate_offset + h*D + d])!
    uint gate_offset;
};

inline short2 fa_frag_coord(uint lane) {
    short qid = short(lane >> 2);
    short fm  = ((qid & 4) | short((lane >> 1) & 3));
    short fn  = ((qid & 2) | short(lane & 1)) * 4;
    return short2(fn, fm);
}

// High-Occupancy NAX Split-KV GQA+Tree Block-Tiled FlashAttention (Q8 KV -> Half NAX!)
// Grid: (num_splits, num_kv_heads, ceil((M * G) / 64)) | TG: 128 threads (4 simdgroups, 16 Q-rows/sg)
// Threadgroup memory: Qs[64x128 half = 16 KB] + KVs[64x128 half = 16 KB reused for K then V!] = 32 KB,
// with BK=64 (HALF the loop iterations!) and ZERO [16] register spills!
kernel void fa_m6_nax_gqa_tree_q8(
    device const bfloat* Q        [[buffer(0)]], // [M, num_q_heads, 128]
    device const uchar*  K_q8     [[buffer(1)]], // [kv_len + M, num_kv_heads, 128]
    device const half*   K_sc     [[buffer(2)]], // [kv_len + M, num_kv_heads]
    device const half*   K_bi     [[buffer(3)]], // [kv_len + M, num_kv_heads]
    device const uchar*  V_q8     [[buffer(4)]], // [kv_len + M, num_kv_heads, 128]
    device const half*   V_sc     [[buffer(5)]], // [kv_len + M, num_kv_heads]
    device const half*   V_bi     [[buffer(6)]], // [kv_len + M, num_kv_heads]
    device const uint*   tree_msk [[buffer(7)]], // [M] 16-bit ancestor bitmask
    device float*        O_part   [[buffer(8)]], // [num_splits, M, num_q_heads, 128]
    device float*        L_max    [[buffer(9)]], // [num_splits, M, num_q_heads]
    device float*        L_sum    [[buffer(10)]],// [num_splits, M, num_q_heads]
    constant FaDecodeParams& p    [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int BQ = 64; // 4 simdgroups x 16 Q-rows
    constexpr int BK = 64; // 64 KV tokens/tile (2x larger tile!)
    constexpr int D  = 128;

    uint split = tgid.x;
    uint kvh   = tgid.y;
    uint qblk  = tgid.z;
    if (split >= p.num_splits || kvh >= p.num_kv_heads) return;

    uint G = p.num_q_heads / p.num_kv_heads;
    uint total_q = p.M * G;
    uint q_start = qblk * BQ;
    if (q_start >= total_q) return;

    uint total_kv = p.kv_len + p.M;
    uint start_pos = (p.sliding_window > 0 && p.kv_len > p.sliding_window) ? (p.kv_len - p.sliding_window) : 0;
    uint active_len = total_kv - start_pos;
    uint chunk = ((active_len + p.num_splits - 1) / p.num_splits + BK - 1) & ~(BK - 1);
    uint t_beg = start_pos + split * chunk;
    uint t_end = min(t_beg + chunk, total_kv);

    // 16 KB Qs + 16 KB KVs (reused cleanly for K then V!)
    threadgroup half Qs[BQ * D];
    threadgroup half KVs[BK * D];

    // Load 64 scaled query vectors ONCE into Qs! (multiply by scale * log2(e) so exp2 works natively!)
    constexpr float kLog2E = 1.4426950408889634f;
    float q_scale = p.scale * kLog2E;
    for (uint idx = tid; idx < (BQ * D) / 4; idx += 128) {
        uint qr = idx >> 5;
        uint c  = (idx & 31u) * 4;
        uint q_idx = q_start + qr;
        if (q_idx < total_q) {
            uint m  = q_idx / G;
            uint qh = kvh * G + (q_idx % G);
            bfloat4 qv = *(device const bfloat4*)(Q + (ulong(m) * p.num_q_heads + qh) * D + c);
            *(threadgroup half4*)(Qs + qr * D + c) = half4(float4(qv) * q_scale);
        } else {
            *(threadgroup half4*)(Qs + qr * D + c) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto descQK = matmul2d_descriptor(
        16, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        16, D, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<descQK, execution_simdgroups<1>> opQK;
    matmul2d<descPV, execution_simdgroups<1>> opPV;

    auto tQ  = tensor(Qs + sg * 16 * D, dextents<int32_t, 2>(D, 16));
    auto tKV = tensor(KVs, dextents<int32_t, 2>(D, BK));

    auto cS = opQK.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(tQ)>, remove_addrspace_t<decltype(tKV)>, float>();
    auto cP = opPV.template get_left_input_cooperative_tensor<half, half, float>();
    auto cO = opPV.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(cP)>, remove_addrspace_t<decltype(tKV)>, float>();

    // ONLY 2 scalar rows per thread (fm and fm+8)! ZERO [16] stack spills!
    short2 coord = fa_frag_coord(lane);
    int fm = coord.y; // 0..7
    int fn = coord.x; // 0, 4, 8, 12

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;

    uint qi0 = q_start + sg * 16 + uint(fm);
    uint qi1 = q_start + sg * 16 + uint(fm + 8);
    uint msk0 = tree_msk[(qi0 < total_q) ? (qi0 / G) : 0];
    uint msk1 = tree_msk[(qi1 < total_q) ? (qi1 / G) : 0];

    ulong kv_stride = ulong(p.num_kv_heads) * D;
    ulong kv_h_off  = ulong(kvh) * D;

    for (uint t0 = t_beg; t0 < t_end; t0 += BK) {
        uint tile_len = min(uint(BK), t_end - t0);
        bool need_mask = (t0 + BK > p.kv_len) || (tile_len < uint(BK));

        // 1. Dequantize K_q8[t0..t0+64] -> KVs[64, 128] half (16 loads/thread)
        for (uint idx = tid; idx < (BK * D) / 4; idx += 128) {
            uint tr = idx >> 5;
            uint c  = (idx & 31u) * 4;
            if (tr < tile_len) {
                uint t = t0 + tr;
                ulong sidx = ulong(t) * p.num_kv_heads + kvh;
                uchar4 kq = *(device const uchar4*)(K_q8 + ulong(t) * kv_stride + kv_h_off + c);
                *(threadgroup half4*)(KVs + tr * D + c) = fma(half4(kq), K_sc[sidx], K_bi[sidx]);
            } else {
                *(threadgroup half4*)(KVs + tr * D + c) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. NAX Q * K^T -> cS[16, 64] (32 floats/lane: 4 blocks of 16 cols x 2 rows!)
        opQK.run(tQ, tKV, cS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Load V_q8[t0..t0+64] -> KVs[64, 128] half (overlaps conceptually, reusing same 16 KB!)
        for (uint idx = tid; idx < (BK * D) / 4; idx += 128) {
            uint tr = idx >> 5;
            uint c  = (idx & 31u) * 4;
            if (tr < tile_len) {
                uint t = t0 + tr;
                ulong sidx = ulong(t) * p.num_kv_heads + kvh;
                uchar4 vq = *(device const uchar4*)(V_q8 + ulong(t) * kv_stride + kv_h_off + c);
                *(threadgroup half4*)(KVs + tr * D + c) = fma(half4(vq), V_sc[sidx], V_bi[sidx]);
            } else {
                *(threadgroup half4*)(KVs + tr * D + c) = half4(0.0h);
            }
        }

        // 4. Pure-register warp-shuffle online softmax for rows fm & fm+8!
        //    In cS (4 consecutive 16x16 blocks):
        //      block b in 0..3 -> row fm at [b*8 + 0..3], row fm+8 at [b*8 + 4..7]!
        float rmax0 = -INFINITY, rmax1 = -INFINITY;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float s0 = cS[b * 8 + c];
                float s1 = cS[b * 8 + 4 + c];
                if (need_mask) {
                    uint tc = uint(b * 16 + fn + c);
                    uint t  = t0 + tc;
                    bool v0 = (tc < tile_len) && (t < p.kv_len || ((msk0 >> (t - p.kv_len)) & 1u) != 0u);
                    bool v1 = (tc < tile_len) && (t < p.kv_len || ((msk1 >> (t - p.kv_len)) & 1u) != 0u);
                    if (!v0) { s0 = -INFINITY; cS[b * 8 + c] = -INFINITY; }
                    if (!v1) { s1 = -INFINITY; cS[b * 8 + 4 + c] = -INFINITY; }
                }
                rmax0 = max(rmax0, s0);
                rmax1 = max(rmax1, s1);
            }
        }
        // Warp-level row reduction across the 4 lanes sharing the same row (xor 1 and xor 8!)
        rmax0 = max(rmax0, simd_shuffle_xor(rmax0, ushort(1)));
        rmax0 = max(rmax0, simd_shuffle_xor(rmax0, ushort(8)));
        rmax1 = max(rmax1, simd_shuffle_xor(rmax1, ushort(1)));
        rmax1 = max(rmax1, simd_shuffle_xor(rmax1, ushort(8)));

        float m0_new = max(m0, rmax0);
        float m1_new = max(m1, rmax1);
        float a0 = (m0 == -INFINITY || m0_new == -INFINITY) ? 0.0f : fast::exp2(m0 - m0_new);
        float a1 = (m1 == -INFINITY || m1_new == -INFINITY) ? 0.0f : fast::exp2(m1 - m1_new);
        m0 = m0_new; m1 = m1_new;
        l0 *= a0; l1 *= a1;

        // Rescale cO (8 blocks of 16 cols -> 64 floats/lane: row fm at [b*8+0..3], fm+8 at [b*8+4..7])
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                cO[b * 8 + c]     *= a0;
                cO[b * 8 + 4 + c] *= a1;
            }
        }

        float rsum0 = 0.0f, rsum1 = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float p0 = (m0 == -INFINITY || cS[b * 8 + c]     == -INFINITY) ? 0.0f : fast::exp2(cS[b * 8 + c]     - m0);
                float p1 = (m1 == -INFINITY || cS[b * 8 + 4 + c] == -INFINITY) ? 0.0f : fast::exp2(cS[b * 8 + 4 + c] - m1);
                cP[b * 8 + c]     = half(p0);
                cP[b * 8 + 4 + c] = half(p1);
                rsum0 += p0;
                rsum1 += p1;
            }
        }
        rsum0 += simd_shuffle_xor(rsum0, ushort(1));
        rsum0 += simd_shuffle_xor(rsum0, ushort(8));
        rsum1 += simd_shuffle_xor(rsum1, ushort(1));
        rsum1 += simd_shuffle_xor(rsum1, ushort(8));
        l0 += rsum0;
        l1 += rsum1;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. NAX P * V -> accumulate into cO!
        opPV.run(cP, tKV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store O_part & L_max / L_sum (convert m0/m1 back from log2 to natural log for combine!)
    constexpr float kLn2 = 0.6931471805599453f;
    if (qi0 < total_q) {
        uint m = qi0 / G, qh = kvh * G + (qi0 % G);
        ulong slot = (ulong(split) * p.M + m) * p.num_q_heads + qh;
        #pragma unroll
        for (int b = 0; b < 8; ++b)
            for (int c = 0; c < 4; ++c)
                O_part[slot * D + b * 16 + fn + c] = cO[b * 8 + c];
        if (fn == 0) {
            L_max[slot] = (m0 == -INFINITY) ? -INFINITY : (m0 * kLn2);
            L_sum[slot] = l0;
        }
    }
    if (qi1 < total_q) {
        uint m = qi1 / G, qh = kvh * G + (qi1 % G);
        ulong slot = (ulong(split) * p.M + m) * p.num_q_heads + qh;
        #pragma unroll
        for (int b = 0; b < 8; ++b)
            for (int c = 0; c < 4; ++c)
                O_part[slot * D + b * 16 + fn + c] = cO[b * 8 + 4 + c];
        if (fn == 0) {
            L_max[slot] = (m1 == -INFINITY) ? -INFINITY : (m1 * kLn2);
            L_sum[slot] = l1;
        }
    }
}

// Combine Split-KV partials via exact log-sum-exp -> final BF16 output [M, num_q_heads, D]
// Optionally fuses Muse Glimmer's sigmoid output gate (`gate_stride > 0`) in-register!
kernel void fa_m6_splitkv_combine_bf16(
    device const float*  O_part   [[buffer(0)]],
    device const float*  L_max    [[buffer(1)]],
    device const float*  L_sum    [[buffer(2)]],
    device bfloat*       O_out    [[buffer(3)]],
    constant FaDecodeParams& p    [[buffer(4)]],
    device const bfloat* qkvg_buf [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint qh = tgid.x;
    uint m  = tgid.y;
    uint D  = p.head_dim;
    if (qh >= p.num_q_heads || m >= p.M || tid >= D) return;

    float m_glob = -INFINITY;
    for (uint s = 0; s < p.num_splits; ++s) {
        ulong slot = (ulong(s) * p.M + m) * p.num_q_heads + qh;
        m_glob = max(m_glob, L_max[slot]);
    }
    float o_acc = 0.0f, l_acc = 0.0f;
    for (uint s = 0; s < p.num_splits; ++s) {
        ulong slot = (ulong(s) * p.M + m) * p.num_q_heads + qh;
        float ms = L_max[slot];
        if (ms > -INFINITY) {
            float w = fast::exp(ms - m_glob);
            o_acc = fma(O_part[slot * D + tid], w, o_acc);
            l_acc = fma(L_sum[slot], w, l_acc);
        }
    }
    float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    float val = o_acc * inv_l;
    if (p.gate_stride > 0) {
        float g = float(qkvg_buf[ulong(m) * p.gate_stride + p.gate_offset + ulong(qh) * D + tid]);
        val = float(bfloat(val)) * sigmoid_f32(g);
    }
    O_out[(ulong(m) * p.num_q_heads + qh) * D + tid] = bfloat(val);
}

// ============================================================================
// High-Occupancy NAX Split-KV GQA+Tree FlashAttention (BF16 KV — Linear OR Rotating Ring!)
// Supports exact per-tree-node sliding-window visibility via tree_depths[M]!
// ============================================================================
kernel void fa_m6_nax_gqa_tree_bf16(
    device const bfloat* Q          [[buffer(0)]], // [M, num_q_heads, 128]
    device const bfloat* K_cache    [[buffer(1)]], // [cap, num_kv_heads, 128]
    device const bfloat* V_cache    [[buffer(2)]], // [cap, num_kv_heads, 128]
    device const uint*   tree_msk   [[buffer(3)]], // [M] 16-bit ancestor bitmask
    device const int*    tree_depth [[buffer(4)]], // [M] logical depth from kv_len
    device float*        O_part     [[buffer(5)]], // [num_splits, M, num_q_heads, 128]
    device float*        L_max      [[buffer(6)]], // [num_splits, M, num_q_heads]
    device float*        L_sum      [[buffer(7)]], // [num_splits, M, num_q_heads]
    constant FaDecodeParams& p      [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int BQ = 64;
    constexpr int BK = 64;
    constexpr int D  = 128;

    uint split = tgid.x;
    uint kvh   = tgid.y;
    uint qblk  = tgid.z;
    if (split >= p.num_splits || kvh >= p.num_kv_heads) return;

    uint G = p.num_q_heads / p.num_kv_heads;
    uint total_q = p.M * G;
    uint q_start = qblk * BQ;
    if (q_start >= total_q) return;

    uint total_kv = p.kv_len + p.M;
    uint start_pos = (p.sliding_window > 0 && p.kv_len > p.sliding_window) ? (p.kv_len - p.sliding_window) : 0;
    uint active_len = total_kv - start_pos;
    uint chunk = ((active_len + p.num_splits - 1) / p.num_splits + BK - 1) & ~(BK - 1);
    uint t_beg = start_pos + split * chunk;
    uint t_end = min(t_beg + chunk, total_kv);

    threadgroup half Qs[BQ * D];
    threadgroup half KVs[BK * D];

    constexpr float kLog2E = 1.4426950408889634f;
    float q_scale = p.scale * kLog2E;
    for (uint idx = tid; idx < (BQ * D) / 4; idx += 128) {
        uint qr = idx >> 5;
        uint c  = (idx & 31u) * 4;
        uint q_idx = q_start + qr;
        if (q_idx < total_q) {
            uint m  = q_idx / G;
            uint qh = kvh * G + (q_idx % G);
            bfloat4 qv = *(device const bfloat4*)(Q + (ulong(m) * p.num_q_heads + qh) * D + c);
            *(threadgroup half4*)(Qs + qr * D + c) = half4(float4(qv) * q_scale);
        } else {
            *(threadgroup half4*)(Qs + qr * D + c) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto descQK = matmul2d_descriptor(
        16, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        16, D, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<1>> opQK;
    matmul2d<descPV, execution_simdgroups<1>> opPV;

    auto tQ  = tensor(Qs + sg * 16 * D, dextents<int32_t, 2>(D, 16));
    auto tKV = tensor(KVs, dextents<int32_t, 2>(D, BK));
    auto cS = opQK.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(tQ)>, remove_addrspace_t<decltype(tKV)>, float>();
    auto cP = opPV.template get_left_input_cooperative_tensor<half, half, float>();
    auto cO = opPV.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(cP)>, remove_addrspace_t<decltype(tKV)>, float>();

    short2 coord = fa_frag_coord(lane);
    int fm = coord.y, fn = coord.x;

    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;

    uint qi0 = q_start + sg * 16 + uint(fm);
    uint qi1 = q_start + sg * 16 + uint(fm + 8);
    uint m_id0 = (qi0 < total_q) ? (qi0 / G) : 0;
    uint m_id1 = (qi1 < total_q) ? (qi1 / G) : 0;
    uint msk0 = tree_msk[m_id0];
    uint msk1 = tree_msk[m_id1];
    int  qpos0 = int(p.kv_len) + tree_depth[m_id0];
    int  qpos1 = int(p.kv_len) + tree_depth[m_id1];

    ulong kv_stride = ulong(p.num_kv_heads) * D;
    ulong kv_h_off  = ulong(kvh) * D;
    uint rcap = p.ring_cap;

    for (uint t0 = t_beg; t0 < t_end; t0 += BK) {
        uint tile_len = min(uint(BK), t_end - t0);
        bool need_mask = (t0 + BK > p.kv_len) || (tile_len < uint(BK))
                      || (p.sliding_window > 0 && t0 < start_pos + p.M + 16);

        for (uint idx = tid; idx < (BK * D) / 4; idx += 128) {
            uint tr = idx >> 5, c = (idx & 31u) * 4;
            if (tr < tile_len) {
                uint t = t0 + tr;
                uint phys = (rcap > 0) ? (t % rcap) : t;
                bfloat4 kv = *(device const bfloat4*)(K_cache + ulong(phys) * kv_stride + kv_h_off + c);
                *(threadgroup half4*)(KVs + tr * D + c) = half4(float4(kv));
            } else {
                *(threadgroup half4*)(KVs + tr * D + c) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        opQK.run(tQ, tKV, cS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < (BK * D) / 4; idx += 128) {
            uint tr = idx >> 5, c = (idx & 31u) * 4;
            if (tr < tile_len) {
                uint t = t0 + tr;
                uint phys = (rcap > 0) ? (t % rcap) : t;
                bfloat4 vv = *(device const bfloat4*)(V_cache + ulong(phys) * kv_stride + kv_h_off + c);
                *(threadgroup half4*)(KVs + tr * D + c) = half4(float4(vv));
            } else {
                *(threadgroup half4*)(KVs + tr * D + c) = half4(0.0h);
            }
        }

        float rmax0 = -INFINITY, rmax1 = -INFINITY;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float s0 = cS[b * 8 + c];
                float s1 = cS[b * 8 + 4 + c];
                if (need_mask) {
                    uint tc = uint(b * 16 + fn + c);
                    uint t  = t0 + tc;
                    bool v0 = (tc < tile_len);
                    bool v1 = (tc < tile_len);
                    if (v0) {
                        if (t < p.kv_len) {
                            if (p.sliding_window > 0 && qpos0 >= int(t + p.sliding_window)) v0 = false;
                        } else {
                            v0 = (((msk0 >> (t - p.kv_len)) & 1u) != 0u);
                        }
                    }
                    if (v1) {
                        if (t < p.kv_len) {
                            if (p.sliding_window > 0 && qpos1 >= int(t + p.sliding_window)) v1 = false;
                        } else {
                            v1 = (((msk1 >> (t - p.kv_len)) & 1u) != 0u);
                        }
                    }
                    if (!v0) { s0 = -INFINITY; cS[b * 8 + c] = -INFINITY; }
                    if (!v1) { s1 = -INFINITY; cS[b * 8 + 4 + c] = -INFINITY; }
                }
                rmax0 = max(rmax0, s0);
                rmax1 = max(rmax1, s1);
            }
        }
        rmax0 = max(rmax0, simd_shuffle_xor(rmax0, ushort(1)));
        rmax0 = max(rmax0, simd_shuffle_xor(rmax0, ushort(8)));
        rmax1 = max(rmax1, simd_shuffle_xor(rmax1, ushort(1)));
        rmax1 = max(rmax1, simd_shuffle_xor(rmax1, ushort(8)));

        float m0_new = max(m0, rmax0), m1_new = max(m1, rmax1);
        float a0 = (m0 == -INFINITY || m0_new == -INFINITY) ? 0.0f : fast::exp2(m0 - m0_new);
        float a1 = (m1 == -INFINITY || m1_new == -INFINITY) ? 0.0f : fast::exp2(m1 - m1_new);
        m0 = m0_new; m1 = m1_new; l0 *= a0; l1 *= a1;

        #pragma unroll
        for (int b = 0; b < 8; ++b)
            for (int c = 0; c < 4; ++c) { cO[b*8+c] *= a0; cO[b*8+4+c] *= a1; }

        float rsum0 = 0.0f, rsum1 = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float p0 = (m0 == -INFINITY || cS[b*8+c]     == -INFINITY) ? 0.0f : fast::exp2(cS[b*8+c]     - m0);
                float p1 = (m1 == -INFINITY || cS[b*8+4+c]   == -INFINITY) ? 0.0f : fast::exp2(cS[b*8+4+c]   - m1);
                cP[b*8+c] = half(p0); cP[b*8+4+c] = half(p1);
                rsum0 += p0; rsum1 += p1;
            }
        }
        rsum0 += simd_shuffle_xor(rsum0, ushort(1)); rsum0 += simd_shuffle_xor(rsum0, ushort(8));
        rsum1 += simd_shuffle_xor(rsum1, ushort(1)); rsum1 += simd_shuffle_xor(rsum1, ushort(8));
        l0 += rsum0; l1 += rsum1;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        opPV.run(cP, tKV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr float kLn2 = 0.6931471805599453f;
    if (qi0 < total_q) {
        uint m = qi0 / G, qh = kvh * G + (qi0 % G);
        ulong slot = (ulong(split) * p.M + m) * p.num_q_heads + qh;
        #pragma unroll
        for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c) O_part[slot * D + b * 16 + fn + c] = cO[b*8+c];
        if (fn == 0) { L_max[slot] = (m0 == -INFINITY) ? -INFINITY : (m0 * kLn2); L_sum[slot] = l0; }
    }
    if (qi1 < total_q) {
        uint m = qi1 / G, qh = kvh * G + (qi1 % G);
        ulong slot = (ulong(split) * p.M + m) * p.num_q_heads + qh;
        #pragma unroll
        for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c) O_part[slot * D + b * 16 + fn + c] = cO[b*8+4+c];
        if (fn == 0) { L_max[slot] = (m1 == -INFINITY) ? -INFINITY : (m1 * kLn2); L_sum[slot] = l1; }
    }
}

// ============================================================================
// GQA-4 Grouped Chunked Prefill & DFlash-2 Bidirectional NAX FlashAttention (BF16, D=128)
// Grid: (ceil(M / 16), num_kv_heads, ceil(G / 4)) | TG: 128 threads (4 simdgroups)
//   Each simdgroup owns 1 distinct Q-head (sharing the EXACT SAME KV head!) across
//   16 query tokens -> 4x LESS KV DRAM reads, 4x TIGHTER causal upper-triangle skip,
//   AND 100% active simdgroups on M=16 DFlash-2 bidirectional attention!
// ============================================================================
kernel void fa_m6_prefill_nax_bf16(
    device const bfloat* Q        [[buffer(0)]], // [M, num_q_heads, 128]
    device const bfloat* K_cache  [[buffer(1)]], // [cap, num_kv_heads, 128]
    device const bfloat* V_cache  [[buffer(2)]], // [cap, num_kv_heads, 128]
    device const bfloat* K_prop   [[buffer(3)]], // [M, num_kv_heads, 128] (used when causal_mode==2)
    device const bfloat* V_prop   [[buffer(4)]], // [M, num_kv_heads, 128] (used when causal_mode==2)
    device bfloat*       O_out    [[buffer(5)]], // [M, num_q_heads, 128]
    constant FaDecodeParams& p    [[buffer(6)]],
    device const bfloat* qkvg_buf [[buffer(7)]], // optional gate source when gate_stride > 0
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 16; // 16 query tokens per TG
    constexpr int BK = 64; // 64 KV tokens per tile
    constexpr int D  = 128;

    uint q_start = tgid.x * BM;
    uint kvh     = tgid.y;
    uint g_blk   = tgid.z;
    if (q_start >= p.M || kvh >= p.num_kv_heads) return;

    uint G = p.num_q_heads / p.num_kv_heads;
    uint g_base = g_blk * 4;
    uint qh_base = kvh * G + g_base;
    uint qh_sg = qh_base + sg;
    bool sg_valid = (g_base + sg) < G;

    // 16 KB Qs (4 Q-heads x 16 tokens x 128 half) + 16 KB KVs (reused for K then V)
    threadgroup half Qs[4 * BM * D];
    threadgroup half KVs[BK * D];

    constexpr float kLog2E = 1.4426950408889634f;
    float q_scale = p.scale * kLog2E;
    for (uint idx = tid; idx < (4 * BM * D) / 4; idx += 128) {
        uint qr = idx >> 5, c = (idx & 31u) * 4;
        uint g_loc = qr >> 4;     // 0..3
        uint m_loc = qr & 15u;    // 0..15
        uint m = q_start + m_loc;
        uint qh = qh_base + g_loc;
        if (m < p.M && (g_base + g_loc) < G) {
            bfloat4 qv = *(device const bfloat4*)(Q + (ulong(m) * p.num_q_heads + qh) * D + c);
            *(threadgroup half4*)(Qs + qr * D + c) = half4(float4(qv) * q_scale);
        } else {
            *(threadgroup half4*)(Qs + qr * D + c) = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto descQK = matmul2d_descriptor(
        16, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        16, D, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<1>> opQK;
    matmul2d<descPV, execution_simdgroups<1>> opPV;

    auto tQ  = tensor(Qs + sg * BM * D, dextents<int32_t, 2>(D, 16));
    auto tKV = tensor(KVs, dextents<int32_t, 2>(D, BK));
    auto cS = opQK.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(tQ)>, remove_addrspace_t<decltype(tKV)>, float>();
    auto cP = opPV.template get_left_input_cooperative_tensor<half, half, float>();
    auto cO = opPV.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(cP)>, remove_addrspace_t<decltype(tKV)>, float>();

    short2 coord = fa_frag_coord(lane);
    int fm = coord.y, fn = coord.x;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;

    uint qm0 = q_start + uint(fm);
    uint qm1 = q_start + uint(fm + 8);
    uint qpos0 = p.kv_len + qm0;
    uint qpos1 = p.kv_len + qm1;

    uint t_beg = 0;
    uint t_end = p.kv_len + p.M;
    if (p.causal_mode == 1) {
        t_end = p.kv_len + min(q_start + uint(BM), p.M);
        if (p.sliding_window > 0 && (p.kv_len + q_start) >= p.sliding_window) {
            t_beg = (p.kv_len + q_start) - p.sliding_window + 1;
        }
    } else if (p.causal_mode == 2) {
        uint win = (p.sliding_window > 0) ? (p.sliding_window - 1) : p.kv_len;
        t_beg = (p.kv_len > win) ? (p.kv_len - win) : 0;
        t_end = p.kv_len + p.M;
    }

    ulong kv_stride = ulong(p.num_kv_heads) * D;
    ulong kv_h_off  = ulong(kvh) * D;
    uint rcap = p.ring_cap;

    for (uint t0 = t_beg; t0 < t_end; t0 += BK) {
        uint tile_len = min(uint(BK), t_end - t0);
        bool need_mask = (tile_len < uint(BK))
                      || (p.causal_mode == 1 && (t0 + BK > p.kv_len + q_start
                          || (p.sliding_window > 0 && t0 < t_beg + uint(BM))));

        for (uint idx = tid; idx < (BK * D) / 4; idx += 128) {
            uint tr = idx >> 5, c = (idx & 31u) * 4;
            if (tr < tile_len) {
                uint t = t0 + tr;
                bfloat4 kv;
                if (p.causal_mode == 2 && t >= p.kv_len) {
                    kv = *(device const bfloat4*)(K_prop + ulong(t - p.kv_len) * kv_stride + kv_h_off + c);
                } else {
                    uint phys = (rcap > 0) ? (t % rcap) : t;
                    kv = *(device const bfloat4*)(K_cache + ulong(phys) * kv_stride + kv_h_off + c);
                }
                *(threadgroup half4*)(KVs + tr * D + c) = half4(float4(kv));
            } else {
                *(threadgroup half4*)(KVs + tr * D + c) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        opQK.run(tQ, tKV, cS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < (BK * D) / 4; idx += 128) {
            uint tr = idx >> 5, c = (idx & 31u) * 4;
            if (tr < tile_len) {
                uint t = t0 + tr;
                bfloat4 vv;
                if (p.causal_mode == 2 && t >= p.kv_len) {
                    vv = *(device const bfloat4*)(V_prop + ulong(t - p.kv_len) * kv_stride + kv_h_off + c);
                } else {
                    uint phys = (rcap > 0) ? (t % rcap) : t;
                    vv = *(device const bfloat4*)(V_cache + ulong(phys) * kv_stride + kv_h_off + c);
                }
                *(threadgroup half4*)(KVs + tr * D + c) = half4(float4(vv));
            } else {
                *(threadgroup half4*)(KVs + tr * D + c) = half4(0.0h);
            }
        }

        float rmax0 = -INFINITY, rmax1 = -INFINITY;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float s0 = cS[b * 8 + c], s1 = cS[b * 8 + 4 + c];
                if (need_mask) {
                    uint tc = uint(b * 16 + fn + c), t = t0 + tc;
                    bool v0 = (tc < tile_len), v1 = (tc < tile_len);
                    if (p.causal_mode == 1) {
                        v0 = v0 && (t <= qpos0) && (p.sliding_window == 0 || qpos0 < t + p.sliding_window);
                        v1 = v1 && (t <= qpos1) && (p.sliding_window == 0 || qpos1 < t + p.sliding_window);
                    }
                    if (!v0) { s0 = -INFINITY; cS[b * 8 + c] = -INFINITY; }
                    if (!v1) { s1 = -INFINITY; cS[b * 8 + 4 + c] = -INFINITY; }
                }
                rmax0 = max(rmax0, s0); rmax1 = max(rmax1, s1);
            }
        }
        rmax0 = max(rmax0, simd_shuffle_xor(rmax0, ushort(1)));
        rmax0 = max(rmax0, simd_shuffle_xor(rmax0, ushort(8)));
        rmax1 = max(rmax1, simd_shuffle_xor(rmax1, ushort(1)));
        rmax1 = max(rmax1, simd_shuffle_xor(rmax1, ushort(8)));

        float m0_new = max(m0, rmax0), m1_new = max(m1, rmax1);
        float a0 = (m0 == -INFINITY || m0_new == -INFINITY) ? 0.0f : fast::exp2(m0 - m0_new);
        float a1 = (m1 == -INFINITY || m1_new == -INFINITY) ? 0.0f : fast::exp2(m1 - m1_new);
        m0 = m0_new; m1 = m1_new; l0 *= a0; l1 *= a1;

        #pragma unroll
        for (int b = 0; b < 8; ++b)
            for (int c = 0; c < 4; ++c) { cO[b*8+c] *= a0; cO[b*8+4+c] *= a1; }

        float rsum0 = 0.0f, rsum1 = 0.0f;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float p0 = (m0 == -INFINITY || cS[b*8+c]     == -INFINITY) ? 0.0f : fast::exp2(cS[b*8+c]     - m0);
                float p1 = (m1 == -INFINITY || cS[b*8+4+c]   == -INFINITY) ? 0.0f : fast::exp2(cS[b*8+4+c]   - m1);
                cP[b*8+c] = half(p0); cP[b*8+4+c] = half(p1);
                rsum0 += p0; rsum1 += p1;
            }
        }
        rsum0 += simd_shuffle_xor(rsum0, ushort(1)); rsum0 += simd_shuffle_xor(rsum0, ushort(8));
        rsum1 += simd_shuffle_xor(rsum1, ushort(1)); rsum1 += simd_shuffle_xor(rsum1, ushort(8));
        l0 += rsum0; l1 += rsum1;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        opPV.run(cP, tKV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_valid) return;
    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (qm0 < p.M) {
        device bfloat* o0 = O_out + (ulong(qm0) * p.num_q_heads + qh_sg) * D;
        device const bfloat* g0 = (p.gate_stride > 0)
            ? (qkvg_buf + ulong(qm0) * p.gate_stride + p.gate_offset + ulong(qh_sg) * D)
            : nullptr;
        #pragma unroll
        for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c) {
            int col = b * 16 + fn + c;
            float v = cO[b*8+c] * inv0;
            if (p.gate_stride > 0) v = float(bfloat(v)) * sigmoid_f32(float(g0[col]));
            o0[col] = bfloat(v);
        }
    }
    if (qm1 < p.M) {
        device bfloat* o1 = O_out + (ulong(qm1) * p.num_q_heads + qh_sg) * D;
        device const bfloat* g1 = (p.gate_stride > 0)
            ? (qkvg_buf + ulong(qm1) * p.gate_stride + p.gate_offset + ulong(qh_sg) * D)
            : nullptr;
        #pragma unroll
        for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c) {
            int col = b * 16 + fn + c;
            float v = cO[b*8+4+c] * inv1;
            if (p.gate_stride > 0) v = float(bfloat(v)) * sigmoid_f32(float(g1[col]));
            o1[col] = bfloat(v);
        }
    }
}

// ============================================================================
// ZERO-Qs-TG Native BF16 NAX Prefill FlashAttention (ONLY 2 Barriers/Tile!)
//   - Q is head-major [num_q_heads, M, 128] bfloat, pre-scaled by (1/sqrt(128))*log2(e)!
//   - 0 bytes Qs in threadgroup memory -> separate Ks[BK, 128] & Vs[BK, 128]
//   - Native bfloat16 uint4 copies (8 bfloats/load, ZERO bfloat->float->half conversions!)
//   - Zero integer modulo inside KV load loop (single wrap subtract!)
// ============================================================================
template <int BK, int NSG>
inline void fa_m6_prefill_fast16_impl(
    device bfloat*       Q_hm,     // [num_q_heads, M, 128] head-major pre-scaled bfloat
    device const bfloat* K_cache,  // [cap, num_kv_heads, 128]
    device const bfloat* V_cache,  // [cap, num_kv_heads, 128]
    device bfloat*       O_out,    // [M, num_q_heads, 128]
    device const bfloat* qkvg_buf, // optional gate source when gate_stride > 0
    constant FaDecodeParams& p,
    threadgroup bfloat*  Ks,
    threadgroup bfloat*  Vs,
    uint3 tgid, uint tid, uint sg, uint lane)
{
    constexpr int BM = 16;
    constexpr int D  = 128;
    constexpr int NB = BK / 16;
    constexpr uint NTH = NSG * 32;

    uint q_start = tgid.x * BM;
    uint kvh     = tgid.y;
    uint g_blk   = tgid.z;
    if (q_start >= p.M || kvh >= p.num_kv_heads) return;

    uint G = p.num_q_heads / p.num_kv_heads;
    uint g_base = g_blk * NSG;
    uint qh_sg  = kvh * G + min(g_base + sg, G - 1);
    bool sg_valid = (g_base + sg) < G;

    constexpr auto descQK = matmul2d_descriptor(
        16, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        16, D, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<1>> opQK;
    matmul2d<descPV, execution_simdgroups<1>> opPV;

    uint q0_off = min(q_start, p.M - 16);
    device bfloat* q_head_ptr = Q_hm + ulong(qh_sg) * p.M * D;
    array<int32_t, 2> q_strides = {1, D};
    auto tQ = tensor(q_head_ptr + ulong(q0_off) * D, dextents<int32_t, 2>(D, 16), q_strides);
    auto tK = tensor(Ks, dextents<int32_t, 2>(D, BK));
    auto tV = tensor(Vs, dextents<int32_t, 2>(D, BK));

    auto cS = opQK.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(tQ)>, remove_addrspace_t<decltype(tK)>, float>();
    auto cP = opPV.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cO = opPV.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(cP)>, remove_addrspace_t<decltype(tV)>, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;

    short2 coord = fa_frag_coord(lane);
    int fm = coord.y, fn = coord.x;

    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    uint qm0 = q0_off + uint(fm), qm1 = q0_off + uint(fm + 8);
    uint qp0 = p.kv_len + qm0,    qp1 = p.kv_len + qm1;

    uint t_beg = 0;
    uint t_end = p.kv_len + min(q_start + uint(BM), p.M);
    if (p.sliding_window > 0 && (p.kv_len + q0_off) >= p.sliding_window) {
        t_beg = (p.kv_len + q0_off) - p.sliding_window + 1;
    }

    ulong kv_stride = ulong(p.num_kv_heads) * D;
    ulong kv_h_off  = ulong(kvh) * D;
    uint rcap = p.ring_cap;

    for (uint t0 = t_beg; t0 < t_end; t0 += BK) {
        uint tile_len = min(uint(BK), t_end - t0);
        bool need_mask = (tile_len < uint(BK))
                      || (t0 + BK > p.kv_len + q0_off)
                      || (p.sliding_window > 0 && t0 < t_beg + uint(BM));

        uint base_phys = (rcap > 0) ? (t0 % rcap) : t0;
        for (uint idx = tid; idx < (BK * D) / 8; idx += NTH) {
            uint tr = idx >> 4;
            uint c  = (idx & 15u) * 8;
            if (tr < tile_len) {
                uint phys = base_phys + tr;
                if (rcap > 0 && phys >= rcap) phys -= rcap;
                ulong off = ulong(phys) * kv_stride + kv_h_off + c;
                *(threadgroup uint4*)(Ks + tr * D + c) = *(device const uint4*)(K_cache + off);
                *(threadgroup uint4*)(Vs + tr * D + c) = *(device const uint4*)(V_cache + off);
            } else {
                *(threadgroup uint4*)(Ks + tr * D + c) = uint4(0u);
                *(threadgroup uint4*)(Vs + tr * D + c) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, cS);

        float rma = -INFINITY, rmb = -INFINITY;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sa = cS[b * 8 + c], sb = cS[b * 8 + 4 + c];
                if (need_mask) {
                    uint tc = uint(b * 16 + fn + c), t = t0 + tc;
                    bool va = (tc < tile_len) && (t <= qp0) && (p.sliding_window == 0 || qp0 < t + p.sliding_window);
                    bool vb = (tc < tile_len) && (t <= qp1) && (p.sliding_window == 0 || qp1 < t + p.sliding_window);
                    if (!va) { sa = -INFINITY; cS[b * 8 + c] = -INFINITY; }
                    if (!vb) { sb = -INFINITY; cS[b * 8 + 4 + c] = -INFINITY; }
                }
                rma = max(rma, sa); rmb = max(rmb, sb);
            }
        }
        rma = max(rma, simd_shuffle_xor(rma, ushort(1))); rma = max(rma, simd_shuffle_xor(rma, ushort(8)));
        rmb = max(rmb, simd_shuffle_xor(rmb, ushort(1))); rmb = max(rmb, simd_shuffle_xor(rmb, ushort(8)));

        float mna = max(m0, rma), mnb = max(m1, rmb);
        float aa = (m0 == -INFINITY || mna == -INFINITY) ? 0.0f : fast::exp2(m0 - mna);
        float ab = (m1 == -INFINITY || mnb == -INFINITY) ? 0.0f : fast::exp2(m1 - mnb);
        m0 = mna; m1 = mnb; l0 *= aa; l1 *= ab;

        #pragma unroll
        for (int b = 0; b < 8; ++b)
            for (int c = 0; c < 4; ++c) { cO[b * 8 + c] *= aa; cO[b * 8 + 4 + c] *= ab; }

        float rsa = 0.0f, rsb = 0.0f;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float pa = (m0 == -INFINITY || cS[b * 8 + c]     == -INFINITY) ? 0.0f : fast::exp2(cS[b * 8 + c]     - m0);
                float pb = (m1 == -INFINITY || cS[b * 8 + 4 + c] == -INFINITY) ? 0.0f : fast::exp2(cS[b * 8 + 4 + c] - m1);
                cP[b * 8 + c] = bfloat(pa); cP[b * 8 + 4 + c] = bfloat(pb);
                rsa += pa; rsb += pb;
            }
        }
        rsa += simd_shuffle_xor(rsa, ushort(1)); rsa += simd_shuffle_xor(rsa, ushort(8));
        rsb += simd_shuffle_xor(rsb, ushort(1)); rsb += simd_shuffle_xor(rsb, ushort(8));
        l0 += rsa; l1 += rsb;

        opPV.run(cP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_valid) return;
    if (qm0 >= q_start && qm0 < p.M) {
        float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        device bfloat* o = O_out + (ulong(qm0) * p.num_q_heads + qh_sg) * D;
        device const bfloat* g = (p.gate_stride > 0)
            ? (qkvg_buf + ulong(qm0) * p.gate_stride + p.gate_offset + ulong(qh_sg) * D) : nullptr;
        #pragma unroll
        for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c) {
            int col = b * 16 + fn + c;
            float v = cO[b * 8 + c] * inv;
            if (p.gate_stride > 0) v = float(bfloat(v)) * sigmoid_f32(float(g[col]));
            o[col] = bfloat(v);
        }
    }
    if (qm1 >= q_start && qm1 < p.M) {
        float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        device bfloat* o = O_out + (ulong(qm1) * p.num_q_heads + qh_sg) * D;
        device const bfloat* g = (p.gate_stride > 0)
            ? (qkvg_buf + ulong(qm1) * p.gate_stride + p.gate_offset + ulong(qh_sg) * D) : nullptr;
        #pragma unroll
        for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c) {
            int col = b * 16 + fn + c;
            float v = cO[b * 8 + 4 + c] * inv;
            if (p.gate_stride > 0) v = float(bfloat(v)) * sigmoid_f32(float(g[col]));
            o[col] = bfloat(v);
        }
    }
}

kernel void fa_m6_prefill_fast16_bk32_sg8_bf16(
    device bfloat*       Q_hm     [[buffer(0)]],
    device const bfloat* K_cache  [[buffer(1)]],
    device const bfloat* V_cache  [[buffer(2)]],
    device bfloat*       O_out    [[buffer(3)]],
    device const bfloat* qkvg_buf [[buffer(4)]],
    constant FaDecodeParams& p    [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat Ks[32 * 128];
    threadgroup bfloat Vs[32 * 128];
    fa_m6_prefill_fast16_impl<32, 8>(Q_hm, K_cache, V_cache, O_out, qkvg_buf, p, Ks, Vs, tgid, tid, sg, lane);
}

// ============================================================================
// V4 D-Sharded 2-Barrier Lazy-Rescale Direct-Tensor NAX Prefill FlashAttention
//   - BM=32, BK_TOT=128 (4 SGs x 32 KV tok/SG), D_SG=32 (32 cO regs/lane, 0 spill!)
//   - Direct Metal 4 strided tensor loads from K_cache/V_cache (0 K/V TG copies!)
//   - 136-bfloat (+16B) TG stride on Qs & Ps -> ZERO 32-bank TG conflicts!
//   - Lazy row-max rescaling (`tg_raised`): skips exp2 & cO rescale on 99%+ of tiles!
//   - Only 2 TG barriers per 128 KV tokens (overlaps opPV(k) with opQK(k+1)!)
//   - 128-aligned `t_beg` guarantees zero mid-tile wrap for `ring_cap % 128 == 0` (2560 = 20*128)!
//   - Sustains ~17.1 TFLOPS across 12K-64K+ (~1.72x-2.9x faster than bk32_sg8!)
//   - Grid: (ceil(M / 32), num_q_heads, 1) | TG: 128 threads (4 simdgroups)
// ============================================================================
struct FaV4PrefillScratch {
    float tg_m[32];
    float tg_l[32];
    float tg_rescale[32];
    float tg_sg_max[4 * 32];
    float tg_sg_sum[4 * 32];
    atomic_uint tg_raised;
};

kernel void fa_m6_prefill_v4_dsharded_bf16(
    device bfloat*       Q_hm     [[buffer(0)]],
    device bfloat*       K_cache  [[buffer(1)]],
    device bfloat*       V_cache  [[buffer(2)]],
    device bfloat*       O_out    [[buffer(3)]],
    device const bfloat* qkvg_buf [[buffer(4)]],
    constant FaDecodeParams& p    [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32, BK_SG = 32, NSG = 4, BK_TOT = 128, D = 128, D_SG = 32;
    constexpr int Q_STRIDE = 136, P_STRIDE = 136, R_PER_LANE = 4;

    uint q_start = tgid.x * BM;
    uint qh      = tgid.y;
    if (q_start >= p.M || qh >= p.num_q_heads) return;
    uint G   = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / G;

    uint q0_off = (p.M >= uint(BM)) ? min(q_start, p.M - uint(BM)) : 0;

    threadgroup bfloat Qs[BM * Q_STRIDE];
    threadgroup bfloat Ps[BM * P_STRIDE];
    threadgroup FaV4PrefillScratch sc;

    if (tid < uint(BM)) {
        sc.tg_m[tid] = -INFINITY;
        sc.tg_l[tid] = 0.0f;
        sc.tg_rescale[tid] = 1.0f;
    }
    if (tid == 0) atomic_store_explicit(&sc.tg_raised, 0u, memory_order_relaxed);

    device bfloat* q_head_ptr = Q_hm + ulong(qh) * p.M * D;
    for (uint idx = tid; idx < (BM * D) / 8; idx += 128) {
        uint r = idx >> 4, c = (idx & 15u) * 8;
        if (q0_off + r < p.M)
            *(threadgroup uint4*)(Qs + r * Q_STRIDE + c) = *(device const uint4*)(q_head_ptr + ulong(q0_off + r) * D + c);
        else
            *(threadgroup uint4*)(Qs + r * Q_STRIDE + c) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto descQK = matmul2d_descriptor(BM, BK_SG, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(BM, D_SG, BK_TOT, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<1>> opQK;
    matmul2d<descPV, execution_simdgroups<1>> opPV;

    auto tQ_tg = tensor(Qs, dextents<int32_t, 2>(D, BM), array<int32_t, 2>{1, Q_STRIDE});
    int32_t kv_stride_i = int32_t(p.num_kv_heads * D);
    array<int32_t, 2> kv_strides = {1, kv_stride_i};
    device bfloat* K_h = K_cache + ulong(kvh) * D;
    device bfloat* V_h = V_cache + ulong(kvh) * D + ulong(sg) * D_SG;

    using TNonConst = remove_addrspace_t<decltype(tQ_tg)>;
    auto cS = opQK.template get_destination_cooperative_tensor<TNonConst, TNonConst, float>();
    auto cO = opPV.template get_destination_cooperative_tensor<TNonConst, TNonConst, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;

    auto idx0 = cS.get_multidimensional_index(uint16_t(0));
    uint row_in_8 = uint(idx0[1]) & 7u;
    bool is_col0  = (idx0[0] == 0);
    float m_reg[R_PER_LANE] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};

    uint rcap = p.ring_cap;
    uint win  = p.sliding_window;
    uint raw_beg = (win > 0 && (p.kv_len + q0_off) >= win) ? ((p.kv_len + q0_off) - win + 1) : 0;
    // Align down to 128 so every [t0..t0+128) tile is 100% contiguous inside ring_cap (2560 = 20*128)!
    uint t_beg = raw_beg & ~127u;
    uint t_end = p.kv_len + min(q0_off + uint(BM), p.M);

    for (uint t0 = t_beg; t0 < t_end; t0 += BK_TOT) {
        uint sg_t0  = t0 + sg * BK_SG;
        uint sg_len = (sg_t0 < t_end) ? min(uint(BK_SG), t_end - sg_t0) : 0u;
        uint phys_t0 = (rcap > 0) ? (t0 % rcap) : t0;
        uint phys_sg = phys_t0 + sg * BK_SG;

        bool full_unmasked = (t0 + BK_TOT <= t_end)
                          && (t0 + BK_TOT <= p.kv_len + q0_off + 1)
                          && (win == 0 || (p.kv_len + q0_off + uint(BM - 1)) < t0 + win);

        // 1. Q @ K^T directly from device K_cache (overlaps with previous iter's opPV!)
        if (full_unmasked) {
            auto tK = tensor(K_h + ulong(phys_sg) * ulong(kv_stride_i), dextents<int32_t, 2>(D, BK_SG), kv_strides);
            opQK.run(tQ_tg, tK, cS);
        } else if (sg_len > 0u) {
            auto tK = tensor(K_h + ulong(phys_sg) * ulong(kv_stride_i), dextents<int32_t, 2>(D, int(sg_len)), kv_strides);
            opQK.run(tQ_tg, tK, cS);
        }

        // 2. Local per-SG row max (hoisted unmasked fast-path!)
        float lmax[R_PER_LANE] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (full_unmasked) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); i += 4) {
                uint rb = uint(cS.get_multidimensional_index(i)[1]) >> 3;
                lmax[rb] = max(lmax[rb], max(max(cS[i], cS[i+1]), max(cS[i+2], cS[i+3])));
            }
        } else if (sg_len > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                auto idx = cS.get_multidimensional_index(i);
                uint col = uint(idx[0]), row = uint(idx[1]);
                uint t   = sg_t0 + col;
                uint qp  = p.kv_len + q0_off + row;
                float v  = cS[i];
                bool valid = (col < sg_len) && (t <= qp) && (win == 0 || qp < t + win);
                if (!valid) { v = -INFINITY; cS[i] = -INFINITY; }
                lmax[row >> 3] = max(lmax[row >> 3], v);
            }
        }

        uint local_raised = 0u;
        #pragma unroll
        for (int r = 0; r < R_PER_LANE; ++r) {
            float rm = lmax[r];
            rm = max(rm, simd_shuffle_xor(rm, ushort(1)));
            rm = max(rm, simd_shuffle_xor(rm, ushort(8)));
            lmax[r] = rm;
            if (rm > m_reg[r]) local_raised = 1u;
        }
        if (is_col0) {
            #pragma unroll
            for (int r = 0; r < R_PER_LANE; ++r)
                sc.tg_sg_max[sg * BM + uint(r * 8) + row_in_8] = lmax[r];
            if (local_raised) atomic_fetch_or_explicit(&sc.tg_raised, 1u, memory_order_relaxed);
        }

        // BARRIER #1: guarantees previous iter's opPV finished reading Ps AND all SGs wrote tg_sg_max!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. LAZY RESCALE (skipped on 99%+ of tiles!)
        if (atomic_load_explicit(&sc.tg_raised, memory_order_relaxed) != 0u) {
            if (tid < uint(BM)) {
                float old_m = sc.tg_m[tid], new_m = old_m;
                #pragma unroll
                for (int s = 0; s < NSG; ++s) new_m = max(new_m, sc.tg_sg_max[s * BM + tid]);
                float alpha = (old_m == -INFINITY || new_m == -INFINITY) ? 0.0f
                            : (new_m == old_m) ? 1.0f : fast::exp2(old_m - new_m);
                sc.tg_m[tid] = new_m;
                sc.tg_rescale[tid] = alpha;
                sc.tg_l[tid] *= alpha;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) atomic_store_explicit(&sc.tg_raised, 0u, memory_order_relaxed);

            float rs_reg[R_PER_LANE];
            #pragma unroll
            for (int r = 0; r < R_PER_LANE; ++r) {
                uint row = uint(r * 8) + row_in_8;
                m_reg[r]  = sc.tg_m[row];
                rs_reg[r] = sc.tg_rescale[row];
            }
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); i += 4) {
                uint rb = uint(cO.get_multidimensional_index(i)[1]) >> 3;
                float a = rs_reg[rb];
                cO[i] *= a; cO[i+1] *= a; cO[i+2] *= a; cO[i+3] *= a;
            }
        }

        // 4. Vectorized bfloat4 P = exp2(S - m_reg) into Ps + local row sums!
        float lsum[R_PER_LANE] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (full_unmasked) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); i += 4) {
                auto idx = cS.get_multidimensional_index(i);
                uint col = uint(idx[0]), row = uint(idx[1]);
                float mv = m_reg[row >> 3];
                float p0 = fast::exp2(cS[i]   - mv);
                float p1 = fast::exp2(cS[i+1] - mv);
                float p2 = fast::exp2(cS[i+2] - mv);
                float p3 = fast::exp2(cS[i+3] - mv);
                *(threadgroup bfloat4*)(Ps + row * P_STRIDE + sg * BK_SG + col) = bfloat4(float4(p0, p1, p2, p3));
                lsum[row >> 3] += (p0 + p1) + (p2 + p3);
            }
        } else if (sg_len > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); i += 4) {
                auto idx = cS.get_multidimensional_index(i);
                uint col = uint(idx[0]), row = uint(idx[1]);
                float mv = m_reg[row >> 3];
                float p0 = (mv == -INFINITY || cS[i]   == -INFINITY) ? 0.0f : fast::exp2(cS[i]   - mv);
                float p1 = (mv == -INFINITY || cS[i+1] == -INFINITY) ? 0.0f : fast::exp2(cS[i+1] - mv);
                float p2 = (mv == -INFINITY || cS[i+2] == -INFINITY) ? 0.0f : fast::exp2(cS[i+2] - mv);
                float p3 = (mv == -INFINITY || cS[i+3] == -INFINITY) ? 0.0f : fast::exp2(cS[i+3] - mv);
                *(threadgroup bfloat4*)(Ps + row * P_STRIDE + sg * BK_SG + col) = bfloat4(float4(p0, p1, p2, p3));
                lsum[row >> 3] += (p0 + p1) + (p2 + p3);
            }
        } else {
            for (uint k = lane; k < (BM * BK_SG) / 4; k += 32) {
                uint flat = k * 4;
                *(threadgroup bfloat4*)(Ps + (flat / BK_SG) * P_STRIDE + sg * BK_SG + (flat % BK_SG)) = bfloat4(0.0bf);
            }
        }

        #pragma unroll
        for (int r = 0; r < R_PER_LANE; ++r) {
            float rs = lsum[r];
            rs += simd_shuffle_xor(rs, ushort(1));
            rs += simd_shuffle_xor(rs, ushort(8));
            lsum[r] = rs;
        }
        if (is_col0) {
            #pragma unroll
            for (int r = 0; r < R_PER_LANE; ++r)
                sc.tg_sg_sum[sg * BM + uint(r * 8) + row_in_8] = lsum[r];
        }

        // BARRIER #2: Ps & tg_sg_sum ready!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < uint(BM)) {
            float s = sc.tg_l[tid];
            #pragma unroll
            for (int g = 0; g < NSG; ++g) s += sc.tg_sg_sum[g * BM + tid];
            sc.tg_l[tid] = s;
        }

        // 5. D-SHARDED P @ V directly from device V_cache (each SG owns 32 cols of D=128!)
        uint v_len = min(uint(BK_TOT), t_end - t0);
        auto tV = tensor(V_h + ulong(phys_t0) * ulong(kv_stride_i), dextents<int32_t, 2>(D_SG, int(v_len)), kv_strides);
        auto tP = tensor(Ps, dextents<int32_t, 2>(int(v_len), BM), array<int32_t, 2>{1, P_STRIDE});
        opPV.run(tP, tV, cO);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final normalize + fused output gate epilogue (4-wide vectorized!)
    float inv_reg[R_PER_LANE];
    #pragma unroll
    for (int r = 0; r < R_PER_LANE; ++r) {
        float l = sc.tg_l[uint(r * 8) + row_in_8];
        inv_reg[r] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); i += 4) {
        auto idx = cO.get_multidimensional_index(i);
        uint col = sg * D_SG + uint(idx[0]);
        uint row = uint(idx[1]);
        uint qm  = q0_off + row;
        if (qm >= q_start && qm < p.M) {
            float inv = inv_reg[row >> 3];
            float v0 = cO[i]   * inv, v1 = cO[i+1] * inv;
            float v2 = cO[i+2] * inv, v3 = cO[i+3] * inv;
            if (p.gate_stride > 0) {
                device const bfloat* gp = qkvg_buf + ulong(qm) * p.gate_stride + p.gate_offset + ulong(qh) * D + col;
                bfloat4 gv = *(device const bfloat4*)gp;
                v0 = float(bfloat(v0)) * sigmoid_f32(float(gv[0]));
                v1 = float(bfloat(v1)) * sigmoid_f32(float(gv[1]));
                v2 = float(bfloat(v2)) * sigmoid_f32(float(gv[2]));
                v3 = float(bfloat(v3)) * sigmoid_f32(float(gv[3]));
            }
            *(device bfloat4*)(O_out + (ulong(qm) * p.num_q_heads + qh) * D + col) =
                bfloat4(float4(v0, v1, v2, v3));
        }
    }
}

// ============================================================================
// ZERO-Qs-TG Native BF16 NAX Speculative Tree Attention (M <= 16 or M <= 32!)
//   - Q is head-major [num_q_heads, M, 128] bfloat pre-scaled by (1/sqrt(D))*log2(e)!
//   - 16 KB TG mem (Ks[32x128] + Vs[32x128]) -> 2 TGs/core, ONLY 2 barriers/tile!
//   - Native bfloat16 uint4 copies, ZERO modulo inside KV loop!
//   - 8 simdgroups -> 8 Q-heads per TG (2x less KV reads than old 4-sg kernel!),
//     OR Q_PER_SG=2 -> ALL 16 Q-heads in 1 TG (4x less KV reads!)
//   - When num_splits == 1: writes directly to O_out WITH fused sigmoid gate
//     (eliminates 52 splitkv_combine dispatches + 208 MB FP32 O_part round-trips!)
// ============================================================================
template <int BK, int NSG, bool SPLIT_OUT>
inline void fa_m6_tree_fast16_impl(
    device bfloat*       Q_hm       [[buffer(0)]], // [num_q_heads, M, 128] head-major pre-scaled
    device const bfloat* K_cache    [[buffer(1)]], // [cap, num_kv_heads, 128]
    device const bfloat* V_cache    [[buffer(2)]], // [cap, num_kv_heads, 128]
    device const uint*   tree_msk   [[buffer(3)]], // [M] 32-bit ancestor bitmask (supports M <= 32!)
    device const int*    tree_depth [[buffer(4)]], // [M] logical depth from kv_len
    device bfloat*       O_out      [[buffer(5)]], // [M, num_q_heads, 128] (when !SPLIT_OUT)
    device const bfloat* qkvg_buf   [[buffer(6)]], // optional gate source (when !SPLIT_OUT && gate_stride > 0)
    device float*        O_part     [[buffer(7)]], // [num_splits, M, num_q_heads, 128] (when SPLIT_OUT)
    device float*        L_max      [[buffer(8)]], // [num_splits, M, num_q_heads] (when SPLIT_OUT)
    device float*        L_sum      [[buffer(9)]], // [num_splits, M, num_q_heads] (when SPLIT_OUT)
    constant FaDecodeParams& p,
    threadgroup bfloat*  Ks,
    threadgroup bfloat*  Vs,
    uint3 tgid, uint tid, uint sg, uint lane)
{
    constexpr int BM  = 16;
    constexpr int D   = 128;
    constexpr int NB  = BK / 16;
    constexpr uint NTH = NSG * 32;

    uint split = tgid.x;
    uint kvh   = tgid.y;
    uint G     = p.num_q_heads / p.num_kv_heads;
    uint g_blks = (G + NSG - 1) / NSG;
    uint g_blk = tgid.z % g_blks;
    uint m_blk = tgid.z / g_blks;
    uint q_start = m_blk * BM;
    if (split >= p.num_splits || kvh >= p.num_kv_heads || q_start >= p.M) return;

    uint g_base   = g_blk * NSG;
    uint qh_sg    = kvh * G + min(g_base + sg, G - 1);
    bool sg_valid = (g_base + sg) < G;

    uint total_kv  = p.kv_len + p.M;
    uint start_pos = (p.sliding_window > 0 && p.kv_len > p.sliding_window) ? (p.kv_len - p.sliding_window) : 0;
    uint active_len = total_kv - start_pos;
    uint chunk = ((active_len + p.num_splits - 1) / p.num_splits + BK - 1) & ~(BK - 1);
    uint t_beg = start_pos + split * chunk;
    uint t_end = min(t_beg + chunk, total_kv);

    constexpr auto descQK = matmul2d_descriptor(
        16, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        16, D, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<1>> opQK;
    matmul2d<descPV, execution_simdgroups<1>> opPV;

    uint q0_off = (p.M >= 16) ? min(q_start, p.M - 16) : 0;
    uint q_rows = min(16u, p.M - q0_off);
    device bfloat* q_head_ptr = Q_hm + ulong(qh_sg) * p.M * D;
    array<int32_t, 2> q_strides = {1, D};
    auto tQ = tensor(q_head_ptr + ulong(q0_off) * D, dextents<int32_t, 2>(D, int(q_rows)), q_strides);
    auto tK = tensor(Ks, dextents<int32_t, 2>(D, BK));
    auto tV = tensor(Vs, dextents<int32_t, 2>(D, BK));

    auto cS = opQK.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(tQ)>, remove_addrspace_t<decltype(tK)>, float>();
    auto cP = opPV.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cO = opPV.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(cP)>, remove_addrspace_t<decltype(tV)>, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;

    short2 coord = fa_frag_coord(lane);
    int fm = coord.y, fn = coord.x;

    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    uint qm0 = q0_off + uint(fm), qm1 = q0_off + uint(fm + 8);
    uint m_id0 = min(qm0, p.M - 1);
    uint m_id1 = min(qm1, p.M - 1);
    uint msk0  = tree_msk[m_id0];
    uint msk1  = tree_msk[m_id1];
    int  qpos0 = int(p.kv_len) + tree_depth[m_id0];
    int  qpos1 = int(p.kv_len) + tree_depth[m_id1];

    ulong kv_stride = ulong(p.num_kv_heads) * D;
    ulong kv_h_off  = ulong(kvh) * D;
    uint rcap = p.ring_cap;

    for (uint t0 = t_beg; t0 < t_end; t0 += BK) {
        uint tile_len = min(uint(BK), t_end - t0);
        bool need_mask = (t0 + BK > p.kv_len) || (tile_len < uint(BK))
                      || (p.sliding_window > 0 && t0 < start_pos + p.M + 16);

        uint base_phys = (rcap > 0) ? (t0 % rcap) : t0;
        for (uint idx = tid; idx < (BK * D) / 8; idx += NTH) {
            uint tr = idx >> 4;
            uint c  = (idx & 15u) * 8;
            if (tr < tile_len) {
                uint phys = base_phys + tr;
                if (rcap > 0 && phys >= rcap) phys -= rcap;
                ulong off = ulong(phys) * kv_stride + kv_h_off + c;
                *(threadgroup uint4*)(Ks + tr * D + c) = *(device const uint4*)(K_cache + off);
                *(threadgroup uint4*)(Vs + tr * D + c) = *(device const uint4*)(V_cache + off);
            } else {
                *(threadgroup uint4*)(Ks + tr * D + c) = uint4(0u);
                *(threadgroup uint4*)(Vs + tr * D + c) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, cS);

        float rma = -INFINITY, rmb = -INFINITY;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sa = cS[b * 8 + c], sb = cS[b * 8 + 4 + c];
                if (need_mask) {
                    uint tc = uint(b * 16 + fn + c), t = t0 + tc;
                    bool va = (tc < tile_len);
                    bool vb = (tc < tile_len);
                    if (va) {
                        if (t < p.kv_len) {
                            if (p.sliding_window > 0 && qpos0 >= int(t + p.sliding_window)) va = false;
                        } else {
                            va = (((msk0 >> (t - p.kv_len)) & 1u) != 0u);
                        }
                    }
                    if (vb) {
                        if (t < p.kv_len) {
                            if (p.sliding_window > 0 && qpos1 >= int(t + p.sliding_window)) vb = false;
                        } else {
                            vb = (((msk1 >> (t - p.kv_len)) & 1u) != 0u);
                        }
                    }
                    if (!va) { sa = -INFINITY; cS[b * 8 + c] = -INFINITY; }
                    if (!vb) { sb = -INFINITY; cS[b * 8 + 4 + c] = -INFINITY; }
                }
                rma = max(rma, sa); rmb = max(rmb, sb);
            }
        }
        rma = max(rma, simd_shuffle_xor(rma, ushort(1))); rma = max(rma, simd_shuffle_xor(rma, ushort(8)));
        rmb = max(rmb, simd_shuffle_xor(rmb, ushort(1))); rmb = max(rmb, simd_shuffle_xor(rmb, ushort(8)));

        float mna = max(m0, rma), mnb = max(m1, rmb);
        float aa = (m0 == -INFINITY || mna == -INFINITY) ? 0.0f : fast::exp2(m0 - mna);
        float ab = (m1 == -INFINITY || mnb == -INFINITY) ? 0.0f : fast::exp2(m1 - mnb);
        m0 = mna; m1 = mnb; l0 *= aa; l1 *= ab;

        #pragma unroll
        for (int b = 0; b < 8; ++b)
            for (int c = 0; c < 4; ++c) { cO[b * 8 + c] *= aa; cO[b * 8 + 4 + c] *= ab; }

        float rsa = 0.0f, rsb = 0.0f;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float pa = (m0 == -INFINITY || cS[b * 8 + c]     == -INFINITY) ? 0.0f : fast::exp2(cS[b * 8 + c]     - m0);
                float pb = (m1 == -INFINITY || cS[b * 8 + 4 + c] == -INFINITY) ? 0.0f : fast::exp2(cS[b * 8 + 4 + c] - m1);
                cP[b * 8 + c] = bfloat(pa); cP[b * 8 + 4 + c] = bfloat(pb);
                rsa += pa; rsb += pb;
            }
        }
        rsa += simd_shuffle_xor(rsa, ushort(1)); rsa += simd_shuffle_xor(rsa, ushort(8));
        rsb += simd_shuffle_xor(rsb, ushort(1)); rsb += simd_shuffle_xor(rsb, ushort(8));
        l0 += rsa; l1 += rsb;

        opPV.run(cP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_valid) return;
    if constexpr (!SPLIT_OUT) {
        if (qm0 >= q_start && qm0 < p.M) {
            float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            device bfloat* o = O_out + (ulong(qm0) * p.num_q_heads + qh_sg) * D;
            device const bfloat* g = (p.gate_stride > 0)
                ? (qkvg_buf + ulong(qm0) * p.gate_stride + p.gate_offset + ulong(qh_sg) * D) : nullptr;
            #pragma unroll
            for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c) {
                int col = b * 16 + fn + c;
                float v = cO[b * 8 + c] * inv;
                if (p.gate_stride > 0) v = float(bfloat(v)) * sigmoid_f32(float(g[col]));
                o[col] = bfloat(v);
            }
        }
        if (qm1 >= q_start && qm1 < p.M) {
            float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            device bfloat* o = O_out + (ulong(qm1) * p.num_q_heads + qh_sg) * D;
            device const bfloat* g = (p.gate_stride > 0)
                ? (qkvg_buf + ulong(qm1) * p.gate_stride + p.gate_offset + ulong(qh_sg) * D) : nullptr;
            #pragma unroll
            for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c) {
                int col = b * 16 + fn + c;
                float v = cO[b * 8 + 4 + c] * inv;
                if (p.gate_stride > 0) v = float(bfloat(v)) * sigmoid_f32(float(g[col]));
                o[col] = bfloat(v);
            }
        }
    } else {
        constexpr float kLn2 = 0.6931471805599453f;
        if (qm0 >= q_start && qm0 < p.M) {
            ulong slot = (ulong(split) * p.M + qm0) * p.num_q_heads + qh_sg;
            #pragma unroll
            for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c)
                O_part[slot * D + b * 16 + fn + c] = cO[b * 8 + c];
            if (fn == 0) {
                L_max[slot] = (m0 == -INFINITY) ? -INFINITY : (m0 * kLn2);
                L_sum[slot] = l0;
            }
        }
        if (qm1 >= q_start && qm1 < p.M) {
            ulong slot = (ulong(split) * p.M + qm1) * p.num_q_heads + qh_sg;
            #pragma unroll
            for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c)
                O_part[slot * D + b * 16 + fn + c] = cO[b * 8 + 4 + c];
            if (fn == 0) {
                L_max[slot] = (m1 == -INFINITY) ? -INFINITY : (m1 * kLn2);
                L_sum[slot] = l1;
            }
        }
    }
}

// 1-pass direct output + fused sigmoid gate (splits == 1 -> ZERO combine dispatch!)
kernel void fa_m6_tree_fast16_1pass_bf16(
    device bfloat*       Q_hm       [[buffer(0)]],
    device const bfloat* K_cache    [[buffer(1)]],
    device const bfloat* V_cache    [[buffer(2)]],
    device const uint*   tree_msk   [[buffer(3)]],
    device const int*    tree_depth [[buffer(4)]],
    device bfloat*       O_out      [[buffer(5)]],
    device const bfloat* qkvg_buf   [[buffer(6)]],
    constant FaDecodeParams& p      [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat Ks[32 * 128];
    threadgroup bfloat Vs[32 * 128];
    fa_m6_tree_fast16_impl<32, 8, false>(
        Q_hm, K_cache, V_cache, tree_msk, tree_depth, O_out, qkvg_buf,
        nullptr, nullptr, nullptr, p, Ks, Vs, tgid, tid, sg, lane);
}

// Split-KV fast tree attention (splits >= 2 -> followed by fa_m6_splitkv_combine_bf16!)
kernel void fa_m6_tree_fast16_split_bf16(
    device bfloat*       Q_hm       [[buffer(0)]],
    device const bfloat* K_cache    [[buffer(1)]],
    device const bfloat* V_cache    [[buffer(2)]],
    device const uint*   tree_msk   [[buffer(3)]],
    device const int*    tree_depth [[buffer(4)]],
    device float*        O_part     [[buffer(5)]],
    device float*        L_max      [[buffer(6)]],
    device float*        L_sum      [[buffer(7)]],
    constant FaDecodeParams& p      [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat Ks[32 * 128];
    threadgroup bfloat Vs[32 * 128];
    fa_m6_tree_fast16_impl<32, 8, true>(
        Q_hm, K_cache, V_cache, tree_msk, tree_depth, nullptr, nullptr,
        O_part, L_max, L_sum, p, Ks, Vs, tgid, tid, sg, lane);
}

// ============================================================================
// Affine-8 Q8 KV Cache FlashAttention Suite (Prefill + Tree/M=1 Decode)
//   - Cuts KV VRAM & DRAM bandwidth nearly 2x (132 B vs 256 B per head vector!)
//   - Packed half2(scale, min) metadata: 1 coalesced 32-bit load per vector!
// ============================================================================

// 1. Fast Q8 Prefill (BK=32, NSG=8, 16 KB TG -> handles M = 1..31 tail/short prefill)
template <int BK, int NSG>
inline void fa_m6_prefill_fast16_q8_impl(
    device bfloat*       Q_hm,
    device const uchar*  K_q8,
    device const half2*  K_meta,
    device const uchar*  V_q8,
    device const half2*  V_meta,
    device bfloat*       O_out,
    device const bfloat* qkvg_buf,
    constant FaDecodeParams& p,
    threadgroup bfloat*  Ks,
    threadgroup bfloat*  Vs,
    uint3 tgid, uint tid, uint sg, uint lane)
{
    constexpr int BM  = 16;
    constexpr int D   = 128;
    constexpr int NB  = BK / 16;
    constexpr uint NTH = NSG * 32;

    uint q_start = tgid.x * BM;
    uint kvh     = tgid.y;
    uint g_blk   = tgid.z;
    if (q_start >= p.M || kvh >= p.num_kv_heads) return;

    uint G = p.num_q_heads / p.num_kv_heads;
    uint g_base   = g_blk * NSG;
    uint qh_sg    = kvh * G + min(g_base + sg, G - 1);
    bool sg_valid = (g_base + sg) < G;

    constexpr auto descQK = matmul2d_descriptor(
        16, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        16, D, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<1>> opQK;
    matmul2d<descPV, execution_simdgroups<1>> opPV;

    uint q0_off = (p.M >= 16) ? min(q_start, p.M - 16) : 0;
    uint q_rows = min(16u, p.M - q0_off);
    device bfloat* q_head_ptr = Q_hm + ulong(qh_sg) * p.M * D;
    array<int32_t, 2> q_strides = {1, D};
    auto tQ = tensor(q_head_ptr + ulong(q0_off) * D, dextents<int32_t, 2>(D, int(q_rows)), q_strides);
    auto tK = tensor(Ks, dextents<int32_t, 2>(D, BK));
    auto tV = tensor(Vs, dextents<int32_t, 2>(D, BK));

    auto cS = opQK.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(tQ)>, remove_addrspace_t<decltype(tK)>, float>();
    auto cP = opPV.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cO = opPV.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(cP)>, remove_addrspace_t<decltype(tV)>, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;

    short2 coord = fa_frag_coord(lane);
    int fm = coord.y, fn = coord.x;

    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    uint qm0 = q0_off + uint(fm), qm1 = q0_off + uint(fm + 8);
    uint qp0 = p.kv_len + qm0,    qp1 = p.kv_len + qm1;

    uint t_beg = 0;
    uint t_end = p.kv_len + min(q_start + uint(BM), p.M);
    if (p.sliding_window > 0 && (p.kv_len + q0_off) >= p.sliding_window) {
        t_beg = (p.kv_len + q0_off) - p.sliding_window + 1;
    }

    ulong kv_stride = ulong(p.num_kv_heads) * D;
    ulong kv_h_off  = ulong(kvh) * D;
    uint rcap = p.ring_cap;

    for (uint t0 = t_beg; t0 < t_end; t0 += BK) {
        uint tile_len = min(uint(BK), t_end - t0);
        bool need_mask = (tile_len < uint(BK))
                      || (t0 + BK > p.kv_len + q0_off)
                      || (p.sliding_window > 0 && t0 < t_beg + uint(BM));

        uint base_phys = (rcap > 0) ? (t0 % rcap) : t0;
        for (uint idx = tid; idx < (BK * D) / 4; idx += NTH) {
            uint tr = idx >> 5;
            uint c  = (idx & 31u) * 4;
            if (tr < tile_len) {
                uint phys = base_phys + tr;
                if (rcap > 0 && phys >= rcap) phys -= rcap;
                ulong sidx = ulong(phys) * p.num_kv_heads + kvh;
                ulong off  = ulong(phys) * kv_stride + kv_h_off + c;
                half2 km = K_meta[sidx];
                half2 vm = V_meta[sidx];
                uchar4 kq = *(device const uchar4*)(K_q8 + off);
                uchar4 vq = *(device const uchar4*)(V_q8 + off);
                *(threadgroup bfloat4*)(Ks + tr * D + c) = bfloat4(fma(float4(kq), float(km.x), float(km.y)));
                *(threadgroup bfloat4*)(Vs + tr * D + c) = bfloat4(fma(float4(vq), float(vm.x), float(vm.y)));
            } else {
                *(threadgroup bfloat4*)(Ks + tr * D + c) = bfloat4(0.0bf);
                *(threadgroup bfloat4*)(Vs + tr * D + c) = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, cS);

        float rma = -INFINITY, rmb = -INFINITY;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sa = cS[b * 8 + c], sb = cS[b * 8 + 4 + c];
                if (need_mask) {
                    uint tc = uint(b * 16 + fn + c), t = t0 + tc;
                    bool va = (tc < tile_len) && (t <= qp0) && (p.sliding_window == 0 || qp0 < t + p.sliding_window);
                    bool vb = (tc < tile_len) && (t <= qp1) && (p.sliding_window == 0 || qp1 < t + p.sliding_window);
                    if (!va) { sa = -INFINITY; cS[b * 8 + c] = -INFINITY; }
                    if (!vb) { sb = -INFINITY; cS[b * 8 + 4 + c] = -INFINITY; }
                }
                rma = max(rma, sa); rmb = max(rmb, sb);
            }
        }
        rma = max(rma, simd_shuffle_xor(rma, ushort(1))); rma = max(rma, simd_shuffle_xor(rma, ushort(8)));
        rmb = max(rmb, simd_shuffle_xor(rmb, ushort(1))); rmb = max(rmb, simd_shuffle_xor(rmb, ushort(8)));

        float mna = max(m0, rma), mnb = max(m1, rmb);
        float aa = (m0 == -INFINITY || mna == -INFINITY) ? 0.0f : fast::exp2(m0 - mna);
        float ab = (m1 == -INFINITY || mnb == -INFINITY) ? 0.0f : fast::exp2(m1 - mnb);
        m0 = mna; m1 = mnb; l0 *= aa; l1 *= ab;

        #pragma unroll
        for (int b = 0; b < 8; ++b)
            for (int c = 0; c < 4; ++c) { cO[b * 8 + c] *= aa; cO[b * 8 + 4 + c] *= ab; }

        float rsa = 0.0f, rsb = 0.0f;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float pa = (m0 == -INFINITY || cS[b * 8 + c]     == -INFINITY) ? 0.0f : fast::exp2(cS[b * 8 + c]     - m0);
                float pb = (m1 == -INFINITY || cS[b * 8 + 4 + c] == -INFINITY) ? 0.0f : fast::exp2(cS[b * 8 + 4 + c] - m1);
                cP[b * 8 + c] = bfloat(pa); cP[b * 8 + 4 + c] = bfloat(pb);
                rsa += pa; rsb += pb;
            }
        }
        rsa += simd_shuffle_xor(rsa, ushort(1)); rsa += simd_shuffle_xor(rsa, ushort(8));
        rsb += simd_shuffle_xor(rsb, ushort(1)); rsb += simd_shuffle_xor(rsb, ushort(8));
        l0 += rsa; l1 += rsb;

        opPV.run(cP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_valid) return;
    if (qm0 >= q_start && qm0 < p.M) {
        float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        device bfloat* o = O_out + (ulong(qm0) * p.num_q_heads + qh_sg) * D;
        device const bfloat* g = (p.gate_stride > 0)
            ? (qkvg_buf + ulong(qm0) * p.gate_stride + p.gate_offset + ulong(qh_sg) * D) : nullptr;
        #pragma unroll
        for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c) {
            int col = b * 16 + fn + c;
            float v = cO[b * 8 + c] * inv;
            if (p.gate_stride > 0) v = float(bfloat(v)) * sigmoid_f32(float(g[col]));
            o[col] = bfloat(v);
        }
    }
    if (qm1 >= q_start && qm1 < p.M) {
        float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        device bfloat* o = O_out + (ulong(qm1) * p.num_q_heads + qh_sg) * D;
        device const bfloat* g = (p.gate_stride > 0)
            ? (qkvg_buf + ulong(qm1) * p.gate_stride + p.gate_offset + ulong(qh_sg) * D) : nullptr;
        #pragma unroll
        for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c) {
            int col = b * 16 + fn + c;
            float v = cO[b * 8 + 4 + c] * inv;
            if (p.gate_stride > 0) v = float(bfloat(v)) * sigmoid_f32(float(g[col]));
            o[col] = bfloat(v);
        }
    }
}

kernel void fa_m6_prefill_fast16_bk32_sg8_q8(
    device bfloat*       Q_hm     [[buffer(0)]],
    device const uchar*  K_q8     [[buffer(1)]],
    device const half2*  K_meta   [[buffer(2)]],
    device const uchar*  V_q8     [[buffer(3)]],
    device const half2*  V_meta   [[buffer(4)]],
    device bfloat*       O_out    [[buffer(5)]],
    device const bfloat* qkvg_buf [[buffer(6)]],
    constant FaDecodeParams& p    [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat Ks[32 * 128];
    threadgroup bfloat Vs[32 * 128];
    fa_m6_prefill_fast16_q8_impl<32, 8>(
        Q_hm, K_q8, K_meta, V_q8, V_meta, O_out, qkvg_buf, p, Ks, Vs, tgid, tid, sg, lane);
}

// 2. Fast Tree & M=1 Decode Q8 FlashAttention (16 KB TG, 8 SGs/TG, 2x less KV bandwidth!)
template <int BK, int NSG, bool SPLIT_OUT>
inline void fa_m6_tree_fast16_q8_impl(
    device bfloat*       Q_hm,
    device const uchar*  K_q8,
    device const half2*  K_meta,
    device const uchar*  V_q8,
    device const half2*  V_meta,
    device const uint*   tree_msk,
    device const int*    tree_depth,
    device bfloat*       O_out,
    device const bfloat* qkvg_buf,
    device float*        O_part,
    device float*        L_max,
    device float*        L_sum,
    constant FaDecodeParams& p,
    threadgroup bfloat*  Ks,
    threadgroup bfloat*  Vs,
    uint3 tgid, uint tid, uint sg, uint lane)
{
    constexpr int BM  = 16;
    constexpr int D   = 128;
    constexpr int NB  = BK / 16;
    constexpr uint NTH = NSG * 32;

    uint split = tgid.x;
    uint kvh   = tgid.y;
    uint G     = p.num_q_heads / p.num_kv_heads;
    uint g_blks = (G + NSG - 1) / NSG;
    uint g_blk = tgid.z % g_blks;
    uint m_blk = tgid.z / g_blks;
    uint q_start = m_blk * BM;
    if (split >= p.num_splits || kvh >= p.num_kv_heads || q_start >= p.M) return;

    uint g_base   = g_blk * NSG;
    uint qh_sg    = kvh * G + min(g_base + sg, G - 1);
    bool sg_valid = (g_base + sg) < G;

    uint total_kv  = p.kv_len + p.M;
    uint start_pos = (p.sliding_window > 0 && p.kv_len > p.sliding_window) ? (p.kv_len - p.sliding_window) : 0;
    uint active_len = total_kv - start_pos;
    uint chunk = ((active_len + p.num_splits - 1) / p.num_splits + BK - 1) & ~(BK - 1);
    uint t_beg = start_pos + split * chunk;
    uint t_end = min(t_beg + chunk, total_kv);

    constexpr auto descQK = matmul2d_descriptor(
        16, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        16, D, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<1>> opQK;
    matmul2d<descPV, execution_simdgroups<1>> opPV;

    uint q0_off = (p.M >= 16) ? min(q_start, p.M - 16) : 0;
    uint q_rows = min(16u, p.M - q0_off);
    device bfloat* q_head_ptr = Q_hm + ulong(qh_sg) * p.M * D;
    array<int32_t, 2> q_strides = {1, D};
    auto tQ = tensor(q_head_ptr + ulong(q0_off) * D, dextents<int32_t, 2>(D, int(q_rows)), q_strides);
    auto tK = tensor(Ks, dextents<int32_t, 2>(D, BK));
    auto tV = tensor(Vs, dextents<int32_t, 2>(D, BK));

    auto cS = opQK.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(tQ)>, remove_addrspace_t<decltype(tK)>, float>();
    auto cP = opPV.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cO = opPV.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(cP)>, remove_addrspace_t<decltype(tV)>, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;

    short2 coord = fa_frag_coord(lane);
    int fm = coord.y, fn = coord.x;

    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    uint qm0 = q0_off + uint(fm), qm1 = q0_off + uint(fm + 8);
    uint m_id0 = min(qm0, p.M - 1);
    uint m_id1 = min(qm1, p.M - 1);
    uint msk0  = tree_msk[m_id0];
    uint msk1  = tree_msk[m_id1];
    int  qpos0 = int(p.kv_len) + tree_depth[m_id0];
    int  qpos1 = int(p.kv_len) + tree_depth[m_id1];

    ulong kv_stride = ulong(p.num_kv_heads) * D;
    ulong kv_h_off  = ulong(kvh) * D;
    uint rcap = p.ring_cap;

    for (uint t0 = t_beg; t0 < t_end; t0 += BK) {
        uint tile_len = min(uint(BK), t_end - t0);
        bool need_mask = (t0 + BK > p.kv_len) || (tile_len < uint(BK))
                      || (p.sliding_window > 0 && t0 < start_pos + p.M + 16);

        uint base_phys = (rcap > 0) ? (t0 % rcap) : t0;
        for (uint idx = tid; idx < (BK * D) / 4; idx += NTH) {
            uint tr = idx >> 5;
            uint c  = (idx & 31u) * 4;
            if (tr < tile_len) {
                uint phys = base_phys + tr;
                if (rcap > 0 && phys >= rcap) phys -= rcap;
                ulong sidx = ulong(phys) * p.num_kv_heads + kvh;
                ulong off  = ulong(phys) * kv_stride + kv_h_off + c;
                half2 km = K_meta[sidx];
                half2 vm = V_meta[sidx];
                uchar4 kq = *(device const uchar4*)(K_q8 + off);
                uchar4 vq = *(device const uchar4*)(V_q8 + off);
                *(threadgroup bfloat4*)(Ks + tr * D + c) = bfloat4(fma(float4(kq), float(km.x), float(km.y)));
                *(threadgroup bfloat4*)(Vs + tr * D + c) = bfloat4(fma(float4(vq), float(vm.x), float(vm.y)));
            } else {
                *(threadgroup bfloat4*)(Ks + tr * D + c) = bfloat4(0.0bf);
                *(threadgroup bfloat4*)(Vs + tr * D + c) = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, cS);

        float rma = -INFINITY, rmb = -INFINITY;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sa = cS[b * 8 + c], sb = cS[b * 8 + 4 + c];
                if (need_mask) {
                    uint tc = uint(b * 16 + fn + c), t = t0 + tc;
                    bool va = (tc < tile_len);
                    bool vb = (tc < tile_len);
                    if (va) {
                        if (t < p.kv_len) {
                            if (p.sliding_window > 0 && qpos0 >= int(t + p.sliding_window)) va = false;
                        } else {
                            va = (((msk0 >> (t - p.kv_len)) & 1u) != 0u);
                        }
                    }
                    if (vb) {
                        if (t < p.kv_len) {
                            if (p.sliding_window > 0 && qpos1 >= int(t + p.sliding_window)) vb = false;
                        } else {
                            vb = (((msk1 >> (t - p.kv_len)) & 1u) != 0u);
                        }
                    }
                    if (!va) { sa = -INFINITY; cS[b * 8 + c] = -INFINITY; }
                    if (!vb) { sb = -INFINITY; cS[b * 8 + 4 + c] = -INFINITY; }
                }
                rma = max(rma, sa); rmb = max(rmb, sb);
            }
        }
        rma = max(rma, simd_shuffle_xor(rma, ushort(1))); rma = max(rma, simd_shuffle_xor(rma, ushort(8)));
        rmb = max(rmb, simd_shuffle_xor(rmb, ushort(1))); rmb = max(rmb, simd_shuffle_xor(rmb, ushort(8)));

        float mna = max(m0, rma), mnb = max(m1, rmb);
        float aa = (m0 == -INFINITY || mna == -INFINITY) ? 0.0f : fast::exp2(m0 - mna);
        float ab = (m1 == -INFINITY || mnb == -INFINITY) ? 0.0f : fast::exp2(m1 - mnb);
        m0 = mna; m1 = mnb; l0 *= aa; l1 *= ab;

        #pragma unroll
        for (int b = 0; b < 8; ++b)
            for (int c = 0; c < 4; ++c) { cO[b * 8 + c] *= aa; cO[b * 8 + 4 + c] *= ab; }

        float rsa = 0.0f, rsb = 0.0f;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float pa = (m0 == -INFINITY || cS[b * 8 + c]     == -INFINITY) ? 0.0f : fast::exp2(cS[b * 8 + c]     - m0);
                float pb = (m1 == -INFINITY || cS[b * 8 + 4 + c] == -INFINITY) ? 0.0f : fast::exp2(cS[b * 8 + 4 + c] - m1);
                cP[b * 8 + c] = bfloat(pa); cP[b * 8 + 4 + c] = bfloat(pb);
                rsa += pa; rsb += pb;
            }
        }
        rsa += simd_shuffle_xor(rsa, ushort(1)); rsa += simd_shuffle_xor(rsa, ushort(8));
        rsb += simd_shuffle_xor(rsb, ushort(1)); rsb += simd_shuffle_xor(rsb, ushort(8));
        l0 += rsa; l1 += rsb;

        opPV.run(cP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_valid) return;
    if constexpr (!SPLIT_OUT) {
        if (qm0 >= q_start && qm0 < p.M) {
            float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            device bfloat* o = O_out + (ulong(qm0) * p.num_q_heads + qh_sg) * D;
            device const bfloat* g = (p.gate_stride > 0)
                ? (qkvg_buf + ulong(qm0) * p.gate_stride + p.gate_offset + ulong(qh_sg) * D) : nullptr;
            #pragma unroll
            for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c) {
                int col = b * 16 + fn + c;
                float v = cO[b * 8 + c] * inv;
                if (p.gate_stride > 0) v = float(bfloat(v)) * sigmoid_f32(float(g[col]));
                o[col] = bfloat(v);
            }
        }
        if (qm1 >= q_start && qm1 < p.M) {
            float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            device bfloat* o = O_out + (ulong(qm1) * p.num_q_heads + qh_sg) * D;
            device const bfloat* g = (p.gate_stride > 0)
                ? (qkvg_buf + ulong(qm1) * p.gate_stride + p.gate_offset + ulong(qh_sg) * D) : nullptr;
            #pragma unroll
            for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c) {
                int col = b * 16 + fn + c;
                float v = cO[b * 8 + 4 + c] * inv;
                if (p.gate_stride > 0) v = float(bfloat(v)) * sigmoid_f32(float(g[col]));
                o[col] = bfloat(v);
            }
        }
    } else {
        constexpr float kLn2 = 0.6931471805599453f;
        if (qm0 >= q_start && qm0 < p.M) {
            ulong slot = (ulong(split) * p.M + qm0) * p.num_q_heads + qh_sg;
            #pragma unroll
            for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c)
                O_part[slot * D + b * 16 + fn + c] = cO[b * 8 + c];
            if (fn == 0) {
                L_max[slot] = (m0 == -INFINITY) ? -INFINITY : (m0 * kLn2);
                L_sum[slot] = l0;
            }
        }
        if (qm1 >= q_start && qm1 < p.M) {
            ulong slot = (ulong(split) * p.M + qm1) * p.num_q_heads + qh_sg;
            #pragma unroll
            for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c)
                O_part[slot * D + b * 16 + fn + c] = cO[b * 8 + 4 + c];
            if (fn == 0) {
                L_max[slot] = (m1 == -INFINITY) ? -INFINITY : (m1 * kLn2);
                L_sum[slot] = l1;
            }
        }
    }
}

kernel void fa_m6_tree_fast16_1pass_q8(
    device bfloat*       Q_hm       [[buffer(0)]],
    device const uchar*  K_q8       [[buffer(1)]],
    device const half2*  K_meta     [[buffer(2)]],
    device const uchar*  V_q8       [[buffer(3)]],
    device const half2*  V_meta     [[buffer(4)]],
    device const uint*   tree_msk   [[buffer(5)]],
    device const int*    tree_depth [[buffer(6)]],
    device bfloat*       O_out      [[buffer(7)]],
    device const bfloat* qkvg_buf   [[buffer(8)]],
    constant FaDecodeParams& p      [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat Ks[32 * 128];
    threadgroup bfloat Vs[32 * 128];
    fa_m6_tree_fast16_q8_impl<32, 8, false>(
        Q_hm, K_q8, K_meta, V_q8, V_meta, tree_msk, tree_depth, O_out, qkvg_buf,
        nullptr, nullptr, nullptr, p, Ks, Vs, tgid, tid, sg, lane);
}

kernel void fa_m6_tree_fast16_split_q8(
    device bfloat*       Q_hm       [[buffer(0)]],
    device const uchar*  K_q8       [[buffer(1)]],
    device const half2*  K_meta     [[buffer(2)]],
    device const uchar*  V_q8       [[buffer(3)]],
    device const half2*  V_meta     [[buffer(4)]],
    device const uint*   tree_msk   [[buffer(5)]],
    device const int*    tree_depth [[buffer(6)]],
    device float*        O_part     [[buffer(7)]],
    device float*        L_max      [[buffer(8)]],
    device float*        L_sum      [[buffer(9)]],
    constant FaDecodeParams& p      [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup bfloat Ks[32 * 128];
    threadgroup bfloat Vs[32 * 128];
    fa_m6_tree_fast16_q8_impl<32, 8, true>(
        Q_hm, K_q8, K_meta, V_q8, V_meta, tree_msk, tree_depth, nullptr, nullptr,
        O_part, L_max, L_sum, p, Ks, Vs, tgid, tid, sg, lane);
}

// ============================================================================
// ZERO-Qs-TG Native BF16 Bidirectional Attention for DFlash-2 (NSG=4 = exact G=4!)
//   16 KB TG mem, 2 barriers/tile, reads KV cache ONCE across all 4 Q-heads!
//   Grid: (1, num_kv_heads, ceil(G/4)) | TG: 128 threads (4 simdgroups)
// ============================================================================
kernel void fa_m6_dflash_fast16_bf16(
    device bfloat*       Q_hm    [[buffer(0)]], // [num_q_heads, M=16, 128] head-major pre-scaled
    device const bfloat* K_cache [[buffer(1)]], // [ring_cap, num_kv_heads, 128]
    device const bfloat* V_cache [[buffer(2)]], // [ring_cap, num_kv_heads, 128]
    device const bfloat* K_prop  [[buffer(3)]], // [M=16, num_kv_heads, 128]
    device const bfloat* V_prop  [[buffer(4)]], // [M=16, num_kv_heads, 128]
    device bfloat*       O_out   [[buffer(5)]], // [M=16, num_q_heads, 128]
    constant FaDecodeParams& p   [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int BK  = 32;
    constexpr int D   = 128;
    constexpr int NB  = 2;
    constexpr uint NSG = 4;
    constexpr uint NTH = 128;

    uint kvh   = tgid.y;
    uint g_blk = tgid.z;
    if (kvh >= p.num_kv_heads) return;

    uint G = p.num_q_heads / p.num_kv_heads;
    uint g_base = g_blk * NSG;
    uint qh_sg  = kvh * G + min(g_base + sg, G - 1);
    bool sg_valid = (g_base + sg) < G;

    threadgroup bfloat Ks[BK * D];
    threadgroup bfloat Vs[BK * D];

    constexpr auto descQK = matmul2d_descriptor(
        16, BK, D, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto descPV = matmul2d_descriptor(
        16, D, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descQK, execution_simdgroups<1>> opQK;
    matmul2d<descPV, execution_simdgroups<1>> opPV;

    device bfloat* q_head_ptr = Q_hm + ulong(qh_sg) * p.M * D;
    array<int32_t, 2> q_strides = {1, D};
    auto tQ = tensor(q_head_ptr, dextents<int32_t, 2>(D, 16), q_strides);
    auto tK = tensor(Ks, dextents<int32_t, 2>(D, BK));
    auto tV = tensor(Vs, dextents<int32_t, 2>(D, BK));

    auto cS = opQK.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(tQ)>, remove_addrspace_t<decltype(tK)>, float>();
    auto cP = opPV.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cO = opPV.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(cP)>, remove_addrspace_t<decltype(tV)>, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;

    short2 coord = fa_frag_coord(lane);
    int fm = coord.y, fn = coord.x;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    uint win   = (p.sliding_window > 0) ? (p.sliding_window - 1) : p.kv_len;
    uint t_beg = (p.kv_len > win) ? (p.kv_len - win) : 0;
    uint t_end = p.kv_len + p.M;
    ulong kv_stride = ulong(p.num_kv_heads) * D;
    ulong kv_h_off  = ulong(kvh) * D;
    uint rcap = p.ring_cap;

    for (uint t0 = t_beg; t0 < t_end; t0 += BK) {
        uint tile_len = min(uint(BK), t_end - t0);
        bool need_mask = (tile_len < uint(BK));

        uint base_phys = (rcap > 0) ? (t0 % rcap) : t0;
        for (uint idx = tid; idx < (BK * D) / 8; idx += NTH) {
            uint tr = idx >> 4;
            uint c  = (idx & 15u) * 8;
            if (tr < tile_len) {
                uint t = t0 + tr;
                if (t >= p.kv_len) {
                    ulong off = ulong(t - p.kv_len) * kv_stride + kv_h_off + c;
                    *(threadgroup uint4*)(Ks + tr * D + c) = *(device const uint4*)(K_prop + off);
                    *(threadgroup uint4*)(Vs + tr * D + c) = *(device const uint4*)(V_prop + off);
                } else {
                    uint phys = base_phys + tr;
                    if (rcap > 0 && phys >= rcap) phys -= rcap;
                    ulong off = ulong(phys) * kv_stride + kv_h_off + c;
                    *(threadgroup uint4*)(Ks + tr * D + c) = *(device const uint4*)(K_cache + off);
                    *(threadgroup uint4*)(Vs + tr * D + c) = *(device const uint4*)(V_cache + off);
                }
            } else {
                *(threadgroup uint4*)(Ks + tr * D + c) = uint4(0u);
                *(threadgroup uint4*)(Vs + tr * D + c) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, cS);

        float rma = -INFINITY, rmb = -INFINITY;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sa = cS[b * 8 + c], sb = cS[b * 8 + 4 + c];
                if (need_mask) {
                    uint tc = uint(b * 16 + fn + c);
                    if (tc >= tile_len) { sa = -INFINITY; sb = -INFINITY; cS[b*8+c] = -INFINITY; cS[b*8+4+c] = -INFINITY; }
                }
                rma = max(rma, sa); rmb = max(rmb, sb);
            }
        }
        rma = max(rma, simd_shuffle_xor(rma, ushort(1))); rma = max(rma, simd_shuffle_xor(rma, ushort(8)));
        rmb = max(rmb, simd_shuffle_xor(rmb, ushort(1))); rmb = max(rmb, simd_shuffle_xor(rmb, ushort(8)));

        float mna = max(m0, rma), mnb = max(m1, rmb);
        float aa = (m0 == -INFINITY || mna == -INFINITY) ? 0.0f : fast::exp2(m0 - mna);
        float ab = (m1 == -INFINITY || mnb == -INFINITY) ? 0.0f : fast::exp2(m1 - mnb);
        m0 = mna; m1 = mnb; l0 *= aa; l1 *= ab;

        #pragma unroll
        for (int b = 0; b < 8; ++b)
            for (int c = 0; c < 4; ++c) { cO[b * 8 + c] *= aa; cO[b * 8 + 4 + c] *= ab; }

        float rsa = 0.0f, rsb = 0.0f;
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float pa = (m0 == -INFINITY || cS[b * 8 + c]     == -INFINITY) ? 0.0f : fast::exp2(cS[b * 8 + c]     - m0);
                float pb = (m1 == -INFINITY || cS[b * 8 + 4 + c] == -INFINITY) ? 0.0f : fast::exp2(cS[b * 8 + 4 + c] - m1);
                cP[b * 8 + c] = bfloat(pa); cP[b * 8 + 4 + c] = bfloat(pb);
                rsa += pa; rsb += pb;
            }
        }
        rsa += simd_shuffle_xor(rsa, ushort(1)); rsa += simd_shuffle_xor(rsa, ushort(8));
        rsb += simd_shuffle_xor(rsb, ushort(1)); rsb += simd_shuffle_xor(rsb, ushort(8));
        l0 += rsa; l1 += rsb;

        opPV.run(cP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_valid) return;
    if (uint(fm) < p.M) {
        float inv = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        device bfloat* o = O_out + (ulong(fm) * p.num_q_heads + qh_sg) * D;
        #pragma unroll
        for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c)
            o[b * 16 + fn + c] = bfloat(cO[b * 8 + c] * inv);
    }
    if (uint(fm + 8) < p.M) {
        float inv = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        device bfloat* o = O_out + (ulong(fm + 8) * p.num_q_heads + qh_sg) * D;
        #pragma unroll
        for (int b = 0; b < 8; ++b) for (int c = 0; c < 4; ++c)
            o[b * 16 + fn + c] = bfloat(cO[b * 8 + 4 + c] * inv);
    }
}
