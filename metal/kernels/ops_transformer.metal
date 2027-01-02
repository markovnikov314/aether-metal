#include "common.metal"

using namespace metal;
using namespace aether;

// ============================================================================
// Core Reusable Metal 4.1 Transformer Operations
//   - Quantized 4-bit Embedding Lookup (+ optional fused scaleless RMSNorm)
//   - Fused QK-Norm + NeoX RoPE + Linear/Ring KV Store (BF16 & Q8)
//   - Fused Attention Output Gate (out *= sigmoid(gate))
//   - CenteredRMSNorm Residual Add, Plain Residual Add, SwiGLU
//   - Logit Scale + Softcap + Fast GPU Argmax
//   - Compact BF16 Dense Linear (for DFlash-2 conv & selector projections)
//   - Non-Aliasing Speculative Tree KV Compaction
// ============================================================================

struct EmbedParams {
    uint M;
    uint dim;
    uint vocab_size;
    float norm_eps; // > 0 => apply scaleless RMSNorm (Muse Glimmer target); 0 => raw embed (DFlash-2)
};

kernel void embed_affine4_gs64_bf16(
    device const uint*   w      [[buffer(0)]], // [vocab, dim/8] uint32
    device const bfloat* scales [[buffer(1)]], // [vocab, dim/64]
    device const bfloat* biases [[buffer(2)]], // [vocab, dim/64]
    device const int*    tokens [[buffer(3)]], // [M]
    device bfloat*       out    [[buffer(4)]], // [M, dim]
    constant EmbedParams& p     [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= p.M) return;
    threadgroup float smem[8];

    uint tok = uint(clamp(tokens[tgid], 0, int(p.vocab_size) - 1));
    uint groups = p.dim >> 6;
    uint words  = p.dim >> 3;
    device const uint*   wr = w + ulong(tok) * words;
    device const bfloat* sr = scales + ulong(tok) * groups;
    device const bfloat* br = biases + ulong(tok) * groups;
    device bfloat*       yr = out + ulong(tgid) * p.dim;

    float ss = 0.0f;
    for (uint wi = tid; wi < words; wi += 256) {
        uint g = wi >> 3;
        float sc = float(sr[g]), bi = float(br[g]);
        uint pk = wr[wi];
        float4 lo = dequant_u4_lo(pk, sc, bi);
        float4 hi = dequant_u4_hi(pk, sc, bi);
        bfloat4 blo = bfloat4(lo), bhi = bfloat4(hi);
        *(device bfloat4*)(yr + wi * 8 + 0) = blo;
        *(device bfloat4*)(yr + wi * 8 + 4) = bhi;
        if (p.norm_eps > 0.0f) {
            float4 flo = float4(blo), fhi = float4(bhi);
            ss += dot(flo, flo) + dot(fhi, fhi);
        }
    }
    if (p.norm_eps > 0.0f) {
        float inv = rsqrt(tg_sum<8>(ss, sg, lane, smem) / float(p.dim) + p.norm_eps);
        uint d4 = p.dim >> 2;
        device bfloat4* yr4 = (device bfloat4*)yr;
        for (uint i = tid; i < d4; i += 256) {
            yr4[i] = bfloat4(float4(yr4[i]) * inv);
        }
    }
}

// ============================================================================
// MEGA-FUSED QK-Norm + NeoX RoPE + KV Cache Store (BF16 Linear or Ring!)
//   Input:  packed QKV[Gate] output [M, row_stride] where:
//             Q starts at col 0           (num_q_heads * D)
//             K starts at col k_col_off   (num_kv_heads * D)
//             V starts at col v_col_off   (num_kv_heads * D)
//   Outputs:
//             Q_out[M, num_q_heads, D] BF16
//             K_cache[(base_pos + m) % ring_cap, num_kv_heads, D] BF16 (if write_cache)
//             V_cache[(base_pos + m) % ring_cap, num_kv_heads, D] BF16 (if write_cache)
//   Grid: (num_q_heads + 2 * num_kv_heads, M, 1) | TG: (64, 1, 1) (2 simdgroups, D=128 -> 2 elems/lane)
// ============================================================================

struct QkRopeKvParams {
    uint  M;
    uint  row_stride;      // e.g. 8704 for fused Q+K+V+Gate, or 4096 for separate Q
    uint  k_col_off;       // e.g. 4096
    uint  v_col_off;       // e.g. 4352
    uint  num_q_heads;
    uint  num_kv_heads;
    uint  head_dim;        // 128
    uint  base_pos;        // KV cache write offset (logical position)
    uint  ring_cap;        // 0 = linear, >0 = rotating ring buffer
    uint  use_rope;        // 1 = apply NeoX RoPE, 0 = NoPE
    uint  use_qk_norm;     // 0 = none, 1 = scaleless RMSNorm, 2 = weighted RMSNorm (q_w / k_w)
    uint  use_tree_depths; // 1 = pos = base_pos + tree_depths[m]; 0 = pos = base_pos + m
    float qk_eps;
    float qk_scale_factor; // 3.87 for Muse Glimmer Q, 1.0 otherwise
    float rope_theta;      // 500000.0
    uint  write_kv_cache;  // bit 0: 1=write KV cache at (base_pos+m)%ring_cap; bit 1: 1=write Q head-major [nq, M, D] scaled by attn_scale*log2(e)!
};

kernel void qk_norm_rope_kv_store_bf16(
    device const bfloat* qkv_in     [[buffer(0)]],
    device const bfloat* q_norm_w   [[buffer(1)]], // optional (when use_qk_norm == 2)
    device const bfloat* k_norm_w   [[buffer(2)]], // optional (when use_qk_norm == 2)
    device const int*    tree_depth [[buffer(3)]], // optional (when use_tree_depths == 1)
    device bfloat*       q_out      [[buffer(4)]], // [M, num_q_heads, D]
    device bfloat*       k_cache    [[buffer(5)]], // [cap, num_kv_heads, D]
    device bfloat*       v_cache    [[buffer(6)]], // [cap, num_kv_heads, D]
    constant QkRopeKvParams& p      [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint head_task = tgid.x;
    uint m         = tgid.y;
    uint D         = p.head_dim;
    uint half_d    = D >> 1; // 64
    if (m >= p.M || tid >= half_d) return;

    threadgroup float smem[2];

    // Classify task: [0..nq) = Q, [nq..nq+nkv) = K, [nq+nkv..nq+2*nkv) = V
    bool is_q = head_task < p.num_q_heads;
    bool is_k = (!is_q) && (head_task < p.num_q_heads + p.num_kv_heads);
    uint h_idx = is_q ? head_task : (is_k ? (head_task - p.num_q_heads) : (head_task - p.num_q_heads - p.num_kv_heads));

    ulong src_off = ulong(m) * p.row_stride
                  + (is_q ? ulong(h_idx) * D
                   : (is_k ? (ulong(p.k_col_off) + ulong(h_idx) * D)
                           : (ulong(p.v_col_off) + ulong(h_idx) * D)));

    float x0 = float(qkv_in[src_off + tid]);
    float x1 = float(qkv_in[src_off + tid + half_d]);

    // V just copies straight to V_cache!
    if (!is_q && !is_k) {
        bool wc = (p.write_kv_cache & 1u) != 0u;
        uint slot = wc
            ? ((p.ring_cap > 0) ? ((p.base_pos + m) % p.ring_cap) : (p.base_pos + m))
            : m;
        device bfloat* dst = v_cache + (ulong(slot) * p.num_kv_heads + h_idx) * D;
        dst[tid]          = bfloat(x0);
        dst[tid + half_d] = bfloat(x1);
        return;
    }

    // Q or K: optional RMSNorm (scaleless or weighted)
    if (p.use_qk_norm > 0) {
        float ss = x0 * x0 + x1 * x1;
        ss = simd_sum(ss);
        if (lane == 0) smem[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_ss = smem[0] + smem[1];
        float inv = rsqrt(total_ss / float(D) + p.qk_eps);
        if (p.use_qk_norm == 1) {
            x0 = float(bfloat(x0 * inv));
            x1 = float(bfloat(x1 * inv));
        } else {
            device const bfloat* nw = is_q ? q_norm_w : k_norm_w;
            x0 = float(bfloat(x0 * inv * float(nw[tid])));
            x1 = float(bfloat(x1 * inv * float(nw[tid + half_d])));
        }
        if (is_q && p.qk_scale_factor != 1.0f) {
            x0 = float(bfloat(x0 * p.qk_scale_factor));
            x1 = float(bfloat(x1 * p.qk_scale_factor));
        }
    }

    // Optional NeoX split-half RoPE
    if (p.use_rope) {
        float pos = float(p.use_tree_depths ? (int(p.base_pos) + tree_depth[m]) : int(p.base_pos + m));
        float inv_freq = pow(p.rope_theta, -2.0f * float(tid) / float(D));
        float angle = pos * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        float r0 = x0 * c - x1 * s;
        float r1 = x0 * s + x1 * c;
        x0 = r0;
        x1 = r1;
    }

    if (is_q) {
        if ((p.write_kv_cache & 2u) != 0u) {
            // Head-major [num_q_heads, M, D] pre-scaled by (1/sqrt(D))*log2(e) for zero-Qs-TG prefill NAX!
            constexpr float kLog2E = 1.4426950408889634f;
            float sc = rsqrt(float(D)) * kLog2E;
            device bfloat* dst = q_out + (ulong(h_idx) * p.M + m) * D;
            dst[tid]          = bfloat(x0 * sc);
            dst[tid + half_d] = bfloat(x1 * sc);
        } else {
            device bfloat* dst = q_out + (ulong(m) * p.num_q_heads + h_idx) * D;
            dst[tid]          = bfloat(x0);
            dst[tid + half_d] = bfloat(x1);
        }
    } else {
        bool wc = (p.write_kv_cache & 1u) != 0u;
        uint slot = wc
            ? ((p.ring_cap > 0) ? ((p.base_pos + m) % p.ring_cap) : (p.base_pos + m))
            : m;
        device bfloat* dst = k_cache + (ulong(slot) * p.num_kv_heads + h_idx) * D;
        dst[tid]          = bfloat(x0);
        dst[tid + half_d] = bfloat(x1);
    }
}

// ============================================================================
// Quantize BF16 KV slice [base_pos..base_pos+M) -> Affine-8 Q8 KV Cache
// ============================================================================
struct KvQuantParams {
    uint M;
    uint num_kv_heads;
    uint head_dim;
    uint base_pos;
};

kernel void kv_quant_bf16_to_q8(
    device const bfloat* k_bf16 [[buffer(0)]],
    device const bfloat* v_bf16 [[buffer(1)]],
    device uchar*        k_q8   [[buffer(2)]],
    device half*         k_sc   [[buffer(3)]],
    device half*         k_bi   [[buffer(4)]],
    device uchar*        v_q8   [[buffer(5)]],
    device half*         v_sc   [[buffer(6)]],
    device half*         v_bi   [[buffer(7)]],
    constant KvQuantParams& p   [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    // tgid.x = head (0..2*nkv-1; <nkv => K, >=nkv => V), tgid.y = m in [0..M)
    uint h_task = tgid.x;
    uint m      = tgid.y;
    uint D      = p.head_dim;
    if (m >= p.M || tid >= D) return;

    bool is_k = h_task < p.num_kv_heads;
    uint h = is_k ? h_task : (h_task - p.num_kv_heads);
    uint slot = p.base_pos + m;
    ulong off = (ulong(slot) * p.num_kv_heads + h) * D;
    ulong sidx = ulong(slot) * p.num_kv_heads + h;

    threadgroup float smin[4], smax[4];
    float v = float((is_k ? k_bf16 : v_bf16)[off + tid]);
    float mn = simd_min(v);
    float mx = simd_max(v);
    if (lane == 0) { smin[sg] = mn; smax[sg] = mx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmin = min(min(smin[0], smin[1]), min(smin[2], smin[3]));
    float gmax = max(max(smax[0], smax[1]), max(smax[2], smax[3]));
    float sc = max((gmax - gmin) / 255.0f, 1e-7f);
    uchar q = uchar(clamp(rint((v - gmin) / sc), 0.0f, 255.0f));
    if (is_k) {
        k_q8[off + tid] = q;
        if (tid == 0) { k_sc[sidx] = half(sc); k_bi[sidx] = half(gmin); }
    } else {
        v_q8[off + tid] = q;
        if (tid == 0) { v_sc[sidx] = half(sc); v_bi[sidx] = half(gmin); }
    }
}

// Non-aliasing single-slot KV commit copy for speculative tree sibling hit!
struct KvCopySlotParams {
    uint src_slot;
    uint dst_slot;
    uint num_kv_heads;
    uint head_dim;
};

kernel void kv_copy_slot_bf16(
    device bfloat* k_cache [[buffer(0)]],
    device bfloat* v_cache [[buffer(1)]],
    constant KvCopySlotParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.num_kv_heads * p.head_dim;
    if (gid >= total) return;
    ulong s = ulong(p.src_slot) * total + gid;
    ulong d = ulong(p.dst_slot) * total + gid;
    k_cache[d] = k_cache[s];
    v_cache[d] = v_cache[s];
}

// ============================================================================
// MEGA-FUSED QK-Norm + NeoX RoPE + Affine-8 Q8 KV Cache Store (Linear or Ring!)
//   Quantizes K and V directly from live registers into uchar[cap, nkv, D] + half2[cap, nkv]
//   (scale, min) with ZERO extra dispatches and ZERO intermediate BF16 KV buffer!
//   Grid: (num_q_heads + 2 * num_kv_heads, M, 1) | TG: (64, 1, 1)
// ============================================================================
kernel void qk_norm_rope_kv_store_q8(
    device const bfloat* qkv_in     [[buffer(0)]],
    device const bfloat* q_norm_w   [[buffer(1)]],
    device const bfloat* k_norm_w   [[buffer(2)]],
    device const int*    tree_depth [[buffer(3)]],
    device bfloat*       q_out      [[buffer(4)]],
    device uchar*        k_q8       [[buffer(5)]],
    device half2*        k_meta     [[buffer(6)]],
    device uchar*        v_q8       [[buffer(7)]],
    device half2*        v_meta     [[buffer(8)]],
    constant QkRopeKvParams& p      [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint head_task = tgid.x;
    uint m         = tgid.y;
    uint D         = p.head_dim;
    uint half_d    = D >> 1; // 64
    if (m >= p.M || tid >= half_d) return;

    threadgroup float smem[2];
    threadgroup float smin[2];
    threadgroup float smax[2];

    bool is_q = head_task < p.num_q_heads;
    bool is_k = (!is_q) && (head_task < p.num_q_heads + p.num_kv_heads);
    uint h_idx = is_q ? head_task : (is_k ? (head_task - p.num_q_heads) : (head_task - p.num_q_heads - p.num_kv_heads));

    ulong src_off = ulong(m) * p.row_stride
                  + (is_q ? ulong(h_idx) * D
                   : (is_k ? (ulong(p.k_col_off) + ulong(h_idx) * D)
                           : (ulong(p.v_col_off) + ulong(h_idx) * D)));

    float x0 = float(qkv_in[src_off + tid]);
    float x1 = float(qkv_in[src_off + tid + half_d]);

    // V: quantize directly from live registers into v_q8 + v_meta!
    if (!is_q && !is_k) {
        float lmin = simd_min(min(x0, x1));
        float lmax = simd_max(max(x0, x1));
        if (lane == 0) { smin[sg] = lmin; smax[sg] = lmax; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmin = float(half(min(smin[0], smin[1])));
        float gmax = max(smax[0], smax[1]);
        float sc   = float(half(max((gmax - gmin) / 255.0f, 1e-5f)));
        float inv_sc = 1.0f / sc;
        bool wc = (p.write_kv_cache & 1u) != 0u;
        uint slot = wc
            ? ((p.ring_cap > 0) ? ((p.base_pos + m) % p.ring_cap) : (p.base_pos + m))
            : m;
        ulong sidx = ulong(slot) * p.num_kv_heads + h_idx;
        device uchar* dst = v_q8 + sidx * D;
        dst[tid]          = uchar(clamp(rint((x0 - gmin) * inv_sc), 0.0f, 255.0f));
        dst[tid + half_d] = uchar(clamp(rint((x1 - gmin) * inv_sc), 0.0f, 255.0f));
        if (tid == 0) v_meta[sidx] = half2(half(sc), half(gmin));
        return;
    }

    // Q or K: optional RMSNorm (scaleless or weighted)
    if (p.use_qk_norm > 0) {
        float ss = x0 * x0 + x1 * x1;
        ss = simd_sum(ss);
        if (lane == 0) smem[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_ss = smem[0] + smem[1];
        float inv = rsqrt(total_ss / float(D) + p.qk_eps);
        if (p.use_qk_norm == 1) {
            x0 = float(bfloat(x0 * inv));
            x1 = float(bfloat(x1 * inv));
        } else {
            device const bfloat* nw = is_q ? q_norm_w : k_norm_w;
            x0 = float(bfloat(x0 * inv * float(nw[tid])));
            x1 = float(bfloat(x1 * inv * float(nw[tid + half_d])));
        }
        if (is_q && p.qk_scale_factor != 1.0f) {
            x0 = float(bfloat(x0 * p.qk_scale_factor));
            x1 = float(bfloat(x1 * p.qk_scale_factor));
        }
    }

    // Optional NeoX split-half RoPE
    if (p.use_rope) {
        float pos = float(p.use_tree_depths ? (int(p.base_pos) + tree_depth[m]) : int(p.base_pos + m));
        float inv_freq = pow(p.rope_theta, -2.0f * float(tid) / float(D));
        float angle = pos * inv_freq;
        float c = cos(angle);
        float s = sin(angle);
        float r0 = x0 * c - x1 * s;
        float r1 = x0 * s + x1 * c;
        x0 = r0;
        x1 = r1;
    }

    if (is_q) {
        if ((p.write_kv_cache & 2u) != 0u) {
            constexpr float kLog2E = 1.4426950408889634f;
            float sc = rsqrt(float(D)) * kLog2E;
            device bfloat* dst = q_out + (ulong(h_idx) * p.M + m) * D;
            dst[tid]          = bfloat(x0 * sc);
            dst[tid + half_d] = bfloat(x1 * sc);
        } else {
            device bfloat* dst = q_out + (ulong(m) * p.num_q_heads + h_idx) * D;
            dst[tid]          = bfloat(x0);
            dst[tid + half_d] = bfloat(x1);
        }
    } else {
        float lmin = simd_min(min(x0, x1));
        float lmax = simd_max(max(x0, x1));
        if (lane == 0) { smin[sg] = lmin; smax[sg] = lmax; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gmin = float(half(min(smin[0], smin[1])));
        float gmax = max(smax[0], smax[1]);
        float sc   = float(half(max((gmax - gmin) / 255.0f, 1e-5f)));
        float inv_sc = 1.0f / sc;
        bool wc = (p.write_kv_cache & 1u) != 0u;
        uint slot = wc
            ? ((p.ring_cap > 0) ? ((p.base_pos + m) % p.ring_cap) : (p.base_pos + m))
            : m;
        ulong sidx = ulong(slot) * p.num_kv_heads + h_idx;
        device uchar* dst = k_q8 + sidx * D;
        dst[tid]          = uchar(clamp(rint((x0 - gmin) * inv_sc), 0.0f, 255.0f));
        dst[tid + half_d] = uchar(clamp(rint((x1 - gmin) * inv_sc), 0.0f, 255.0f));
        if (tid == 0) k_meta[sidx] = half2(half(sc), half(gmin));
    }
}

// Non-aliasing single-slot Q8 KV commit copy for speculative tree branch commits!
kernel void kv_copy_slot_q8(
    device uchar* k_q8   [[buffer(0)]],
    device half2* k_meta [[buffer(1)]],
    device uchar* v_q8   [[buffer(2)]],
    device half2* v_meta [[buffer(3)]],
    constant KvCopySlotParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.num_kv_heads * p.head_dim;
    if (gid >= total) return;
    ulong s = ulong(p.src_slot) * total + gid;
    ulong d = ulong(p.dst_slot) * total + gid;
    k_q8[d] = k_q8[s];
    v_q8[d] = v_q8[s];
    if (gid < p.num_kv_heads) {
        ulong ms = ulong(p.src_slot) * p.num_kv_heads + gid;
        ulong md = ulong(p.dst_slot) * p.num_kv_heads + gid;
        k_meta[md] = k_meta[ms];
        v_meta[md] = v_meta[ms];
    }
}

// High-bandwidth Affine-8 Q8 -> BF16 dequantization into a single reusable 1-layer prefill scratch!
// Grid: (num_slots, 2 * num_kv_heads, 1) | TG: (32, 1, 1) (32 lanes x 4 elems = D=128, 0 barriers!)
struct KvDequantParams {
    uint num_slots;
    uint num_kv_heads;
    uint head_dim;
    uint pad0;
};

kernel void kv_dequant_q8_to_bf16(
    device const uchar* k_q8    [[buffer(0)]],
    device const half2* k_meta  [[buffer(1)]],
    device const uchar* v_q8    [[buffer(2)]],
    device const half2* v_meta  [[buffer(3)]],
    device bfloat*      k_bf16  [[buffer(4)]],
    device bfloat*      v_bf16  [[buffer(5)]],
    constant KvDequantParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint slot = tgid.x;
    uint ht   = tgid.y;
    uint col  = tid * 4;
    if (slot >= p.num_slots || col >= p.head_dim) return;
    bool is_k = ht < p.num_kv_heads;
    uint h    = is_k ? ht : (ht - p.num_kv_heads);
    ulong sidx = ulong(slot) * p.num_kv_heads + h;
    ulong off  = sidx * p.head_dim + col;
    if (is_k) {
        half2 m = k_meta[sidx];
        uchar4 q = *(device const uchar4*)(k_q8 + off);
        *(device bfloat4*)(k_bf16 + off) = bfloat4(fma(float4(q), float(m.x), float(m.y)));
    } else {
        half2 m = v_meta[sidx];
        uchar4 q = *(device const uchar4*)(v_q8 + off);
        *(device bfloat4*)(v_bf16 + off) = bfloat4(fma(float4(q), float(m.x), float(m.y)));
    }
}

// ============================================================================
// Elementwise Fused Ops: Attention Output Gate, SwiGLU, Residual, CenteredRMSNorm Res
// ============================================================================
struct AttnGateParams {
    uint M;
    uint attn_dim;    // 4096
    uint qkvo_stride; // 8704
    uint gate_offset; // 4608
};

kernel void attn_gate_mul_bf16(
    device bfloat*       attn_out [[buffer(0)]], // [M, attn_dim] (in-place!)
    device const bfloat* qkvo_buf [[buffer(1)]], // [M, qkvo_stride]
    constant AttnGateParams& p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x * 4;
    uint m   = gid.y;
    if (m >= p.M || col >= p.attn_dim) return;
    device bfloat4* ao = (device bfloat4*)(attn_out + ulong(m) * p.attn_dim + col);
    float4 a = float4(*ao);
    float4 g = float4(*(device const bfloat4*)(qkvo_buf + ulong(m) * p.qkvo_stride + p.gate_offset + col));
    float4 sig = float4(sigmoid_f32(g.x), sigmoid_f32(g.y), sigmoid_f32(g.z), sigmoid_f32(g.w));
    *ao = bfloat4(a * sig);
}

struct ElemParams { uint count; };

kernel void swiglu_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    device bfloat*       out  [[buffer(2)]],
    constant ElemParams& p    [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint i = gid * 4;
    if (i >= p.count) return;
    float4 g = float4(*(device const bfloat4*)(gate + i));
    float4 u = float4(*(device const bfloat4*)(up   + i));
    float4 s = float4(silu_f32(g.x), silu_f32(g.y), silu_f32(g.z), silu_f32(g.w));
    *(device bfloat4*)(out + i) = bfloat4(s * u);
}

kernel void residual_add_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat*       y [[buffer(2)]],
    constant ElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint i = gid * 4;
    if (i >= p.count) return;
    float4 av = float4(*(device const bfloat4*)(a + i));
    float4 bv = float4(*(device const bfloat4*)(b + i));
    *(device bfloat4*)(y + i) = bfloat4(av + bv);
}

struct CrmsResParams {
    uint rows;
    uint dim;
    float post_eps;
    uint pad0;
};

kernel void centered_rmsnorm_res_bf16(
    device const bfloat* residual [[buffer(0)]],
    device const bfloat* sub_out  [[buffer(1)]],
    device const bfloat* w_post   [[buffer(2)]],
    device bfloat*       res_out  [[buffer(3)]],
    constant CrmsResParams& p     [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= p.rows) return;
    threadgroup float smem[8];
    uint d4 = p.dim >> 2;
    ulong base = ulong(tgid) * d4;
    device const bfloat4* r4  = ((device const bfloat4*)residual) + base;
    device const bfloat4* s4  = ((device const bfloat4*)sub_out)  + base;
    device const bfloat4* wp4 = (device const bfloat4*)w_post;
    device bfloat4*       ro4 = ((device bfloat4*)res_out) + base;

    float ss = 0.0f;
    for (uint i = tid; i < d4; i += 256) {
        float4 v = float4(s4[i]);
        ss += dot(v, v);
    }
    float inv = rsqrt(tg_sum<8>(ss, sg, lane, smem) / float(p.dim) + p.post_eps);
    for (uint i = tid; i < d4; i += 256) {
        float4 post = float4(s4[i]) * inv * (1.0f + float4(wp4[i]));
        ro4[i] = bfloat4(float4(r4[i]) + float4(bfloat4(post)));
    }
}

// ============================================================================
// Copy strided hidden capture slice [M, dim] -> captures[M, num_caps * dim] at cap_slot
// ============================================================================
struct CaptureCopyParams {
    uint M;
    uint dim;
    uint num_caps;
    uint cap_slot;
};

kernel void copy_capture_slot_bf16(
    device const bfloat* src [[buffer(0)]], // [M, dim]
    device bfloat*       dst [[buffer(1)]], // [M, num_caps * dim]
    constant CaptureCopyParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x * 4;
    uint m   = gid.y;
    if (m >= p.M || col >= p.dim) return;
    ulong dst_off = ulong(m) * ulong(p.num_caps) * p.dim + ulong(p.cap_slot) * p.dim + col;
    *(device bfloat4*)(dst + dst_off) = *(device const bfloat4*)(src + ulong(m) * p.dim + col);
}

// GPU-direct gather of committed capture rows from target.capture_buf -> drafter.raw_cap_buf!
// Eliminates 400 KB double CPU memcpy + heap allocation every single speculative cycle!
struct GatherCapParams {
    uint s_new;     // number of committed rows (1..32)
    uint row_u4;    // row width in uint4 (num_caps * dim * 2 / 16)
    uint pad0;
    uint pad1;
};

kernel void gpu_gather_captures_bf16(
    device const uint4* src      [[buffer(0)]], // target.capture_buf
    device const int*   node_ids [[buffer(1)]], // [s_new] winning tree node indices
    device uint4*       dst      [[buffer(2)]], // drafter.raw_cap_buf
    constant GatherCapParams& p  [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint r   = gid.y;
    if (r >= p.s_new || col >= p.row_u4) return;
    uint src_node = uint(node_ids[r]);
    dst[ulong(r) * p.row_u4 + col] = src[ulong(src_node) * p.row_u4 + col];
}

// ============================================================================
// Logit Scale + Softcap (in-place BF16 or -> F32) + Fast 1-Pass GPU Argmax!
// ============================================================================
struct LogitPostParams {
    uint  M;
    uint  vocab;
    float multiplier;
    float softcap; // <= 0 disables softcap
};

kernel void logit_scale_softcap_argmax_bf16(
    device bfloat*       logits  [[buffer(0)]], // [M, vocab] in-place scaled & softcapped
    device int*          argmax  [[buffer(1)]], // [M]
    device float*        maxval  [[buffer(2)]], // [M]
    constant LogitPostParams& p  [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= p.M) return;
    device bfloat* row = logits + ulong(tgid) * p.vocab;

    float best_v = -INFINITY;
    int   best_i = 0;
    for (uint i = tid; i < p.vocab; i += 256) {
        float v = float(row[i]) * p.multiplier;
        if (p.softcap > 0.0f) v = softcap_f32(v, p.softcap);
        bfloat bv = bfloat(v);
        row[i] = bv;
        float fv = float(bv);
        if (fv > best_v || (fv == best_v && int(i) < best_i)) {
            best_v = fv;
            best_i = int(i);
        }
    }

    // Warp-level argmax
    float wmax = simd_max(best_v);
    int   widx = simd_min((best_v == wmax) ? best_i : int(p.vocab));
    threadgroup float sm_v[8];
    threadgroup int   sm_i[8];
    if (lane == 0) { sm_v[sg] = wmax; sm_i[sg] = widx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = (lane < 8) ? sm_v[lane] : -INFINITY;
        int   idx = (lane < 8) ? sm_i[lane] : int(p.vocab);
        float gmax = simd_max(v);
        int   gidx = simd_min((v == gmax) ? idx : int(p.vocab));
        if (lane == 0) {
            argmax[tgid] = gidx;
            maxval[tgid] = gmax;
        }
    }
}

// ============================================================================
// Compact BF16 Dense Linear: y[M, N] = x[M, K] @ W[N, K]^T (M <= 16 -> reads W ONCE!)
//   Used for DFlash-2 BF16 kernel_projection [1664, 6656] & hidden_projection [256, 6656].
//   Streams W ONCE across all M <= 16 rows -> 16x less DRAM traffic (0.15 ms vs 2.4 ms)!
// ============================================================================
struct DenseBf16Params {
    uint M;
    uint N;
    uint K;
    uint pad0;
};

kernel void linear_bf16_nt(
    device const bfloat* x [[buffer(0)]], // [M, K]
    device const bfloat* w [[buffer(1)]], // [N, K]
    device bfloat*       y [[buffer(2)]], // [M, N]
    constant DenseBf16Params& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n = tgid * 4 + sg;
    if (n >= p.N) return;

    uint M = min(p.M, 16u);
    uint k4 = p.K >> 2;
    device const bfloat4* wr = (device const bfloat4*)(w + ulong(n) * p.K);

    float acc[16];
    #pragma unroll
    for (uint m = 0; m < 16; ++m) acc[m] = 0.0f;

    for (uint i = lane; i < k4; i += 32) {
        float4 wv = float4(wr[i]);
        for (uint m = 0; m < M; ++m) {
            float4 xv = float4(*(device const bfloat4*)(x + ulong(m) * p.K + i * 4));
            acc[m] += dot(xv, wv);
        }
    }
    for (uint m = 0; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0) {
            y[ulong(m) * p.N + n] = bfloat(s);
        }
    }
}
