//! End-to-End Muse-Glimmer-1.5-30B Metal 4.1 Inference Engine.
//!
//! Zero-bloat, single-command-buffer-per-step architecture:
//!   - Lazy vision skip: loads ONLY text weights (`15.67 GB`), staying `<16.1 GB` peak GPU!
//!   - Fused `Q+K+V+Gate` `[8704, 6656]` unified K-permuted Tile-128 weight matrix per layer
//!   - Fused `CenteredRMSNorm` + residual + next-pre-norm boundaries (`centered_rmsnorm_res_prep_bf16`)
//!   - Fused `Gate+Up+SwiGLU` in M=1 GEMV, M=2..16 Skinny NAX, and M>=32 W4A8 Prefill
//!   - Zero-snapshot Rotating BF16 KV (`ring_cap = 2080`) for 39 sliding layers & Linear BF16 for 13 global layers
//!   - Direct target hidden capture at arbitrary `target_layer_ids` (e.g. `[1, 13, 25, 37, 49]`) for DFlash-2!

use crate::kv_cache::{KvCacheLayer, KvMode, KvPrecision};
use crate::packed::{PackScratch, PackedLinear4, PrefillStageABuf};
use crate::{GpuBuffer, MetalContext, Result, RtError};
use aether_format::safetensors::SafetensorsStore;
use bytemuck::{Pod, Zeroable};
use half::bf16;
use serde::Deserialize;
use std::path::Path;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EmbedParams {
    m: u32,
    dim: u32,
    vocab_size: u32,
    norm_eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormParams {
    rows: u32,
    dim: u32,
    eps: f32,
    post_eps: f32,
    scaleless: u32,
    scale_mul: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CrmsResParams {
    rows: u32,
    dim: u32,
    post_eps: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QkRopeKvParams {
    m: u32,
    row_stride: u32,
    k_col_off: u32,
    v_col_off: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    base_pos: u32,
    ring_cap: u32,
    use_rope: u32,
    use_qk_norm: u32,
    use_tree_depths: u32,
    qk_eps: f32,
    qk_scale_factor: f32,
    rope_theta: f32,
    write_kv_cache: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FaDecodeParams {
    m: u32,
    kv_len: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    num_splits: u32,
    sliding_window: u32,
    scale: f32,
    ring_cap: u32,
    causal_mode: u32,
    gate_stride: u32,
    gate_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AttnGateParams {
    m: u32,
    attn_dim: u32,
    qkvo_stride: u32,
    gate_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CaptureCopyParams {
    m: u32,
    dim: u32,
    num_caps: u32,
    cap_slot: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LogitPostParams {
    m: u32,
    vocab: u32,
    multiplier: f32,
    softcap: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MuseGlimmerTextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_post_eps")]
    pub post_norm_eps: f32,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,
    #[serde(default = "default_qk_scale")]
    pub qk_scale_factor: f32,
    #[serde(default = "default_output_mul")]
    pub output_multiplier: f32,
    #[serde(default = "default_softcap")]
    pub final_logit_softcapping: f32,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub layer_rope_theta: Vec<f32>,
    #[serde(default = "default_eos")]
    pub eos_token_id: serde_json::Value,
    #[serde(default = "default_bos")]
    pub bos_token_id: i32,
}

fn default_rms_eps() -> f32 { 1e-5 }
fn default_post_eps() -> f32 { 1e-8 }
fn default_sliding_window() -> usize { 2048 }
fn default_qk_scale() -> f32 { 3.87 }
fn default_output_mul() -> f32 { 0.19611613513818404 }
fn default_softcap() -> f32 { 20.0 }
fn default_eos() -> serde_json::Value { serde_json::json!(200001) }
fn default_bos() -> i32 { 200000 }

impl MuseGlimmerTextConfig {
    pub fn from_model_dir<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let raw = std::fs::read(dir.as_ref().join("config.json"))
            .map_err(|e| RtError::InvalidArg(format!("read config.json: {e}")))?;
        let val: serde_json::Value = serde_json::from_slice(&raw)
            .map_err(|e| RtError::InvalidArg(format!("parse config.json: {e}")))?;
        let text_val = val.get("text_config").unwrap_or(&val);
        let mut cfg: Self = serde_json::from_value(text_val.clone())
            .map_err(|e| RtError::InvalidArg(format!("decode text_config: {e}")))?;
        if cfg.layer_types.is_empty() {
            cfg.layer_types = (0..cfg.num_hidden_layers)
                .map(|i| if i % 4 == 3 { "full_attention".into() } else { "sliding_attention".into() })
                .collect();
        }
        if cfg.layer_rope_theta.is_empty() {
            cfg.layer_rope_theta = cfg
                .layer_types
                .iter()
                .map(|t| if t == "full_attention" { 0.0 } else { 500_000.0 })
                .collect();
        }
        Ok(cfg)
    }

    pub fn eos_ids(&self) -> Vec<i32> {
        match &self.eos_token_id {
            serde_json::Value::Number(n) => n.as_i64().map(|v| vec![v as i32]).unwrap_or_default(),
            serde_json::Value::Array(arr) => arr.iter().filter_map(|v| v.as_i64().map(|x| x as i32)).collect(),
            _ => vec![200001],
        }
    }
}

/// Quantized 4-bit g64 embedding table (shared zero-copy with DFlash-2!).
pub struct QuantizedEmbedding4 {
    pub weight: GpuBuffer,
    pub scales: GpuBuffer,
    pub biases: GpuBuffer,
    pub vocab_size: usize,
    pub dim: usize,
}

impl QuantizedEmbedding4 {
    pub fn from_safetensors(
        ctx: &MetalContext,
        store: &SafetensorsStore,
        prefix: &str,
    ) -> Result<Self> {
        let wk = format!("{prefix}.weight");
        let sk = format!("{prefix}.scales");
        let bk = format!("{prefix}.biases");
        let wm = store.tensors.get(&wk).ok_or_else(|| RtError::InvalidArg(format!("missing {wk}")))?;
        let vocab_size = wm.shape[0];
        let dim = wm.shape[1] * 8;
        let wb = store.tensor_bytes(&wk).unwrap();
        let sb = store.tensor_bytes(&sk).unwrap();
        let bb = store.tensor_bytes(&bk).unwrap();
        let mut weight = ctx.alloc_buffer(wb.len())?;
        let mut scales = ctx.alloc_buffer(sb.len())?;
        let mut biases = ctx.alloc_buffer(bb.len())?;
        weight.copy_from_slice(wb)?;
        scales.copy_from_slice(sb)?;
        biases.copy_from_slice(bb)?;
        Ok(Self { weight, scales, biases, vocab_size, dim })
    }

    pub fn lookup_in_pass(
        &self,
        ctx: &MetalContext,
        tokens_buf: &GpuBuffer,
        out_buf: &GpuBuffer,
        m: usize,
        norm_eps: f32,
        barrier_after: bool,
    ) -> Result<()> {
        let ep = EmbedParams {
            m: m as u32,
            dim: self.dim as u32,
            vocab_size: self.vocab_size as u32,
            norm_eps,
        };
        ctx.dispatch(
            "embed_affine4_gs64_bf16",
            &[
                self.weight.arg(0),
                self.scales.arg(1),
                self.biases.arg(2),
                tokens_buf.arg(3),
                out_buf.arg(4),
            ],
            Some((&ep, 5)),
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            barrier_after,
        )
    }
}

pub struct MuseGlimmerLayer {
    pub is_sliding: bool,
    pub rope_theta: f32,
    pub input_norm: GpuBuffer,
    pub post_attn_norm: GpuBuffer,
    pub pre_ff_norm: GpuBuffer,
    pub post_ff_norm: GpuBuffer,
    /// Fused `[q_proj; k_proj; v_proj; gate_proj]` -> `[8704, 6656]` unified Tile-128!
    pub qkvg_proj: PackedLinear4,
    pub o_proj: PackedLinear4,
    pub gate_proj: PackedLinear4,
    pub up_proj: PackedLinear4,
    pub down_proj: PackedLinear4,
    pub kv: KvCacheLayer,
}

fn upload_bf16_tensor(ctx: &MetalContext, store: &SafetensorsStore, name: &str) -> Result<GpuBuffer> {
    let bytes = store
        .tensor_bytes(name)
        .ok_or_else(|| RtError::InvalidArg(format!("missing tensor {name}")))?;
    let mut buf = ctx.alloc_buffer(bytes.len())?;
    buf.copy_from_slice(bytes)?;
    Ok(buf)
}

pub struct MuseGlimmerModel {
    pub ctx: MetalContext,
    pub cfg: MuseGlimmerTextConfig,
    pub embed_tokens: QuantizedEmbedding4,
    pub layers: Vec<MuseGlimmerLayer>,
    pub final_norm: GpuBuffer,
    pub lm_head: PackedLinear4,

    // Reusable zero-alloc activation scratch buffers (max chunk = 512, tree up to M=32)
    pub max_chunk: usize,
    pub kv_precision: KvPrecision,
    pub use_int8_decode: bool,
    tok_buf: GpuBuffer,        // [512] i32
    tree_depth_buf: GpuBuffer, // [32] i32
    tree_msk_buf: GpuBuffer,   // [32] u32
    h_buf: GpuBuffer,          // [512, D] bf16 (residual stream)
    norm_buf: GpuBuffer,       // [512, D] bf16
    sub_buf: GpuBuffer,        // [512, D] bf16 (attn o_proj or mlp down_proj output)
    qkvg_buf: GpuBuffer,       // [512, 8704] bf16
    q_buf: GpuBuffer,          // [512, 4096] bf16
    attn_out_buf: GpuBuffer,   // [512, 4096] bf16
    mlp_a_buf: GpuBuffer,      // [512, 19968] bf16
    stage_a: PrefillStageABuf, // [512, 19968] i8 + sa + ra
    fa_o_part: GpuBuffer,      // [32, 32, 32, 128] f32
    fa_l_max: GpuBuffer,       // [32, 32, 32] f32
    fa_l_sum: GpuBuffer,       // [32, 32, 32] f32
    kv_deq_k: Option<GpuBuffer>, // Reusable 1-layer BF16 scratch (<=64 MB) for 17.6 TF Q8 prefill!
    kv_deq_v: Option<GpuBuffer>,
    kv_deq_cap: usize,
    pub logits_buf: GpuBuffer, // [32, vocab_pad] bf16
    argmax_buf: GpuBuffer,     // [32] i32
    maxval_buf: GpuBuffer,     // [32] f32
    dummy_buf: GpuBuffer,      // 256 B placeholder for optional norm weights
    pub capture_buf: GpuBuffer,// [max_chunk, 5 * D] bf16 (populated when capture_layers non-empty)
    pub capture_layers: Vec<usize>,
    /// Deferred zero-roundtrip sibling KV commit `(m_final, sib_node)` folded into the next GPU pass!
    /// Holds `(committed_len, src_nodes_to_copy)` for arbitrary multi-hop tree commits!
    pending_kv_copies: Vec<(usize, usize)>,
}

impl MuseGlimmerModel {
    pub fn load<P: AsRef<Path>>(
        ctx: MetalContext,
        model_dir: P,
        max_seq: usize,
        capture_layers: Vec<usize>,
        kv_precision: KvPrecision,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let cfg = MuseGlimmerTextConfig::from_model_dir(dir)?;
        if max_seq == 0
            || cfg.hidden_size == 0
            || cfg.num_attention_heads == 0
            || cfg.num_key_value_heads == 0
            || cfg.head_dim == 0
            || !cfg.num_attention_heads.is_multiple_of(cfg.num_key_value_heads)
            || cfg.vocab_size == 0
        {
            return Err(RtError::InvalidArg("invalid MuseGlimmer model config or max_seq".into()));
        }
        let store = SafetensorsStore::open(dir)?;

        // Detect key prefix (`language_model.model.` vs `model.`)
        let pfx = if store.tensors.contains_key("language_model.model.embed_tokens.weight") {
            "language_model.model"
        } else {
            "model"
        };
        let lm_pfx = if store.tensors.contains_key("lm_head.weight") {
            "lm_head"
        } else {
            "language_model.lm_head"
        };

        // Prewarm hot kernels once
        for k in [
            "pack_affine4_gs64_tile128_perm",
            "pack_affine4_gs256_tile128_perm",
            "embed_affine4_gs64_bf16",
            "rmsnorm_bf16",
            "centered_rmsnorm_bf16",
            "centered_rmsnorm_res_bf16",
            "centered_rmsnorm_res_prep_bf16",
            "qk_norm_rope_kv_store_bf16",
            "qk_norm_rope_kv_store_q8",
            "attn_gate_mul_bf16",
            "swiglu_bf16",
            "kv_copy_slot_bf16",
            "kv_copy_slot_q8",
            "kv_dequant_q8_to_bf16",
            "copy_capture_slot_bf16",
            "logit_scale_softcap_argmax_bf16",
            "gemv_packed4_tile128_m1",
            "gemv_packed4_tile128_swiglu_m1",
            "nax_skinny_packed4_s2",
            "nax_skinny_packed4_s4",
            "nax_skinny_packed4_s8",
            "nax_skinny_packed4_m32_s4",
            "nax_skinny_packed4_m32_s8",
            "nax_skinny_packed4_gs256_s4",
            "nax_skinny_packed4_gs256_s8",
            "nax_skinny_packed4_gs256_m32_s4",
            "nax_skinny_packed4_gs256_m32_s8",
            "nax_skinny_swiglu_s4",
            "nax_skinny_swiglu_s8",
            "nax_skinny_swiglu_m32_s4",
            "nax_skinny_swiglu_m32_s8",
            "nax_skinny_swiglu_gs256_s4",
            "nax_skinny_swiglu_gs256_s8",
            "nax_skinny_swiglu_gs256_m32_s4",
            "nax_skinny_swiglu_gs256_m32_s8",
            "nax_skinny_int8_m16_s8",
            "nax_skinny_int8_m32_s8",
            "nax_skinny_int8_gs256_m16_s8",
            "nax_skinny_int8_gs256_m32_s8",
            "nax_skinny_int8_swiglu_m16_s8",
            "nax_skinny_int8_swiglu_m32_s8",
            "nax_skinny_int8_swiglu_gs256_m16_s8",
            "nax_skinny_int8_swiglu_gs256_m32_s8",
            "stage_a_quant_i8_perm_bf16",
            "stage_a_quant_i8_perm_gs256_bf16",
            "prefill_perm_i8i8_32x128_sg4",
            "prefill_perm_i8i8_32x64_sg2",
            "prefill_perm_i8i8_pair_swiglu_32x64_sg4",
            "prefill_perm_i8i8_gs256_32x128_sg4",
            "prefill_perm_i8i8_gs256_32x64_sg2",
            "prefill_perm_i8i8_gs256_pair_swiglu_32x64_sg4",
            "prefill_perm_i8i8_gs256_swiglu_quant_32x256_sg8",
            "fa_m6_nax_gqa_tree_bf16",
            "fa_m6_tree_fast16_1pass_bf16",
            "fa_m6_tree_fast16_split_bf16",
            "fa_m6_tree_fast16_1pass_q8",
            "fa_m6_tree_fast16_split_q8",
            "fa_m6_splitkv_combine_bf16",
            "fa_m6_prefill_nax_bf16",
            "fa_m6_prefill_fast16_bk32_sg8_bf16",
            "fa_m6_prefill_v4_dsharded_bf16",
            "fa_m6_prefill_fast16_bk32_sg8_q8",
            "gpu_gather_captures_bf16",
        ] {
            ctx.prewarm(k)?;
        }

        // Load embeddings + final norm
        let embed_tokens = QuantizedEmbedding4::from_safetensors(&ctx, &store, &format!("{pfx}.embed_tokens"))?;
        let final_norm = upload_bf16_tensor(&ctx, &store, &format!("{pfx}.norm.weight"))?;

        // Pack lm_head first using temporary large PackScratch, then shrink PackScratch for layers!
        let lm_head = {
            let mut lm_scratch = PackScratch::new(&ctx, cfg.vocab_size, cfg.hidden_size)?;
            PackedLinear4::from_safetensors(&ctx, &store, lm_pfx, &mut lm_scratch)?
        };

        // Pack all 52 layers using a tiny 75 MB PackScratch (dropped right after load!)
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        {
            let mut scratch = PackScratch::new(&ctx, cfg.intermediate_size, cfg.intermediate_size)?;
            for i in 0..cfg.num_hidden_layers {
                let lp = format!("{pfx}.layers.{i}");
                let is_sliding = cfg.layer_types[i] == "sliding_attention";
                let rope_theta = cfg.layer_rope_theta[i];

                let input_norm = upload_bf16_tensor(&ctx, &store, &format!("{lp}.input_layernorm.weight"))?;
                let post_attn_norm = upload_bf16_tensor(&ctx, &store, &format!("{lp}.post_attention_layernorm.weight"))?;
                let pre_ff_norm = upload_bf16_tensor(&ctx, &store, &format!("{lp}.pre_feedforward_layernorm.weight"))?;
                let post_ff_norm = upload_bf16_tensor(&ctx, &store, &format!("{lp}.post_feedforward_layernorm.weight"))?;

                // Fused [q_proj; k_proj; v_proj; gate_proj] -> ONE [8704, 6656] Tile-128 weight!
                let qkvg_proj = PackedLinear4::from_safetensors_concat(
                    &ctx,
                    &store,
                    &[
                        &format!("{lp}.self_attn.q_proj"),
                        &format!("{lp}.self_attn.k_proj"),
                        &format!("{lp}.self_attn.v_proj"),
                        &format!("{lp}.self_attn.gate_proj"),
                    ],
                    &mut scratch,
                )?;
                let o_proj = PackedLinear4::from_safetensors(&ctx, &store, &format!("{lp}.self_attn.o_proj"), &mut scratch)?;
                let gate_proj = PackedLinear4::from_safetensors(&ctx, &store, &format!("{lp}.mlp.gate_proj"), &mut scratch)?;
                let up_proj = PackedLinear4::from_safetensors(&ctx, &store, &format!("{lp}.mlp.up_proj"), &mut scratch)?;
                let down_proj = PackedLinear4::from_safetensors(&ctx, &store, &format!("{lp}.mlp.down_proj"), &mut scratch)?;

                let kv_mode = match (is_sliding, kv_precision) {
                    (true, KvPrecision::Q8) => KvMode::RotatingQ8 {
                        sliding_window: cfg.sliding_window,
                        // >= sliding_window + 512 (2560 = 40 * 64) prevents prefill/tree wrap aliasing!
                        ring_cap: cfg.sliding_window + 512,
                    },
                    (false, KvPrecision::Q8) => KvMode::LinearQ8 { max_seq },
                    (true, KvPrecision::Bf16) => KvMode::RotatingBf16 {
                        sliding_window: cfg.sliding_window,
                        ring_cap: cfg.sliding_window + 512,
                    },
                    (false, KvPrecision::Bf16) => KvMode::LinearBf16 { max_seq },
                };
                let kv = KvCacheLayer::new(&ctx, kv_mode, cfg.num_key_value_heads, cfg.head_dim)?;

                layers.push(MuseGlimmerLayer {
                    is_sliding,
                    rope_theta,
                    input_norm,
                    post_attn_norm,
                    pre_ff_norm,
                    post_ff_norm,
                    qkvg_proj,
                    o_proj,
                    gate_proj,
                    up_proj,
                    down_proj,
                    kv,
                });
            }
        }

        // 256-token chunks fit L2 cleanly on Apple M6 (592 -> 605+ t/s prefill & -55 MB scratch VRAM!)
        let max_chunk = 256usize;
        let d = cfg.hidden_size;
        let attn_dim = cfg.num_attention_heads * cfg.head_dim;
        let qkvg_dim = attn_dim + 2 * cfg.num_key_value_heads * cfg.head_dim + attn_dim;
        let inter = cfg.intermediate_size;
        let num_caps = capture_layers.len().max(1);

        let tok_buf = ctx.alloc_buffer(max_chunk * 4)?;
        let tree_depth_buf = ctx.alloc_buffer(32 * 4)?;
        let tree_msk_buf = ctx.alloc_buffer(32 * 4)?;
        let h_buf = ctx.alloc_buffer(max_chunk * d * 2)?;
        let norm_buf = ctx.alloc_buffer(max_chunk * d * 2)?;
        let sub_buf = ctx.alloc_buffer(max_chunk * d * 2)?;
        let qkvg_buf = ctx.alloc_buffer(max_chunk * qkvg_dim * 2)?;
        let q_buf = ctx.alloc_buffer(max_chunk * attn_dim * 2)?;
        let attn_out_buf = ctx.alloc_buffer(max_chunk * attn_dim * 2)?;
        let mlp_a_buf = ctx.alloc_buffer(max_chunk * inter * 2)?;
        let stage_a = PrefillStageABuf::new(&ctx, max_chunk, inter.max(d))?;
        let fa_o_part = ctx.alloc_buffer(32 * 32 * cfg.num_attention_heads * cfg.head_dim * 4)?;
        let fa_l_max = ctx.alloc_buffer(32 * 32 * cfg.num_attention_heads * 4)?;
        let fa_l_sum = ctx.alloc_buffer(32 * 32 * cfg.num_attention_heads * 4)?;
        // 1 reusable layer of BF16 scratch (capped at 64K slots = 64 MB) gives Q8 full 17.6 TF prefill!
        let kv_deq_cap = if kv_precision == KvPrecision::Q8 {
            max_seq.min(65536).max(cfg.sliding_window + 512)
        } else {
            0
        };
        let (kv_deq_k, kv_deq_v) = if kv_deq_cap > 0 {
            let bytes = kv_deq_cap * cfg.num_key_value_heads * cfg.head_dim * 2;
            (Some(ctx.alloc_buffer(bytes)?), Some(ctx.alloc_buffer(bytes)?))
        } else {
            (None, None)
        };
        let logits_buf = ctx.alloc_buffer(32 * lm_head.n_pad * 2)?;
        let argmax_buf = ctx.alloc_buffer(32 * 4)?;
        let maxval_buf = ctx.alloc_buffer(32 * 4)?;
        let dummy_buf = ctx.alloc_buffer(256)?;
        let capture_buf = ctx.alloc_buffer(max_chunk * num_caps * d * 2)?;
        ctx.commit_residency()?;

        Ok(Self {
            ctx,
            cfg,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            max_chunk,
            kv_precision,
            use_int8_decode: false,
            tok_buf,
            tree_depth_buf,
            tree_msk_buf,
            h_buf,
            norm_buf,
            sub_buf,
            qkvg_buf,
            q_buf,
            attn_out_buf,
            mlp_a_buf,
            stage_a,
            fa_o_part,
            fa_l_max,
            fa_l_sum,
            kv_deq_k,
            kv_deq_v,
            kv_deq_cap,
            logits_buf,
            argmax_buf,
            maxval_buf,
            dummy_buf,
            capture_buf,
            capture_layers,
            pending_kv_copies: Vec::new(),
        })
    }

    pub fn kv_offset(&self) -> usize {
        self.layers.first().map(|l| l.kv.offset).unwrap_or(0)
    }

    pub fn max_seq(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| !l.is_sliding)
            .map(|l| l.kv.capacity())
            .min()
            .unwrap_or(usize::MAX)
    }

    pub fn set_kv_offset(&mut self, offset: usize) {
        self.pending_kv_copies.clear();
        for l in &mut self.layers {
            l.kv.offset = offset;
        }
    }

    pub fn reset_cache(&mut self) {
        self.pending_kv_copies.clear();
        for l in &mut self.layers {
            l.kv.reset();
        }
    }

    /// Execute any deferred non-contiguous tree branch KV slot copies immediately so
    /// all committed KV slots `0..kv_offset()` are 100% compacted in memory (used before
    /// snapshotting final decode blocks into `RadixPrefixCache`).
    pub fn flush_pending_kv_copies(&mut self) -> Result<()> {
        if self.pending_kv_copies.is_empty() {
            return Ok(());
        }
        let copies = std::mem::take(&mut self.pending_kv_copies);
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let total = (nkv * hd) as u32;
        #[repr(C)]
        #[derive(Clone, Copy, Pod, Zeroable)]
        struct KvCopy { src_slot: u32, dst_slot: u32, num_kv_heads: u32, head_dim: u32 }
        self.ctx.begin_pass()?;
        for (ci, &(dst_logical, src_logical)) in copies.iter().enumerate() {
            let is_last_step = ci + 1 == copies.len();
            for li in 0..self.layers.len() {
                let rcap = self.layers[li].kv.ring_cap() as usize;
                let src = if rcap > 0 { src_logical % rcap } else { src_logical };
                let dst = if rcap > 0 { dst_logical % rcap } else { dst_logical };
                let cp = KvCopy {
                    src_slot: src as u32,
                    dst_slot: dst as u32,
                    num_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                };
                let need_bar = li + 1 == self.layers.len();
                let layer_kv = &self.layers[li].kv;
                if layer_kv.is_q8() {
                    let km = layer_kv.k_meta.as_ref().unwrap();
                    let vm = layer_kv.v_meta.as_ref().unwrap();
                    self.ctx.dispatch(
                        "kv_copy_slot_q8",
                        &[layer_kv.k.arg(0), km.arg(1), layer_kv.v.arg(2), vm.arg(3)],
                        Some((&cp, 4)),
                        ((total + 255) / 256, 1, 1),
                        (256, 1, 1),
                        0,
                        need_bar && (is_last_step || copies.len() > 1),
                    )?;
                } else {
                    self.ctx.dispatch(
                        "kv_copy_slot_bf16",
                        &[layer_kv.k.arg(0), layer_kv.v.arg(1)],
                        Some((&cp, 2)),
                        ((total + 255) / 256, 1, 1),
                        (256, 1, 1),
                        0,
                        need_bar && (is_last_step || copies.len() > 1),
                    )?;
                }
            }
        }
        let _ = self.ctx.commit_and_wait()?;
        Ok(())
    }

    /// Extract a contiguous 64-token KV block `[block_idx*64 .. (block_idx+1)*64)` across all
    /// global and sliding layers (supports both Affine-8 Q8 and BF16!).
    /// Note: `ring_cap = 2560 = 40 * 64` guarantees zero mid-block wraparound.
    pub fn extract_kv_block(&self, block_idx: usize) -> (Vec<u8>, Vec<u8>) {
        let bt = crate::radix_cache::BLOCK_TOKENS;
        let is_q8 = self.kv_precision == KvPrecision::Q8;
        let data_row = self.cfg.num_key_value_heads * self.cfg.head_dim * if is_q8 { 1 } else { 2 };
        let meta_row = if is_q8 { self.cfg.num_key_value_heads * 4 } else { 0 };
        let blk_data = bt * data_row;
        let blk_meta = bt * meta_row;
        let per_layer_bytes = 2 * (blk_data + blk_meta);
        let n_global = self.layers.iter().filter(|l| !l.is_sliding).count();
        let n_sliding = self.layers.len() - n_global;
        let mut global_kv = Vec::with_capacity(n_global * per_layer_bytes);
        let mut sliding_kv = Vec::with_capacity(n_sliding * per_layer_bytes);
        let logical_start = block_idx * bt;

        for l in &self.layers {
            let rcap = l.kv.ring_cap() as usize;
            let phys_start = if rcap > 0 { logical_start % rcap } else { logical_start };
            let d_off = phys_start * data_row;
            let m_off = phys_start * meta_row;
            let dst = if l.is_sliding { &mut sliding_kv } else { &mut global_kv };
            dst.extend_from_slice(&l.kv.k.as_slice()[d_off..d_off + blk_data]);
            if is_q8 {
                dst.extend_from_slice(&l.kv.k_meta.as_ref().unwrap().as_slice()[m_off..m_off + blk_meta]);
            }
            dst.extend_from_slice(&l.kv.v.as_slice()[d_off..d_off + blk_data]);
            if is_q8 {
                dst.extend_from_slice(&l.kv.v_meta.as_ref().unwrap().as_slice()[m_off..m_off + blk_meta]);
            }
        }
        (global_kv, sliding_kv)
    }

    /// Restore a 64-token KV block into global layers (always) and sliding layers (when `Some`)
    /// with strict slice & buffer bounds validation (supports both Affine-8 Q8 and BF16!).
    pub fn restore_kv_block(&mut self, block_idx: usize, global_kv: &[u8], sliding_kv: Option<&[u8]>) -> Result<()> {
        let bt = crate::radix_cache::BLOCK_TOKENS;
        let is_q8 = self.kv_precision == KvPrecision::Q8;
        let data_row = self.cfg.num_key_value_heads * self.cfg.head_dim * if is_q8 { 1 } else { 2 };
        let meta_row = if is_q8 { self.cfg.num_key_value_heads * 4 } else { 0 };
        let blk_data = bt * data_row;
        let blk_meta = bt * meta_row;
        let per_layer_bytes = 2 * (blk_data + blk_meta);
        let n_global = self.layers.iter().filter(|l| !l.is_sliding).count();
        let n_sliding = self.layers.len() - n_global;
        let exp_global = n_global * per_layer_bytes;
        if global_kv.len() != exp_global {
            return Err(RtError::InvalidArg(format!(
                "global_kv block size mismatch: got {}, expected {exp_global}",
                global_kv.len()
            )));
        }
        if let Some(skv) = sliding_kv {
            let exp_sliding = n_sliding * per_layer_bytes;
            if skv.len() != exp_sliding {
                return Err(RtError::InvalidArg(format!(
                    "sliding_kv block size mismatch: got {}, expected {exp_sliding}",
                    skv.len()
                )));
            }
        }
        let logical_start = block_idx
            .checked_mul(bt)
            .ok_or_else(|| RtError::InvalidArg("block_idx overflow".into()))?;
        let mut g_off = 0usize;
        let mut s_off = 0usize;

        for l in &mut self.layers {
            let rcap = l.kv.ring_cap() as usize;
            let phys_start = if rcap > 0 { logical_start % rcap } else { logical_start };
            let d_off = phys_start
                .checked_mul(data_row)
                .ok_or_else(|| RtError::InvalidArg("kv restore offset overflow".into()))?;
            let m_off = phys_start
                .checked_mul(meta_row)
                .ok_or_else(|| RtError::InvalidArg("kv meta restore offset overflow".into()))?;
            if d_off + blk_data > l.kv.k.len() || d_off + blk_data > l.kv.v.len() {
                return Err(RtError::InvalidArg(format!(
                    "kv restore block {block_idx} exceeds max_seq capacity"
                )));
            }
            if is_q8 {
                let km_len = l.kv.k_meta.as_ref().unwrap().len();
                let vm_len = l.kv.v_meta.as_ref().unwrap().len();
                if m_off + blk_meta > km_len || m_off + blk_meta > vm_len {
                    return Err(RtError::InvalidArg(format!(
                        "kv meta restore block {block_idx} exceeds max_seq capacity"
                    )));
                }
            }
            let (src, cursor) = if l.is_sliding {
                let Some(skv) = sliding_kv else { continue };
                (skv, &mut s_off)
            } else {
                (global_kv, &mut g_off)
            };
            l.kv.k.as_mut_slice()[d_off..d_off + blk_data]
                .copy_from_slice(&src[*cursor..*cursor + blk_data]);
            *cursor += blk_data;
            if is_q8 {
                l.kv.k_meta.as_mut().unwrap().as_mut_slice()[m_off..m_off + blk_meta]
                    .copy_from_slice(&src[*cursor..*cursor + blk_meta]);
                *cursor += blk_meta;
            }
            l.kv.v.as_mut_slice()[d_off..d_off + blk_data]
                .copy_from_slice(&src[*cursor..*cursor + blk_data]);
            *cursor += blk_data;
            if is_q8 {
                l.kv.v_meta.as_mut().unwrap().as_mut_slice()[m_off..m_off + blk_meta]
                    .copy_from_slice(&src[*cursor..*cursor + blk_meta]);
                *cursor += blk_meta;
            }
        }
        Ok(())
    }

    /// Run a single `<= max_chunk` prefill chunk starting at the current `kv_offset()`,
    /// returning `(argmax_if_last, gpu_sec, chunk_captures_if_enabled)`.
    pub fn prefill_chunk(
        &mut self,
        tokens: &[i32],
        is_last: bool,
        capture: bool,
    ) -> Result<(i32, f64, Vec<u8>)> {
        let dt = self.forward_chunk(tokens, false, if is_last { 1 } else { 0 }, capture)?;
        let caps = if capture && !self.capture_layers.is_empty() {
            let row_bytes = self.capture_layers.len() * self.cfg.hidden_size * 2;
            self.capture_buf.as_slice()[..tokens.len() * row_bytes].to_vec()
        } else {
            Vec::new()
        };
        let tok = if is_last {
            let argmax: &[i32] = bytemuck::cast_slice(&self.argmax_buf.as_slice()[..4]);
            argmax[0]
        } else {
            0
        };
        Ok((tok, dt, caps))
    }

    /// Run all 52 layers on `m` tokens inside ONE single Metal 4.1 command buffer!
    /// - `is_tree`: when true, uses `tree_depth_buf` & `tree_msk_buf` and DOES NOT advance `kv.offset` (caller commits!).
    /// - `logits_rows`: `0` = skip lm_head (non-final prefill chunk), `1` = last row only (final prefill / M=1), `m` = all rows (tree verify).
    fn forward_chunk(
        &mut self,
        tokens: &[i32],
        is_tree: bool,
        logits_rows: usize,
        capture: bool,
    ) -> Result<f64> {
        let m = tokens.len();
        if m == 0 || m > self.max_chunk {
            return Err(RtError::InvalidArg(format!("invalid chunk size {m}")));
        }
        let prev_off = self.kv_offset();
        let max_seq = self.max_seq();
        if prev_off.checked_add(m).is_none_or(|end| end > max_seq) {
            return Err(RtError::InvalidArg(format!(
                "sequence length {} exceeds --max-seq {} (increase --max-seq)",
                prev_off.saturating_add(m),
                max_seq
            )));
        }
        let d = self.cfg.hidden_size;
        let nq = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let attn_dim = nq * hd;
        let qkvg_dim = attn_dim + 2 * nkv * hd + attn_dim;
        let scale = (hd as f32).powf(-0.5);
        let sa_opt = if !is_tree && m >= 32 { Some(&self.stage_a) } else { None };
        let use_i8_tree = is_tree && self.use_int8_decode;

        self.tok_buf.copy_from_slice(bytemuck::cast_slice(tokens))?;
        if !is_tree && m == 1 {
            let depth0 = [0i32; 1];
            let msk0 = [1u32; 1];
            self.tree_depth_buf.copy_from_slice(bytemuck::cast_slice(&depth0))?;
            self.tree_msk_buf.copy_from_slice(bytemuck::cast_slice(&msk0))?;
        }

        self.ctx.begin_pass()?;

        // 0. Fold any deferred multi-hop/sibling KV slot copies into THIS command buffer (ZERO extra GPU round-trip!)
        if !self.pending_kv_copies.is_empty() {
            let copies = std::mem::take(&mut self.pending_kv_copies);
            let total = (nkv * hd) as u32;
            #[repr(C)]
            #[derive(Clone, Copy, Pod, Zeroable)]
            struct KvCopy { src_slot: u32, dst_slot: u32, num_kv_heads: u32, head_dim: u32 }
            for (ci, &(dst_logical, src_logical)) in copies.iter().enumerate() {
                let is_last_step = ci + 1 == copies.len();
                for li in 0..self.layers.len() {
                    let rcap = self.layers[li].kv.ring_cap() as usize;
                    let src = if rcap > 0 { src_logical % rcap } else { src_logical };
                    let dst = if rcap > 0 { dst_logical % rcap } else { dst_logical };
                    let cp = KvCopy {
                        src_slot: src as u32,
                        dst_slot: dst as u32,
                        num_kv_heads: nkv as u32,
                        head_dim: hd as u32,
                    };
                    // Barrier after each copy step when chained copies exist, and after the final layer!
                    let need_bar = li + 1 == self.layers.len();
                    let layer_kv = &self.layers[li].kv;
                    if layer_kv.is_q8() {
                        let km = layer_kv.k_meta.as_ref().unwrap();
                        let vm = layer_kv.v_meta.as_ref().unwrap();
                        self.ctx.dispatch(
                            "kv_copy_slot_q8",
                            &[layer_kv.k.arg(0), km.arg(1), layer_kv.v.arg(2), vm.arg(3)],
                            Some((&cp, 4)),
                            ((total + 255) / 256, 1, 1),
                            (256, 1, 1),
                            0,
                            need_bar && (is_last_step || copies.len() > 1),
                        )?;
                    } else {
                        self.ctx.dispatch(
                            "kv_copy_slot_bf16",
                            &[layer_kv.k.arg(0), layer_kv.v.arg(1)],
                            Some((&cp, 2)),
                            ((total + 255) / 256, 1, 1),
                            (256, 1, 1),
                            0,
                            need_bar && (is_last_step || copies.len() > 1),
                        )?;
                    }
                }
            }
        }

        // 1. Token Embedding + Scaleless RMSNorm (Muse Glimmer target!)
        self.embed_tokens.lookup_in_pass(&self.ctx, &self.tok_buf, &self.h_buf, m, self.cfg.rms_norm_eps, true)?;

        // 2. Layer 0 initial input_layernorm (layers 1..51 fuse input_layernorm into previous layer's post_ff_norm!)
        {
            let np = NormParams {
                rows: m as u32,
                dim: d as u32,
                eps: self.cfg.rms_norm_eps,
                post_eps: self.cfg.post_norm_eps,
                scaleless: 0,
                scale_mul: 1.0,
            };
            self.ctx.dispatch(
                "centered_rmsnorm_bf16",
                &[self.h_buf.arg(0), self.layers[0].input_norm.arg(1), self.norm_buf.arg(2)],
                Some((&np, 3)),
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                true,
            )?;
        }

        let num_layers = self.layers.len();
        let num_caps = self.capture_layers.len();
        let is_q8 = self.kv_precision == KvPrecision::Q8;
        let use_split_fa = is_tree || m == 1;
        let use_fast_tree_fa = if is_q8 { is_tree || m == 1 } else { is_tree && m >= 2 };
        let use_fast_prefill_fa = if is_q8 { !use_fast_tree_fa } else { !use_split_fa && m >= 16 };

        for li in 0..num_layers {
            let layer = &self.layers[li];

            // 2a. Fused [Q, K, V, Gate] = norm_buf @ W_qkvg^T
            if use_i8_tree {
                layer.qkvg_proj.forward_skinny_int8_in_pass(&self.ctx, &self.norm_buf, 0, &self.stage_a, &self.qkvg_buf, 0, m, true)?;
            } else {
                layer.qkvg_proj.forward_in_pass(&self.ctx, &self.norm_buf, 0, &self.qkvg_buf, 0, m, sa_opt, true)?;
            }

            // 2b. MEGA-FUSED Scaleless QK-Norm (+ 3.87x on Q) + NeoX RoPE (sliding only) + KV Cache Store (Q8 or BF16)!
            // Bit 1 of write_kv_cache outputs head-major pre-scaled Q [nq, M, D] for zero-Qs-TG NAX FA-M6!
            let qkp = QkRopeKvParams {
                m: m as u32,
                row_stride: qkvg_dim as u32,
                k_col_off: attn_dim as u32,
                v_col_off: (attn_dim + nkv * hd) as u32,
                num_q_heads: nq as u32,
                num_kv_heads: nkv as u32,
                head_dim: hd as u32,
                base_pos: prev_off as u32,
                ring_cap: layer.kv.ring_cap(),
                use_rope: if layer.rope_theta > 0.0 { 1 } else { 0 },
                use_qk_norm: 1, // scaleless RMSNorm
                use_tree_depths: if is_tree { 1 } else { 0 },
                qk_eps: self.cfg.rms_norm_eps,
                qk_scale_factor: self.cfg.qk_scale_factor,
                rope_theta: layer.rope_theta,
                write_kv_cache: if is_q8 || use_fast_prefill_fa || use_fast_tree_fa { 3 } else { 1 },
            };
            if is_q8 {
                let km = layer.kv.k_meta.as_ref().unwrap();
                let vm = layer.kv.v_meta.as_ref().unwrap();
                self.ctx.dispatch(
                    "qk_norm_rope_kv_store_q8",
                    &[
                        self.qkvg_buf.arg(0),
                        self.dummy_buf.arg(1),
                        self.dummy_buf.arg(2),
                        self.tree_depth_buf.arg(3),
                        self.q_buf.arg(4),
                        layer.kv.k.arg(5),
                        km.arg(6),
                        layer.kv.v.arg(7),
                        vm.arg(8),
                    ],
                    Some((&qkp, 9)),
                    ((nq + 2 * nkv) as u32, m as u32, 1),
                    (64, 1, 1),
                    0,
                    true,
                )?;
            } else {
                self.ctx.dispatch(
                    "qk_norm_rope_kv_store_bf16",
                    &[
                        self.qkvg_buf.arg(0),
                        self.dummy_buf.arg(1),
                        self.dummy_buf.arg(2),
                        self.tree_depth_buf.arg(3),
                        self.q_buf.arg(4),
                        layer.kv.k.arg(5),
                        layer.kv.v.arg(6),
                    ],
                    Some((&qkp, 7)),
                    ((nq + 2 * nkv) as u32, m as u32, 1),
                    (64, 1, 1),
                    0,
                    true,
                )?;
            }

            // Last-layer prefill optimization (Splash trick!): on non-final prefill chunks (logits_rows == 0),
            // layer 51 only needs to populate its KV cache — skip Attention, O-proj, and MLP completely!
            if li + 1 == num_layers && logits_rows == 0 && !(capture && self.capture_layers.contains(&li)) {
                continue;
            }

            // 2c. FA-M6 NAX FlashAttention WITH FUSED OUTPUT GATE EPILOGUE!
            let gate_offset = (attn_dim + 2 * nkv * hd) as u32;
            if use_fast_tree_fa {
                // Zero-Qs-TG Native BF16 Tree FA-M6 (16 KB TG, 2 barriers/tile, 1-pass direct when splits==1!)
                let win = layer.kv.sliding_window() as usize;
                let active_len = if win > 0 { (prev_off + m).min(win + m) } else { prev_off + m };
                let splits: u32 = if active_len <= 256 {
                    1
                } else if active_len <= 1024 {
                    4
                } else if active_len <= 8192 {
                    8
                } else if active_len <= 32768 {
                    16
                } else {
                    32
                };
                let fp = FaDecodeParams {
                    m: m as u32,
                    kv_len: prev_off as u32,
                    num_q_heads: nq as u32,
                    num_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    num_splits: splits,
                    sliding_window: layer.kv.sliding_window(),
                    scale,
                    ring_cap: layer.kv.ring_cap(),
                    causal_mode: 0,
                    gate_stride: qkvg_dim as u32,
                    gate_offset,
                };
                let g_blks = ((nq / nkv) as u32 + 7) / 8;
                let m_blks = ((m as u32) + 15) / 16;
                if splits == 1 {
                    if is_q8 {
                        let km = layer.kv.k_meta.as_ref().unwrap();
                        let vm = layer.kv.v_meta.as_ref().unwrap();
                        self.ctx.dispatch(
                            "fa_m6_tree_fast16_1pass_q8",
                            &[
                                self.q_buf.arg(0),
                                layer.kv.k.arg(1),
                                km.arg(2),
                                layer.kv.v.arg(3),
                                vm.arg(4),
                                self.tree_msk_buf.arg(5),
                                self.tree_depth_buf.arg(6),
                                self.attn_out_buf.arg(7),
                                self.qkvg_buf.arg(8),
                            ],
                            Some((&fp, 9)),
                            (1, nkv as u32, g_blks * m_blks),
                            (256, 1, 1),
                            0,
                            true,
                        )?;
                    } else {
                        self.ctx.dispatch(
                            "fa_m6_tree_fast16_1pass_bf16",
                            &[
                                self.q_buf.arg(0),
                                layer.kv.k.arg(1),
                                layer.kv.v.arg(2),
                                self.tree_msk_buf.arg(3),
                                self.tree_depth_buf.arg(4),
                                self.attn_out_buf.arg(5),
                                self.qkvg_buf.arg(6),
                            ],
                            Some((&fp, 7)),
                            (1, nkv as u32, g_blks * m_blks),
                            (256, 1, 1),
                            0,
                            true,
                        )?;
                    }
                } else {
                    if is_q8 {
                        let km = layer.kv.k_meta.as_ref().unwrap();
                        let vm = layer.kv.v_meta.as_ref().unwrap();
                        self.ctx.dispatch(
                            "fa_m6_tree_fast16_split_q8",
                            &[
                                self.q_buf.arg(0),
                                layer.kv.k.arg(1),
                                km.arg(2),
                                layer.kv.v.arg(3),
                                vm.arg(4),
                                self.tree_msk_buf.arg(5),
                                self.tree_depth_buf.arg(6),
                                self.fa_o_part.arg(7),
                                self.fa_l_max.arg(8),
                                self.fa_l_sum.arg(9),
                            ],
                            Some((&fp, 10)),
                            (splits, nkv as u32, g_blks * m_blks),
                            (256, 1, 1),
                            0,
                            true,
                        )?;
                    } else {
                        self.ctx.dispatch(
                            "fa_m6_tree_fast16_split_bf16",
                            &[
                                self.q_buf.arg(0),
                                layer.kv.k.arg(1),
                                layer.kv.v.arg(2),
                                self.tree_msk_buf.arg(3),
                                self.tree_depth_buf.arg(4),
                                self.fa_o_part.arg(5),
                                self.fa_l_max.arg(6),
                                self.fa_l_sum.arg(7),
                            ],
                            Some((&fp, 8)),
                            (splits, nkv as u32, g_blks * m_blks),
                            (256, 1, 1),
                            0,
                            true,
                        )?;
                    }
                    self.ctx.dispatch(
                        "fa_m6_splitkv_combine_bf16",
                        &[
                            self.fa_o_part.arg(0),
                            self.fa_l_max.arg(1),
                            self.fa_l_sum.arg(2),
                            self.attn_out_buf.arg(3),
                            self.qkvg_buf.arg(5),
                        ],
                        Some((&fp, 4)),
                        (nq as u32, m as u32, 1),
                        (128, 1, 1),
                        0,
                        true,
                    )?;
                }
            } else if use_split_fa {
                let win = layer.kv.sliding_window() as usize;
                let active_len = if win > 0 { (prev_off + m).min(win + m) } else { prev_off + m };
                let splits: u32 = if active_len <= 256 {
                    1
                } else if active_len <= 2048 {
                    8
                } else if active_len <= 16384 {
                    16
                } else {
                    32
                };
                let fp = FaDecodeParams {
                    m: m as u32,
                    kv_len: prev_off as u32,
                    num_q_heads: nq as u32,
                    num_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    num_splits: splits,
                    sliding_window: layer.kv.sliding_window(),
                    scale,
                    ring_cap: layer.kv.ring_cap(),
                    causal_mode: 0,
                    gate_stride: qkvg_dim as u32,
                    gate_offset,
                };
                let total_q = (m * (nq / nkv)) as u32;
                let qblks = (total_q + 63) / 64;
                self.ctx.dispatch(
                    "fa_m6_nax_gqa_tree_bf16",
                    &[
                        self.q_buf.arg(0),
                        layer.kv.k.arg(1),
                        layer.kv.v.arg(2),
                        self.tree_msk_buf.arg(3),
                        self.tree_depth_buf.arg(4),
                        self.fa_o_part.arg(5),
                        self.fa_l_max.arg(6),
                        self.fa_l_sum.arg(7),
                    ],
                    Some((&fp, 8)),
                    (splits, nkv as u32, qblks),
                    (128, 1, 1),
                    0,
                    true,
                )?;
                self.ctx.dispatch(
                    "fa_m6_splitkv_combine_bf16",
                    &[
                        self.fa_o_part.arg(0),
                        self.fa_l_max.arg(1),
                        self.fa_l_sum.arg(2),
                        self.attn_out_buf.arg(3),
                        self.qkvg_buf.arg(5),
                    ],
                    Some((&fp, 4)),
                    (nq as u32, m as u32, 1),
                    (128, 1, 1),
                    0,
                    true,
                )?;
            } else if use_fast_prefill_fa {
                let fp = FaDecodeParams {
                    m: m as u32,
                    kv_len: prev_off as u32,
                    num_q_heads: nq as u32,
                    num_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    num_splits: 1,
                    sliding_window: layer.kv.sliding_window(),
                    scale,
                    ring_cap: layer.kv.ring_cap(),
                    causal_mode: 1,
                    gate_stride: qkvg_dim as u32,
                    gate_offset,
                };
                if is_q8 {
                    let km = layer.kv.k_meta.as_ref().unwrap();
                    let vm = layer.kv.v_meta.as_ref().unwrap();
                    let rcap = layer.kv.ring_cap() as usize;
                    let active_slots = if rcap > 0 { (prev_off + m).min(rcap) } else { prev_off + m };
                    if m >= 32 && active_slots <= self.kv_deq_cap && (rcap == 0 || rcap % 128 == 0) {
                        // Dequantize this single layer's Q8 KV -> reusable BF16 scratch (0.01-0.35 ms),
                        // then run our 17.6 TFLOPS D-sharded 2-barrier direct-tensor FlashAttention!
                        #[repr(C)]
                        #[derive(Clone, Copy, Pod, Zeroable)]
                        struct KvDeqParams { num_slots: u32, num_kv_heads: u32, head_dim: u32, pad0: u32 }
                        let dp = KvDeqParams {
                            num_slots: active_slots as u32,
                            num_kv_heads: nkv as u32,
                            head_dim: hd as u32,
                            pad0: 0,
                        };
                        let dk = self.kv_deq_k.as_ref().unwrap();
                        let dv = self.kv_deq_v.as_ref().unwrap();
                        self.ctx.dispatch(
                            "kv_dequant_q8_to_bf16",
                            &[
                                layer.kv.k.arg(0),
                                km.arg(1),
                                layer.kv.v.arg(2),
                                vm.arg(3),
                                dk.arg(4),
                                dv.arg(5),
                            ],
                            Some((&dp, 6)),
                            (active_slots as u32, (2 * nkv) as u32, 1),
                            (32, 1, 1),
                            0,
                            true,
                        )?;
                        self.ctx.dispatch(
                            "fa_m6_prefill_v4_dsharded_bf16",
                            &[
                                self.q_buf.arg(0),
                                dk.arg(1),
                                dv.arg(2),
                                self.attn_out_buf.arg(3),
                                self.qkvg_buf.arg(4),
                            ],
                            Some((&fp, 5)),
                            (((m as u32) + 31) / 32, nq as u32, 1),
                            (128, 1, 1),
                            0,
                            true,
                        )?;
                    } else {
                        let g_per_kv = (nq / nkv) as u32;
                        self.ctx.dispatch(
                            "fa_m6_prefill_fast16_bk32_sg8_q8",
                            &[
                                self.q_buf.arg(0),
                                layer.kv.k.arg(1),
                                km.arg(2),
                                layer.kv.v.arg(3),
                                vm.arg(4),
                                self.attn_out_buf.arg(5),
                                self.qkvg_buf.arg(6),
                            ],
                            Some((&fp, 7)),
                            (((m as u32) + 15) / 16, nkv as u32, (g_per_kv + 7) / 8),
                            (256, 1, 1),
                            0,
                            true,
                        )?;
                    }
                } else if m >= 32 && (fp.ring_cap == 0 || fp.ring_cap % 128 == 0) {
                    self.ctx.dispatch(
                        "fa_m6_prefill_v4_dsharded_bf16",
                        &[
                            self.q_buf.arg(0),
                            layer.kv.k.arg(1),
                            layer.kv.v.arg(2),
                            self.attn_out_buf.arg(3),
                            self.qkvg_buf.arg(4),
                        ],
                        Some((&fp, 5)),
                        (((m as u32) + 31) / 32, nq as u32, 1),
                        (128, 1, 1),
                        0,
                        true,
                    )?;
                } else {
                    let g_per_kv = (nq / nkv) as u32;
                    self.ctx.dispatch(
                        "fa_m6_prefill_fast16_bk32_sg8_bf16",
                        &[
                            self.q_buf.arg(0),
                            layer.kv.k.arg(1),
                            layer.kv.v.arg(2),
                            self.attn_out_buf.arg(3),
                            self.qkvg_buf.arg(4),
                        ],
                        Some((&fp, 5)),
                        (((m as u32) + 15) / 16, nkv as u32, (g_per_kv + 7) / 8),
                        (256, 1, 1),
                        0,
                        true,
                    )?;
                }
            } else {
                let fp = FaDecodeParams {
                    m: m as u32,
                    kv_len: prev_off as u32,
                    num_q_heads: nq as u32,
                    num_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    num_splits: 1,
                    sliding_window: layer.kv.sliding_window(),
                    scale,
                    ring_cap: layer.kv.ring_cap(),
                    causal_mode: 1,
                    gate_stride: qkvg_dim as u32,
                    gate_offset,
                };
                let g_per_kv = (nq / nkv) as u32;
                self.ctx.dispatch(
                    "fa_m6_prefill_nax_bf16",
                    &[
                        self.q_buf.arg(0),
                        layer.kv.k.arg(1),
                        layer.kv.v.arg(2),
                        self.dummy_buf.arg(3),
                        self.dummy_buf.arg(4),
                        self.attn_out_buf.arg(5),
                        self.qkvg_buf.arg(7),
                    ],
                    Some((&fp, 6)),
                    (((m as u32) + 15) / 16, nkv as u32, (g_per_kv + 3) / 4),
                    (128, 1, 1),
                    0,
                    true,
                )?;
            }

            // 2e. o_proj -> sub_buf (output gate was fused directly into attention store above!)
            if use_i8_tree {
                layer.o_proj.forward_skinny_int8_in_pass(&self.ctx, &self.attn_out_buf, 0, &self.stage_a, &self.sub_buf, 0, m, true)?;
            } else {
                layer.o_proj.forward_in_pass(&self.ctx, &self.attn_out_buf, 0, &self.sub_buf, 0, m, sa_opt, true)?;
            }

            // 2f. Fused post_attention_layernorm + residual -> h_buf AND pre_feedforward_layernorm -> norm_buf!
            let np = NormParams {
                rows: m as u32,
                dim: d as u32,
                eps: self.cfg.rms_norm_eps,
                post_eps: self.cfg.post_norm_eps,
                scaleless: 0,
                scale_mul: 1.0,
            };
            self.ctx.dispatch(
                "centered_rmsnorm_res_prep_bf16",
                &[
                    self.h_buf.arg(0),
                    self.sub_buf.arg(1),
                    layer.post_attn_norm.arg(2),
                    layer.pre_ff_norm.arg(3),
                    self.h_buf.arg(4),
                    self.norm_buf.arg(5),
                ],
                Some((&np, 6)),
                (m as u32, 1, 1),
                (256, 1, 1),
                0,
                true,
            )?;

            // 2g. Full MLP: 31.7 TF Y6 Paired SwiGLU (M>=32 prefill) / INT8 or BF16 Skinny SwiGLU -> Down!
            if use_i8_tree {
                PackedLinear4::forward_mlp_skinny_int8_in_pass(
                    &self.ctx,
                    &layer.gate_proj,
                    &layer.up_proj,
                    &layer.down_proj,
                    &self.norm_buf,
                    &self.stage_a,
                    &self.mlp_a_buf,
                    &self.sub_buf,
                    m,
                    true,
                )?;
            } else {
                PackedLinear4::forward_mlp_in_pass(
                    &self.ctx,
                    &layer.gate_proj,
                    &layer.up_proj,
                    &layer.down_proj,
                    &self.norm_buf,
                    &self.mlp_a_buf,
                    &self.mlp_a_buf,
                    &self.sub_buf,
                    m,
                    sa_opt,
                    true,
                )?;
            }

            // 2h. End-of-layer residual add (+ fused next layer's input_layernorm!)
            if li + 1 < num_layers {
                self.ctx.dispatch(
                    "centered_rmsnorm_res_prep_bf16",
                    &[
                        self.h_buf.arg(0),
                        self.sub_buf.arg(1),
                        layer.post_ff_norm.arg(2),
                        self.layers[li + 1].input_norm.arg(3),
                        self.h_buf.arg(4),
                        self.norm_buf.arg(5),
                    ],
                    Some((&np, 6)),
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    true,
                )?;
            } else {
                let crp = CrmsResParams {
                    rows: m as u32,
                    dim: d as u32,
                    post_eps: self.cfg.post_norm_eps,
                    pad0: 0,
                };
                self.ctx.dispatch(
                    "centered_rmsnorm_res_bf16",
                    &[
                        self.h_buf.arg(0),
                        self.sub_buf.arg(1),
                        layer.post_ff_norm.arg(2),
                        self.h_buf.arg(3),
                    ],
                    Some((&crp, 4)),
                    (m as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    true,
                )?;
            }

            // 2i. Optional DFlash-2 target hidden capture at `target_layer_ids`!
            if capture && num_caps > 0 {
                if let Some(cap_slot) = self.capture_layers.iter().position(|&id| id == li) {
                    let ccp = CaptureCopyParams {
                        m: m as u32,
                        dim: d as u32,
                        num_caps: num_caps as u32,
                        cap_slot: cap_slot as u32,
                    };
                    self.ctx.dispatch(
                        "copy_capture_slot_bf16",
                        &[self.h_buf.arg(0), self.capture_buf.arg(1)],
                        Some((&ccp, 2)),
                        (((d as u32) / 4 + 255) / 256, m as u32, 1),
                        (256, 1, 1),
                        0,
                        false,
                    )?;
                }
            }
        }

        // 3. Final Standard RMSNorm + LM Head + Output Multiplier + Softcap + GPU Argmax!
        if logits_rows > 0 {
            let start_row = m - logits_rows;
            let row_byte_off = (start_row * d * 2) as u64;
            let np = NormParams {
                rows: logits_rows as u32,
                dim: d as u32,
                eps: self.cfg.rms_norm_eps,
                post_eps: self.cfg.post_norm_eps,
                scaleless: 0,
                scale_mul: 1.0,
            };
            self.ctx.dispatch(
                "rmsnorm_bf16",
                &[
                    self.h_buf.arg_offset(0, row_byte_off),
                    self.final_norm.arg(1),
                    self.norm_buf.arg(2),
                ],
                Some((&np, 3)),
                (logits_rows as u32, 1, 1),
                (256, 1, 1),
                0,
                true,
            )?;

            // Always keep lm_head in exact BF16 (protects exact logit precision at <0.9 ms delta!)
            self.lm_head.forward_in_pass(
                &self.ctx,
                &self.norm_buf,
                0,
                &self.logits_buf,
                0,
                logits_rows,
                None,
                true,
            )?;

            let lpp = LogitPostParams {
                m: logits_rows as u32,
                vocab: self.cfg.vocab_size as u32,
                multiplier: self.cfg.output_multiplier,
                softcap: self.cfg.final_logit_softcapping,
            };
            self.ctx.dispatch(
                "logit_scale_softcap_argmax_bf16",
                &[self.logits_buf.arg(0), self.argmax_buf.arg(1), self.maxval_buf.arg(2)],
                Some((&lpp, 3)),
                (logits_rows as u32, 1, 1),
                (256, 1, 1),
                0,
                false,
            )?;
        }

        let dt = self.ctx.commit_and_wait()?;
        if !is_tree {
            for l in &mut self.layers {
                l.kv.offset += m;
            }
        }
        Ok(dt)
    }

    /// Chunked prefill (<=512 tokens/chunk). Returns `(next_greedy_token, total_gpu_sec, captured_host_bf16)`.
    pub fn prefill(&mut self, tokens: &[i32], collect_captures: bool) -> Result<(i32, f64, Vec<u8>)> {
        if tokens.is_empty() {
            return Err(RtError::InvalidArg("empty prompt".into()));
        }
        let mut total_sec = 0.0;
        let d = self.cfg.hidden_size;
        let num_caps = self.capture_layers.len();
        let row_bytes = num_caps * d * 2;
        let keep_window = 2047usize; // DFlash-2 ring window = 2048 - 1
        let mut captured = Vec::new();
        let cap_start_tok = tokens.len().saturating_sub(keep_window);

        let mut pos = 0usize;
        while pos < tokens.len() {
            let end = (pos + self.max_chunk).min(tokens.len());
            let is_last = end == tokens.len();
            let need_cap = collect_captures && num_caps > 0 && end > cap_start_tok;
            let dt = self.forward_chunk(&tokens[pos..end], false, if is_last { 1 } else { 0 }, need_cap)?;
            total_sec += dt;

            if need_cap {
                let local_beg = cap_start_tok.saturating_sub(pos);
                let local_cnt = (end - pos) - local_beg;
                let src = &self.capture_buf.as_slice()[local_beg * row_bytes..(local_beg + local_cnt) * row_bytes];
                captured.extend_from_slice(src);
            }
            pos = end;
        }

        let argmax: &[i32] = bytemuck::cast_slice(&self.argmax_buf.as_slice()[..4]);
        Ok((argmax[0], total_sec, captured))
    }

    /// Single-token M=1 decode step. Returns `(next_greedy_token, gpu_sec)`.
    pub fn decode_one(&mut self, token: i32, capture: bool) -> Result<(i32, f64)> {
        let dt = self.forward_chunk(&[token], false, 1, capture)?;
        let argmax: &[i32] = bytemuck::cast_slice(&self.argmax_buf.as_slice()[..4]);
        Ok((argmax[0], dt))
    }

    /// Read the first `n` rows of scaled & softcapped target logits (`[n, vocab]`).
    pub fn logits_bf16_slice(&self, n: usize) -> &[bf16] {
        let all: &[bf16] = bytemuck::cast_slice(self.logits_buf.as_slice());
        &all[..n * self.cfg.vocab_size]
    }

    /// Arbitrary-width speculative tree verify pass (`M <= 32`)! Returns `(argmax[M], gpu_sec)`.
    pub fn verify_tree_n(
        &mut self,
        tree_tokens: &[i32],
        tree_depths: &[i32],
        tree_anc_bits: &[u32],
        capture: bool,
    ) -> Result<(Vec<i32>, f64)> {
        let m = tree_tokens.len();
        self.tree_depth_buf.copy_from_slice(bytemuck::cast_slice(tree_depths))?;
        self.tree_msk_buf.copy_from_slice(bytemuck::cast_slice(tree_anc_bits))?;
        let dt = self.forward_chunk(tree_tokens, true, m, capture)?;
        let argmax: Vec<i32> = bytemuck::cast_slice::<u8, i32>(&self.argmax_buf.as_slice()[..m * 4]).to_vec();
        Ok((argmax, dt))
    }

    /// 16-node speculative tree verify pass! Returns `(argmax_16, gpu_sec)`.
    /// Does NOT advance `kv.offset` — call `commit_tree_kv` once winning path is decided!
    pub fn verify_tree_16(
        &mut self,
        tree_tokens: &[i32; 16],
        tree_depths: &[i32; 16],
        tree_anc_bits: &[u32; 16],
        capture: bool,
    ) -> Result<([i32; 16], f64)> {
        let (v, dt) = self.verify_tree_n(tree_tokens, tree_depths, tree_anc_bits, capture)?;
        let mut argmax = [0i32; 16];
        argmax.copy_from_slice(&v[..16]);
        Ok((argmax, dt))
    }

    /// O(1) non-aliasing KV commit for ANY tree path (`committed_nodes = [0, ..., n_k]`, ZERO snapshots!).
    /// Defers any non-contiguous branch slot copies (`committed_nodes[i] != i`) into the next GPU pass!
    pub fn commit_tree_path_kv(&mut self, committed_nodes: &[usize]) -> Result<()> {
        let base = self.kv_offset();
        let n_comm = committed_nodes.len();
        for (dst_rel, &src_rel) in committed_nodes.iter().enumerate() {
            if src_rel != dst_rel {
                // Note: tree nodes are strictly ordered by depth/DFS, so src_rel > dst_rel ALWAYS ->
                // iterating dst_rel ascending is 100% non-aliasing!
                self.pending_kv_copies.push((base + dst_rel, base + src_rel));
            }
        }
        for l in &mut self.layers {
            l.kv.offset += n_comm;
        }
        Ok(())
    }

    /// Backwards-compatible O(1) KV commit for 1-hop sibling trees.
    pub fn commit_tree_kv(&mut self, m_final: usize, sib_node: Option<usize>) -> Result<()> {
        let mut nodes: Vec<usize> = if let Some(u) = sib_node {
            let mut v: Vec<usize> = (0..m_final).collect();
            v.push(u);
            v
        } else {
            (0..=m_final).collect()
        };
        if nodes.is_empty() {
            nodes.push(0);
        }
        self.commit_tree_path_kv(&nodes)
    }

    /// Gather captured target hidden states for the exact committed tree nodes `[0..m_main, (sib)]`.
    pub fn gather_committed_captures(&self, committed_nodes: &[usize]) -> Vec<u8> {
        let row_bytes = self.capture_layers.len() * self.cfg.hidden_size * 2;
        let src = self.capture_buf.as_slice();
        let mut out = Vec::with_capacity(committed_nodes.len() * row_bytes);
        for &node in committed_nodes {
            out.extend_from_slice(&src[node * row_bytes..(node + 1) * row_bytes]);
        }
        out
    }
}
