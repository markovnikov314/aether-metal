//! Zero-Snapshot Rotating & Linear KV Cache Layers (Affine-8 Q8 & BF16).
//!
//! - Affine-8 (`KvPrecision::Q8`, default): stores `uint8[cap, nkv, head_dim]` + packed
//!   `half2(scale, min)[cap, nkv]` (`132 B` per 128-dim head vector vs `256 B` in BF16 —
//!   `1.94x` less KV VRAM, DRAM bandwidth, and RadixAttention cache storage).
//! - BF16 (`KvPrecision::Bf16`): full 16-bit lossless bfloat16 KV cache.
//!
//! For sliding-window layers, allocating `ring_cap = sliding_window + 512` (`2560`) guarantees
//! chunked prefill and speculative tree writes NEVER alias active prefix tokens.

use crate::{GpuBuffer, MetalContext, Result, RtError};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvCopySlotParams {
    src_slot: u32,
    dst_slot: u32,
    num_kv_heads: u32,
    head_dim: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvPrecision {
    #[default]
    Q8,
    Bf16,
}

impl KvPrecision {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "q8" | "8" | "int8" | "u8" | "affine8" | "affine-8" | "8bit" | "8-bit" => Ok(Self::Q8),
            "bf16" | "16" | "f16" | "16bit" | "16-bit" => Ok(Self::Bf16),
            other => Err(RtError::InvalidArg(format!(
                "unsupported --kv-cache '{other}': expected q8 (8) or bf16"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q8 => "q8",
            Self::Bf16 => "bf16",
        }
    }

    pub fn fingerprint_tag(self) -> usize {
        match self {
            Self::Q8 => 8,
            Self::Bf16 => 16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    /// Rotating ring buffer in BF16.
    RotatingBf16 { sliding_window: usize, ring_cap: usize },
    /// Linear grow-up-to-max_seq BF16 KV cache.
    LinearBf16 { max_seq: usize },
    /// Rotating ring buffer in Affine-8 Q8 (`uchar` codes + `half2(scale, min)` metadata).
    RotatingQ8 { sliding_window: usize, ring_cap: usize },
    /// Linear grow-up-to-max_seq Affine-8 Q8 KV cache.
    LinearQ8 { max_seq: usize },
}

pub struct KvCacheLayer {
    pub k: GpuBuffer,
    pub v: GpuBuffer,
    /// Packed `half2(scale, min)` `[cap, num_kv_heads]` metadata for Affine-8 Q8 layers (`None` for BF16).
    pub k_meta: Option<GpuBuffer>,
    pub v_meta: Option<GpuBuffer>,
    pub mode: KvMode,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Logical token count currently committed in this cache.
    pub offset: usize,
}

impl KvCacheLayer {
    pub fn new(
        ctx: &MetalContext,
        mode: KvMode,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let (cap, is_q8) = match mode {
            KvMode::RotatingBf16 { ring_cap, .. } => (ring_cap, false),
            KvMode::LinearBf16 { max_seq } => (max_seq, false),
            KvMode::RotatingQ8 { ring_cap, .. } => (ring_cap, true),
            KvMode::LinearQ8 { max_seq } => (max_seq, true),
        };
        let elem_bytes = if is_q8 { 1usize } else { 2usize };
        let data_bytes = cap
            .checked_mul(num_kv_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .and_then(|v| v.checked_mul(elem_bytes))
            .ok_or_else(|| RtError::InvalidArg("KV cache size overflow".into()))?;
        let k = ctx.alloc_buffer(data_bytes)?;
        let v = ctx.alloc_buffer(data_bytes)?;
        let (k_meta, v_meta) = if is_q8 {
            // 1 half2 (4 bytes) per (slot, kv_head)
            let meta_bytes = cap
                .checked_mul(num_kv_heads)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| RtError::InvalidArg("KV meta size overflow".into()))?;
            (Some(ctx.alloc_buffer(meta_bytes)?), Some(ctx.alloc_buffer(meta_bytes)?))
        } else {
            (None, None)
        };
        Ok(Self { k, v, k_meta, v_meta, mode, num_kv_heads, head_dim, offset: 0 })
    }

    pub fn is_q8(&self) -> bool {
        matches!(self.mode, KvMode::RotatingQ8 { .. } | KvMode::LinearQ8 { .. })
    }

    pub fn data_row_bytes(&self) -> usize {
        self.num_kv_heads * self.head_dim * if self.is_q8() { 1 } else { 2 }
    }

    pub fn meta_row_bytes(&self) -> usize {
        if self.is_q8() { self.num_kv_heads * 4 } else { 0 }
    }

    pub fn ring_cap(&self) -> u32 {
        match self.mode {
            KvMode::RotatingBf16 { ring_cap, .. } | KvMode::RotatingQ8 { ring_cap, .. } => ring_cap as u32,
            KvMode::LinearBf16 { .. } | KvMode::LinearQ8 { .. } => 0,
        }
    }

    pub fn sliding_window(&self) -> u32 {
        match self.mode {
            KvMode::RotatingBf16 { sliding_window, .. } | KvMode::RotatingQ8 { sliding_window, .. } => sliding_window as u32,
            KvMode::LinearBf16 { .. } | KvMode::LinearQ8 { .. } => 0,
        }
    }

    pub fn capacity(&self) -> usize {
        match self.mode {
            KvMode::RotatingBf16 { ring_cap, .. } | KvMode::RotatingQ8 { ring_cap, .. } => ring_cap,
            KvMode::LinearBf16 { max_seq } | KvMode::LinearQ8 { max_seq } => max_seq,
        }
    }

    pub fn reset(&mut self) {
        self.offset = 0;
    }

    /// Commit speculative tree verification result in O(1) with ZERO snapshots!
    pub fn commit_tree_in_pass(
        &mut self,
        ctx: &MetalContext,
        m_final: usize,
        sib_node: Option<usize>,
    ) -> Result<()> {
        if let Some(u) = sib_node
            && u != m_final
        {
            let rcap = self.ring_cap() as usize;
            let src = if rcap > 0 { (self.offset + u) % rcap } else { self.offset + u };
            let dst = if rcap > 0 { (self.offset + m_final) % rcap } else { self.offset + m_final };
            let cp = KvCopySlotParams {
                src_slot: src as u32,
                dst_slot: dst as u32,
                num_kv_heads: self.num_kv_heads as u32,
                head_dim: self.head_dim as u32,
            };
            let total = (self.num_kv_heads * self.head_dim) as u32;
            if self.is_q8() {
                let km = self.k_meta.as_ref().unwrap();
                let vm = self.v_meta.as_ref().unwrap();
                ctx.dispatch(
                    "kv_copy_slot_q8",
                    &[self.k.arg(0), km.arg(1), self.v.arg(2), vm.arg(3)],
                    Some((&cp, 4)),
                    (total.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    false,
                )?;
            } else {
                ctx.dispatch(
                    "kv_copy_slot_bf16",
                    &[self.k.arg(0), self.v.arg(1)],
                    Some((&cp, 2)),
                    (total.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    false,
                )?;
            }
        }
        self.offset += m_final + 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kv_precision_parse_and_default() {
        assert_eq!(KvPrecision::default(), KvPrecision::Q8);
        assert_eq!(KvPrecision::parse("q8").unwrap(), KvPrecision::Q8);
        assert_eq!(KvPrecision::parse("8").unwrap(), KvPrecision::Q8);
        assert_eq!(KvPrecision::parse("affine8").unwrap(), KvPrecision::Q8);
        assert_eq!(KvPrecision::parse("bf16").unwrap(), KvPrecision::Bf16);
        assert_eq!(KvPrecision::parse("16").unwrap(), KvPrecision::Bf16);
        assert!(KvPrecision::parse("invalid").is_err());
    }
}
