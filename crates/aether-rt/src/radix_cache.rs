//! Persistent RadixAttention Prefix Cache (RAM LRU + Content-Addressed NVMe SSD Store).
//!
//! Designed specifically for hybrid Sliding+Global attention + DFlash-2 drafter architectures
//! (Muse-Glimmer-1.5-30B: 13 global layers + 39 rotating 2048-window layers + 5 DFlash-2 ring layers):
//!   - Block granularity: `BLOCK_TOKENS = 64` (exact divisor of `ring_cap = 2560`, so every
//!     block in both linear and rotating caches is 100% contiguous with zero mid-block wrap!).
//!   - Prefix trie nodes are keyed by `(parent_hash, tokens[64])` with 128-bit chained FNV-1a
//!     hashes + exact 64-token verification (zero hash-collision risk!).
//!   - Selective sliding/drafter restoration: for a cached prefix of length `P`, restores ALL
//!     `P/64` global blocks (`13 KiB/tok`) but ONLY the last `<= 2048` tokens (`<= 32` blocks)
//!     of sliding-window & DFlash-2 KV (`59 KiB/tok`), skipping dead historical ring slots both
//!     in memory copies and in NVMe SSD file seeks!
//!   - Optional persistent SSD directory (`<hash>.akv` files) survives process restarts with
//!     automatic LRU disk budget eviction.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

pub const BLOCK_TOKENS: usize = 64;
const DISK_MAGIC: &[u8; 8] = b"AETHRKV1";
const HEADER_BYTES: usize = 8 + 16 + 16 + (BLOCK_TOKENS * 4) + 4 + 4 + 4; // 308 bytes
const MAX_DISK_BLOCK_BYTES: usize = 64 * 1024 * 1024; // 64 MiB anti-OOM cap per block file

/// Deterministic 128-bit FNV-1a chain hash (zero external deps, fast, collision-checked by exact tokens).
pub fn fnv128_chain(seed: u128, bytes: &[u8]) -> u128 {
    const PRIME: u128 = 0x00000000_01000000_00000000_0000013B;
    let mut h = seed;
    for &b in bytes {
        h ^= b as u128;
        h = h.wrapping_mul(PRIME);
    }
    h
}

pub fn block_hash(parent_hash: u128, tokens: &[i32; BLOCK_TOKENS]) -> u128 {
    let mut bytes = [0u8; BLOCK_TOKENS * 4];
    for (i, &t) in tokens.iter().enumerate() {
        bytes[i * 4..(i + 1) * 4].copy_from_slice(&t.to_le_bytes());
    }
    fnv128_chain(parent_hash, &bytes)
}

/// Fingerprint tying cached KV blocks strictly to a specific model, drafter, and KV precision.
#[allow(clippy::too_many_arguments)]
pub fn model_fingerprint(
    num_layers: usize,
    num_global: usize,
    num_sliding: usize,
    hidden_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    dflash_layers: usize,
    dflash_kv_heads: usize,
    kv_precision_tag: usize,
) -> u128 {
    const OFFSET: u128 = 0x6C62272E_07BB0142_62B82175_6295C58D;
    let mut buf = Vec::with_capacity(10 * 8);
    for v in [
        num_layers, num_global, num_sliding, hidden_size, num_kv_heads,
        head_dim, sliding_window, dflash_layers, dflash_kv_heads, kv_precision_tag,
    ] {
        buf.extend_from_slice(&(v as u64).to_le_bytes());
    }
    fnv128_chain(OFFSET, &buf)
}

#[derive(Clone)]
pub struct KvBlockPayload {
    pub global_kv: Vec<u8>,
    pub sliding_kv: Vec<u8>,
    pub dflash_kv: Vec<u8>,
}

impl KvBlockPayload {
    pub fn byte_len(&self) -> usize {
        self.global_kv.len() + self.sliding_kv.len() + self.dflash_kv.len()
    }
}

struct RadixEntry {
    parent_hash: u128,
    tokens: [i32; BLOCK_TOKENS],
    ram_payload: Option<KvBlockPayload>,
    on_disk: bool,
    disk_bytes: usize,
}

#[derive(Debug, Clone, Default)]
pub struct RadixCacheStats {
    pub ram_blocks: usize,
    pub disk_blocks: usize,
    pub ram_bytes: usize,
    pub disk_bytes: usize,
    pub total_hits: usize,
    pub total_matched_tokens: usize,
    pub ram_block_reads: usize,
    pub disk_block_reads: usize,
    pub block_inserts: usize,
}

pub struct RadixPrefixCache {
    root_hash: u128,
    sliding_window: usize,
    entries: HashMap<u128, RadixEntry>,
    /// LRU order of hashes currently resident in RAM (front = oldest, back = most recent).
    ram_lru: VecDeque<u128>,
    /// LRU order of hashes persisted on disk.
    disk_lru: VecDeque<u128>,
    ram_bytes: usize,
    ram_budget: usize,
    disk_dir: Option<PathBuf>,
    disk_bytes: usize,
    disk_budget: usize,
    pub stats: RadixCacheStats,
}

impl RadixPrefixCache {
    pub fn new(
        root_hash: u128,
        sliding_window: usize,
        ram_budget_bytes: usize,
        disk_dir: Option<PathBuf>,
        disk_budget_bytes: usize,
    ) -> std::io::Result<Self> {
        let mut cache = Self {
            root_hash,
            sliding_window,
            entries: HashMap::new(),
            ram_lru: VecDeque::new(),
            disk_lru: VecDeque::new(),
            ram_bytes: 0,
            ram_budget: ram_budget_bytes,
            disk_dir: disk_dir.clone(),
            disk_bytes: 0,
            disk_budget: disk_budget_bytes,
            stats: RadixCacheStats::default(),
        };
        if let Some(dir) = disk_dir {
            fs::create_dir_all(&dir)?;
            cache.scan_disk_dir(&dir)?;
        }
        Ok(cache)
    }

    pub fn root_hash(&self) -> u128 {
        self.root_hash
    }

    fn block_path(&self, hash: u128) -> Option<PathBuf> {
        self.disk_dir.as_ref().map(|d| d.join(format!("{hash:032x}.akv")))
    }

    /// Scan persistent SSD directory at startup to rebuild the Radix Trie index without reading KV payloads!
    fn scan_disk_dir(&mut self, dir: &Path) -> std::io::Result<()> {
        let mut discovered: Vec<(std::time::SystemTime, u128, u128, [i32; BLOCK_TOKENS], usize)> = Vec::new();
        for ent in fs::read_dir(dir)? {
            let ent = ent?;
            let path = ent.path();
            if path.extension().and_then(|s| s.to_str()) != Some("akv") {
                continue;
            }
            let meta = match ent.metadata() {
                Ok(m) if m.is_file() && m.len() >= HEADER_BYTES as u64 => m,
                _ => continue,
            };
            let mut f = match File::open(&path) {
                Ok(f) => f,
                Err(_) => continue,
            };
            let mut hdr = [0u8; HEADER_BYTES];
            if f.read_exact(&mut hdr).is_err() || &hdr[0..8] != DISK_MAGIC {
                continue;
            }
            let parent_hash = u128::from_le_bytes(hdr[8..24].try_into().unwrap());
            let hash = u128::from_le_bytes(hdr[24..40].try_into().unwrap());
            let mut tokens = [0i32; BLOCK_TOKENS];
            for i in 0..BLOCK_TOKENS {
                let off = 40 + i * 4;
                tokens[i] = i32::from_le_bytes(hdr[off..off + 4].try_into().unwrap());
            }
            if block_hash(parent_hash, &tokens) != hash {
                continue; // corrupt file guard
            }
            let g_off = 40 + BLOCK_TOKENS * 4;
            let g_len = u32::from_le_bytes(hdr[g_off..g_off + 4].try_into().unwrap()) as u64;
            let s_len = u32::from_le_bytes(hdr[g_off + 4..g_off + 8].try_into().unwrap()) as u64;
            let d_len = u32::from_le_bytes(hdr[g_off + 8..g_off + 12].try_into().unwrap()) as u64;
            let expected_len = (HEADER_BYTES as u64)
                .saturating_add(g_len)
                .saturating_add(s_len)
                .saturating_add(d_len);
            if expected_len != meta.len() || expected_len > MAX_DISK_BLOCK_BYTES as u64 {
                continue; // truncated or oversized block file guard
            }
            let mtime = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            discovered.push((mtime, hash, parent_hash, tokens, meta.len() as usize));
        }
        // Oldest first so LRU evicts oldest entries first
        discovered.sort_by_key(|x| x.0);
        for (_, hash, parent_hash, tokens, fbytes) in discovered {
            self.entries.insert(hash, RadixEntry {
                parent_hash,
                tokens,
                ram_payload: None,
                on_disk: true,
                disk_bytes: fbytes,
            });
            self.disk_lru.push_back(hash);
            self.disk_bytes = self.disk_bytes.saturating_add(fbytes);
        }
        self.evict_disk_if_needed();
        self.sync_stats();
        Ok(())
    }

    fn touch_ram(&mut self, hash: u128) {
        if let Some(pos) = self.ram_lru.iter().position(|&h| h == hash) {
            self.ram_lru.remove(pos);
        }
        self.ram_lru.push_back(hash);
    }

    fn touch_disk(&mut self, hash: u128) {
        if let Some(pos) = self.disk_lru.iter().position(|&h| h == hash) {
            self.disk_lru.remove(pos);
        }
        self.disk_lru.push_back(hash);
    }

    fn evict_ram_if_needed(&mut self) {
        if self.ram_bytes <= self.ram_budget {
            return;
        }
        // Pass 1: Global-Only RAM Compression (5.5x more prefix capacity in the SAME RAM budget!).
        // Strip sliding_kv & dflash_kv (~3.78 MiB/block) from older RAM blocks outside the active
        // trailing window, retaining their global_kv (~0.83 MiB/block) so 32K-128K prefixes never
        // evict their own root!
        let keep_tail = ((self.sliding_window + BLOCK_TOKENS - 1) / BLOCK_TOKENS) + 4;
        let scan_end = self.ram_lru.len().saturating_sub(keep_tail);
        for idx in 0..scan_end {
            if self.ram_bytes <= self.ram_budget {
                return;
            }
            let h = self.ram_lru[idx];
            if let Some(e) = self.entries.get_mut(&h) {
                if let Some(p) = e.ram_payload.as_mut() {
                    let drop_sz = p.sliding_kv.len() + p.dflash_kv.len();
                    if drop_sz > 0 {
                        p.sliding_kv.clear();
                        p.sliding_kv.shrink_to_fit();
                        p.dflash_kv.clear();
                        p.dflash_kv.shrink_to_fit();
                        self.ram_bytes = self.ram_bytes.saturating_sub(drop_sz);
                    }
                }
            }
        }
        // Pass 2: Leaf-First LRU Eviction (never orphan an active prefix root while leaves exist!).
        while self.ram_bytes > self.ram_budget && !self.ram_lru.is_empty() {
            let mut has_child: HashMap<u128, usize> = HashMap::new();
            for e in self.entries.values() {
                if e.ram_payload.is_some() || e.on_disk {
                    *has_child.entry(e.parent_hash).or_insert(0) += 1;
                }
            }
            let victim_pos = self.ram_lru.iter().position(|h| *has_child.get(h).unwrap_or(&0) == 0).unwrap_or(0);
            let old = self.ram_lru.remove(victim_pos).unwrap();
            let mut drop_entry = false;
            if let Some(e) = self.entries.get_mut(&old) {
                if let Some(p) = e.ram_payload.take() {
                    self.ram_bytes = self.ram_bytes.saturating_sub(p.byte_len());
                }
                if !e.on_disk {
                    drop_entry = true;
                }
            }
            if drop_entry {
                self.entries.remove(&old);
            }
        }
    }

    fn evict_disk_if_needed(&mut self) {
        if self.disk_dir.is_none() {
            return;
        }
        while self.disk_bytes > self.disk_budget {
            let Some(old) = self.disk_lru.pop_front() else { break };
            if let Some(path) = self.block_path(old) {
                let _ = fs::remove_file(path);
            }
            let mut drop_entry = false;
            if let Some(e) = self.entries.get_mut(&old) {
                self.disk_bytes = self.disk_bytes.saturating_sub(e.disk_bytes);
                e.on_disk = false;
                e.disk_bytes = 0;
                if e.ram_payload.is_none() {
                    drop_entry = true;
                }
            }
            if drop_entry {
                self.entries.remove(&old);
            }
        }
    }

    fn sync_stats(&mut self) {
        self.stats.ram_blocks = self.ram_lru.len();
        self.stats.disk_blocks = self.disk_lru.len();
        self.stats.ram_bytes = self.ram_bytes;
        self.stats.disk_bytes = self.disk_bytes;
    }

    fn write_block_to_disk(&self, hash: u128, parent_hash: u128, tokens: &[i32; BLOCK_TOKENS], payload: &KvBlockPayload) -> std::io::Result<usize> {
        let Some(path) = self.block_path(hash) else { return Ok(0); };
        let g_len = u32::try_from(payload.global_kv.len())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "global_kv exceeds u32"))?;
        let s_len = u32::try_from(payload.sliding_kv.len())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "sliding_kv exceeds u32"))?;
        let d_len = u32::try_from(payload.dflash_kv.len())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "dflash_kv exceeds u32"))?;
        let total = HEADER_BYTES
            .checked_add(payload.byte_len())
            .filter(|&n| n <= MAX_DISK_BLOCK_BYTES)
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "block exceeds cap"))?;

        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        opts.mode(0o600);
        let mut f = opts.open(&tmp)?;
        let mut hdr = [0u8; HEADER_BYTES];
        hdr[0..8].copy_from_slice(DISK_MAGIC);
        hdr[8..24].copy_from_slice(&parent_hash.to_le_bytes());
        hdr[24..40].copy_from_slice(&hash.to_le_bytes());
        for (i, &t) in tokens.iter().enumerate() {
            let off = 40 + i * 4;
            hdr[off..off + 4].copy_from_slice(&t.to_le_bytes());
        }
        let g_off = 40 + BLOCK_TOKENS * 4;
        hdr[g_off..g_off + 4].copy_from_slice(&g_len.to_le_bytes());
        hdr[g_off + 4..g_off + 8].copy_from_slice(&s_len.to_le_bytes());
        hdr[g_off + 8..g_off + 12].copy_from_slice(&d_len.to_le_bytes());
        f.write_all(&hdr)?;
        f.write_all(&payload.global_kv)?;
        f.write_all(&payload.sliding_kv)?;
        f.write_all(&payload.dflash_kv)?;
        f.flush()?;
        drop(f);
        fs::rename(&tmp, &path)?;
        Ok(total)
    }

    /// Read a block from SSD. When `need_window_kv == false` (blocks older than `P - sliding_window`),
    /// reads ONLY `global_kv` (`0.83 MiB` instead of `4.61 MiB` -> 5.5x less NVMe I/O!).
    fn read_block_from_disk(&self, hash: u128, need_window_kv: bool) -> std::io::Result<KvBlockPayload> {
        let path = self.block_path(hash).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "no disk_dir"))?;
        let mut f = File::open(path)?;
        let file_len = f.metadata()?.len();
        if file_len < HEADER_BYTES as u64 || file_len > MAX_DISK_BLOCK_BYTES as u64 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid block file size"));
        }
        let mut hdr = [0u8; HEADER_BYTES];
        f.read_exact(&mut hdr)?;
        if &hdr[0..8] != DISK_MAGIC {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad magic"));
        }
        let parent_hash = u128::from_le_bytes(hdr[8..24].try_into().unwrap());
        let file_hash = u128::from_le_bytes(hdr[24..40].try_into().unwrap());
        let mut tokens = [0i32; BLOCK_TOKENS];
        for i in 0..BLOCK_TOKENS {
            let off = 40 + i * 4;
            tokens[i] = i32::from_le_bytes(hdr[off..off + 4].try_into().unwrap());
        }
        if file_hash != hash || block_hash(parent_hash, &tokens) != hash {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "corrupt block hash"));
        }
        let g_off = 40 + BLOCK_TOKENS * 4;
        let g_len = u32::from_le_bytes(hdr[g_off..g_off + 4].try_into().unwrap()) as usize;
        let s_len = u32::from_le_bytes(hdr[g_off + 4..g_off + 8].try_into().unwrap()) as usize;
        let d_len = u32::from_le_bytes(hdr[g_off + 8..g_off + 12].try_into().unwrap()) as usize;
        let expected_len = (HEADER_BYTES as u64)
            .saturating_add(g_len as u64)
            .saturating_add(s_len as u64)
            .saturating_add(d_len as u64);
        if expected_len != file_len {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "block section length mismatch"));
        }

        let mut global_kv = vec![0u8; g_len];
        f.read_exact(&mut global_kv)?;
        if !need_window_kv {
            let _ = f.seek(SeekFrom::Current((s_len + d_len) as i64));
            return Ok(KvBlockPayload { global_kv, sliding_kv: Vec::new(), dflash_kv: Vec::new() });
        }
        let mut sliding_kv = vec![0u8; s_len];
        f.read_exact(&mut sliding_kv)?;
        let mut dflash_kv = vec![0u8; d_len];
        f.read_exact(&mut dflash_kv)?;
        Ok(KvBlockPayload { global_kv, sliding_kv, dflash_kv })
    }

    /// Find the longest cached block-aligned prefix of `prompt_ids` strictly shorter than `prompt_ids.len()`
    /// (always leaves `>= 1` suffix token so the target model produces the next-token logits!).
    /// Returns the chain of block hashes `(block_idx = 0..k)` from root to deepest match.
    pub fn match_prefix(&self, prompt_ids: &[i32]) -> Vec<u128> {
        if prompt_ids.len() <= BLOCK_TOKENS {
            return Vec::new();
        }
        // Leave at least 1 token uncached so forward pass always emits logits for the final prompt token!
        let max_blocks = (prompt_ids.len() - 1) / BLOCK_TOKENS;
        let mut matched = Vec::with_capacity(max_blocks);
        let mut parent = self.root_hash;
        for b in 0..max_blocks {
            let mut toks = [0i32; BLOCK_TOKENS];
            toks.copy_from_slice(&prompt_ids[b * BLOCK_TOKENS..(b + 1) * BLOCK_TOKENS]);
            let h = block_hash(parent, &toks);
            let Some(ent) = self.entries.get(&h) else { break };
            if ent.parent_hash != parent || ent.tokens != toks {
                break; // exact token verification (zero hash collision risk)
            }
            if ent.ram_payload.is_none() && !ent.on_disk {
                break;
            }
            matched.push(h);
            parent = h;
        }
        // Guarantee every block inside the trailing sliding window has window KV restorable (RAM or SSD).
        let window_blocks = (self.sliding_window + BLOCK_TOKENS - 1) / BLOCK_TOKENS;
        while !matched.is_empty() {
            let win_start = matched.len().saturating_sub(window_blocks);
            let tail_ok = matched[win_start..].iter().all(|h| {
                self.entries.get(h).map(|e| {
                    e.on_disk || e.ram_payload.as_ref().map(|p| !p.sliding_kv.is_empty()).unwrap_or(false)
                }).unwrap_or(false)
            });
            if tail_ok {
                break;
            }
            matched.pop();
        }
        matched
    }

    /// Load matched blocks for restoration into the live KV caches!
    /// Calls `on_block(block_idx, global_kv, opt_sliding_kv, opt_dflash_kv)` for every block `0..k`.
    /// Blocks older than `k * 64 - sliding_window` pass `None` for sliding/dflash (zero wasted I/O!).
    pub fn restore_blocks<F>(&mut self, matched_hashes: &[u128], mut on_block: F) -> std::io::Result<usize>
    where
        F: FnMut(usize, &[u8], Option<&[u8]>, Option<&[u8]>) -> std::io::Result<()>,
    {
        let n_blocks = matched_hashes.len();
        if n_blocks == 0 {
            return Ok(0);
        }
        let window_blocks = (self.sliding_window + BLOCK_TOKENS - 1) / BLOCK_TOKENS;
        let win_start_block = n_blocks.saturating_sub(window_blocks);

        for (b, &h) in matched_hashes.iter().enumerate() {
            let need_win = b >= win_start_block;
            let ram_ready = self.entries.get(&h).and_then(|e| e.ram_payload.as_ref()).map(|p| {
                !need_win || !p.sliding_kv.is_empty()
            }).unwrap_or(false);
            if ram_ready {
                self.touch_ram(h);
                self.stats.ram_block_reads += 1;
                let p = self.entries.get(&h).unwrap().ram_payload.as_ref().unwrap();
                let sl = if need_win { Some(p.sliding_kv.as_slice()) } else { None };
                let df = if need_win && !p.dflash_kv.is_empty() { Some(p.dflash_kv.as_slice()) } else { None };
                on_block(b, &p.global_kv, sl, df)?;
            } else {
                let p = self.read_block_from_disk(h, need_win)?;
                self.touch_disk(h);
                self.stats.disk_block_reads += 1;
                let sl = if need_win { Some(p.sliding_kv.as_slice()) } else { None };
                let df = if need_win && !p.dflash_kv.is_empty() { Some(p.dflash_kv.as_slice()) } else { None };
                on_block(b, &p.global_kv, sl, df)?;
                // Promote full window blocks back into RAM LRU if budget allows!
                if need_win && p.byte_len() <= self.ram_budget {
                    let sz = p.byte_len();
                    if let Some(e) = self.entries.get_mut(&h) {
                        e.ram_payload = Some(p);
                        self.ram_bytes = self.ram_bytes.saturating_add(sz);
                    }
                    self.touch_ram(h);
                    self.evict_ram_if_needed();
                }
            }
        }
        self.stats.total_hits += 1;
        self.stats.total_matched_tokens += n_blocks * BLOCK_TOKENS;
        self.sync_stats();
        Ok(n_blocks * BLOCK_TOKENS)
    }

    /// Insert a newly computed 64-token KV block under `parent_hash`, returning its chained `hash`.
    pub fn insert_block(
        &mut self,
        parent_hash: u128,
        tokens: &[i32; BLOCK_TOKENS],
        payload: KvBlockPayload,
    ) -> std::io::Result<u128> {
        let h = block_hash(parent_hash, tokens);
        if let Some(e) = self.entries.get(&h) {
            if e.ram_payload.is_some() && (self.disk_dir.is_none() || e.on_disk) {
                self.touch_ram(h);
                return Ok(h);
            }
        }

        let mut on_disk = false;
        let mut disk_bytes = 0usize;
        if self.disk_dir.is_some() && self.disk_budget > 0 {
            if let Ok(wb) = self.write_block_to_disk(h, parent_hash, tokens, &payload) {
                on_disk = true;
                disk_bytes = wb;
                self.disk_bytes += wb;
                self.touch_disk(h);
            }
        }

        let p_bytes = payload.byte_len();
        let store_ram = p_bytes <= self.ram_budget;
        let old_ram = self.entries.get(&h).and_then(|e| e.ram_payload.as_ref()).map(|p| p.byte_len()).unwrap_or(0);
        let old_disk = self.entries.get(&h).map(|e| e.disk_bytes).unwrap_or(0);
        self.ram_bytes = self.ram_bytes.saturating_sub(old_ram);
        self.disk_bytes = self.disk_bytes.saturating_sub(old_disk);

        self.entries.insert(h, RadixEntry {
            parent_hash,
            tokens: *tokens,
            ram_payload: if store_ram { Some(payload) } else { None },
            on_disk,
            disk_bytes,
        });
        if store_ram {
            self.ram_bytes += p_bytes;
            self.touch_ram(h);
            self.evict_ram_if_needed();
        }
        self.evict_disk_if_needed();
        self.stats.block_inserts += 1;
        self.sync_stats();
        Ok(h)
    }

    /// Compute the chained parent hash after `n_blocks` full blocks of `tokens`.
    pub fn chain_hash_prefix(&self, tokens: &[i32], n_blocks: usize) -> u128 {
        let mut h = self.root_hash;
        for b in 0..n_blocks {
            let mut blk = [0i32; BLOCK_TOKENS];
            blk.copy_from_slice(&tokens[b * BLOCK_TOKENS..(b + 1) * BLOCK_TOKENS]);
            h = block_hash(h, &blk);
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radix_cache_ram_and_persistent_disk() {
        let tmp = std::env::temp_dir().join(format!("aether_radix_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let fp = model_fingerprint(52, 13, 39, 6656, 2, 128, 2048, 5, 8, 8);

        let toks: Vec<i32> = (0..192).collect(); // 3 blocks of 64
        let make_payload = |tag: u8| KvBlockPayload {
            global_kv: vec![tag; 1024],
            sliding_kv: vec![tag.wrapping_add(1); 2048],
            dflash_kv: vec![tag.wrapping_add(2); 512],
        };

        {
            let mut c = RadixPrefixCache::new(fp, 128, 64 * 1024, Some(tmp.clone()), 1024 * 1024).unwrap();
            let mut ph = c.root_hash();
            for b in 0..3 {
                let mut blk = [0i32; BLOCK_TOKENS];
                blk.copy_from_slice(&toks[b * BLOCK_TOKENS..(b + 1) * BLOCK_TOKENS]);
                ph = c.insert_block(ph, &blk, make_payload(b as u8 + 10)).unwrap();
            }
            // Query with 193 tokens (all 3 blocks match, leaving 1 suffix token)
            let mut q = toks.clone();
            q.push(999);
            let m = c.match_prefix(&q);
            assert_eq!(m.len(), 3);

            // Sliding window = 128 (2 blocks) -> block 0 should pass None for sliding/dflash!
            let mut seen = Vec::new();
            let restored = c.restore_blocks(&m, |b, g, s, d| {
                seen.push((b, g[0], s.is_some(), d.is_some()));
                Ok(())
            }).unwrap();
            assert_eq!(restored, 192);
            assert_eq!(seen, vec![(0, 10, false, false), (1, 11, true, true), (2, 12, true, true)]);
        }

        // Re-open fresh cache from disk (simulating full process restart!)
        {
            let mut c2 = RadixPrefixCache::new(fp, 128, 64 * 1024, Some(tmp.clone()), 1024 * 1024).unwrap();
            assert_eq!(c2.stats.disk_blocks, 3);
            let mut q = toks.clone();
            q.push(777);
            let m = c2.match_prefix(&q);
            assert_eq!(m.len(), 3);
            let mut seen = Vec::new();
            c2.restore_blocks(&m, |b, g, s, d| {
                seen.push((b, g[0], s.map(|v| v[0]), d.map(|v| v[0])));
                Ok(())
            }).unwrap();
            assert_eq!(seen, vec![
                (0, 10, None, None),
                (1, 11, Some(12), Some(13)),
                (2, 12, Some(13), Some(14)),
            ]);
            assert_eq!(c2.stats.disk_block_reads, 3);
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_radix_cache_global_compression_preserves_long_prefix() {
        let fp = model_fingerprint(52, 13, 39, 6656, 2, 128, 128, 5, 8, 8);
        // 10 blocks: full payload = 10 * 3584 = 35.8 KB, compressed = 4 * 1024 + 6 * 3584 = 25.6 KB.
        // Budget = 26 KB -> MUST compress old blocks to global-only instead of evicting block 0!
        let mut c = RadixPrefixCache::new(fp, 128, 26 * 1024, None, 0).unwrap();
        let toks: Vec<i32> = (0..640).collect();
        let mut ph = c.root_hash();
        for b in 0..10 {
            let mut blk = [0i32; BLOCK_TOKENS];
            blk.copy_from_slice(&toks[b * BLOCK_TOKENS..(b + 1) * BLOCK_TOKENS]);
            let payload = KvBlockPayload {
                global_kv: vec![b as u8; 1024],
                sliding_kv: vec![b as u8 + 100; 2048],
                dflash_kv: vec![b as u8 + 200; 512],
            };
            ph = c.insert_block(ph, &blk, payload).unwrap();
        }
        let mut q = toks.clone();
        q.push(9999);
        let m = c.match_prefix(&q);
        assert_eq!(m.len(), 10, "root must NOT be evicted; old blocks compress to global-only!");
        assert!(c.stats.ram_bytes <= 26 * 1024);
        let mut seen = Vec::new();
        c.restore_blocks(&m, |b, g, s, d| {
            seen.push((b, g[0], s.is_some(), d.is_some()));
            Ok(())
        }).unwrap();
        assert_eq!(seen.len(), 10);
        // Blocks 0..8 global-only, last 2 blocks (8, 9) full window KV!
        for i in 0..8 {
            assert_eq!(seen[i], (i, i as u8, false, false));
        }
        assert_eq!(seen[8], (8, 8, true, true));
        assert_eq!(seen[9], (9, 9, true, true));
    }

    #[test]
    fn test_radix_cache_rejects_corrupt_oversized_disk_header() {
        let tmp = std::env::temp_dir().join(format!("aether_radix_corrupt_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let fp = model_fingerprint(52, 13, 39, 6656, 2, 128, 128, 5, 8, 8);
        let blk = [7i32; BLOCK_TOKENS];
        let h = block_hash(fp, &blk);
        // Craft a malicious 308-byte header claiming 4 GiB global_kv length!
        let mut hdr = [0u8; HEADER_BYTES];
        hdr[0..8].copy_from_slice(DISK_MAGIC);
        hdr[8..24].copy_from_slice(&fp.to_le_bytes());
        hdr[24..40].copy_from_slice(&h.to_le_bytes());
        for i in 0..BLOCK_TOKENS {
            hdr[40 + i * 4..40 + (i + 1) * 4].copy_from_slice(&blk[i].to_le_bytes());
        }
        let g_off = 40 + BLOCK_TOKENS * 4;
        hdr[g_off..g_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        fs::write(tmp.join(format!("{h:032x}.akv")), &hdr).unwrap();

        let c = RadixPrefixCache::new(fp, 128, 64 * 1024, Some(tmp.clone()), 1024 * 1024).unwrap();
        assert_eq!(c.stats.disk_blocks, 0, "corrupt/oversized .akv must be rejected on scan");
        let _ = fs::remove_dir_all(&tmp);
    }
}
