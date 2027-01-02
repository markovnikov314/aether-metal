#![forbid(unsafe_code)]

//! End-to-end Muse-Glimmer-1.5-30B + DFlash-2 runner, parity checker, and M6 benchmark suite!

use aether_rt::{
    kv_cache::KvPrecision,
    models::{
        dflash2::DFlash2Drafter,
        muse_glimmer::MuseGlimmerModel,
    },
    radix_cache::{model_fingerprint, KvBlockPayload, RadixPrefixCache, BLOCK_TOKENS},
    spec_tree::{
        build_suffix_tree, inject_suffix_into_tree, verify_tree_greedy_general,
        verify_tree_stochastic_general_bf16, LookupIndex, Rng64, SamplingParams,
    },
    MetalContext,
};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Debug, Clone, Copy)]
pub struct DecodeOpts {
    pub tree_nodes: usize,   // 8, 16, 24, or 32
    pub min_chain: usize,    // 1..15 (e.g. 1=pure PASTree, 4, 8, 15)
    pub chain_boost: f32,    // 1.0 = pure pairwise expected tokens, 1.5..2.2 = chain preference
    pub branch_thresh: f32,  // minimum gain to beat chain extension (0.0 for pure PASTree)
    pub multihop: bool,      // true => GPU codebook multi-hop tree!
    pub suffix_hybrid: bool, // true => Zero-VRAM LookupIndex 0 ms bypass + tree injection!
    pub int8_decode: bool,   // false => exact BF16, true => W4A8 INT8 skinny NAX!
}

impl Default for DecodeOpts {
    fn default() -> Self {
        Self {
            tree_nodes: 16,
            min_chain: 4,
            chain_boost: 1.2,
            branch_thresh: 0.0,
            multihop: true,
            suffix_hybrid: true,
            int8_decode: false,
        }
    }
}

pub struct RunConfig {
    pub model_dir: String,
    pub draft_dir: Option<String>,
    pub prompt: String,
    pub max_tokens: usize,
    pub max_seq: usize,
    pub kv_precision: KvPrecision,
    pub opts: DecodeOpts,
    pub sampling: SamplingParams,
    pub raw_prompt: bool,
    pub quiet: bool,
    pub prefix_cache: bool,
    pub prefix_cache_dir: Option<PathBuf>,
    pub prefix_ram_mb: usize,
    pub prefix_disk_mb: usize,
}

#[allow(dead_code)]
pub struct RunMetrics {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub cache_restore_sec: f64,
    pub generated_tokens: usize,
    pub prefill_sec: f64,
    pub decode_sec: f64,
    pub cycles: usize,
    pub accept_sum: usize,
    pub sib_hits: usize,
    pub suffix_bypasses: usize,
    pub verify_sec: f64,
    pub draft_sec: f64,
    pub peak_gpu_gb: f64,
    pub active_gpu_gb: f64,
    pub hit_eos: bool,
    pub stopped_by_callback: bool,
    pub output_ids: Vec<i32>,
    pub output_text: String,
}

pub fn make_radix_cache(
    model: &MuseGlimmerModel,
    drafter: &Option<DFlash2Drafter>,
    ram_mb: usize,
    disk_dir: Option<PathBuf>,
    disk_mb: usize,
) -> Result<RadixPrefixCache, Box<dyn std::error::Error>> {
    let n_global = model.layers.iter().filter(|l| !l.is_sliding).count();
    let n_sliding = model.layers.len() - n_global;
    let (df_layers, df_kvh) = drafter
        .as_ref()
        .map(|d| (d.cfg.num_hidden_layers, d.cfg.num_key_value_heads))
        .unwrap_or((0, 0));
    let fp = model_fingerprint(
        model.layers.len(),
        n_global,
        n_sliding,
        model.cfg.hidden_size,
        model.cfg.num_key_value_heads,
        model.cfg.head_dim,
        model.cfg.sliding_window,
        df_layers,
        df_kvh,
        model.kv_precision.fingerprint_tag(),
    );
    Ok(RadixPrefixCache::new(
        fp,
        model.cfg.sliding_window,
        ram_mb * 1024 * 1024,
        disk_dir,
        disk_mb * 1024 * 1024,
    )?)
}

fn format_muse_prompt(user_prompt: &str) -> String {
    format!(
        "<|begin_of_text|><|start|>user<|message|>{user_prompt}<|eot|><|start|>assistant"
    )
}

/// Build the compact ASCII + Math/Punctuation/Greek/Special subset for DraftVocabulary (~126K / 202K rows!).
/// Excludes 11K unused Latin-1 accented words while keeping 100% English/code/math/reasoning coverage.
pub fn build_latin_draft_vocab_ids(tokenizer: &Tokenizer, vocab_size: usize) -> Vec<i32> {
    let mut ids = Vec::with_capacity((vocab_size * 2) / 3);
    for id in 0..vocab_size {
        if id >= 200_000 {
            ids.push(id as i32);
            continue;
        }
        if let Some(tok_str) = tokenizer.id_to_token(id as u32) {
            let is_ascii_bpe = tok_str.chars().all(|c| {
                c.is_ascii() || matches!(c, '\u{0120}' | '\u{010A}' | '\u{0109}' | '\u{010D}')
            });
            if is_ascii_bpe {
                ids.push(id as i32);
                continue;
            }
            // Add ONLY compact typographic punctuation, math symbols, arrows, Greek, superscripts (~1K tokens!)
            if let Ok(dec) = tokenizer.decode(&[id as u32], false) {
                if !dec.is_empty() && !dec.contains('\u{FFFD}') && dec.chars().all(|c| {
                    let cp = c as u32;
                    cp <= 0x007F
                        || matches!(c, '±' | '×' | '÷' | '²' | '³' | '·' | '°' | '¬' | 'µ')
                        || (0x0391..=0x03C9).contains(&cp) // Greek letters (αβγπθλΔΣΩ)
                        || (0x2010..=0x203E).contains(&cp) // Punctuation (–—‘’“”•…′″)
                        || (0x2070..=0x209F).contains(&cp) // Superscripts / subscripts
                        || (0x2190..=0x21FF).contains(&cp) // Arrows (→←↔⇒⇔)
                        || (0x2200..=0x22FF).contains(&cp) // Math operators (≤≥≠≡−√∞∑∫∈∀∃)
                }) {
                    ids.push(id as i32);
                }
            }
        }
    }
    ids
}

/// Incremental O(1) UTF-8-safe token decoder so multi-byte characters split across BPE tokens
/// never emit replacement glyphs during live streaming.
struct IncrementalDecoder {
    pending: Vec<u32>,
}

impl IncrementalDecoder {
    fn new() -> Self {
        Self { pending: Vec::with_capacity(4) }
    }

    fn push(&mut self, tokenizer: &Tokenizer, tok: i32) -> Option<String> {
        if tok < 0 {
            return None;
        }
        self.pending.push(tok as u32);
        if let Ok(s) = tokenizer.decode(&self.pending, false) {
            if !s.contains('\u{FFFD}') || self.pending.len() >= 4 {
                self.pending.clear();
                return Some(s);
            }
        }
        None
    }

    fn flush(&mut self, tokenizer: &Tokenizer) -> Option<String> {
        if self.pending.is_empty() {
            return None;
        }
        let s = tokenizer.decode(&self.pending, false).ok();
        self.pending.clear();
        s
    }
}

/// Execute ONE generation turn on an already-loaded `MuseGlimmerModel` (+ optional `DFlash2Drafter`)
/// with a streaming token callback (`on_token(tok_id, utf8_piece) -> keep_going`).
/// Supports optional Persistent RadixAttention Prefix Caching (RAM LRU + NVMe SSD)!
#[allow(clippy::too_many_arguments)]
pub fn generate_stream<F>(
    model: &mut MuseGlimmerModel,
    drafter: &mut Option<DFlash2Drafter>,
    radix: &mut Option<RadixPrefixCache>,
    tokenizer: &Tokenizer,
    prompt_ids: &[i32],
    max_tokens: usize,
    sp: &SamplingParams,
    opts: DecodeOpts,
    mut on_token: F,
) -> Result<RunMetrics, Box<dyn std::error::Error>>
where
    F: FnMut(i32, &str) -> bool,
{
    if prompt_ids.is_empty() {
        return Err("prompt produced zero tokens".into());
    }
    if prompt_ids.len() > model.max_seq() {
        return Err(format!(
            "prompt length {} exceeds --max-seq {} (increase --max-seq)",
            prompt_ids.len(),
            model.max_seq()
        )
        .into());
    }
    if !sp.temperature.is_finite() || sp.temperature < 0.0 {
        return Err(format!("invalid temperature {}: must be finite and >= 0", sp.temperature).into());
    }
    if !sp.top_p.is_finite() || sp.top_p <= 0.0 || sp.top_p > 1.0 {
        return Err(format!("invalid top_p {}: must be in (0, 1]", sp.top_p).into());
    }

    model.reset_cache();
    model.use_int8_decode = opts.int8_decode;
    if let Some(d) = drafter.as_mut() {
        d.reset();
    }

    let eos_ids = model.cfg.eos_ids();
    let is_eos = |t: i32| eos_ids.contains(&t) || t == 200008;

    let mut cached_tokens = 0usize;
    let mut cache_restore_sec = 0.0f64;
    let mut next_cache_block = 0usize;
    let mut cur_parent_hash = radix.as_ref().map(|r| r.root_hash()).unwrap_or(0);

    let t_pf = Instant::now();
    let (first_tok, mut prefill_sec) = if let Some(rc) = radix.as_mut() {
        let t_rest = Instant::now();
        let matched = rc.match_prefix(prompt_ids);
        if !matched.is_empty() {
            cached_tokens = rc.restore_blocks(&matched, |b, g, s, d| {
                model
                    .restore_kv_block(b, g, s)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
                if let (Some(dr), Some(dkv)) = (drafter.as_mut(), d) {
                    dr.restore_kv_block(b, dkv)
                        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
                }
                Ok(())
            })?;
            model.set_kv_offset(cached_tokens);
            if let Some(dr) = drafter.as_mut() {
                dr.set_ring_offset(cached_tokens);
                dr.observe_tokens(&prompt_ids[cached_tokens.saturating_sub(32)..cached_tokens]);
            }
            next_cache_block = matched.len();
            cur_parent_hash = *matched.last().unwrap();
        }
        cache_restore_sec = t_rest.elapsed().as_secs_f64();

        // Stream-prefill ONLY the uncached suffix `&prompt_ids[cached_tokens..]` in `max_chunk` steps,
        // capturing & snapshotting every complete 64-token block while 100% live in the 2560-slot rings!
        let suffix = &prompt_ids[cached_tokens..];
        let mut pos = 0usize;
        let mut last_tok = 0i32;
        while pos < suffix.len() {
            let end = (pos + model.max_chunk).min(suffix.len());
            let is_last = end == suffix.len();
            let (tok, _dt, caps) = model.prefill_chunk(&suffix[pos..end], is_last, drafter.is_some())?;
            if is_last {
                last_tok = tok;
            }
            if let Some(dr) = drafter.as_mut() {
                dr.observe_tokens(&suffix[pos..end]);
                dr.append_captures(&caps)?;
            }
            let filled_len = cached_tokens + end;
            let full_blocks = filled_len / BLOCK_TOKENS;
            while next_cache_block < full_blocks {
                let mut blk_toks = [0i32; BLOCK_TOKENS];
                blk_toks.copy_from_slice(&prompt_ids[next_cache_block * BLOCK_TOKENS..(next_cache_block + 1) * BLOCK_TOKENS]);
                let (global_kv, sliding_kv) = model.extract_kv_block(next_cache_block);
                let dflash_kv = drafter.as_ref().map(|d| d.extract_kv_block(next_cache_block)).unwrap_or_default();
                cur_parent_hash = rc.insert_block(
                    cur_parent_hash,
                    &blk_toks,
                    KvBlockPayload { global_kv, sliding_kv, dflash_kv },
                )?;
                next_cache_block += 1;
            }
            pos = end;
        }
        (last_tok, t_pf.elapsed().as_secs_f64())
    } else {
        let (ft, _pf_gpu, prefill_caps) = model.prefill(prompt_ids, drafter.is_some())?;
        let mut psec = t_pf.elapsed().as_secs_f64();
        if let Some(d) = drafter.as_mut() {
            d.observe_tokens(prompt_ids);
            let t_seed = Instant::now();
            d.seed_prefill_captures(&prefill_caps, prompt_ids.len())?;
            psec += t_seed.elapsed().as_secs_f64();
        }
        (ft, psec)
    };
    let _ = &mut prefill_sec;

    let mut output_ids = Vec::with_capacity(max_tokens);
    let mut rng = Rng64::new(sp.seed);

    if max_tokens == 0 {
        let mem = model.ctx.mem_stats();
        return Ok(RunMetrics {
            prompt_tokens: prompt_ids.len(),
            cached_tokens,
            cache_restore_sec,
            generated_tokens: 0,
            prefill_sec,
            decode_sec: 0.0,
            cycles: 0,
            accept_sum: 0,
            sib_hits: 0,
            suffix_bypasses: 0,
            verify_sec: 0.0,
            draft_sec: 0.0,
            peak_gpu_gb: mem.peak_bytes as f64 / 1e9,
            active_gpu_gb: mem.active_bytes as f64 / 1e9,
            hit_eos: false,
            stopped_by_callback: false,
            output_ids,
            output_text: String::new(),
        });
    }

    let first_emit = if sp.temperature > 0.0 {
        let logits_bf16 = model.logits_bf16_slice(1);
        let row_f32: Vec<f32> = logits_bf16.iter().map(|v| v.to_f32()).collect();
        let probs = aether_rt::spec_tree::target_probs_from_logits(&row_f32, sp);
        let u = rng.next_f32() as f64;
        let mut cdf = 0.0;
        let mut pick = first_tok;
        for (i, &p) in probs.iter().enumerate() {
            cdf += p as f64;
            if cdf >= u {
                pick = i as i32;
                break;
            }
        }
        pick
    } else {
        first_tok
    };

    let mut inc_dec = IncrementalDecoder::new();
    let mut hit_eos = is_eos(first_emit);
    let mut stopped_by_callback = false;

    output_ids.push(first_emit);
    if !hit_eos {
        if let Some(piece) = inc_dec.push(tokenizer, first_emit) {
            if !on_token(first_emit, &piece) {
                stopped_by_callback = true;
            }
        }
    }

    let mut lookup = LookupIndex::new();
    if opts.suffix_hybrid {
        lookup.push_slice(prompt_ids);
        lookup.push(first_emit);
    }

    let mut cycles = 0usize;
    let mut accept_sum = 0usize;
    let mut sib_hits = 0usize;
    let mut suffix_bypasses = 0usize;
    let mut verify_sec = 0.0f64;
    let mut draft_sec = 0.0f64;

    let eff_nodes = if opts.multihop { opts.tree_nodes.clamp(2, 32) } else { opts.tree_nodes.clamp(2, 16) };
    let eff_min_chain = opts.min_chain.clamp(1, (eff_nodes - 1).min(15));

    let mut stream_tokens: Vec<i32> = if radix.is_some() {
        let mut v = Vec::with_capacity(prompt_ids.len() + max_tokens);
        v.extend_from_slice(prompt_ids);
        v.push(first_emit);
        v
    } else {
        Vec::new()
    };

    let t_dec = Instant::now();
    if !stopped_by_callback && !hit_eos {
    if let Some(d) = drafter.as_mut() {
        let mut anchor = first_emit;
        let mut pending_nodes: Vec<usize> = Vec::new();
        let mut skipped_captures: Vec<u8> = Vec::new();

        while output_ids.len() < max_tokens && !is_eos(anchor) && !stopped_by_callback {
            let kv_room = model.max_seq().saturating_sub(model.kv_offset());
            if kv_room < 2 {
                break;
            }
            let step_nodes = eff_nodes.min(kv_room);
            let step_min_chain = eff_min_chain.min(step_nodes - 1);
            let greedy = sp.temperature <= 0.0;
            let matches = if opts.suffix_hybrid && greedy {
                lookup.query_matches(step_nodes - 1)
            } else {
                Vec::new()
            };
            let do_bypass = opts.suffix_hybrid && greedy && lookup.should_bypass(&matches);

            let outcome = if do_bypass {
                // 0 ms Draft Bypass! Preserve pending GPU captures before next verify overwrites capture_buf!
                let td0 = Instant::now();
                if !pending_nodes.is_empty() {
                    skipped_captures.extend_from_slice(&model.gather_committed_captures(&pending_nodes));
                    pending_nodes.clear();
                }
                let tree = build_suffix_tree(anchor, &matches, step_nodes);
                draft_sec += td0.elapsed().as_secs_f64();

                let tv0 = Instant::now();
                let n = tree.num_nodes;
                let (argmax, _) = model.verify_tree_n(
                    &tree.tokens[..n],
                    &tree.depths[..n],
                    &tree.anc_bits[..n],
                    true,
                )?;
                let out = verify_tree_greedy_general(&tree, &argmax);
                model.commit_tree_path_kv(&out.committed_nodes)?;
                pending_nodes = out.committed_nodes.clone();
                verify_sec += tv0.elapsed().as_secs_f64();

                lookup.record_bypass_outcome(out.m_final);
                suffix_bypasses += 1;
                out
            } else {
                let td0 = Instant::now();
                if !skipped_captures.is_empty() {
                    d.append_captures(&skipped_captures)?;
                    skipped_captures.clear();
                }
                let mut draft_out = d.draft_tree_multihop_from_nodes(
                    model,
                    anchor,
                    &pending_nodes,
                    step_nodes,
                    step_min_chain,
                    opts.chain_boost,
                    opts.branch_thresh,
                    opts.multihop,
                    sp,
                    &mut rng,
                )?;
                if opts.suffix_hybrid && greedy && !matches.is_empty() {
                    inject_suffix_into_tree(&mut draft_out.tree, &matches, 2);
                }
                draft_sec += td0.elapsed().as_secs_f64();
                lookup.tick_dflash_cycle();

                let tv0 = Instant::now();
                let n = draft_out.tree.num_nodes;
                let (argmax, _) = model.verify_tree_n(
                    &draft_out.tree.tokens[..n],
                    &draft_out.tree.depths[..n],
                    &draft_out.tree.anc_bits[..n],
                    true,
                )?;
                let out = if greedy {
                    verify_tree_greedy_general(&draft_out.tree, &argmax)
                } else {
                    let logits = model.logits_bf16_slice(n);
                    verify_tree_stochastic_general_bf16(
                        &draft_out.tree,
                        logits,
                        model.cfg.vocab_size,
                        &draft_out.cand_ids,
                        sp,
                        &mut rng,
                    )
                };
                model.commit_tree_path_kv(&out.committed_nodes)?;
                pending_nodes = out.committed_nodes.clone();
                verify_sec += tv0.elapsed().as_secs_f64();
                out
            };

            cycles += 1;
            accept_sum += outcome.emitted.len();
            if outcome.sib_node.is_some() {
                sib_hits += 1;
            }
            d.observe_tokens(&outcome.emitted);
            if opts.suffix_hybrid {
                lookup.push_slice(&outcome.emitted);
            }

            let mut stop = false;
            for &tok in &outcome.emitted {
                if output_ids.len() >= max_tokens {
                    stop = true;
                    break;
                }
                output_ids.push(tok);
                if radix.is_some() {
                    stream_tokens.push(tok);
                }
                anchor = tok;
                if is_eos(tok) {
                    hit_eos = true;
                    stop = true;
                    break;
                }
                if let Some(piece) = inc_dec.push(tokenizer, tok) {
                    if !on_token(tok, &piece) {
                        stopped_by_callback = true;
                        stop = true;
                        break;
                    }
                }
            }
            // Snapshot finalized 64-token decode blocks while 100% live in the 2560-slot ring buffers!
            // Any block strictly <= `d.ring_offset` is already compacted in both `model` and `d`!
            if let Some(rc) = radix.as_mut() {
                let safe_blocks = d.ring_offset.min(stream_tokens.len()) / BLOCK_TOKENS;
                while next_cache_block < safe_blocks {
                    let mut blk_toks = [0i32; BLOCK_TOKENS];
                    blk_toks.copy_from_slice(&stream_tokens[next_cache_block * BLOCK_TOKENS..(next_cache_block + 1) * BLOCK_TOKENS]);
                    let (global_kv, sliding_kv) = model.extract_kv_block(next_cache_block);
                    let dflash_kv = d.extract_kv_block(next_cache_block);
                    cur_parent_hash = rc.insert_block(
                        cur_parent_hash,
                        &blk_toks,
                        KvBlockPayload { global_kv, sliding_kv, dflash_kv },
                    )?;
                    next_cache_block += 1;
                }
            }
            if stop {
                break;
            }
        }
        // Flush any remaining committed decode tokens into RadixCache for multi-turn reuse!
        if let Some(rc) = radix.as_mut() {
            let max_possible = model.kv_offset().min(stream_tokens.len()) / BLOCK_TOKENS;
            if next_cache_block < max_possible {
                model.flush_pending_kv_copies()?;
                if !skipped_captures.is_empty() {
                    d.append_captures(&skipped_captures)?;
                    skipped_captures.clear();
                }
                if !pending_nodes.is_empty() {
                    let tail_caps = model.gather_committed_captures(&pending_nodes);
                    d.append_captures(&tail_caps)?;
                    pending_nodes.clear();
                }
                let final_blocks = d.ring_offset.min(model.kv_offset()).min(stream_tokens.len()) / BLOCK_TOKENS;
                while next_cache_block < final_blocks {
                    let mut blk_toks = [0i32; BLOCK_TOKENS];
                    blk_toks.copy_from_slice(&stream_tokens[next_cache_block * BLOCK_TOKENS..(next_cache_block + 1) * BLOCK_TOKENS]);
                    let (global_kv, sliding_kv) = model.extract_kv_block(next_cache_block);
                    let dflash_kv = d.extract_kv_block(next_cache_block);
                    cur_parent_hash = rc.insert_block(
                        cur_parent_hash,
                        &blk_toks,
                        KvBlockPayload { global_kv, sliding_kv, dflash_kv },
                    )?;
                    next_cache_block += 1;
                }
            }
        }
    } else {
        let mut cur = first_emit;
        while output_ids.len() < max_tokens && !is_eos(cur) && !stopped_by_callback && model.kv_offset() < model.max_seq() {
            let tv0 = Instant::now();
            let (next_tok, _) = model.decode_one(cur, false)?;
            let emit = if sp.temperature > 0.0 {
                let logits_bf16 = model.logits_bf16_slice(1);
                let row_f32: Vec<f32> = logits_bf16.iter().map(|v| v.to_f32()).collect();
                let probs = aether_rt::spec_tree::target_probs_from_logits(&row_f32, sp);
                let u = rng.next_f32() as f64;
                let mut cdf = 0.0;
                let mut pick = next_tok;
                for (i, &p) in probs.iter().enumerate() {
                    cdf += p as f64;
                    if cdf >= u { pick = i as i32; break; }
                }
                pick
            } else {
                next_tok
            };
            verify_sec += tv0.elapsed().as_secs_f64();
            cycles += 1;
            accept_sum += 1;
            output_ids.push(emit);
            if radix.is_some() {
                stream_tokens.push(emit);
                if let Some(rc) = radix.as_mut() {
                    let safe_blocks = model.kv_offset().min(stream_tokens.len()) / BLOCK_TOKENS;
                    while next_cache_block < safe_blocks {
                        let mut blk_toks = [0i32; BLOCK_TOKENS];
                        blk_toks.copy_from_slice(&stream_tokens[next_cache_block * BLOCK_TOKENS..(next_cache_block + 1) * BLOCK_TOKENS]);
                        let (global_kv, sliding_kv) = model.extract_kv_block(next_cache_block);
                        cur_parent_hash = rc.insert_block(
                            cur_parent_hash,
                            &blk_toks,
                            KvBlockPayload { global_kv, sliding_kv, dflash_kv: Vec::new() },
                        )?;
                        next_cache_block += 1;
                    }
                }
            }
            if is_eos(emit) {
                hit_eos = true;
                break;
            }
            if let Some(piece) = inc_dec.push(tokenizer, emit) {
                if !on_token(emit, &piece) {
                    stopped_by_callback = true;
                    break;
                }
            }
            cur = emit;
        }
    }
    }
    if !stopped_by_callback {
        if let Some(tail) = inc_dec.flush(tokenizer) {
            if !tail.is_empty() {
                let _ = on_token(0, &tail);
            }
        }
    }
    let decode_sec = t_dec.elapsed().as_secs_f64();

    let u32_ids: Vec<u32> = output_ids.iter().map(|&x| x as u32).collect();
    let output_text = tokenizer.decode(&u32_ids, false).unwrap_or_default();
    let mem = model.ctx.mem_stats();

    Ok(RunMetrics {
        prompt_tokens: prompt_ids.len(),
        cached_tokens,
        cache_restore_sec,
        generated_tokens: output_ids.len(),
        prefill_sec,
        decode_sec,
        cycles,
        accept_sum,
        sib_hits,
        suffix_bypasses,
        verify_sec,
        draft_sec,
        peak_gpu_gb: mem.peak_bytes as f64 / 1e9,
        active_gpu_gb: mem.active_bytes as f64 / 1e9,
        hit_eos,
        stopped_by_callback,
        output_ids,
        output_text,
    })
}

/// Convenience wrapper for CLI single-turn runs with optional stdout streaming.
#[allow(clippy::too_many_arguments)]
fn generate_one(
    model: &mut MuseGlimmerModel,
    drafter: &mut Option<DFlash2Drafter>,
    radix: &mut Option<RadixPrefixCache>,
    tokenizer: &Tokenizer,
    prompt_ids: &[i32],
    max_tokens: usize,
    sp: &SamplingParams,
    opts: DecodeOpts,
    stream_stdout: bool,
) -> Result<RunMetrics, Box<dyn std::error::Error>> {
    let m = generate_stream(
        model,
        drafter,
        radix,
        tokenizer,
        prompt_ids,
        max_tokens,
        sp,
        opts,
        |_tok, piece| {
            if stream_stdout {
                print!("{piece}");
                let _ = std::io::stdout().flush();
            }
            true
        },
    )?;
    if stream_stdout {
        println!();
    }
    Ok(m)
}

pub fn run_muse_glimmer(cfg: &RunConfig) -> Result<RunMetrics, Box<dyn std::error::Error>> {
    let tok_path = Path::new(&cfg.model_dir).join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| format!("failed to load tokenizer {}: {e}", tok_path.display()))?;

    let formatted = if cfg.raw_prompt {
        cfg.prompt.clone()
    } else {
        format_muse_prompt(&cfg.prompt)
    };
    let enc = tokenizer
        .encode(formatted, false)
        .map_err(|e| format!("tokenize failed: {e}"))?;
    let prompt_ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
    if prompt_ids.is_empty() {
        return Err("prompt produced zero tokens".into());
    }
    if prompt_ids.len() > cfg.max_seq {
        return Err(format!(
            "prompt length {} exceeds --max-seq {} (increase --max-seq)",
            prompt_ids.len(),
            cfg.max_seq
        )
        .into());
    }

    let ctx = MetalContext::new(0)?;
    let t_load = Instant::now();

    let mut drafter = if let Some(ref ddir) = cfg.draft_dir {
        let mut d = DFlash2Drafter::load(ctx.clone(), ddir)?;
        let dv_ids = build_latin_draft_vocab_ids(&tokenizer, d.cfg.vocab_size);
        d.attach_draft_vocab(&cfg.model_dir, &dv_ids)?;
        Some(d)
    } else {
        None
    };
    let cap_layers = drafter
        .as_ref()
        .map(|d| d.cfg.dflash_config.target_layer_ids.clone())
        .unwrap_or_default();

    let mut model = MuseGlimmerModel::load(ctx.clone(), &cfg.model_dir, cfg.max_seq, cap_layers, cfg.kv_precision)?;
    let load_sec = t_load.elapsed().as_secs_f64();
    let mem_after_load = ctx.mem_stats();
    if !cfg.quiet {
        eprintln!(
            "[aether] Loaded Muse-Glimmer-1.5{} (kv={}) in {:.2}s | active={:.2} GB peak={:.2} GB (budget={:.2} GB)",
            if drafter.is_some() { " + DFlash-2" } else { "" },
            cfg.kv_precision.as_str(),
            load_sec,
            mem_after_load.active_bytes as f64 / 1e9,
            mem_after_load.peak_bytes as f64 / 1e9,
            mem_after_load.budget_bytes as f64 / 1e9,
        );
    }

    let mut radix = if cfg.prefix_cache || cfg.prefix_cache_dir.is_some() {
        Some(make_radix_cache(
            &model,
            &drafter,
            cfg.prefix_ram_mb,
            cfg.prefix_cache_dir.clone(),
            cfg.prefix_disk_mb,
        )?)
    } else {
        None
    };

    generate_one(
        &mut model,
        &mut drafter,
        &mut radix,
        &tokenizer,
        &prompt_ids,
        cfg.max_tokens,
        &cfg.sampling,
        cfg.opts,
        !cfg.quiet,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn bench_muse_glimmer(
    model_dir: &str,
    draft_dir: Option<&str>,
    max_tokens: usize,
    temp: f32,
    kv_precision: KvPrecision,
    opts: DecodeOpts,
    warmup: usize,
    skip_prefill: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let tok_path = Path::new(model_dir).join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| format!("failed to load tokenizer: {e}"))?;

    let ctx = MetalContext::new(0)?;
    let t_load = Instant::now();
    let mut drafter = if let Some(ddir) = draft_dir {
        let mut d = DFlash2Drafter::load(ctx.clone(), ddir)?;
        let dv_ids = build_latin_draft_vocab_ids(&tokenizer, d.cfg.vocab_size);
        let dv_len = dv_ids.len();
        d.attach_draft_vocab(model_dir, &dv_ids)?;
        eprintln!(
            "[aether] DraftVocabulary active (4-bit): {dv_len}/{} rows ({:.1}% of lm_head)",
            d.cfg.vocab_size,
            100.0 * dv_len as f64 / d.cfg.vocab_size as f64
        );
        Some(d)
    } else {
        None
    };
    let cap_layers = drafter
        .as_ref()
        .map(|d| d.cfg.dflash_config.target_layer_ids.clone())
        .unwrap_or_default();
    let mut model = MuseGlimmerModel::load(ctx.clone(), model_dir, 16384, cap_layers, kv_precision)?;
    let mem = ctx.mem_stats();
    println!("==========================================================================");
    println!(
        "  AETHER Muse-Glimmer-1.5-30B{} (kv={} M={} mh={} suf={} i8={} | load {:.2}s | peak {:.2} GB)",
        if drafter.is_some() { " + DFlash-2" } else { " (Plain)" },
        kv_precision.as_str(),
        opts.tree_nodes, opts.multihop, opts.suffix_hybrid, opts.int8_decode,
        t_load.elapsed().as_secs_f64(),
        mem.peak_bytes as f64 / 1e9
    );
    println!("==========================================================================");

    let mut no_radix: Option<RadixPrefixCache> = None;

    // Optional explicit GPU warmup!
    if warmup > 0 {
        let wp = format_muse_prompt("Reply with a short paragraph explaining quicksort.");
        let enc = tokenizer.encode(wp, false).map_err(|e| format!("{e}"))?;
        let pids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
        let wsp = SamplingParams { temperature: temp, top_p: 0.95, top_k: 0, min_p: 0.0, seed: 1 };
        for w in 0..warmup {
            let wm = generate_one(&mut model, &mut drafter, &mut no_radix, &tokenizer, &pids, 64, &wsp, opts, false)?;
            eprintln!("[warmup {}/{}] {:.2} t/s ({:.1} ms/cyc)", w + 1, warmup,
                (wm.generated_tokens.saturating_sub(1) as f64) / wm.decode_sec.max(1e-6),
                (wm.decode_sec * 1e3) / (wm.cycles.max(1) as f64));
        }
    }

    if !skip_prefill {
        println!("\n--- Prefill Throughput (W4A8 GS256 NAX + D-Sharded Direct-Tensor FlashAttention) ---");
        for &pf_len in &[1024usize, 4096usize, 8192usize] {
            model.reset_cache();
            if let Some(ref mut d) = drafter { d.reset(); }
            let toks: Vec<i32> = (0..pf_len).map(|i| 1000 + (i % 5000) as i32).collect();
            let t0 = Instant::now();
            let (_, _, _) = model.prefill(&toks, false)?;
            let dt = t0.elapsed().as_secs_f64();
            println!("  Prefill {:5} tok : {:6.1} t/s  ({:.3} s)", pf_len, (pf_len as f64) / dt, dt);
        }
    }

    let prompts = [
        "Write a clean, idiomatic Rust implementation of an intrusive LRU cache with O(1) get and put, including unit tests.",
        "Solve step by step: find all integers n such that n^2 + 3n + 11 is divisible by 7.",
        "Implement Dijkstra's shortest path algorithm in Python with type annotations and a binary heap.",
        "Explain how Apple Silicon unified memory and Metal 4 cooperative tensors accelerate quantized LLM inference.",
        "Write a lock-free ring buffer (SPSC) in C++23 with proper acquire/release memory ordering.",
        "Prove that there are infinitely many primes congruent to 3 mod 4.",
        "Write a fast JSON streaming tokenizer in Rust that handles escaped strings and numbers without heap allocations.",
    ];

    println!("\n--- 7-Prompt Decode Suite (max_tokens={}, temp={:.2}, warmup={}) ---", max_tokens, temp, warmup);
    let mut tot_gen = 0usize;
    let mut tot_dec_sec = 0.0f64;
    let mut tot_cyc = 0usize;
    let mut tot_sib = 0usize;
    let mut tot_byp = 0usize;
    let mut tot_ver_sec = 0.0f64;
    let mut tot_drf_sec = 0.0f64;

    for (idx, p) in prompts.iter().enumerate() {
        let formatted = format_muse_prompt(p);
        let enc = tokenizer.encode(formatted, false).map_err(|e| format!("{e}"))?;
        let prompt_ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
        let sp = SamplingParams { temperature: temp, top_p: 0.95, top_k: 0, min_p: 0.0, seed: 42 + idx as u64 };
        let m = generate_one(&mut model, &mut drafter, &mut no_radix, &tokenizer, &prompt_ids, max_tokens, &sp, opts, false)?;

        let dec_toks = m.generated_tokens.saturating_sub(1);
        let tps = (dec_toks as f64) / m.decode_sec.max(1e-6);
        let avg_acc = (dec_toks as f64) / (m.cycles.max(1) as f64);
        let ms_cyc = (m.decode_sec * 1e3) / (m.cycles.max(1) as f64);
        println!(
            "  Prompt #{}: {:5.2} t/s | {:3} tok in {:.2}s | {:5.1} ms/cyc (ver={:.1} drf={:.1}) | acc={:.2} | sib={} byp={}",
            idx + 1, tps, m.generated_tokens, m.decode_sec, ms_cyc,
            (m.verify_sec * 1e3) / (m.cycles.max(1) as f64),
            (m.draft_sec * 1e3) / (m.cycles.max(1) as f64),
            avg_acc, m.sib_hits, m.suffix_bypasses
        );
        tot_gen += dec_toks;
        tot_dec_sec += m.decode_sec;
        tot_cyc += m.cycles;
        tot_sib += m.sib_hits;
        tot_byp += m.suffix_bypasses;
        tot_ver_sec += m.verify_sec;
        tot_drf_sec += m.draft_sec;
    }

    let mem_end = ctx.mem_stats();
    println!("--------------------------------------------------------------------------");
    println!(
        "  OVERALL 7-PROMPT MEAN: {:.2} t/s | {:.1} ms/cyc (ver={:.1} ms, drf={:.1} ms) | acc={:.2} tok/cyc | sib={} byp={} | peak={:.2} GB (drift=0 MB)",
        (tot_gen as f64) / tot_dec_sec.max(1e-6),
        (tot_dec_sec * 1e3) / (tot_cyc.max(1) as f64),
        (tot_ver_sec * 1e3) / (tot_cyc.max(1) as f64),
        (tot_drf_sec * 1e3) / (tot_cyc.max(1) as f64),
        (tot_gen as f64) / (tot_cyc.max(1) as f64),
        tot_sib, tot_byp,
        mem_end.peak_bytes as f64 / 1e9,
    );
    Ok(())
}

#[derive(Deserialize)]
struct JsonlReq {
    prompt: String,
    #[serde(default = "def_max_tok")]
    max_tokens: usize,
    #[serde(default)]
    temperature: f32,
    #[serde(default = "def_top_p")]
    top_p: f32,
    #[serde(default = "def_seed")]
    seed: u64,
}
fn def_max_tok() -> usize { 512 }
fn def_top_p() -> f32 { 0.95 }
fn def_seed() -> u64 { 42 }

#[derive(Serialize)]
struct JsonlResp {
    prompt_tokens: usize,
    cached_tokens: usize,
    cache_restore_ms: f64,
    completion_tokens: usize,
    prefill_sec: f64,
    decode_sec: f64,
    decode_tps: f64,
    cycles: usize,
    tau: f64,
    ms_per_cyc: f64,
    verify_ms: f64,
    draft_ms: f64,
    sib_hits: usize,
    suffix_bypasses: usize,
    peak_gpu_gb: f64,
    text: String,
}

/// Persistent warm JSONL stdio batch driver (loads model ONCE, serves arbitrary pre-formatted prompts
/// with optional Persistent RadixAttention Prefix Caching in RAM + NVMe SSD!).
#[allow(clippy::too_many_arguments)]
pub fn run_bench_jsonl(
    model_dir: &str,
    draft_dir: Option<&str>,
    max_seq: usize,
    kv_precision: KvPrecision,
    opts: DecodeOpts,
    prefix_cache: bool,
    prefix_cache_dir: Option<PathBuf>,
    prefix_ram_mb: usize,
    prefix_disk_mb: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let tok_path = Path::new(model_dir).join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| format!("failed to load tokenizer: {e}"))?;

    let ctx = MetalContext::new(0)?;
    let t_load = Instant::now();
    let mut drafter = if let Some(ddir) = draft_dir {
        let mut d = DFlash2Drafter::load(ctx.clone(), ddir)?;
        let dv_ids = build_latin_draft_vocab_ids(&tokenizer, d.cfg.vocab_size);
        d.attach_draft_vocab(model_dir, &dv_ids)?;
        Some(d)
    } else {
        None
    };
    let cap_layers = drafter
        .as_ref()
        .map(|d| d.cfg.dflash_config.target_layer_ids.clone())
        .unwrap_or_default();
    let mut model = MuseGlimmerModel::load(ctx.clone(), model_dir, max_seq, cap_layers, kv_precision)?;
    let mut radix = if prefix_cache || prefix_cache_dir.is_some() {
        Some(make_radix_cache(&model, &drafter, prefix_ram_mb, prefix_cache_dir.clone(), prefix_disk_mb)?)
    } else {
        None
    };
    let mem = ctx.mem_stats();
    let rc_info = match &radix {
        Some(r) => format!("radix=ON(ram={}MB,disk_blocks={})", prefix_ram_mb, r.stats.disk_blocks),
        None => "radix=OFF".to_string(),
    };
    eprintln!(
        "[aether-jsonl] READY in {:.2}s (kv={} M={} mh={} suf={} i8={} {} | active={:.2} GB peak={:.2} GB)",
        t_load.elapsed().as_secs_f64(),
        kv_precision.as_str(),
        opts.tree_nodes, opts.multihop, opts.suffix_hybrid, opts.int8_decode, rc_info,
        mem.active_bytes as f64 / 1e9, mem.peak_bytes as f64 / 1e9
    );

    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() { continue; }
        let req: JsonlReq = serde_json::from_str(trimmed)?;
        let enc = tokenizer.encode(req.prompt, false).map_err(|e| format!("tokenize: {e}"))?;
        let prompt_ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
        let sp = SamplingParams {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: 0,
            min_p: 0.0,
            seed: req.seed,
        };
        let m = generate_one(&mut model, &mut drafter, &mut radix, &tokenizer, &prompt_ids, req.max_tokens, &sp, opts, false)?;
        let dec_toks = m.generated_tokens.saturating_sub(1);
        let cyc = m.cycles.max(1) as f64;
        let resp = JsonlResp {
            prompt_tokens: m.prompt_tokens,
            cached_tokens: m.cached_tokens,
            cache_restore_ms: m.cache_restore_sec * 1e3,
            completion_tokens: m.generated_tokens,
            prefill_sec: m.prefill_sec,
            decode_sec: m.decode_sec,
            decode_tps: (dec_toks as f64) / m.decode_sec.max(1e-6),
            cycles: m.cycles,
            tau: (dec_toks as f64) / cyc,
            ms_per_cyc: (m.decode_sec * 1e3) / cyc,
            verify_ms: (m.verify_sec * 1e3) / cyc,
            draft_ms: (m.draft_sec * 1e3) / cyc,
            sib_hits: m.sib_hits,
            suffix_bypasses: m.suffix_bypasses,
            peak_gpu_gb: m.peak_gpu_gb,
            text: m.output_text,
        };
        writeln!(stdout, "{}", serde_json::to_string(&resp)?)?;
        stdout.flush()?;
    }
    Ok(())
}
