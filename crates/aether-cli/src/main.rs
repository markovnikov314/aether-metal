#![forbid(unsafe_code)]

mod bakeoff;
mod glimmer_runner;
mod server;

use aether_format::{gguf::GgufFile, safetensors::SafetensorsStore};
use aether_rt::{kv_cache::KvPrecision, MetalContext};
use bytemuck::{Pod, Zeroable};
use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemvParams {
    m: u32,
    n: u32,
    k: u32,
    group_size: u32,
}

fn cmd_info() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = MetalContext::new(0)?;
    let info = ctx.device_info();
    println!("=== AETHER Device & Watchdog Info ===");
    println!("  Device            : {}", info.name);
    println!("  Apple11 / Metal 4 : {} / {}", info.supports_apple11, info.supports_metal4);
    println!("  Working Set       : {:.2} GiB", info.recommended_working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("  Hard GPU Budget   : {:.2} GiB", info.hard_budget_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("  Max Buffer Length : {:.2} GiB", info.max_buffer_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("  Threadgroup Mem   : {} KB", info.max_threadgroup_memory_bytes / 1024);
    println!("  Metallib          : {}", MetalContext::resolve_metallib_path());

    // Quick sanity benchmark on Muse Glimmer MLP shape (N=19968, K=6656) M=1 affine4 GEMV
    let (n, k) = (19968u32, 6656u32);
    let groups = k / 64;
    let mut bw = ctx.alloc_buffer((n as usize) * (k as usize / 2))?;
    let mut bs = ctx.alloc_buffer((n as usize) * (groups as usize) * 2)?;
    let mut bb = ctx.alloc_buffer((n as usize) * (groups as usize) * 2)?;
    let mut bx = ctx.alloc_buffer((k as usize) * 2)?;
    let by = ctx.alloc_buffer((n as usize) * 2)?;

    bw.as_mut_slice().fill(0x55);
    // BF16 1.0 = 0x3F80
    for c in bs.as_mut_slice().chunks_exact_mut(2) { c.copy_from_slice(&0x3F80u16.to_le_bytes()); }
    bb.as_mut_slice().fill(0);
    for c in bx.as_mut_slice().chunks_exact_mut(2) { c.copy_from_slice(&0x3F80u16.to_le_bytes()); }
    ctx.commit_residency()?;
    ctx.prewarm("gemv_affine4_gs64_m1_bf16")?;

    let p = GemvParams { m: 1, n, k, group_size: 64 };
    let args = [bw.arg(0), bs.arg(1), bb.arg(2), bx.arg(3), by.arg(4)];
    let grid = ((n + 7) / 8, 1, 1);
    let tg = (128, 1, 1);

    // Warmup + timed batch of 20 dispatches in one Metal 4.1 encoder
    ctx.begin_pass()?;
    ctx.dispatch("gemv_affine4_gs64_m1_bf16", &args, Some((&p, 5)), grid, tg, 0, false)?;
    ctx.commit_and_wait()?;

    let mut samples = Vec::new();
    for _ in 0..7 {
        ctx.begin_pass()?;
        for _ in 0..20 {
            ctx.dispatch("gemv_affine4_gs64_m1_bf16", &args, Some((&p, 5)), grid, tg, 0, true)?;
        }
        let dt = ctx.commit_and_wait()? / 20.0;
        samples.push(dt);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let dt = samples[samples.len() / 2];
    let total_bytes = (bw.len() + bs.len() + bb.len() + bx.len() + by.len()) as f64;
    println!(
        "  Smoke M=1 GEMV (Glimmer 19968x6656 affine4 g64): {:.2} GB/s ({:.3} ms, {:.1} MB)",
        (total_bytes / 1e9) / dt,
        dt * 1e3,
        total_bytes / 1e6
    );
    Ok(())
}

fn cmd_inspect(target: &str) -> Result<(), Box<dyn std::error::Error>> {
    let p = Path::new(target);
    if p.extension().and_then(|s| s.to_str()) == Some("gguf") {
        let g = GgufFile::open(p)?;
        println!("=== GGUF v{} Inspect: {} ===", g.version, p.display());
        println!("  Tensors     : {}", g.tensors.len());
        println!("  Total Size  : {:.3} GB", g.total_tensor_bytes() as f64 / 1e9);
        println!("  Alignment   : {} B | Data Offset: {} B", g.alignment, g.data_offset);
        for key in ["general.architecture", "general.name", "general.file_type"] {
            if let Some(v) = g.metadata.get(key) {
                println!("  {key:<24}: {v:?}");
            }
        }
        let mut by_type: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        for t in g.tensors.values() {
            let e = by_type.entry(format!("{:?}", t.dtype)).or_default();
            e.0 += 1;
            e.1 += t.nbytes as u64;
        }
        for (dt, (cnt, nb)) in by_type {
            println!("  dtype {:<10} : {:4} tensors ({:.3} GB)", dt, cnt, nb as f64 / 1e9);
        }
    } else {
        let st = SafetensorsStore::open(p)?;
        println!("=== Safetensors Inspect: {} ===", p.display());
        println!("  Tensors     : {}", st.tensors.len());
        println!("  Total Size  : {:.3} GB", st.total_bytes() as f64 / 1e9);
        let mut cats: BTreeMap<&str, u64> = BTreeMap::new();
        for (k, t) in &st.tensors {
            let cat = if k.contains("ngram") || k.contains(".ple.") { "PLE N-gram (SSD offload)" }
                else if k.contains("visual") || k.contains("vision") || k.contains("projector") { "Vision Tower (Lazy)" }
                else if k.contains("mtp") { "MTP Draft Head" }
                else if k.contains("switch_mlp") || (k.contains("experts") && !k.contains("shared_expert")) { "MoE Routed Experts" }
                else if k.contains("shared_expert") { "MoE Shared Experts" }
                else if k.contains("linear_attn") { "Gated DeltaNet" }
                else if k.contains("self_attn") { "Attention (QSA/GQA)" }
                else if k.contains("hyper_connection") { "Hyper-Connections" }
                else if k.contains(".mlp.") { "Dense MLP" }
                else if k.contains("embed_tokens") || k.contains("lm_head") { "Embed + LM Head" }
                else { "Norms / Other" };
            *cats.entry(cat).or_default() += t.nbytes as u64;
        }
        for (c, nb) in cats {
            println!("  {c:<28}: {:7.3} GB", nb as f64 / 1e9);
        }
    }
    Ok(())
}

fn default_model_path(env_key: &str, subdir: &str) -> String {
    if let Ok(v) = env::var(env_key) {
        if !v.is_empty() {
            return v;
        }
    }
    let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
    format!("{home}/models/{subdir}")
}

fn default_kv_precision() -> Result<KvPrecision, Box<dyn std::error::Error>> {
    if let Ok(v) = env::var("AETHER_KV_CACHE") {
        if !v.is_empty() {
            return Ok(KvPrecision::parse(&v)?);
        }
    }
    Ok(KvPrecision::Q8)
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, Box<dyn std::error::Error>> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("missing value for {flag}").into())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("info") => cmd_info(),
        Some("inspect") => {
            let path = args.get(2).ok_or("usage: aether inspect <path>")?;
            cmd_inspect(path)
        }
        Some("bakeoff") => bakeoff::run_all_bakeoffs(),
        Some("run") => {
            let mut model_dir = default_model_path("AETHER_MODEL_DIR", "Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit");
            let mut draft_dir: Option<String> = None;
            let mut prompt = "Write a 3-line haiku about Apple Silicon GPU speed.".to_string();
            let mut max_tokens = 128usize;
            let mut max_seq = 8192usize;
            let mut kv_precision = default_kv_precision()?;
            let mut opts = glimmer_runner::DecodeOpts::default();
            let mut temp = 0.0f32;
            let mut raw_prompt = false;
            let mut print_ids = false;
            let mut prefix_cache = false;
            let mut prefix_cache_dir: Option<PathBuf> = None;
            let mut prefix_ram_mb = 2048usize;
            let mut prefix_disk_mb = 4096usize;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => { model_dir = next_arg(&args, &mut i, "--model")?.to_string(); }
                    "--draft" => { draft_dir = Some(next_arg(&args, &mut i, "--draft")?.to_string()); }
                    "--prompt" => { prompt = next_arg(&args, &mut i, "--prompt")?.to_string(); }
                    "--max-tokens" => { max_tokens = next_arg(&args, &mut i, "--max-tokens")?.parse()?; }
                    "--max-seq" => { max_seq = next_arg(&args, &mut i, "--max-seq")?.parse()?; }
                    "--kv-cache" => { kv_precision = KvPrecision::parse(next_arg(&args, &mut i, "--kv-cache")?)?; }
                    "--min-chain" => { opts.min_chain = next_arg(&args, &mut i, "--min-chain")?.parse()?; }
                    "--chain-boost" => { opts.chain_boost = next_arg(&args, &mut i, "--chain-boost")?.parse()?; }
                    "--branch-thresh" => { opts.branch_thresh = next_arg(&args, &mut i, "--branch-thresh")?.parse()?; }
                    "--tree-nodes" => { opts.tree_nodes = next_arg(&args, &mut i, "--tree-nodes")?.parse()?; }
                    "--no-multihop" => { opts.multihop = false; }
                    "--no-suffix" => { opts.suffix_hybrid = false; }
                    "--int8-decode" => { opts.int8_decode = true; }
                    "--temp" => { temp = next_arg(&args, &mut i, "--temp")?.parse()?; }
                    "--raw" => { raw_prompt = true; }
                    "--print-ids" => { print_ids = true; }
                    "--prefix-cache" => { prefix_cache = true; }
                    "--prefix-cache-dir" => { prefix_cache = true; prefix_cache_dir = Some(PathBuf::from(next_arg(&args, &mut i, "--prefix-cache-dir")?)); }
                    "--prefix-ram-mb" => { prefix_ram_mb = next_arg(&args, &mut i, "--prefix-ram-mb")?.parse()?; }
                    "--prefix-disk-mb" => { prefix_disk_mb = next_arg(&args, &mut i, "--prefix-disk-mb")?.parse()?; }
                    other => return Err(format!("unknown flag: {other}").into()),
                }
                i += 1;
            }
            if !temp.is_finite() || temp < 0.0 {
                return Err(format!("invalid --temp {temp}: must be finite and >= 0").into());
            }
            let cfg = glimmer_runner::RunConfig {
                model_dir,
                draft_dir,
                prompt,
                max_tokens,
                max_seq,
                kv_precision,
                opts,
                sampling: aether_rt::spec_tree::SamplingParams {
                    temperature: temp,
                    top_p: 0.95,
                    top_k: 0,
                    min_p: 0.0,
                    seed: 42,
                },
                raw_prompt,
                quiet: false,
                prefix_cache,
                prefix_cache_dir,
                prefix_ram_mb,
                prefix_disk_mb,
            };
            let m = glimmer_runner::run_muse_glimmer(&cfg)?;
            if print_ids {
                eprintln!("[ids] {:?}", m.output_ids);
            }
            let dec_toks = m.generated_tokens.saturating_sub(1);
            eprintln!(
                "[stats] prompt={} (cached={} in {:.1}ms | ttft {:.3}s, {:.1} eff t/s) | gen={} ({:.2} t/s, {:.3}s) | cyc={} ({:.1} ms/cyc: ver={:.1} drf={:.1}) | acc={:.2} | sib={} byp={} | peak={:.2} GB",
                m.prompt_tokens,
                m.cached_tokens,
                m.cache_restore_sec * 1e3,
                m.prefill_sec,
                (m.prompt_tokens as f64) / m.prefill_sec.max(1e-6),
                m.generated_tokens,
                (dec_toks as f64) / m.decode_sec.max(1e-6),
                m.decode_sec,
                m.cycles,
                (m.decode_sec * 1e3) / (m.cycles.max(1) as f64),
                (m.verify_sec * 1e3) / (m.cycles.max(1) as f64),
                (m.draft_sec * 1e3) / (m.cycles.max(1) as f64),
                (dec_toks as f64) / (m.cycles.max(1) as f64),
                m.sib_hits,
                m.suffix_bypasses,
                m.peak_gpu_gb,
            );
            Ok(())
        }
        Some("serve") => {
            let mut host = "127.0.0.1".to_string();
            let mut port = 8000u16;
            let mut model_dir = default_model_path("AETHER_MODEL_DIR", "Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit");
            let mut draft_dir: Option<String> = Some(default_model_path("AETHER_DRAFT_DIR", "Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit"));
            let mut model_name: Option<String> = None;
            let mut max_seq = 32768usize;
            let mut kv_precision = default_kv_precision()?;
            let mut opts = glimmer_runner::DecodeOpts::default();
            let mut api_key: Option<String> = env::var("AETHER_API_KEY").ok().filter(|s| !s.is_empty());
            let mut prefix_cache = true;
            let mut prefix_cache_dir: Option<PathBuf> = None;
            let mut prefix_ram_mb = 2048usize;
            let mut prefix_disk_mb = 4096usize;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--host" => { host = next_arg(&args, &mut i, "--host")?.to_string(); }
                    "--port" => { port = next_arg(&args, &mut i, "--port")?.parse()?; }
                    "--model" => { model_dir = next_arg(&args, &mut i, "--model")?.to_string(); }
                    "--draft" => { draft_dir = Some(next_arg(&args, &mut i, "--draft")?.to_string()); }
                    "--no-draft" => { draft_dir = None; }
                    "--model-name" => { model_name = Some(next_arg(&args, &mut i, "--model-name")?.to_string()); }
                    "--max-seq" => { max_seq = next_arg(&args, &mut i, "--max-seq")?.parse()?; }
                    "--kv-cache" => { kv_precision = KvPrecision::parse(next_arg(&args, &mut i, "--kv-cache")?)?; }
                    "--api-key" => { api_key = Some(next_arg(&args, &mut i, "--api-key")?.to_string()); }
                    "--no-prefix-cache" => { prefix_cache = false; }
                    "--prefix-cache-dir" => { prefix_cache = true; prefix_cache_dir = Some(PathBuf::from(next_arg(&args, &mut i, "--prefix-cache-dir")?)); }
                    "--prefix-ram-mb" => { prefix_ram_mb = next_arg(&args, &mut i, "--prefix-ram-mb")?.parse()?; }
                    "--prefix-disk-mb" => { prefix_disk_mb = next_arg(&args, &mut i, "--prefix-disk-mb")?.parse()?; }
                    "--tree-nodes" => { opts.tree_nodes = next_arg(&args, &mut i, "--tree-nodes")?.parse()?; }
                    "--min-chain" => { opts.min_chain = next_arg(&args, &mut i, "--min-chain")?.parse()?; }
                    "--chain-boost" => { opts.chain_boost = next_arg(&args, &mut i, "--chain-boost")?.parse()?; }
                    "--branch-thresh" => { opts.branch_thresh = next_arg(&args, &mut i, "--branch-thresh")?.parse()?; }
                    "--no-multihop" => { opts.multihop = false; }
                    "--no-suffix" => { opts.suffix_hybrid = false; }
                    "--int8-decode" => { opts.int8_decode = true; }
                    other => return Err(format!("unknown flag: {other}").into()),
                }
                i += 1;
            }
            server::run_serve(server::ServeConfig {
                host,
                port,
                model_dir,
                draft_dir,
                model_name,
                max_seq,
                kv_precision,
                opts,
                api_key,
                prefix_cache,
                prefix_cache_dir,
                prefix_ram_mb,
                prefix_disk_mb,
            })
        }
        Some("bench-jsonl") => {
            let mut model_dir = default_model_path("AETHER_MODEL_DIR", "Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit");
            let mut draft_dir: Option<String> = Some(default_model_path("AETHER_DRAFT_DIR", "Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit"));
            let mut max_seq = 16384usize;
            let mut kv_precision = default_kv_precision()?;
            let mut opts = glimmer_runner::DecodeOpts::default();
            let mut prefix_cache = false;
            let mut prefix_cache_dir: Option<PathBuf> = None;
            let mut prefix_ram_mb = 2048usize;
            let mut prefix_disk_mb = 4096usize;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => { model_dir = next_arg(&args, &mut i, "--model")?.to_string(); }
                    "--draft" => { draft_dir = Some(next_arg(&args, &mut i, "--draft")?.to_string()); }
                    "--no-draft" => { draft_dir = None; }
                    "--max-seq" => { max_seq = next_arg(&args, &mut i, "--max-seq")?.parse()?; }
                    "--kv-cache" => { kv_precision = KvPrecision::parse(next_arg(&args, &mut i, "--kv-cache")?)?; }
                    "--tree-nodes" => { opts.tree_nodes = next_arg(&args, &mut i, "--tree-nodes")?.parse()?; }
                    "--min-chain" => { opts.min_chain = next_arg(&args, &mut i, "--min-chain")?.parse()?; }
                    "--chain-boost" => { opts.chain_boost = next_arg(&args, &mut i, "--chain-boost")?.parse()?; }
                    "--branch-thresh" => { opts.branch_thresh = next_arg(&args, &mut i, "--branch-thresh")?.parse()?; }
                    "--no-multihop" => { opts.multihop = false; }
                    "--no-suffix" => { opts.suffix_hybrid = false; }
                    "--int8-decode" => { opts.int8_decode = true; }
                    "--prefix-cache" => { prefix_cache = true; }
                    "--prefix-cache-dir" => { prefix_cache = true; prefix_cache_dir = Some(PathBuf::from(next_arg(&args, &mut i, "--prefix-cache-dir")?)); }
                    "--prefix-ram-mb" => { prefix_ram_mb = next_arg(&args, &mut i, "--prefix-ram-mb")?.parse()?; }
                    "--prefix-disk-mb" => { prefix_disk_mb = next_arg(&args, &mut i, "--prefix-disk-mb")?.parse()?; }
                    other => return Err(format!("unknown flag: {other}").into()),
                }
                i += 1;
            }
            glimmer_runner::run_bench_jsonl(
                &model_dir,
                draft_dir.as_deref(),
                max_seq,
                kv_precision,
                opts,
                prefix_cache,
                prefix_cache_dir,
                prefix_ram_mb,
                prefix_disk_mb,
            )
        }
        Some("bench") => {
            let which = args.get(2).map(|s| s.as_str()).unwrap_or("glimmer");
            let mut model_dir = default_model_path("AETHER_MODEL_DIR", "Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit");
            let mut draft_dir: Option<String> = Some(default_model_path("AETHER_DRAFT_DIR", "Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit"));
            let mut max_tokens = 256usize;
            let mut temp = 0.0f32;
            let mut kv_precision = default_kv_precision()?;
            let mut opts = glimmer_runner::DecodeOpts::default();
            let mut warmup = 0usize;
            let mut skip_prefill = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--model" => { model_dir = next_arg(&args, &mut i, "--model")?.to_string(); }
                    "--draft" => { draft_dir = Some(next_arg(&args, &mut i, "--draft")?.to_string()); }
                    "--no-draft" => { draft_dir = None; }
                    "--max-tokens" => { max_tokens = next_arg(&args, &mut i, "--max-tokens")?.parse()?; }
                    "--temp" => { temp = next_arg(&args, &mut i, "--temp")?.parse()?; }
                    "--kv-cache" => { kv_precision = KvPrecision::parse(next_arg(&args, &mut i, "--kv-cache")?)?; }
                    "--tree-nodes" => { opts.tree_nodes = next_arg(&args, &mut i, "--tree-nodes")?.parse()?; }
                    "--min-chain" => { opts.min_chain = next_arg(&args, &mut i, "--min-chain")?.parse()?; }
                    "--chain-boost" => { opts.chain_boost = next_arg(&args, &mut i, "--chain-boost")?.parse()?; }
                    "--branch-thresh" => { opts.branch_thresh = next_arg(&args, &mut i, "--branch-thresh")?.parse()?; }
                    "--no-multihop" => { opts.multihop = false; }
                    "--no-suffix" => { opts.suffix_hybrid = false; }
                    "--int8-decode" => { opts.int8_decode = true; }
                    "--warmup" => { warmup = next_arg(&args, &mut i, "--warmup")?.parse()?; }
                    "--skip-prefill" => { skip_prefill = true; }
                    other => return Err(format!("unknown flag: {other}").into()),
                }
                i += 1;
            }
            if !temp.is_finite() || temp < 0.0 {
                return Err(format!("invalid --temp {temp}: must be finite and >= 0").into());
            }
            match which {
                "glimmer" => glimmer_runner::bench_muse_glimmer(&model_dir, draft_dir.as_deref(), max_tokens, temp, kv_precision, opts, warmup, skip_prefill),
                other => Err(format!("unknown bench target: {other}").into()),
            }
        }
        _ => {
            println!("AETHER v0.1.0 — Lightweight Apple Silicon LLM Inference Engine");
            println!("Usage:");
            println!("  aether serve [--host H] [--port P] [--model M] [--draft D] [--max-seq S] [--kv-cache q8|bf16] [--api-key K] [--prefix-cache-dir DIR]");
            println!("  aether run [--model M] [--draft D] --prompt P [--max-tokens N] [--max-seq S] [--kv-cache q8|bf16] [--temp T] [--prefix-cache]");
            println!("  aether info                         Show Metal 4.1 device info & GEMV smoke test");
            println!("  aether inspect <path>               Bounds-checked inspect of MLX Safetensors or GGUF v3");
            println!("  aether bench glimmer [--model M] [--draft D] [--no-draft] [--kv-cache q8|bf16] [--max-tokens N] [--temp T]");
            println!("  aether bench-jsonl [--model M] [--draft D] [--max-seq S] [--kv-cache q8|bf16] [--prefix-cache] [--prefix-cache-dir DIR]");
            println!("  aether bakeoff                      Run Apple Silicon Metal 4.1 kernel micro-benchmarks");
            Ok(())
        }
    }
}
