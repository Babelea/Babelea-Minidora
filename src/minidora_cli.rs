//! `babelea-minidora` CLI (`v0.8.1`) — Hybrid `Exoskeleton × Engram` Grounded Reader,
//! Write-Time Deterministic `ingest` Memory/Codebase Distiller, Persistent `.bswarm` Stigmergy,
//! & Arbitrary-$N$ Swarm Engine (`N = 1 .. ∞`) for 100% frozen `summerAIO/minidora`.

use babelea_minidora::babelea::{
    answer_babelea_pack_with_boost, answer_babelea_pack_with_profile,
    answer_babelea_record_with_profile, json_escape, load_queries_sidecar,
    parse_babelea_jsonl_line,
};
use babelea_minidora::code_ast::ingest_codebase_to_repo;
use babelea_minidora::engram::{build_aligned_assistant_prompt_for_model, DEFAULT_COPY_BOOST};
use babelea_minidora::exoskeleton::{
    load_qa_bench_jsonl, tune_exoskeleton_profile, MinidoraExoskeleton, MinidoraTuningProfile,
};
use babelea_minidora::neveremem::{
    apply_deterministic_decay, build_repository_index, ingest_raw_text_to_repo,
    inject_within_budget, load_memory_repo, IngestOptions, DEFAULT_NEVEREMEM_BUDGET,
};
use babelea_minidora::pnrlm4::{Pnrlm4Block, Pnrlm4Model, WeightBuf, E, HD, MF, NH, NL, RK, V};
use babelea_minidora::safetensors::SafeTensors;
use babelea_minidora::stigmergy::PersistentSwarmPod;
use babelea_minidora::swarm::{
    RlConsensusMixer, SwarmConfig, SwarmEngine, SwarmTopology, DEFAULT_TREE_FANOUT,
};
use babelea_minidora::vocab_layer::BabeleaVocabLayer;
use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecoderBackend {
    Hybrid,
    Exoskeleton,
    Engram,
    Raw,
}

fn print_usage() {
    eprintln!(
        "Usage:
  babelea-minidora ingest     --memory <repo_dir> (--code <src_dir> | --text <text> | --file <path> | --stdin) [--today YYYY-MM-DD] [--subject auto|self|counterpart|world] [--core] [--pin]
  babelea-minidora vocab-init --weights <model.safetensors> --out <vocab.bvocab> [--memory <repo_dir>] [--vocab-add <TERM=CTX|HINT>] [--ridge-lambda 0.05]
  babelea-minidora vocab-ask  --vocab <vocab.bvocab> --memory <repo_dir> --weights <model.safetensors> --query <text> [--decoder hybrid|engram]
  babelea-minidora swarm-init --memory <repo_dir> --weights <model.safetensors> --out <pod.bswarm> [--agents N]
  babelea-minidora swarm-ask  --swarm <pod.bswarm> --weights <model.safetensors> --query <text> [--waves 5] [--vocab <vocab.bvocab>] [--memory <repo_dir> --remember <text>]
  babelea-minidora ask      --memory <repo_dir> --weights <model.safetensors> --query <text> [--agents N] [--fanout F] [--mode SPEC] [--budget 100] [--decoder hybrid|exoskeleton|engram|raw] [--copy-boost F] [--profile tuning.json] [--mixer <rl.safetensors>] [--today YYYY-MM-DD] [--show-injected]
  babelea-minidora inject   --memory <repo_dir> --query <text> [--budget 100] [--today YYYY-MM-DD]
  babelea-minidora index    --memory <repo_dir>
  babelea-minidora decay    --memory <repo_dir> --today <YYYY-MM-DD>
  babelea-minidora answer   --weights <model.safetensors> --query <text> --pack <text> [--agents N] [--fanout F] [--mode SPEC] [--budget 100] [--decoder hybrid|exoskeleton|engram|raw] [--copy-boost F] [--profile tuning.json] [--mixer <rl.safetensors>]
  babelea-minidora pipe     --weights <model.safetensors> [--queries <queries.jsonl>] [--agents N] [--fanout F] [--mode SPEC] [--budget 100] [--decoder hybrid|exoskeleton|engram|raw] [--copy-boost F] [--profile tuning.json] [--mixer <rl.safetensors>]
  babelea-minidora tune     --weights <model.safetensors> --qa <bench.jsonl> [--out tuning.json] [--mixer <rl.safetensors>] [--agents N] [--rounds R] [--budget 100]
  babelea-minidora bench    [--agents 16,64,256] [--steps 32] [--weights <model.safetensors>] [--fanout F] [--rounds R] [--seed S]
  babelea-minidora generate --weights <model.safetensors> --prompt <text> [--agents N] [--fanout F] [--mode SPEC] [--max-pixels N] [--temp F] [--noise F] [--mixer <rl.safetensors>]
  babelea-minidora inspect  --weights <model.safetensors>

Decoder & Swarm Options:
  --decoder <MODE>          Grounded decoder: hybrid (default: Exoskeleton + Engram fusion), exoskeleton, engram, or raw
  --agents, -n <N>          Any positive integer agent count (or comma list for bench, e.g. 16,64,256)
  --fanout <F>              Max tree reduction fanout when using --agents (default 8; 0 = flat single-tier)
  --mode, -m <SPEC>         Topology shorthand: <N>, flat:<N>, auto:<N>:<F>, <A>x<B>x<C>, single, 3/8, 3/8/8
  --queries <FILE>          Sidecar queries.jsonl / line file paired by ID or index during `pipe`
  --profile <FILE>          Load/override deterministic MinidoraTuningProfile JSON"
    );
}

pub fn run_minidora_args(args: &[String]) {
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }

    let raw_sub = args[0].as_str();
    let sub = raw_sub.strip_prefix("minidora-").unwrap_or(raw_sub);
    let mut weights_path: Option<PathBuf> = None;
    let mut mixer_path: Option<PathBuf> = None;
    let mut profile_path: Option<PathBuf> = None;
    let mut qa_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut memory_dir: Option<PathBuf> = None;
    let mut queries_file: Option<PathBuf> = None;
    let mut input_file: Option<PathBuf> = None;
    let mut code_path: Option<PathBuf> = None;
    let mut swarm_pod_path: Option<PathBuf> = None;
    let mut vocab_pod_path: Option<PathBuf> = None;
    let mut vocab_add_specs: Vec<String> = Vec::new();
    let mut ridge_lambda: f64 = 0.05;
    let mut remember_text: Option<String> = None;
    let mut max_waves: usize = 5;
    let mut ingest_text = String::new();
    let mut ingest_stdin = false;
    let mut ingest_subject: Option<String> = None;
    let mut ingest_salience: Option<i32> = None;
    let mut ingest_core = false;
    let mut ingest_pin = false;
    let mut prompt = String::new();
    let mut query = String::new();
    let mut pack = String::new();
    let mut today: Option<String> = None;
    let mut audience: Option<String> = None;
    let mut budget: usize = DEFAULT_NEVEREMEM_BUDGET;
    let mut tune_rounds: usize = 3;
    let mut bench_steps: usize = 32;
    let mut show_injected = false;
    let mut explicit_decoder: Option<DecoderBackend> = None;
    let mut copy_boost: f32 = DEFAULT_COPY_BOOST;
    let mut explicit_copy_boost = false;
    let mut explicit_agents_raw: Option<String> = None;
    let mut explicit_fanout: Option<usize> = None;
    let mut cfg = SwarmConfig::default();

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" | "-w" if i + 1 < args.len() => {
                weights_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--mixer" if i + 1 < args.len() => {
                mixer_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--qa" if i + 1 < args.len() => {
                qa_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out" | "-o" if i + 1 < args.len() => {
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--memory" | "-M" if i + 1 < args.len() => {
                memory_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--queries" if i + 1 < args.len() => {
                queries_file = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--text" | "-t" if i + 1 < args.len() => {
                ingest_text = args[i + 1].clone();
                i += 2;
            }
            "--file" | "-f" if i + 1 < args.len() => {
                input_file = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--code" if i + 1 < args.len() => {
                code_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--swarm" if i + 1 < args.len() => {
                swarm_pod_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--vocab" if i + 1 < args.len() => {
                vocab_pod_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--vocab-add" if i + 1 < args.len() => {
                vocab_add_specs.push(args[i + 1].clone());
                i += 2;
            }
            "--ridge-lambda" if i + 1 < args.len() => {
                ridge_lambda = args[i + 1].parse().unwrap_or(0.05);
                i += 2;
            }
            "--remember" if i + 1 < args.len() => {
                remember_text = Some(args[i + 1].clone());
                i += 2;
            }
            "--waves" if i + 1 < args.len() => {
                max_waves = args[i + 1].parse().unwrap_or(5).max(1);
                i += 2;
            }
            "--stdin" => {
                ingest_stdin = true;
                i += 1;
            }
            "--subject" if i + 1 < args.len() => {
                ingest_subject = Some(args[i + 1].clone());
                i += 2;
            }
            "--salience" if i + 1 < args.len() => {
                ingest_salience = args[i + 1].parse().ok();
                i += 2;
            }
            "--core" => {
                ingest_core = true;
                i += 1;
            }
            "--pin" => {
                ingest_pin = true;
                i += 1;
            }
            "--prompt" | "-p" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "--query" | "-q" if i + 1 < args.len() => {
                query = args[i + 1].clone();
                i += 2;
            }
            "--pack" if i + 1 < args.len() => {
                pack = args[i + 1].clone();
                i += 2;
            }
            "--budget" | "-b" if i + 1 < args.len() => {
                budget = args[i + 1].parse().unwrap_or(DEFAULT_NEVEREMEM_BUDGET);
                i += 2;
            }
            "--copy-boost" if i + 1 < args.len() => {
                copy_boost = args[i + 1].parse().unwrap_or(copy_boost);
                explicit_copy_boost = true;
                i += 2;
            }
            "--decoder" if i + 1 < args.len() => {
                explicit_decoder = match args[i + 1].as_str() {
                    "hybrid" | "auto" => Some(DecoderBackend::Hybrid),
                    "exoskeleton" | "exo" | "lattice" => Some(DecoderBackend::Exoskeleton),
                    "engram" | "pointer" => Some(DecoderBackend::Engram),
                    "raw" => Some(DecoderBackend::Raw),
                    other => {
                        eprintln!(
                            "error: unknown --decoder '{other}' (expected hybrid, exoskeleton, engram, or raw)"
                        );
                        std::process::exit(1);
                    }
                };
                i += 2;
            }
            "--today" if i + 1 < args.len() => {
                today = Some(args[i + 1].clone());
                i += 2;
            }
            "--for" if i + 1 < args.len() => {
                audience = Some(args[i + 1].clone());
                i += 2;
            }
            "--show-injected" => {
                show_injected = true;
                i += 1;
            }
            "--raw-decode" => {
                explicit_decoder = Some(DecoderBackend::Raw);
                i += 1;
            }
            "--agents" | "-n" if i + 1 < args.len() => {
                explicit_agents_raw = Some(args[i + 1].clone());
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                let s: usize = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --steps requires an integer >= 1");
                    std::process::exit(1);
                });
                if s == 0 {
                    eprintln!("error: --steps must be >= 1");
                    std::process::exit(1);
                }
                bench_steps = s;
                i += 2;
            }
            "--fanout" if i + 1 < args.len() => {
                let f: usize = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --fanout expects a non-negative integer");
                    std::process::exit(1);
                });
                explicit_fanout = Some(f);
                i += 2;
            }
            "--mode" | "-m" if i + 1 < args.len() => {
                cfg.topology = SwarmTopology::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--max-pixels" if i + 1 < args.len() => {
                cfg.max_pixels = args[i + 1].parse().unwrap_or(64);
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                cfg.temp = args[i + 1].parse().unwrap_or(0.30);
                i += 2;
            }
            "--topk" if i + 1 < args.len() => {
                cfg.topk = args[i + 1].parse().unwrap_or(20);
                i += 2;
            }
            "--noise" if i + 1 < args.len() => {
                cfg.noise = args[i + 1].parse().unwrap_or(0.035);
                i += 2;
            }
            "--rounds" if i + 1 < args.len() => {
                let r = args[i + 1].parse().unwrap_or(2);
                cfg.comm_rounds = r;
                tune_rounds = r;
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                cfg.seed = args[i + 1].parse().unwrap_or(42);
                i += 2;
            }
            other => {
                eprintln!("unknown argument: {other}");
                print_usage();
                std::process::exit(1);
            }
        }
    }

    let decoder = explicit_decoder.unwrap_or(if explicit_copy_boost {
        DecoderBackend::Engram
    } else {
        DecoderBackend::Hybrid
    });

    if sub != "bench" {
        if let Some(ref raw) = explicit_agents_raw {
            let n: usize = raw.parse().unwrap_or_else(|_| {
                eprintln!("error: --agents requires an integer >= 1");
                std::process::exit(1);
            });
            if n == 0 {
                eprintln!("error: --agents must be >= 1");
                std::process::exit(1);
            }
            let f = explicit_fanout.unwrap_or(DEFAULT_TREE_FANOUT);
            cfg.topology = SwarmTopology::with_agents_and_fanout(n, f).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
        } else if let Some(f) = explicit_fanout {
            let n = cfg.topology.num_agents();
            cfg.topology = SwarmTopology::with_agents_and_fanout(n, f).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
        }
    }

    let mut profile = if let Some(ref p) = profile_path {
        MinidoraTuningProfile::load_json(p).unwrap_or_else(|e| {
            eprintln!("failed to load tuning profile {}: {e}", p.display());
            std::process::exit(1);
        })
    } else {
        MinidoraTuningProfile::default()
    };
    if explicit_copy_boost {
        profile.engram_copy_boost = copy_boost;
    }

    match sub {
        "ingest" | "remember" => {
            let dir = memory_dir.unwrap_or_else(|| {
                eprintln!("error: --memory <repo_dir> is required for ingest");
                std::process::exit(1);
            });
            if let Some(ref cp) = code_path {
                let td = today.unwrap_or_else(|| "2026-12-15".to_string());
                let rep = ingest_codebase_to_repo(&dir, cp, &td).unwrap_or_else(|e| {
                    eprintln!("code ingest error: {e}");
                    std::process::exit(1);
                });
                println!(
                    "ingested codebase {} -> {} (files={}, symbols={}, call_edges={}, total_active={})",
                    cp.display(),
                    dir.display(),
                    rep.files_scanned,
                    rep.symbols_extracted,
                    rep.call_edges_linked,
                    rep.total_active_entries
                );
                return;
            }
            let mut raw_body = ingest_text;
            if let Some(ref fpath) = input_file {
                let fc = fs::read_to_string(fpath).unwrap_or_else(|e| {
                    eprintln!("failed to read {}: {e}", fpath.display());
                    std::process::exit(1);
                });
                if !raw_body.is_empty() {
                    raw_body.push('\n');
                }
                raw_body.push_str(&fc);
            }
            if ingest_stdin || (raw_body.trim().is_empty() && input_file.is_none()) {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf).unwrap_or_else(|e| {
                    eprintln!("failed to read stdin: {e}");
                    std::process::exit(1);
                });
                if !raw_body.is_empty() {
                    raw_body.push('\n');
                }
                raw_body.push_str(&buf);
            }
            if raw_body.trim().is_empty() {
                eprintln!("error: provide --text <text>, --file <path>, or --stdin for ingest");
                std::process::exit(1);
            }
            let opts = IngestOptions {
                today_iso: today.unwrap_or_else(|| "2026-12-14".to_string()),
                subject_override: ingest_subject,
                salience_override: ingest_salience,
                audience,
                force_core: ingest_core,
                pin: ingest_pin,
            };
            let rep = ingest_raw_text_to_repo(&dir, &raw_body, &opts).unwrap_or_else(|e| {
                eprintln!("ingest error: {e}");
                std::process::exit(1);
            });
            println!(
                "ingested into {} (created={:?}, updated={:?}, superseded={:?}, total_active={})",
                dir.display(),
                rep.created_ids,
                rep.updated_ids,
                rep.superseded_ids,
                rep.total_active
            );
            return;
        }
        "index" => {
            let dir = memory_dir.unwrap_or_else(|| {
                eprintln!("error: --memory <repo_dir> is required");
                std::process::exit(1);
            });
            let count = build_repository_index(&dir).unwrap_or_else(|e| {
                eprintln!("index error: {e}");
                std::process::exit(1);
            });
            println!("indexed {count} active entries in {}", dir.display());
            return;
        }
        "decay" => {
            let dir = memory_dir.unwrap_or_else(|| {
                eprintln!("error: --memory <repo_dir> is required");
                std::process::exit(1);
            });
            let td = today.as_deref().unwrap_or_else(|| {
                eprintln!("error: --today <YYYY-MM-DD> is required for decay");
                std::process::exit(1);
            });
            let (updated, archived) = apply_deterministic_decay(&dir, td).unwrap_or_else(|e| {
                eprintln!("decay error: {e}");
                std::process::exit(1);
            });
            let _ = build_repository_index(&dir);
            println!("decay complete (updated={updated}, archived={archived})");
            return;
        }
        "inject" => {
            let dir = memory_dir.unwrap_or_else(|| {
                eprintln!("error: --memory <repo_dir> is required");
                std::process::exit(1);
            });
            let entries = load_memory_repo(&dir).unwrap_or_else(|e| {
                eprintln!("load error: {e}");
                std::process::exit(1);
            });
            let inj = inject_within_budget(
                &entries,
                &query,
                budget,
                today.as_deref(),
                audience.as_deref(),
            );
            eprintln!(
                "[neveremem budget={}/{} entries={:?}]",
                inj.used_tokens, budget, inj.selected_ids
            );
            println!("{}", inj.to_unlabeled_prose());
            return;
        }
        "bench" => {
            let agent_counts =
                parse_agent_list(explicit_agents_raw.as_deref().unwrap_or("16,64,256"))
                    .unwrap_or_else(|e| {
                        eprintln!("error: {e}");
                        std::process::exit(1);
                    });
            let (model, weight_src) = match weights_path.as_deref() {
                Some(p) => {
                    let st = SafeTensors::load(p).unwrap_or_else(|e| {
                        eprintln!("failed to load safetensors: {e}");
                        std::process::exit(1);
                    });
                    let m = Pnrlm4Model::from_safetensors(&st).unwrap_or_else(|e| {
                        eprintln!("invalid PNRLM4 weights: {e}");
                        std::process::exit(1);
                    });
                    drop(st);
                    (m, p.display().to_string())
                }
                None => (dummy_pnrlm4_model(), "in-memory-dummy".to_string()),
            };
            let engine = SwarmEngine::new(&model, None);
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            let fanout = explicit_fanout.unwrap_or(DEFAULT_TREE_FANOUT);
            cfg.max_pixels = bench_steps;

            println!("babelea-minidora bench (weights={weight_src}, threads={threads}, steps={bench_steps}, fanout={fanout})");
            println!(
                "{:>8} {:>8} {:>8} {:>12} {:>10} {:>12}",
                "agents", "threads", "steps", "total_ms", "ms/step", "pixels/sec"
            );
            for n in agent_counts {
                let mut run_cfg = cfg.clone();
                run_cfg.topology = SwarmTopology::with_agents_and_fanout(n, fanout).unwrap();
                let t0 = Instant::now();
                let _ = engine.generate_with_non_shared_contexts(&[], "bench", &run_cfg);
                let elapsed_s = t0.elapsed().as_secs_f64();
                let total_ms = elapsed_s * 1000.0;
                let ms_per_step = total_ms / (bench_steps as f64);
                let pixels_per_sec = ((n * bench_steps) as f64) / elapsed_s.max(1e-9);
                println!(
                    "{:>8} {:>8} {:>8} {:>12.2} {:>10.2} {:>12.1}",
                    n, threads, bench_steps, total_ms, ms_per_step, pixels_per_sec
                );
            }
            return;
        }
        _ => {}
    }

    let w_path = weights_path.unwrap_or_else(|| {
        eprintln!("error: --weights <model.safetensors> is required");
        std::process::exit(1);
    });

    let t_load = Instant::now();
    let st = SafeTensors::load(&w_path).unwrap_or_else(|e| {
        eprintln!("failed to load safetensors: {e}");
        std::process::exit(1);
    });
    let tensor_count = st.tensors.len();
    let total_params = st.total_params();
    let dtype_summary = st.dtype_summary();
    let disk_mib = (st.file_bytes as f64) / (1024.0 * 1024.0);

    let model = Pnrlm4Model::from_safetensors(&st).unwrap_or_else(|e| {
        eprintln!("invalid PNRLM4 weights: {e}");
        std::process::exit(1);
    });
    drop(st);

    if sub == "inspect" {
        let slow = model.slow_channel_coords(profile.slow_decay_thresh);
        println!(
            "file: {} ({:.2} MiB on-disk)\narchitecture: {}\ntensors: {} ({})\ntotal_params: {} (runtime weights={:.2} MiB, native_f16c={}, 100% frozen)\nagent_state: {} KiB/agent base F32 ({} KiB/agent .bswarm FP16, +32 KiB lazy Virtual GLA on 3.42M)\nslow_channels (a >= {:.2}): {}/1024 dims",
            w_path.display(),
            disk_mib,
            model.arch_name(),
            tensor_count,
            dtype_summary,
            total_params,
            (model.runtime_weight_bytes() as f64) / (1024.0 * 1024.0),
            model.uses_native_f16(),
            model.state_bytes_per_agent() / 1024,
            model.state_bytes_per_agent() / 2048,
            profile.slow_decay_thresh,
            slow.len()
        );
        if let Some(ref gla) = model.gla_adapter {
            println!(
                "  gla_adapter: {} layers (CausalConv1d k=7 + 8-head 32x32 GLA + SwiGLU-1024) | router_weights={:?}",
                gla.blocks.len(),
                gla.router_weights.iter().map(|w| (w * 10000.0).round() / 10000.0).collect::<Vec<_>>()
            );
        }
        for (l, blk) in model.blocks.iter().enumerate() {
            let mut sorted_a = blk.a.to_vec();
            sorted_a.sort_by(|a, b| a.total_cmp(b));
            let med = 0.5 * (sorted_a[127] + sorted_a[128]);
            let n_slow = blk
                .a
                .iter()
                .filter(|&&x| x >= profile.slow_decay_thresh)
                .count();
            println!(
                "  layer {l}: decay min={:.4} median={:.4} max={:.4} slow(>={:.2})={n_slow}/256",
                sorted_a[0], med, sorted_a[255], profile.slow_decay_thresh
            );
        }
        return;
    }

    let rl_mixer = mixer_path.as_deref().map(|p: &Path| {
        let mst = SafeTensors::load(p).unwrap_or_else(|e| {
            eprintln!("failed to load RL mixer weights {}: {e}", p.display());
            std::process::exit(1);
        });
        RlConsensusMixer::from_safetensors(&mst).unwrap_or_else(|e| {
            eprintln!("invalid RL mixer schema: {e}");
            std::process::exit(1);
        })
    });
    let vocab_layer = if sub != "vocab-init" {
        vocab_pod_path.as_deref().map(|vp: &Path| {
            BabeleaVocabLayer::load_bvocab(vp).unwrap_or_else(|e| {
                eprintln!("failed to load .bvocab {}: {e}", vp.display());
                std::process::exit(1);
            })
        })
    } else {
        None
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let engine = SwarmEngine::new(&model, rl_mixer.as_ref()).with_vocab_layer(vocab_layer.as_ref());
    let n_agents = cfg.topology.num_agents();
    let eff_m = (n_agents as f64) * ((model.param_count() as f64) / 1_000_000.0);
    let state_kb = (n_agents * model.state_bytes_per_agent()) / 1024;
    let topo_label = cfg.topology.label();

    match sub {
        "ask" => {
            let dir = memory_dir.unwrap_or_else(|| {
                eprintln!("error: --memory <repo_dir> is required for ask");
                std::process::exit(1);
            });
            if query.is_empty() {
                eprintln!("error: --query <text> is required for ask");
                std::process::exit(1);
            }
            let t0 = Instant::now();
            let entries = load_memory_repo(&dir).unwrap_or_else(|e| {
                eprintln!("load error: {e}");
                std::process::exit(1);
            });
            let inj = inject_within_budget(
                &entries,
                &query,
                budget,
                today.as_deref(),
                audience.as_deref(),
            );

            match decoder {
                DecoderBackend::Raw => {
                    let slots = inj.to_non_shared_swarm_slots(cfg.topology.max_non_shared_slots());
                    let aligned_prompt = build_aligned_assistant_prompt_for_model(&model, &query);
                    let ans =
                        engine.generate_with_non_shared_contexts(&slots, &aligned_prompt, &cfg);
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[raw-decode topology={topo_label} agents={n_agents} eff={eff_m:.2}M mem_tok={}/{} load={load_ms:.1}ms gen={elapsed_ms:.1}ms]",
                        inj.used_tokens, budget
                    );
                    println!("{ans}");
                }
                DecoderBackend::Engram => {
                    let (core_premise, evidence_slots) =
                        inj.to_grounded_evidence_slots(cfg.topology.max_non_shared_slots());
                    if show_injected {
                        eprintln!(
                            "--- injected ({}/{} tok, {} evidence slots -> {} agents) ---",
                            inj.used_tokens,
                            budget,
                            evidence_slots.len(),
                            n_agents
                        );
                        if !core_premise.is_empty() {
                            eprintln!("  [core] {core_premise}");
                        }
                        for (si, (sl, elig)) in evidence_slots.iter().enumerate() {
                            let kind = if *elig { "fact/ep" } else { "intent" };
                            eprintln!("  [slot {si} ({kind})] {sl}");
                        }
                    }
                    let ans = engine.generate_grounded(
                        &core_premise,
                        &evidence_slots,
                        &query,
                        &cfg,
                        copy_boost,
                    );
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[engram topology={topo_label} agents={n_agents} eff={eff_m:.2}M mem_tok={}/{} slots={} load={load_ms:.1}ms gen={elapsed_ms:.1}ms]",
                        inj.used_tokens,
                        budget,
                        evidence_slots.len()
                    );
                    println!("{ans}");
                }
                DecoderBackend::Exoskeleton | DecoderBackend::Hybrid => {
                    let is_hybrid = matches!(decoder, DecoderBackend::Hybrid);
                    let exo = if is_hybrid {
                        MinidoraExoskeleton::new_hybrid(&engine, profile)
                    } else {
                        MinidoraExoskeleton::new(&engine, profile)
                    };
                    if show_injected {
                        let compiled = exo.compile_from_injection(&inj, &query);
                        eprintln!(
                            "--- {} micro-slots ({}/{} tok, style={:?}, slow_dims={}) ---",
                            if is_hybrid { "hybrid" } else { "exoskeleton" },
                            inj.used_tokens,
                            budget,
                            compiled.style,
                            exo.slow_channel_count()
                        );
                        for (si, sl) in compiled.slots.iter().enumerate() {
                            eprintln!(
                                "  [slot {si} role={:?} px={}] {}",
                                sl.role,
                                sl.aligned_pixels.len(),
                                sl.text
                            );
                        }
                    }
                    let out = exo.answer_injection(&query, &inj, &cfg);
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[{} topology={topo_label} agents={n_agents} eff={eff_m:.2}M mem_tok={}/{} slots={} res={:.3} engram_win={} gated={} load={load_ms:.1}ms exec={elapsed_ms:.1}ms]",
                        if is_hybrid { "hybrid" } else { "exoskeleton" },
                        out.used_tokens,
                        budget,
                        out.active_slots,
                        out.top_resonance,
                        out.engram_selected,
                        out.gated
                    );
                    println!("{}", out.answer);
                }
            }
        }
        "generate" => {
            if prompt.is_empty() {
                eprintln!("error: --prompt <text> is required for generate");
                std::process::exit(1);
            }
            let aligned = build_aligned_assistant_prompt_for_model(&model, &prompt);
            let t0 = Instant::now();
            let ans = engine.generate_with_non_shared_contexts(&[], &aligned, &cfg);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[topology={topo_label} agents={n_agents} eff={eff_m:.2}M state={state_kb}KB load={load_ms:.1}ms gen={elapsed_ms:.1}ms]"
            );
            println!("{ans}");
        }
        "answer" => {
            if query.is_empty() {
                eprintln!("error: --query <text> is required for answer");
                std::process::exit(1);
            }
            let t0 = Instant::now();
            let (ans, gated, used_toks) = match decoder {
                DecoderBackend::Engram => answer_babelea_pack_with_boost(
                    &engine, &query, &pack, "high", budget, copy_boost, &cfg,
                ),
                DecoderBackend::Exoskeleton => answer_babelea_pack_with_profile(
                    &engine, &query, &pack, "high", budget, &profile, &cfg,
                ),
                _ => {
                    let exo = MinidoraExoskeleton::new_hybrid(&engine, profile);
                    let r = exo.answer_raw_pack(&query, &pack, "high", budget, &cfg);
                    (r.answer, r.gated, r.used_tokens)
                }
            };
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[topology={topo_label} agents={n_agents} eff={eff_m:.2}M budget_tok={used_toks}/{budget} gated={gated} exec={elapsed_ms:.1}ms]"
            );
            println!("{ans}");
        }
        "pipe" => {
            let (q_by_id, q_ordered): (HashMap<String, String>, Vec<String>) =
                if let Some(qf) = queries_file.as_deref() {
                    load_queries_sidecar(qf).unwrap_or_else(|e| {
                        eprintln!("{e}");
                        std::process::exit(1);
                    })
                } else {
                    (HashMap::new(), Vec::new())
                };

            let stdin = io::stdin();
            let stdout = io::stdout();
            let mut out = io::BufWriter::new(stdout.lock());
            let exo = if matches!(decoder, DecoderBackend::Hybrid) {
                MinidoraExoskeleton::new_hybrid(&engine, profile)
            } else {
                MinidoraExoskeleton::new(&engine, profile)
            };
            for (line_idx, line_res) in stdin.lock().lines().enumerate() {
                let Ok(line) = line_res else { break };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(rec) = parse_babelea_jsonl_line(trimmed) else {
                    continue;
                };
                let q = if !rec.query.is_empty() {
                    rec.query.as_str()
                } else if let Some(found) = q_by_id.get(&rec.id) {
                    found.as_str()
                } else if let Some(found) = q_ordered.get(line_idx) {
                    found.as_str()
                } else {
                    query.as_str()
                };
                let t0 = Instant::now();
                let (ans, gated, used_toks, res_score) = match decoder {
                    DecoderBackend::Engram if !rec.passthrough => {
                        let eff_pack = rec.effective_pack();
                        let (a, g, u) = answer_babelea_pack_with_boost(
                            &engine,
                            q,
                            &eff_pack,
                            &rec.confidence,
                            budget,
                            copy_boost,
                            &cfg,
                        );
                        (a, g, u, 1.0f32)
                    }
                    _ => answer_babelea_record_with_profile(&exo, q, &rec, budget, &cfg),
                };
                let reader_us = t0.elapsed().as_micros();
                if let Err(e) = writeln!(
                    out,
                    "{{\"id\":{},\"query\":{},\"passthrough\":{},\"topology\":{},\"agents\":{},\"gated\":{},\"answer\":{},\"injected_tokens\":{},\"budget\":{},\"resonance\":{:.4},\"hits\":{},\"reader_latency_us\":{}}}",
                    json_escape(&rec.id),
                    json_escape(q),
                    rec.passthrough,
                    json_escape(&topo_label),
                    n_agents,
                    gated,
                    json_escape(&ans),
                    used_toks,
                    budget,
                    res_score,
                    rec.hits,
                    reader_us
                ).and_then(|_| out.flush()) {
                    if e.kind() == io::ErrorKind::BrokenPipe {
                        break;
                    }
                    eprintln!("pipe write error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "tune" => {
            let qa_file = qa_path.unwrap_or_else(|| {
                eprintln!("error: --qa <bench.jsonl> is required for tune");
                std::process::exit(1);
            });
            let cases = load_qa_bench_jsonl(&qa_file).unwrap_or_else(|e| {
                eprintln!("failed to load QA benchmark {}: {e}", qa_file.display());
                std::process::exit(1);
            });
            let t0 = Instant::now();
            let report = tune_exoskeleton_profile(
                &engine,
                &cases,
                profile,
                budget,
                &cfg,
                tune_rounds.max(1),
            );
            let elapsed_s = t0.elapsed().as_secs_f64();
            eprintln!(
                "[tune cases={} agents={} rounds={} initial_f1={:.4} -> final_f1={:.4} elapsed={:.2}s]",
                report.cases,
                n_agents,
                tune_rounds.max(1),
                report.initial_f1,
                report.final_f1,
                elapsed_s
            );
            if let Some(ref dest) = out_path {
                report.best_profile.save_json(dest).unwrap_or_else(|e| {
                    eprintln!("failed to write profile {}: {e}", dest.display());
                    std::process::exit(1);
                });
                eprintln!("saved tuned MinidoraTuningProfile -> {}", dest.display());
            }
            print!("{}", report.best_profile.to_json_pretty());
        }
        "swarm-init" => {
            let dir = memory_dir.unwrap_or_else(|| {
                eprintln!("error: --memory <repo_dir> is required for swarm-init");
                std::process::exit(1);
            });
            let dest = out_path.or(swarm_pod_path).unwrap_or_else(|| {
                eprintln!("error: --out <pod.bswarm> is required for swarm-init");
                std::process::exit(1);
            });
            let t0 = Instant::now();
            let pod = PersistentSwarmPod::build_from_repo(&model, &dir, n_agents).unwrap_or_else(|e| {
                eprintln!("swarm-init error: {e}");
                std::process::exit(1);
            });
            let bytes = pod.save_bswarm(&dest).unwrap_or_else(|e| {
                eprintln!("failed to save .bswarm: {e}");
                std::process::exit(1);
            });
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "initialized {} persistent specialists ({}) -> {} ({:.1} KiB FP16 pod in {:.1}ms)",
                pod.specialists.len(),
                pod.arch_name,
                dest.display(),
                (bytes as f64) / 1024.0,
                elapsed_ms
            );
            for sp in &pod.specialists {
                println!(
                    "  [agent {:2}] domain={:24} slots={}",
                    sp.agent_id,
                    sp.domain,
                    sp.slots.len()
                );
            }
        }
        "swarm-ask" => {
            let pod_file = swarm_pod_path.unwrap_or_else(|| {
                eprintln!("error: --swarm <pod.bswarm> is required for swarm-ask");
                std::process::exit(1);
            });
            if query.is_empty() {
                eprintln!("error: --query <text> is required for swarm-ask");
                std::process::exit(1);
            }
            let t0 = Instant::now();
            let mut pod = PersistentSwarmPod::load_bswarm(&pod_file).unwrap_or_else(|e| {
                eprintln!("failed to load {}: {e}", pod_file.display());
                std::process::exit(1);
            });
            let pod_load_ms = t0.elapsed().as_secs_f64() * 1000.0;

            if let Some(ref rem_txt) = remember_text {
                let dir = memory_dir.unwrap_or_else(|| {
                    eprintln!("error: --memory <repo_dir> is required with --remember");
                    std::process::exit(1);
                });
                let td = today.as_deref().unwrap_or("2026-12-15");
                let updated = pod
                    .absorb_incremental_text(&model, &dir, rem_txt, td)
                    .unwrap_or_else(|e| {
                        eprintln!("incremental remember error: {e}");
                        std::process::exit(1);
                    });
                if updated > 0 {
                    let _ = pod.save_bswarm(&pod_file);
                }
            }

            let t_q = Instant::now();
            let res = pod.query_stigmergic(&engine, &profile, &query, max_waves, budget, &cfg);
            let q_ms = t_q.elapsed().as_secs_f64() * 1000.0;
            let wave_summary: Vec<String> = res
                .activated_agents
                .iter()
                .map(|a| format!("w{}:#{}({},e={:.3})", a.wave, a.agent_id, a.domain, a.gla_energy))
                .collect();
            eprintln!(
                "[stigmergy specialists={} waves_fired={}/{} active={:?} blackboard={:?} pod_load={pod_load_ms:.1}ms exec={q_ms:.1}ms gated={}]",
                pod.specialists.len(),
                res.waves_fired,
                max_waves,
                wave_summary,
                res.blackboard_symbols,
                res.gated
            );
            println!("{}", res.answer);
        }
        "vocab-init" => {
            let dest = out_path.or(vocab_pod_path).unwrap_or_else(|| {
                eprintln!("error: --out <vocab.bvocab> is required for vocab-init");
                std::process::exit(1);
            });
            let t0 = Instant::now();
            let empty_dir = PathBuf::from("");
            let repo_ref = memory_dir.as_deref().unwrap_or(empty_dir.as_path());
            let vl = BabeleaVocabLayer::build_from_repo(
                &model,
                repo_ref,
                &vocab_add_specs,
                ridge_lambda,
            )
            .unwrap_or_else(|e| {
                eprintln!("vocab-init error: {e}");
                std::process::exit(1);
            });
            let bytes = vl.save_bvocab(&dest).unwrap_or_else(|e| {
                eprintln!("failed to save .bvocab: {e}");
                std::process::exit(1);
            });
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "initialized Babelea FP16 Vocab Layer ({}) -> {} (entries={}, anchors={}, f16_ridge={} KiB, pod={:.1} KiB in {:.1}ms)",
                vl.arch_name,
                dest.display(),
                vl.entries.len(),
                vl.anchors.len(),
                vl.ridge.byte_len() / 1024,
                (bytes as f64) / 1024.0,
                elapsed_ms
            );
        }
        "vocab-ask" => {
            let Some(ref vl) = vocab_layer else {
                eprintln!("error: --vocab <vocab.bvocab> is required for vocab-ask");
                std::process::exit(1);
            };
            let dir = memory_dir.unwrap_or_else(|| {
                eprintln!("error: --memory <repo_dir> is required for vocab-ask");
                std::process::exit(1);
            });
            if query.is_empty() {
                eprintln!("error: --query <text> is required for vocab-ask");
                std::process::exit(1);
            }
            let t0 = Instant::now();
            let entries = load_memory_repo(&dir).unwrap_or_else(|e| {
                eprintln!("load error: {e}");
                std::process::exit(1);
            });
            let inj = inject_within_budget(
                &entries,
                &query,
                budget,
                today.as_deref(),
                audience.as_deref(),
            );
            match decoder {
                DecoderBackend::Engram => {
                    let (core_premise, evidence_slots) =
                        inj.to_grounded_evidence_slots(cfg.topology.max_non_shared_slots());
                    let (ans, jumps) = vl.generate_grounded_vocab_jump(
                        &engine,
                        &core_premise,
                        &evidence_slots,
                        &query,
                        &cfg,
                        copy_boost,
                    );
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[vocab-engram entries={} copy_jumps={jumps} f16_ridge={} agents={n_agents} exec={elapsed_ms:.1}ms]",
                        vl.entries.len(),
                        vl.ridge.is_f16()
                    );
                    println!("{ans}");
                }
                _ => {
                    let exo = MinidoraExoskeleton::new_hybrid(&engine, profile);
                    let out = exo.answer_injection(&query, &inj, &cfg);
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[vocab-hybrid entries={} f16_ridge={} slots={} res={:.3} engram_win={} gated={} exec={elapsed_ms:.1}ms]",
                        vl.entries.len(),
                        vl.ridge.is_f16(),
                        out.active_slots,
                        out.top_resonance,
                        out.engram_selected,
                        out.gated
                    );
                    println!("{}", out.answer);
                }
            }
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            print_usage();
            std::process::exit(1);
        }
    }
}

fn parse_agent_list(raw: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let n: usize = trimmed
            .parse()
            .map_err(|_| format!("invalid agent count '{trimmed}' in --agents"))?;
        if n == 0 {
            return Err("agent count must be >= 1".to_string());
        }
        out.push(n);
    }
    if out.is_empty() {
        return Err("--agents requires at least one integer >= 1".to_string());
    }
    Ok(out)
}

fn dummy_pnrlm4_model() -> Pnrlm4Model {
    let mut blocks = Vec::with_capacity(NL);
    for l in 0..NL {
        let sign = if l % 2 == 0 { 1.0 } else { -1.0 };
        blocks.push(Pnrlm4Block {
            a: [0.5; E],
            n1: [1.0; E],
            n2: [1.0; E],
            wi: WeightBuf::F32(vec![0.01 * sign; E * E]),
            wo: WeightBuf::F32(vec![0.01 * sign; E * E]),
            u_kern: vec![0.05; NH * RK * HD],
            w_kern: vec![0.05; NH * RK * HD],
            wgu: WeightBuf::F32(vec![0.01; 2 * MF * E]),
            wd: WeightBuf::F32(vec![0.01; E * MF]),
        });
    }
    let blocks: [Pnrlm4Block; NL] = blocks.try_into().expect("NL blocks");
    let mut br = [0.0f32; V];
    let mut bg = [0.0f32; V];
    let mut bb = [0.0f32; V];
    br[b'a' as usize] = 4.0;
    bg[b'b' as usize] = 4.0;
    bb[b'c' as usize] = 4.0;

    Pnrlm4Model {
        e0: vec![0.01; V * E],
        e1: vec![0.01; V * E],
        e2: vec![0.01; V * E],
        blocks,
        nf: [1.0; E],
        gla_adapter: None,
        cr: vec![0.01; V * E],
        cg: vec![0.01; V * E],
        wr: vec![0.01; V * E],
        br,
        wg: vec![0.01; V * E],
        bg,
        wb: vec![0.01; V * E],
        bb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_agent_list() {
        assert_eq!(parse_agent_list("16,64,256").unwrap(), vec![16, 64, 256]);
        assert_eq!(parse_agent_list(" 8 ").unwrap(), vec![8]);
        assert!(parse_agent_list("0").is_err());
        assert!(parse_agent_list("").is_err());
        assert!(parse_agent_list("abc").is_err());
    }

    #[test]
    fn test_bench_dummy_model_smoke() {
        let model = dummy_pnrlm4_model();
        let engine = SwarmEngine::new(&model, None);
        let cfg = SwarmConfig {
            topology: SwarmTopology::with_agents_and_fanout(4, DEFAULT_TREE_FANOUT).unwrap(),
            max_pixels: 4,
            ..Default::default()
        };
        let out = engine.generate_with_non_shared_contexts(&[], "bench", &cfg);
        assert!(!out.is_empty());
    }
}
