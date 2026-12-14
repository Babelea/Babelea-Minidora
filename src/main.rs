//! `babelea-minidora` CLI.
//!
//! Subcommands:
//! - `babelea-minidora inspect --weights <model.safetensors>`
//! - `babelea-minidora generate --weights <model.safetensors> --prompt <text> [--mode single|3/8|3/8/8] [--max-pixels N] [--temp F] [--noise F] [--mixer <rl_mixer.safetensors>]`
//! - `babelea-minidora answer --weights <model.safetensors> --query <text> --pack <facts> [--mode 3/8|3/8/8] [--max-pixels N] [--mixer <rl_mixer.safetensors>]`
//! - `babelea-minidora pipe --weights <model.safetensors> [--mode 3/8|3/8/8] [--max-pixels N] [--query <fallback_query>] [--mixer <rl_mixer.safetensors>]`

use babelea_minidora::babelea::{answer_babelea_pack, json_escape, parse_babelea_jsonl_line};
use babelea_minidora::pnrlm4::Pnrlm4Model;
use babelea_minidora::safetensors::SafeTensors;
use babelea_minidora::swarm::{RlConsensusMixer, SwarmConfig, SwarmEngine, SwarmMode};
use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "Usage:
  babelea-minidora inspect  --weights <model.safetensors>
  babelea-minidora generate --weights <model.safetensors> --prompt <text> [--mode single|3/8|3/8/8] [--max-pixels N] [--temp F] [--noise F] [--seed N] [--mixer <rl.safetensors>]
  babelea-minidora answer   --weights <model.safetensors> --query <text> --pack <babelea_pack> [--mode 3/8|3/8/8] [--max-pixels N] [--mixer <rl.safetensors>]
  babelea-minidora pipe     --weights <model.safetensors> [--mode 3/8|3/8/8] [--max-pixels N] [--mixer <rl.safetensors>]"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }

    let sub = args[0].as_str();
    let mut weights_path: Option<PathBuf> = None;
    let mut mixer_path: Option<PathBuf> = None;
    let mut prompt = String::new();
    let mut query = String::new();
    let mut pack = String::new();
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
            "--mode" | "-m" if i + 1 < args.len() => {
                cfg.mode = SwarmMode::parse(&args[i + 1]).unwrap_or_else(|e| {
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
                cfg.comm_rounds = args[i + 1].parse().unwrap_or(2);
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

    let w_path = weights_path.unwrap_or_else(|| {
        eprintln!("error: --weights <model.safetensors> is required");
        std::process::exit(1);
    });

    let t_load = Instant::now();
    let st = SafeTensors::load(&w_path).unwrap_or_else(|e| {
        eprintln!("failed to load safetensors: {e}");
        std::process::exit(1);
    });

    if sub == "inspect" {
        println!(
            "file: {}\ntensors: {}\ntotal_params: {} ({:.2} MiB F32 equiv)",
            w_path.display(),
            st.tensors.len(),
            st.total_params(),
            (st.total_params() * 4) as f64 / (1024.0 * 1024.0)
        );
        let mut names: Vec<&String> = st.tensors.keys().collect();
        names.sort();
        for name in names {
            let t = &st.tensors[name];
            println!("  {name:<16} shape={:?}", t.shape);
        }
        return;
    }

    let model = Pnrlm4Model::from_safetensors(&st).unwrap_or_else(|e| {
        eprintln!("invalid PNRLM4 weights: {e}");
        std::process::exit(1);
    });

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
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let engine = SwarmEngine::new(&model, rl_mixer.as_ref());

    match sub {
        "generate" => {
            if prompt.is_empty() {
                eprintln!("error: --prompt <text> is required for generate");
                std::process::exit(1);
            }
            let formatted = format!("{prompt}  \n### アシスタント:\n");
            let t0 = Instant::now();
            let ans = engine.generate_with_non_shared_contexts(&[], &formatted, &cfg);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[mode={} agents={} load={:.1}ms gen={:.1}ms]",
                cfg.mode.as_str(),
                cfg.mode.num_agents(),
                load_ms,
                elapsed_ms
            );
            println!("{ans}");
        }
        "answer" => {
            if query.is_empty() {
                eprintln!("error: --query <text> is required for answer");
                std::process::exit(1);
            }
            let t0 = Instant::now();
            let (ans, gated) = answer_babelea_pack(&engine, &query, &pack, "high", &cfg);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[mode={} agents={} gated={} gen={:.1}ms]",
                cfg.mode.as_str(),
                cfg.mode.num_agents(),
                gated,
                elapsed_ms
            );
            println!("{ans}");
        }
        "pipe" => {
            let stdin = io::stdin();
            let stdout = io::stdout();
            let mut out = io::BufWriter::new(stdout.lock());
            for line_res in stdin.lock().lines() {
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
                } else {
                    query.as_str()
                };
                let t0 = Instant::now();
                let (ans, gated) =
                    answer_babelea_pack(&engine, q, &rec.pack, &rec.confidence, &cfg);
                let reader_us = t0.elapsed().as_micros();
                let _ = writeln!(
                    out,
                    "{{\"id\":{},\"mode\":{},\"gated\":{},\"answer\":{},\"pack_tokens\":{},\"hits\":{},\"reader_latency_us\":{}}}",
                    json_escape(&rec.id),
                    json_escape(cfg.mode.as_str()),
                    gated,
                    json_escape(&ans),
                    rec.tokens,
                    rec.hits,
                    reader_us
                );
                let _ = out.flush();
            }
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            print_usage();
            std::process::exit(1);
        }
    }
}
