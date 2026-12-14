//! `babelea-minidora` CLI — supports arbitrary Swarm sizes `N = 1 .. ∞`, Neveremem 100-token
//! memory repositories, Attention-Free Byte-RGB Engram grounding, and live `babelea pipe` E2E streams.

use babelea_minidora::babelea::{
    answer_babelea_pack_with_boost, json_escape, load_queries_sidecar, parse_babelea_jsonl_line,
};
use babelea_minidora::engram::{build_aligned_assistant_prompt, DEFAULT_COPY_BOOST};
use babelea_minidora::neveremem::{
    apply_deterministic_decay, build_repository_index, inject_within_budget, load_memory_repo,
    DEFAULT_NEVEREMEM_BUDGET,
};
use babelea_minidora::pnrlm4::Pnrlm4Model;
use babelea_minidora::safetensors::SafeTensors;
use babelea_minidora::swarm::{
    RlConsensusMixer, SwarmConfig, SwarmEngine, SwarmTopology, DEFAULT_TREE_FANOUT,
};
use std::collections::HashMap;
use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "Usage:
  babelea-minidora ask      --memory <repo_dir> --weights <model.safetensors> --query <text> [--agents N] [--fanout F] [--mode SPEC] [--budget 100] [--copy-boost F] [--mixer <rl.safetensors>] [--show-injected]
  babelea-minidora inject   --memory <repo_dir> --query <text> [--budget 100] [--today YYYY-MM-DD]
  babelea-minidora index    --memory <repo_dir>
  babelea-minidora decay    --memory <repo_dir> --today <YYYY-MM-DD>
  babelea-minidora generate --weights <model.safetensors> --prompt <text> [--agents N] [--fanout F] [--mode SPEC] [--max-pixels N] [--temp F] [--noise F] [--mixer <rl.safetensors>]
  babelea-minidora answer   --weights <model.safetensors> --query <text> --pack <text> [--agents N] [--fanout F] [--mode SPEC] [--budget 100] [--copy-boost F] [--mixer <rl.safetensors>]
  babelea-minidora pipe     --weights <model.safetensors> [--queries <queries.jsonl>] [--agents N] [--fanout F] [--mode SPEC] [--budget 100] [--copy-boost F] [--mixer <rl.safetensors>]
  babelea-minidora inspect  --weights <model.safetensors>"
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
    let mut memory_dir: Option<PathBuf> = None;
    let mut queries_file: Option<PathBuf> = None;
    let mut prompt = String::new();
    let mut query = String::new();
    let mut pack = String::new();
    let mut today: Option<String> = None;
    let mut audience: Option<String> = None;
    let mut budget: usize = DEFAULT_NEVEREMEM_BUDGET;
    let mut show_injected = false;
    let mut explicit_agents: Option<usize> = None;
    let mut explicit_fanout: Option<usize> = None;
    let mut copy_boost: f32 = DEFAULT_COPY_BOOST;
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
            "--memory" | "-M" if i + 1 < args.len() => {
                memory_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--queries" if i + 1 < args.len() => {
                queries_file = Some(PathBuf::from(&args[i + 1]));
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
            "--budget" | "-b" if i + 1 < args.len() => {
                budget = args[i + 1].parse().unwrap_or(DEFAULT_NEVEREMEM_BUDGET);
                i += 2;
            }
            "--copy-boost" if i + 1 < args.len() => {
                copy_boost = args[i + 1].parse().unwrap_or(copy_boost);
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
            "--agents" | "-n" if i + 1 < args.len() => {
                let n: usize = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --agents requires an integer >= 1");
                    std::process::exit(1);
                });
                if n == 0 {
                    eprintln!("error: --agents must be >= 1");
                    std::process::exit(1);
                }
                explicit_agents = Some(n);
                i += 2;
            }
            "--fanout" if i + 1 < args.len() => {
                let f: usize = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("error: --fanout requires a non-negative integer");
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
                cfg.max_pixels = args[i + 1].parse().unwrap_or(56);
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                cfg.temp = args[i + 1].parse().unwrap_or(0.08);
                i += 2;
            }
            "--topk" if i + 1 < args.len() => {
                cfg.topk = args[i + 1].parse().unwrap_or(6);
                i += 2;
            }
            "--noise" if i + 1 < args.len() => {
                cfg.noise = args[i + 1].parse().unwrap_or(0.030);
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

    if let Some(n) = explicit_agents {
        let fanout = explicit_fanout.unwrap_or(DEFAULT_TREE_FANOUT);
        cfg.topology = SwarmTopology::with_agents_and_fanout(n, fanout).unwrap();
    } else if let Some(f) = explicit_fanout {
        let current_n = cfg.topology.num_agents();
        cfg.topology = SwarmTopology::with_agents_and_fanout(current_n, f).unwrap();
    }

    match sub {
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
    let topo_label = cfg.topology.label();
    let n_agents = cfg.topology.num_agents();
    let eff_m = (n_agents as f64) * 3.420_160;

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
            let ans =
                engine.generate_grounded(&core_premise, &evidence_slots, &query, &cfg, copy_boost);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[topology={topo_label} agents={n_agents} eff={eff_m:.2}M mem_tok={}/{} slots={} load={load_ms:.1}ms gen={elapsed_ms:.1}ms]",
                inj.used_tokens,
                budget,
                evidence_slots.len()
            );
            println!("{ans}");
        }
        "generate" => {
            if prompt.is_empty() {
                eprintln!("error: --prompt <text> is required for generate");
                std::process::exit(1);
            }
            let aligned = build_aligned_assistant_prompt(&prompt);
            let t0 = Instant::now();
            let ans = engine.generate_with_non_shared_contexts(&[], &aligned, &cfg);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[topology={topo_label} agents={n_agents} eff={eff_m:.2}M state={}KB load={load_ms:.1}ms gen={elapsed_ms:.1}ms]",
                n_agents * 4
            );
            println!("{ans}");
        }
        "answer" => {
            if query.is_empty() {
                eprintln!("error: --query <text> is required for answer");
                std::process::exit(1);
            }
            let t0 = Instant::now();
            let (ans, gated, used_toks) = answer_babelea_pack_with_boost(
                &engine, &query, &pack, "high", budget, copy_boost, &cfg,
            );
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[topology={topo_label} agents={n_agents} eff={eff_m:.2}M budget_tok={used_toks}/{budget} gated={gated} gen={elapsed_ms:.1}ms]"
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
                let (ans, gated, used_toks) = answer_babelea_pack_with_boost(
                    &engine,
                    q,
                    &rec.pack,
                    &rec.confidence,
                    budget,
                    copy_boost,
                    &cfg,
                );
                let reader_us = t0.elapsed().as_micros();
                let _ = writeln!(
                    out,
                    "{{\"id\":{},\"query\":{},\"topology\":{},\"agents\":{},\"gated\":{},\"answer\":{},\"injected_tokens\":{},\"budget\":{},\"hits\":{},\"reader_latency_us\":{}}}",
                    json_escape(&rec.id),
                    json_escape(q),
                    json_escape(&topo_label),
                    n_agents,
                    gated,
                    json_escape(&ans),
                    used_toks,
                    budget,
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
