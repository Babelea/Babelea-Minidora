//! `babelea-minidora` CLI — supports arbitrary Swarm sizes `N = 1 .. ∞` (`--agents N`, `--fanout F`,
//! or `--mode <N | flat:N | auto:N:F | AxBxC | 3/8 | 3/8/8>`).

use babelea_minidora::babelea::{
    answer_babelea_pack_with_budget, json_escape, parse_babelea_jsonl_line,
};
use babelea_minidora::neveremem::{
    apply_deterministic_decay, build_repository_index, inject_within_budget, load_memory_repo,
    DEFAULT_NEVEREMEM_BUDGET,
};
use babelea_minidora::pnrlm4::{Pnrlm4Block, Pnrlm4Model, E, MF, NH, NL, RK, HD, V};
use babelea_minidora::safetensors::SafeTensors;
use babelea_minidora::swarm::{
    RlConsensusMixer, SwarmConfig, SwarmEngine, SwarmTopology, DEFAULT_TREE_FANOUT,
};
use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn print_usage() {
    eprintln!(
        "Usage:
  babelea-minidora ask      --memory <repo_dir> --weights <model.safetensors> --query <text> [--agents N] [--fanout F] [--mode SPEC] [--budget 100] [--today YYYY-MM-DD] [--show-injected]
  babelea-minidora inject   --memory <repo_dir> --query <text> [--budget 100] [--today YYYY-MM-DD]
  babelea-minidora index    --memory <repo_dir>
  babelea-minidora decay    --memory <repo_dir> --today <YYYY-MM-DD>
  babelea-minidora generate --weights <model.safetensors> --prompt <text> [--agents N] [--fanout F] [--mode SPEC] [--max-pixels N] [--temp F] [--noise F] [--mixer <rl.safetensors>]
  babelea-minidora answer   --weights <model.safetensors> --query <text> --pack <text> [--agents N] [--fanout F] [--mode SPEC] [--budget 100] [--mixer <rl.safetensors>]
  babelea-minidora pipe     --weights <model.safetensors> [--agents N] [--fanout F] [--mode SPEC] [--budget 100] [--mixer <rl.safetensors>]
  babelea-minidora bench    [--agents 16,64,256] [--steps 32] [--weights <model.safetensors>] [--fanout F] [--rounds R] [--seed S]
  babelea-minidora inspect  --weights <model.safetensors>

Swarm Topology Options:
  --agents, -n <N>    Any positive integer agent count (e.g. 1, 5, 17, 64, 100, 512)
  --fanout <F>        Max tree reduction fanout when using --agents (default 8; 0 = flat single-tier)
  --mode, -m <SPEC>   Topology shorthand: <N>, flat:<N>, auto:<N>:<F>, <A>x<B>x<C>, single, 3/8, 3/8/8"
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
    let mut prompt = String::new();
    let mut query = String::new();
    let mut pack = String::new();
    let mut today: Option<String> = None;
    let mut audience: Option<String> = None;
    let mut budget: usize = DEFAULT_NEVEREMEM_BUDGET;
    let mut show_injected = false;
    let mut explicit_agents_raw: Option<String> = None;
    let mut explicit_fanout: Option<usize> = None;
    let mut bench_steps: usize = 32;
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
            let fanout = explicit_fanout.unwrap_or(DEFAULT_TREE_FANOUT);
            cfg.topology = SwarmTopology::with_agents_and_fanout(n, fanout).unwrap();
        } else if let Some(f) = explicit_fanout {
            let current_n = cfg.topology.num_agents();
            cfg.topology = SwarmTopology::with_agents_and_fanout(current_n, f).unwrap();
        }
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
        "bench" => {
            let agent_counts = parse_agent_list(
                explicit_agents_raw.as_deref().unwrap_or("16,64,256"),
            )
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
    drop(st);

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
            let slots = inj.to_non_shared_swarm_slots(cfg.topology.max_non_shared_slots());
            if show_injected {
                eprintln!(
                    "--- injected ({}/{} tok, {} non-shared slots -> {} agents) ---",
                    inj.used_tokens,
                    budget,
                    slots.len(),
                    n_agents
                );
                for (si, sl) in slots.iter().enumerate() {
                    eprintln!("  [slot {si}] {}", sl.trim().replace('\n', " / "));
                }
            }
            let shared_prompt = format!("{query}  \n### アシスタント:\n");
            let ans = engine.generate_with_non_shared_contexts(&slots, &shared_prompt, &cfg);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[topology={topo_label} agents={n_agents} eff={eff_m:.2}M mem_tok={}/{} slots={} load={load_ms:.1}ms gen={elapsed_ms:.1}ms]",
                inj.used_tokens,
                budget,
                slots.len()
            );
            println!("{ans}");
        }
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
            let (ans, gated, used_toks) =
                answer_babelea_pack_with_budget(&engine, &query, &pack, "high", budget, &cfg);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[topology={topo_label} agents={n_agents} eff={eff_m:.2}M budget_tok={used_toks}/{budget} gated={gated} gen={elapsed_ms:.1}ms]"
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
                let (ans, gated, used_toks) = answer_babelea_pack_with_budget(
                    &engine,
                    q,
                    &rec.pack,
                    &rec.confidence,
                    budget,
                    &cfg,
                );
                let reader_us = t0.elapsed().as_micros();
                let _ = writeln!(
                    out,
                    "{{\"id\":{},\"topology\":{},\"agents\":{},\"gated\":{},\"answer\":{},\"injected_tokens\":{},\"budget\":{},\"hits\":{},\"reader_latency_us\":{}}}",
                    json_escape(&rec.id),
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
            wi: vec![0.01 * sign; E * E],
            wo: vec![0.01 * sign; E * E],
            u_kern: vec![0.05; NH * RK * HD],
            w_kern: vec![0.05; NH * RK * HD],
            wgu: vec![0.01; 2 * MF * E],
            wd: vec![0.01; E * MF],
        });
    }
    let blocks: [Pnrlm4Block; NL] = blocks.try_into().expect("NL blocks");
    let mut br = [0.0f32; V];
    let mut bg = [0.0f32; V];
    let mut bb = [0.0f32; V];
    // Bias toward printable ASCII bytes so dummy generation doesn't hit EOT (0) immediately.
    br[b'a' as usize] = 4.0;
    bg[b'b' as usize] = 4.0;
    bb[b'c' as usize] = 4.0;

    Pnrlm4Model {
        e0: vec![0.01; V * E],
        e1: vec![0.01; V * E],
        e2: vec![0.01; V * E],
        blocks,
        nf: [1.0; E],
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
        let mut cfg = SwarmConfig::default();
        cfg.topology = SwarmTopology::with_agents_and_fanout(4, DEFAULT_TREE_FANOUT).unwrap();
        cfg.max_pixels = 4;
        let out = engine.generate_with_non_shared_contexts(&[], "bench", &cfg);
        assert!(!out.is_empty());
    }
}
