//! cargo run --release --example bench_inference -- model.safetensors [iterations]

use babelea_minidora::pnrlm4::{AgentState, Pnrlm4Model, XorShift64, E};
use babelea_minidora::safetensors::SafeTensors;
use babelea_minidora::swarm::{SwarmConfig, SwarmEngine, SwarmTopology};
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

fn checksum(values: impl IntoIterator<Item = u64>) -> u64 {
    values.into_iter().fold(0xcbf29ce484222325, |hash, v| {
        (hash ^ v).wrapping_mul(0x100000001b3)
    })
}

fn state_checksum(state: &AgentState, hidden: &[f32; E]) -> u64 {
    checksum(
        state
            .layers
            .iter()
            .flatten()
            .chain(hidden)
            .map(|x| x.to_bits() as u64),
    )
}

fn measure(label: &str, iterations: usize, mut run: impl FnMut() -> u64) {
    let expected = black_box(run());
    let start = Instant::now();
    for _ in 0..iterations {
        assert_eq!(black_box(run()), expected);
    }
    println!(
        "{label:<20} {:>10.3} ms  checksum={expected:016x}",
        start.elapsed().as_secs_f64() * 1000.0 / iterations as f64
    );
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("expected model.safetensors [iterations]")?;
    let iterations = args
        .next()
        .unwrap_or_else(|| "3".into())
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    if iterations == 0 {
        return Err("iterations must be positive".into());
    }
    let model = Pnrlm4Model::from_safetensors(&SafeTensors::load(Path::new(&path))?)?;
    let pixels: Vec<[u8; 3]> = (0..128)
        .map(|i| [i as u8, (i * 3) as u8, (i * 7) as u8])
        .collect();
    println!(
        "iterations={iterations} warmup=1 threads={}",
        std::thread::available_parallelism().map_or(1, |n| n.get())
    );

    measure("prefill/128 pixels", iterations, || {
        let mut state = AgentState::new();
        let hidden = model.encode_pixels_unscaled(black_box(&pixels), &mut state, 0.035, 42, 3);
        state_checksum(&state, &hidden)
    });

    measure("decode/64 pixels", iterations, || {
        let mut state = AgentState::new();
        let mut rng = XorShift64::new(42);
        let mut rgb = pixels[0];
        let mut hidden = [0.0; E];
        for step in 0..64 {
            hidden = model.step_pixel_unscaled(rgb, &mut state, 0.035, 42 + step * 104_729, 3);
            rgb = model.decode_rgb(&model.apply_final_norm(&hidden), &mut rng, 0.3, 20, &[]);
        }
        checksum([
            state_checksum(&state, &hidden),
            u32::from_le_bytes([rgb[0], rgb[1], rgb[2], 0]) as u64,
        ])
    });

    let engine = SwarmEngine::new(&model, None);
    let contexts = ["雨の日は玄関の傘を持って出る。".to_string()];
    let prompt = "雨が降ったらどうすればいいですか？  \n### アシスタント:\n";
    for agents in [1, 8, 17, 64] {
        let cfg = SwarmConfig {
            topology: SwarmTopology::with_agents_and_fanout(agents, 8)?,
            max_pixels: 32,
            ..SwarmConfig::default()
        };
        measure(&format!("generate/{agents} agents"), iterations, || {
            let output = engine.generate_with_non_shared_contexts(&contexts, prompt, &cfg);
            checksum(output.bytes().map(u64::from))
        });
    }
    Ok(())
}
