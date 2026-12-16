use babelea_minidora_1m::pnrlm4::Pnrlm4Model;
use std::env;
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage: babelea-minidora-1m <weights.safetensors> <query> [--temp 0.35] [--max-pixels 80]"
        );
        std::process::exit(1);
    }
    let weights_path = &args[1];
    let query = &args[2];
    let mut temp = 0.35f32;
    let mut max_pixels = 80usize;

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--temp" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(0.35);
                i += 2;
            }
            "--max-pixels" if i + 1 < args.len() => {
                max_pixels = args[i + 1].parse().unwrap_or(80);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let t_load = Instant::now();
    let model = Pnrlm4Model::load(weights_path).unwrap_or_else(|e| {
        eprintln!("Error loading model: {e}");
        std::process::exit(1);
    });
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let t_gen = Instant::now();
    let (ans, n_px) = model.generate(query, max_pixels, temp, 0.85, 1.15, 42);
    let gen_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
    let px_s = (n_px as f64) / (gen_ms / 1000.0).max(1e-6);

    println!("{ans}");
    eprintln!(
        "[babelea-minidora-1m] params={} (E={}, MF={}, NL={}) | load={load_ms:.1}ms | gen={n_px}px in {gen_ms:.1}ms ({px_s:.0} px/s)",
        model.param_count(),
        model.dims.e,
        model.dims.mf,
        model.dims.nl
    );
}
