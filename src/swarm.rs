//! Shared-weight Swarm execution (`Single`, `3/8` 8-agent, and `3/8/8` 64-agent 2-tier fractal)
//! with `std::thread::scope` parallel execution and pluggable RL / Cosine consensus policies.

use crate::pnrlm4::{pack_utf8_to_pixels, sigmoid, AgentState, Pnrlm4Model, XorShift64, E};
use crate::safetensors::SafeTensors;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwarmMode {
    /// 1 agent (`3.42M`, `4 KB` state).
    Single,
    /// 8 agents (`3.42M x 8 = 27.36M` effective, `32 KB` state).
    Swarm3x8,
    /// 64 agents in 8 clusters x 8 agents (`3.42M x 64 = 218.88M` effective, `256 KB` state).
    Swarm3x8x8,
}

impl SwarmMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "1" | "single" => Ok(Self::Single),
            "8" | "3/8" | "3x8" | "swarm-8" => Ok(Self::Swarm3x8),
            "64" | "3/8/8" | "3x8x8" | "swarm-64" => Ok(Self::Swarm3x8x8),
            other => Err(format!(
                "unknown swarm mode '{other}' (expected single, 3/8, or 3/8/8)"
            )),
        }
    }

    pub fn num_agents(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Swarm3x8 => 8,
            Self::Swarm3x8x8 => 64,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Swarm3x8 => "3/8",
            Self::Swarm3x8x8 => "3/8/8",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SwarmConfig {
    pub mode: SwarmMode,
    pub max_pixels: usize,
    pub temp: f32,
    pub topk: usize,
    pub noise: f32,
    pub comm_rounds: usize,
    pub seed: u64,
}

impl Default for SwarmConfig {
    fn default() -> Self {
        Self {
            mode: SwarmMode::Swarm3x8,
            max_pixels: 64,
            temp: 0.30,
            topk: 20,
            noise: 0.035,
            comm_rounds: 2,
            seed: 42,
        }
    }
}

/// Optional trainable RL / MARL 8-way consensus policy weights (`~132K` params).
/// Can be reused fractally at both Tier 1 (8 agents -> 1 cluster) and Tier 2 (8 clusters -> global).
#[derive(Clone, Debug)]
pub struct RlConsensusMixer {
    pub w_score: Vec<f32>, // (1, 256) agent salience scorer
    pub w_gate: Vec<f32>,  // (256, 256) difference pull gate
    pub w_msg: Vec<f32>,   // (256, 256) message projection
    pub temperature: f32,
}

impl RlConsensusMixer {
    pub fn from_safetensors(st: &SafeTensors) -> Result<Self, String> {
        Ok(Self {
            w_score: st.require("w_score", &[E])?.to_vec(),
            w_gate: st.require("w_gate", &[E, E])?.to_vec(),
            w_msg: st.require("w_msg", &[E, E])?.to_vec(),
            temperature: 4.0,
        })
    }

    pub fn fuse_eight(&self, group: &[[f32; E]; 8], rounds: usize) -> [f32; E] {
        let mut cur = *group;
        let mut weights = [0.125f32; 8];

        for _ in 0..rounds.max(1) {
            // Compute learned policy salience + pairwise cosine centrality
            let cent = cosine_centrality_8(&cur);
            let mut max_s = f32::NEG_INFINITY;
            let mut raw_s = [0.0f32; 8];
            for i in 0..8 {
                let mut pol_dot = 0.0f32;
                for d in 0..E {
                    pol_dot += self.w_score[d] * cur[i][d];
                }
                raw_s[i] = self.temperature * cent[i] + pol_dot;
                if raw_s[i] > max_s {
                    max_s = raw_s[i];
                }
            }
            let mut w_sum = 0.0f32;
            for i in 0..8 {
                weights[i] = (raw_s[i] - max_s).exp();
                w_sum += weights[i];
            }
            for w in &mut weights {
                *w /= w_sum.max(1e-6);
            }

            let mut mean_field = [0.0f32; E];
            for i in 0..8 {
                for d in 0..E {
                    mean_field[d] += weights[i] * cur[i][d];
                }
            }

            let mut msg_proj = [0.0f32; E];
            for r in 0..E {
                let row = &self.w_msg[r * E..(r + 1) * E];
                let mut acc = 0.0f32;
                for c in 0..E {
                    acc += row[c] * mean_field[c];
                }
                msg_proj[r] = acc.tanh();
            }

            for i in 0..8 {
                let mut diff = [0.0f32; E];
                for d in 0..E {
                    diff[d] = mean_field[d] - cur[i][d];
                }
                for r in 0..E {
                    let row = &self.w_gate[r * E..(r + 1) * E];
                    let mut g_acc = 0.0f32;
                    for c in 0..E {
                        g_acc += row[c] * diff[c];
                    }
                    let gate = sigmoid(g_acc);
                    cur[i][r] += 0.35 * gate * msg_proj[r];
                }
            }
        }

        let mut out = [0.0f32; E];
        for i in 0..8 {
            for d in 0..E {
                out[d] += weights[i] * cur[i][d];
            }
        }
        out
    }
}

/// Zero-shot attention-free 8-way mutual communication via pairwise cosine centrality.
/// Suppresses outlier single-agent byte/kanji hallucinations without extra parameters.
pub fn zero_shot_fuse_eight(group: &[[f32; E]; 8], rounds: usize) -> [f32; E] {
    let mut cur = *group;
    let mut weights = [0.125f32; 8];

    for _ in 0..rounds.max(1) {
        let cent = cosine_centrality_8(&cur);
        let mut max_c = f32::NEG_INFINITY;
        for &c in &cent {
            if c > max_c {
                max_c = c;
            }
        }
        let mut sum = 0.0f32;
        for i in 0..8 {
            weights[i] = (4.0 * (cent[i] - max_c)).exp();
            sum += weights[i];
        }
        for w in &mut weights {
            *w /= sum.max(1e-6);
        }

        let mut field = [0.0f32; E];
        for i in 0..8 {
            for d in 0..E {
                field[d] += weights[i] * cur[i][d];
            }
        }
        for i in 0..8 {
            for d in 0..E {
                cur[i][d] = 0.65 * cur[i][d] + 0.35 * field[d];
            }
        }
    }

    let mut out = [0.0f32; E];
    for i in 0..8 {
        for d in 0..E {
            out[d] += weights[i] * cur[i][d];
        }
    }
    out
}

fn cosine_centrality_8(vecs: &[[f32; E]; 8]) -> [f32; 8] {
    let mut unit = [[0.0f32; E]; 8];
    for i in 0..8 {
        let mut norm_sq = 0.0f32;
        for d in 0..E {
            norm_sq += vecs[i][d] * vecs[i][d];
        }
        let inv = 1.0 / (norm_sq.sqrt() + 1e-6);
        for d in 0..E {
            unit[i][d] = vecs[i][d] * inv;
        }
    }
    let mut cent = [0.0f32; 8];
    for i in 0..8 {
        let mut s = 0.0f32;
        for j in 0..8 {
            let mut dot = 0.0f32;
            for d in 0..E {
                dot += unit[i][d] * unit[j][d];
            }
            s += dot;
        }
        cent[i] = s * 0.125;
    }
    cent
}

pub struct SwarmEngine<'a> {
    pub model: &'a Pnrlm4Model,
    pub rl_mixer: Option<&'a RlConsensusMixer>,
}

impl<'a> SwarmEngine<'a> {
    pub fn new(model: &'a Pnrlm4Model, rl_mixer: Option<&'a RlConsensusMixer>) -> Self {
        Self { model, rl_mixer }
    }

    fn fuse_8(&self, group: &[[f32; E]; 8], rounds: usize) -> [f32; E] {
        if let Some(rl) = self.rl_mixer {
            rl.fuse_eight(group, rounds)
        } else {
            zero_shot_fuse_eight(group, rounds)
        }
    }

    fn consensus(&self, mode: SwarmMode, x_agents: &[[f32; E]], rounds: usize) -> [f32; E] {
        match mode {
            SwarmMode::Single => x_agents[0],
            SwarmMode::Swarm3x8 => {
                let mut g = [[0.0f32; E]; 8];
                g.copy_from_slice(&x_agents[..8]);
                self.fuse_8(&g, rounds)
            }
            SwarmMode::Swarm3x8x8 => {
                // Fractal 2-tier consensus: 8 clusters x 8 agents -> 8 cluster reps -> 1 global consensus
                let mut tier1 = [[0.0f32; E]; 8];
                for c in 0..8 {
                    let mut sub = [[0.0f32; E]; 8];
                    sub.copy_from_slice(&x_agents[c * 8..(c + 1) * 8]);
                    tier1[c] = self.fuse_8(&sub, rounds);
                }
                self.fuse_8(&tier1, rounds)
            }
        }
    }

    /// Generates a response where each agent (or cluster in `3/8/8`) is first pre-conditioned on
    /// its own **non-shared private context** (`private_contexts[i % len]`), followed by the shared
    /// query prompt, exchanging ONLY final-layer hidden states `x_last` during autoregressive decoding.
    pub fn generate_with_non_shared_contexts(
        &self,
        private_contexts: &[String],
        shared_prompt: &str,
        cfg: &SwarmConfig,
    ) -> String {
        let b = cfg.mode.num_agents();
        let mut states = vec![AgentState::new(); b];
        let mut x_last = vec![[0.0f32; E]; b];

        let (prompt_pixels, remainder) = pack_utf8_to_pixels(shared_prompt.as_bytes());
        let noise = if b == 1 { 0.0 } else { cfg.noise };

        // Parallel initialization across agents / clusters via std::thread::scope
        let hw_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8);

        if b == 1 || hw_threads <= 1 {
            for ag in 0..b {
                init_single_agent(
                    self.model,
                    ag,
                    &mut states[ag],
                    private_contexts,
                    &prompt_pixels,
                    noise,
                    cfg.seed,
                    &mut x_last[ag],
                );
            }
        } else {
            let chunk_size = (b + hw_threads - 1) / hw_threads;
            std::thread::scope(|s| {
                for (chunk_idx, (st_chunk, xl_chunk)) in states
                    .chunks_mut(chunk_size)
                    .zip(x_last.chunks_mut(chunk_size))
                    .enumerate()
                {
                    let base_ag = chunk_idx * chunk_size;
                    let model = self.model;
                    let p_px = &prompt_pixels;
                    s.spawn(move || {
                        for (local_i, (st, xl)) in
                            st_chunk.iter_mut().zip(xl_chunk.iter_mut()).enumerate()
                        {
                            init_single_agent(
                                model,
                                base_ag + local_i,
                                st,
                                private_contexts,
                                p_px,
                                noise,
                                cfg.seed,
                                xl,
                            );
                        }
                    });
                }
            });
        }

        let mut x_cons = self.consensus(cfg.mode, &x_last, cfg.comm_rounds);
        let mut h_normed = self.model.apply_final_norm(&x_cons);
        let mut rng = XorShift64::new(cfg.seed);
        let mut gen_bytes = Vec::with_capacity(cfg.max_pixels * 3);

        for step in 0..cfg.max_pixels {
            let forced = if step == 0 { remainder } else { &[] };
            let rgb = self
                .model
                .decode_rgb(&h_normed, &mut rng, cfg.temp, cfg.topk, forced);
            gen_bytes.extend_from_slice(&rgb);

            if let Some(stop_pos) = find_stop_sequence(&gen_bytes[remainder.len()..]) {
                gen_bytes.truncate(remainder.len() + stop_pos);
                break;
            }

            let step_seed = cfg.seed.wrapping_add(((step + 1) as u64) * 104_729);
            if b == 1 || hw_threads <= 1 {
                for ag in 0..b {
                    x_last[ag] =
                        self.model
                            .step_pixel_unscaled(rgb, &mut states[ag], noise, step_seed, ag);
                }
            } else {
                let chunk_size = (b + hw_threads - 1) / hw_threads;
                std::thread::scope(|s| {
                    for (chunk_idx, (st_chunk, xl_chunk)) in states
                        .chunks_mut(chunk_size)
                        .zip(x_last.chunks_mut(chunk_size))
                        .enumerate()
                    {
                        let base_ag = chunk_idx * chunk_size;
                        let model = self.model;
                        s.spawn(move || {
                            for (local_i, (st, xl)) in
                                st_chunk.iter_mut().zip(xl_chunk.iter_mut()).enumerate()
                            {
                                let ag = base_ag + local_i;
                                *xl = model.step_pixel_unscaled(rgb, st, noise, step_seed, ag);
                            }
                        });
                    }
                });
            }

            x_cons = self.consensus(cfg.mode, &x_last, cfg.comm_rounds);
            h_normed = self.model.apply_final_norm(&x_cons);
        }

        String::from_utf8_lossy(&gen_bytes[remainder.len()..])
            .trim()
            .to_string()
    }
}

#[allow(clippy::too_many_arguments)]
fn init_single_agent(
    model: &Pnrlm4Model,
    ag: usize,
    state: &mut AgentState,
    private_contexts: &[String],
    prompt_pixels: &[[u8; 3]],
    noise: f32,
    seed: u64,
    out_x_last: &mut [f32; E],
) {
    // In 3/8/8 mode, cluster `c = ag / 8` holds fact slot `c`, while the 8 intra-cluster agents
    // explore 8 stochastic trajectories over that cluster's fact!
    let slot = if private_contexts.len() > 8 {
        ag % private_contexts.len()
    } else if !private_contexts.is_empty() {
        let cluster_or_agent = if ag >= 8 { ag / 8 } else { ag };
        cluster_or_agent % private_contexts.len()
    } else {
        0
    };

    if !private_contexts.is_empty() && !private_contexts[slot].is_empty() {
        let (ctx_px, _) = pack_utf8_to_pixels(private_contexts[slot].as_bytes());
        model.encode_pixels_unscaled(&ctx_px, state, noise * 0.5, seed.wrapping_add(17), ag);
    }

    // When no distinct private contexts exist, stagger initial offset slightly to break symmetry
    let start_offset = if private_contexts.is_empty() && ag > 0 && prompt_pixels.len() > 6 {
        (ag % 4).min(prompt_pixels.len() - 5)
    } else {
        0
    };

    *out_x_last = model.encode_pixels_unscaled(
        &prompt_pixels[start_offset..],
        state,
        noise,
        seed.wrapping_add(313),
        ag,
    );
}

fn find_stop_sequence(buf: &[u8]) -> Option<usize> {
    for needle in [b"<|end|>".as_slice(), b"###".as_slice()] {
        if let Some(pos) = buf.windows(needle.len()).position(|w| w == needle) {
            return Some(pos);
        }
    }
    None
}
