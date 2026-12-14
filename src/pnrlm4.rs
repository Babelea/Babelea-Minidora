//! Pure-Rust implementation of `PNRLM4ForByteRGB` (`summerAIO/minidora`, 3,420,160 params).
//!
//! 4-layer attention-free Byte-RGB (`(r, g, b)` 3-byte pixel) low-rank nonlinear recurrent
//! model with intra-pixel autoregressive sub-byte cascade (`r -> g -> b`) and built-in
//! Xorshift32 stochastic state exploration matching the upstream CUDA kernel.

use crate::safetensors::SafeTensors;

pub const E: usize = 256;
pub const MF: usize = 768;
pub const NL: usize = 4;
pub const NH: usize = 8;
pub const RK: usize = 4;
pub const HD: usize = 32;
pub const V: usize = 256;
pub const RMS_EPS: f32 = 1e-6;

/// Private 4-layer recurrent state for a single agent (`4 * 256 * 4 = 4,096` bytes).
#[derive(Clone, Debug)]
pub struct AgentState {
    pub layers: [[f32; E]; NL],
}

impl Default for AgentState {
    fn default() -> Self {
        Self::new()
    }
}

impl AgentState {
    pub fn new() -> Self {
        Self {
            layers: [[0.0; E]; NL],
        }
    }
}

#[derive(Debug)]
pub struct Pnrlm4Block {
    pub a: [f32; E],      // sigmoid(la)
    pub n1: [f32; E],     // RMSNorm 1
    pub n2: [f32; E],     // RMSNorm 2
    pub wi: Vec<f32>,     // (256, 256)
    pub wo: Vec<f32>,     // (256, 256)
    pub u_kern: Vec<f32>, // (8, 4, 32)
    pub w_kern: Vec<f32>, // (8, 4, 32)
    pub wgu: Vec<f32>,    // (1536, 256)
    pub wd: Vec<f32>,     // (256, 768)
}

#[derive(Debug)]
pub struct Pnrlm4Model {
    pub e0: Vec<f32>, // (256, 256)
    pub e1: Vec<f32>, // (256, 256)
    pub e2: Vec<f32>, // (256, 256)
    pub blocks: [Pnrlm4Block; NL],
    pub nf: [f32; E],
    pub cr: Vec<f32>, // (256, 256)
    pub cg: Vec<f32>, // (256, 256)
    pub wr: Vec<f32>, // (256, 256)
    pub br: [f32; V],
    pub wg: Vec<f32>, // (256, 256)
    pub bg: [f32; V],
    pub wb: Vec<f32>, // (256, 256)
    pub bb: [f32; V],
}

impl Pnrlm4Model {
    pub fn from_safetensors(st: &SafeTensors) -> Result<Self, String> {
        let e0 = st.require("e0", &[V, E])?.to_vec();
        let e1 = st.require("e1", &[V, E])?.to_vec();
        let e2 = st.require("e2", &[V, E])?.to_vec();
        let nf = to_arr_256(st.require("nf", &[E])?);
        let cr = st.require("cr", &[V, E])?.to_vec();
        let cg = st.require("cg", &[V, E])?.to_vec();
        let wr = st.require("wr", &[V, E])?.to_vec();
        let br = to_arr_256(st.require("br", &[V])?);
        let wg = st.require("wg", &[V, E])?.to_vec();
        let bg = to_arr_256(st.require("bg", &[V])?);
        let wb = st.require("wb", &[V, E])?.to_vec();
        let bb = to_arr_256(st.require("bb", &[V])?);

        let mut blocks_vec = Vec::with_capacity(NL);
        for l in 0..NL {
            let la = st.require(&format!("blks.{l}.la"), &[E])?;
            let mut a = [0.0f32; E];
            for d in 0..E {
                a[d] = sigmoid(la[d]);
            }
            blocks_vec.push(Pnrlm4Block {
                a,
                n1: to_arr_256(st.require(&format!("blks.{l}.n1"), &[E])?),
                n2: to_arr_256(st.require(&format!("blks.{l}.n2"), &[E])?),
                wi: st.require(&format!("blks.{l}.wi"), &[E, E])?.to_vec(),
                wo: st.require(&format!("blks.{l}.wo"), &[E, E])?.to_vec(),
                u_kern: st.require(&format!("blks.{l}.U"), &[NH, RK, HD])?.to_vec(),
                w_kern: st.require(&format!("blks.{l}.W"), &[NH, RK, HD])?.to_vec(),
                wgu: st.require(&format!("blks.{l}.wgu"), &[2 * MF, E])?.to_vec(),
                wd: st.require(&format!("blks.{l}.wd"), &[E, MF])?.to_vec(),
            });
        }
        let blocks: [Pnrlm4Block; NL] = blocks_vec
            .try_into()
            .map_err(|_| "failed to build 4 PNRLM4 blocks".to_string())?;

        Ok(Self {
            e0,
            e1,
            e2,
            blocks,
            nf,
            cr,
            cg,
            wr,
            br,
            wg,
            bg,
            wb,
            bb,
        })
    }

    /// Processes a single 3-byte pixel `(r, g, b)`, mutating `state` in place and returning
    /// the pre-`nf` final-layer hidden state `x_last` (`[f32; 256]`).
    ///
    /// Returning the pre-`nf` vector allows multi-agent Swarm consensus to fuse vectors
    /// before applying the final `nf` RMSNorm exactly once.
    pub fn step_pixel_unscaled(
        &self,
        rgb: [u8; 3],
        state: &mut AgentState,
        noise: f32,
        seed: u64,
        agent_id: usize,
    ) -> [f32; E] {
        let mut x = [0.0f32; E];
        let r_off = (rgb[0] as usize) * E;
        let g_off = (rgb[1] as usize) * E;
        let b_off = (rgb[2] as usize) * E;
        for d in 0..E {
            x[d] = self.e0[r_off + d] + self.e1[g_off + d] + self.e2[b_off + d];
        }
        self.forward_hidden_unscaled(x, state, noise, seed, agent_id)
    }

    /// Runs the 4 recurrent blocks starting from an embedding vector `x`.
    pub fn forward_hidden_unscaled(
        &self,
        mut x: [f32; E],
        state: &mut AgentState,
        noise: f32,
        seed: u64,
        agent_id: usize,
    ) -> [f32; E] {
        let mut normed = [0.0f32; E];
        let mut u = [0.0f32; E];
        let mut wo_out = [0.0f32; E];
        let mut gv = [0.0f32; 2 * MF];
        let mut swiglu = [0.0f32; MF];
        let mut mlp_out = [0.0f32; E];

        for (l_idx, blk) in self.blocks.iter().enumerate() {
            rms_norm_256(&x, &blk.n1, &mut normed);
            matvec(&blk.wi, E, E, &normed, &mut u);

            let h = &mut state.layers[l_idx];
            let layer_seed = seed.wrapping_add((l_idx as u64) * 1009);

            for hd in 0..NH {
                let d_base = hd * HD;
                let k_base = hd * RK * HD;
                let mut q = [0.0f32; RK];
                for r in 0..RK {
                    let u_slice = &blk.u_kern[k_base + r * HD..k_base + (r + 1) * HD];
                    let mut acc = 0.0f32;
                    for ln in 0..HD {
                        acc += h[d_base + ln] * u_slice[ln];
                    }
                    q[r] = acc * 0.8;
                }
                for ln in 0..HD {
                    let d = d_base + ln;
                    let mut rec = u[d];
                    for r in 0..RK {
                        rec += q[r] * blk.w_kern[k_base + r * HD + ln];
                    }
                    let c = rec.tanh();
                    let z = if noise > 0.0 {
                        let idx = (agent_id * E + d) as u64;
                        let mut rg = ((layer_seed ^ idx.wrapping_mul(2_654_435_761)) as u32) | 1u32;
                        c + cuda_xorshift_noise(&mut rg) * noise
                    } else {
                        c
                    };
                    let ad = blk.a[d];
                    h[d] = ad * h[d] + (1.0 - ad) * z;
                }
            }

            matvec(&blk.wo, E, E, h, &mut wo_out);
            for d in 0..E {
                x[d] += wo_out[d];
            }

            rms_norm_256(&x, &blk.n2, &mut normed);
            matvec(&blk.wgu, 2 * MF, E, &normed, &mut gv);
            for m in 0..MF {
                swiglu[m] = silu(gv[m]) * gv[MF + m];
            }
            matvec(&blk.wd, E, MF, &swiglu, &mut mlp_out);
            for d in 0..E {
                x[d] += mlp_out[d];
            }
        }
        x
    }

    /// Encodes a slice of 3-byte pixels sequentially, returning the last pre-`nf` hidden vector.
    pub fn encode_pixels_unscaled(
        &self,
        pixels: &[[u8; 3]],
        state: &mut AgentState,
        noise: f32,
        seed: u64,
        agent_id: usize,
    ) -> [f32; E] {
        let mut last = [0.0f32; E];
        for (step, &px) in pixels.iter().enumerate() {
            let step_seed = seed.wrapping_add((step as u64) * 7919);
            last = self.step_pixel_unscaled(px, state, noise, step_seed, agent_id);
        }
        last
    }

    pub fn apply_final_norm(&self, x_unscaled: &[f32; E]) -> [f32; E] {
        let mut out = [0.0f32; E];
        rms_norm_256(x_unscaled, &self.nf, &mut out);
        out
    }

    /// Intra-pixel autoregressive sub-byte cascade (`r -> g -> b`) preventing UTF-8 boundary drift.
    pub fn decode_rgb(
        &self,
        h_normed: &[f32; E],
        rng: &mut XorShift64,
        temp: f32,
        topk: usize,
        forced_prefix: &[u8],
    ) -> [u8; 3] {
        let mut logits = [0.0f32; V];

        let r = if !forced_prefix.is_empty() {
            forced_prefix[0]
        } else {
            matvec_bias(&self.wr, V, E, h_normed, &self.br, &mut logits);
            sample_topk(&logits, rng, temp, topk)
        };

        let mut rh = [0.0f32; E];
        let r_off = (r as usize) * E;
        for d in 0..E {
            rh[d] = h_normed[d] + self.cr[r_off + d];
        }

        let g = if forced_prefix.len() >= 2 {
            forced_prefix[1]
        } else {
            matvec_bias(&self.wg, V, E, &rh, &self.bg, &mut logits);
            sample_topk(&logits, rng, temp, topk)
        };

        let mut rgh = [0.0f32; E];
        let g_off = (g as usize) * E;
        for d in 0..E {
            rgh[d] = rh[d] + self.cg[g_off + d];
        }
        matvec_bias(&self.wb, V, E, &rgh, &self.bb, &mut logits);
        let b = sample_topk(&logits, rng, temp, topk);

        [r, g, b]
    }
}

/// Converts raw UTF-8 bytes into full 3-byte RGB pixels plus a `0..=2` byte remainder.
pub fn pack_utf8_to_pixels(raw: &[u8]) -> (Vec<[u8; 3]>, &[u8]) {
    let full_len = (raw.len() / 3) * 3;
    let pixels = raw[..full_len]
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    (pixels, &raw[full_len..])
}

#[inline]
pub fn rms_norm_256(x: &[f32; E], weight: &[f32; E], out: &mut [f32; E]) {
    let mut sum_sq = 0.0f32;
    for &v in x.iter() {
        sum_sq += v * v;
    }
    let inv_rms = 1.0 / ((sum_sq / (E as f32)) + RMS_EPS).sqrt();
    for d in 0..E {
        out[d] = x[d] * inv_rms * weight[d];
    }
}

#[inline]
fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    for (r, row) in w.chunks_exact(cols).enumerate() {
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

#[inline]
fn matvec_bias(w: &[f32], rows: usize, cols: usize, x: &[f32], bias: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    for (r, row) in w.chunks_exact(cols).enumerate() {
        let mut acc = bias[r];
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

#[inline]
fn cuda_xorshift_noise(s: &mut u32) -> f32 {
    let mut step = || -> f32 {
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        ((*s >> 8) as f32) * (1.0 / 16_777_216.0)
    };
    (step() + step() + step() - 1.5) * 2.0
}

fn to_arr_256(slice: &[f32]) -> [f32; E] {
    let mut arr = [0.0f32; E];
    arr.copy_from_slice(&slice[..E]);
    arr
}

#[derive(Clone, Debug)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

pub fn sample_topk(logits: &[f32; V], rng: &mut XorShift64, temp: f32, topk: usize) -> u8 {
    if temp <= 1e-5 || topk <= 1 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u8;
    }

    let k = topk.clamp(1, V);
    let mut idx_val: [(usize, f32); V] = [(0, 0.0); V];
    for i in 0..V {
        idx_val[i] = (i, logits[i] / temp);
    }
    idx_val.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let top = &idx_val[..k];
    let max_v = top[0].1;

    let mut probs = [0.0f32; V];
    let mut sum = 0.0f32;
    for (j, &(_, val)) in top.iter().enumerate() {
        let p = (val - max_v).exp();
        probs[j] = p;
        sum += p;
    }

    let target = rng.next_f32() * sum;
    let mut cum = 0.0f32;
    for (j, &(tok_idx, _)) in top.iter().enumerate() {
        cum += probs[j];
        if target <= cum {
            return tok_idx as u8;
        }
    }
    top[k - 1].0 as u8
}
