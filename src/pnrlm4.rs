//! Pure-Rust implementation of `PNRLM4ForByteRGB` (`summerAIO/minidora`, 3,420,160 params).
//!
//! 4-layer attention-free Byte-RGB (`(r, g, b)` 3-byte pixel) low-rank nonlinear recurrent
//! model with intra-pixel autoregressive sub-byte cascade (`r -> g -> b`) and built-in
//! Xorshift32 stochastic state exploration matching the upstream CUDA kernel.

use crate::engram::ByteEngramCursor;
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

/// Dual-band signature extracted from a frozen `Pnrlm4Model` pass without modifying weights.
#[derive(Clone, Debug)]
pub struct DualBandSignature {
    pub mean_traj: [f32; E],
    pub pixel_traj: Vec<[f32; E]>,
    pub slow_regs: Vec<f32>,
    pub final_state: AgentState,
    pub x_last: [f32; E],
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
        self.forward_hidden_unscaled(self.embed_pixel(rgb), state, noise, seed, agent_id)
    }

    fn embed_pixel(&self, rgb: [u8; 3]) -> [f32; E] {
        let mut x = [0.0f32; E];
        let r_off = (rgb[0] as usize) * E;
        let g_off = (rgb[1] as usize) * E;
        let b_off = (rgb[2] as usize) * E;
        for d in 0..E {
            x[d] = self.e0[r_off + d] + self.e1[g_off + d] + self.e2[b_off + d];
        }
        x
    }

    /// Runs the 4 recurrent blocks starting from an embedding vector `x`.
    pub fn forward_hidden_unscaled(
        &self,
        x: [f32; E],
        state: &mut AgentState,
        noise: f32,
        seed: u64,
        agent_id: usize,
    ) -> [f32; E] {
        self.forward_hidden(x, state, noise, seed, agent_id, true)
    }

    fn forward_hidden(
        &self,
        mut x: [f32; E],
        state: &mut AgentState,
        noise: f32,
        seed: u64,
        agent_id: usize,
        output: bool,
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

            // Intermediate prefill pixels need the last block's state, not its output.
            if l_idx == NL - 1 && !output {
                break;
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
            last = self.forward_hidden(
                self.embed_pixel(px),
                state,
                noise,
                step_seed,
                agent_id,
                step + 1 == pixels.len(),
            );
        }
        last
    }

    /// Returns `(layer_idx, dim_idx)` coordinates of long-horizon recurrent memory channels
    /// where learned decay `a = sigmoid(la) >= thresh` (25 dims on `summerAIO/minidora` at `0.95`).
    pub fn slow_channel_coords(&self, thresh: f32) -> Vec<(usize, usize)> {
        let mut coords = Vec::new();
        for (l, blk) in self.blocks.iter().enumerate() {
            for (d, &ad) in blk.a.iter().enumerate() {
                if ad >= thresh {
                    coords.push((l, d));
                }
            }
        }
        if coords.is_empty() {
            for (l, blk) in self.blocks.iter().enumerate() {
                let mut idx_a: Vec<(usize, f32)> = blk.a.iter().copied().enumerate().collect();
                idx_a.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
                for &(d, _) in idx_a.iter().take(4) {
                    coords.push((l, d));
                }
            }
        }
        coords
    }

    /// Extracts frozen `minidora`'s dual-band feature-extraction signature.
    pub fn extract_dual_band_signature(
        &self,
        pixels: &[[u8; 3]],
        slow_coords: &[(usize, usize)],
    ) -> DualBandSignature {
        let mut state = AgentState::new();
        let mut mean_traj = [0.0f32; E];
        let mut pixel_traj = Vec::with_capacity(pixels.len());
        let mut x_last = [0.0f32; E];

        if !pixels.is_empty() {
            let inv_len = 1.0f32 / (pixels.len() as f32);
            for &px in pixels {
                x_last = self.step_pixel_unscaled(px, &mut state, 0.0, 1, 0);
                let mut h_norm = self.apply_final_norm(&x_last);
                for d in 0..E {
                    mean_traj[d] += h_norm[d] * inv_len;
                }
                l2_normalize_in_place(&mut h_norm);
                pixel_traj.push(h_norm);
            }
            l2_normalize_in_place(&mut mean_traj);
        }

        let mut slow_regs = Vec::with_capacity(slow_coords.len());
        for &(l, d) in slow_coords {
            slow_regs.push(state.layers[l][d]);
        }
        l2_normalize_slice_in_place(&mut slow_regs);

        DualBandSignature {
            mean_traj,
            pixel_traj,
            slow_regs,
            final_state: state,
            x_last,
        }
    }

    /// Evaluates exact sub-byte conditional log-probabilities `(log p(r), log p(g|r), log p(b|r,g))`.
    pub fn rgb_triple_log_probs(&self, h_normed: &[f32; E], rgb: [u8; 3]) -> [f32; 3] {
        let mut logits = [0.0f32; V];
        matvec_bias(&self.wr, V, E, h_normed, &self.br, &mut logits);
        let lp_r = log_softmax_at(&logits, rgb[0] as usize);

        let mut rh = [0.0f32; E];
        let r_off = (rgb[0] as usize) * E;
        for d in 0..E {
            rh[d] = h_normed[d] + self.cr[r_off + d];
        }
        matvec_bias(&self.wg, V, E, &rh, &self.bg, &mut logits);
        let lp_g = log_softmax_at(&logits, rgb[1] as usize);

        let mut rgh = [0.0f32; E];
        let g_off = (rgb[1] as usize) * E;
        for d in 0..E {
            rgh[d] = rh[d] + self.cg[g_off + d];
        }
        matvec_bias(&self.wb, V, E, &rgh, &self.bb, &mut logits);
        let lp_b = log_softmax_at(&logits, rgb[2] as usize);

        [lp_r, lp_g, lp_b]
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

    /// Grounded Byte-RGB cascade decoder with optional MAX-pooled `ByteEngramCursor` pointer boosts.
    pub fn decode_rgb_engram(
        &self,
        h_normed: &[f32; E],
        rng: &mut XorShift64,
        temp: f32,
        topk: usize,
        forced_prefix: &[u8],
        engram: Option<&ByteEngramCursor>,
    ) -> [u8; 3] {
        let Some(eng) = engram else {
            return self.decode_rgb(h_normed, rng, temp, topk, forced_prefix);
        };
        let mut logits = [0.0f32; V];
        let mut boost = [0.0f32; V];
        let cands = if forced_prefix.is_empty() {
            eng.compute_r_boosts(&mut boost)
        } else {
            Vec::new()
        };

        let mask_ctrl = |lg: &mut [f32; V]| {
            for (b, v) in lg.iter_mut().enumerate().take(0x20) {
                if b != 0x0A && b != 0x09 {
                    *v = -1.0e9;
                }
            }
            lg[0x7F] = -1.0e9;
        };

        let r = if !forced_prefix.is_empty() {
            forced_prefix[0]
        } else {
            matvec_bias(&self.wr, V, E, h_normed, &self.br, &mut logits);
            for i in 0..V {
                logits[i] += boost[i];
            }
            mask_ctrl(&mut logits);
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
            if !cands.is_empty() {
                ByteEngramCursor::compute_g_boosts(&cands, r, &mut boost);
                for i in 0..V {
                    logits[i] += boost[i];
                }
            }
            mask_ctrl(&mut logits);
            sample_topk(&logits, rng, temp, topk)
        };

        let mut rgh = [0.0f32; E];
        let g_off = (g as usize) * E;
        for d in 0..E {
            rgh[d] = rh[d] + self.cg[g_off + d];
        }
        matvec_bias(&self.wb, V, E, &rgh, &self.bb, &mut logits);
        if !cands.is_empty() {
            ByteEngramCursor::compute_b_boosts(&cands, r, g, &mut boost);
            for i in 0..V {
                logits[i] += boost[i];
            }
        }
        mask_ctrl(&mut logits);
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

pub fn align_utf8_rgb3(raw: &[u8]) -> Vec<u8> {
    let pad = (3 - (raw.len() % 3)) % 3;
    let mut out = Vec::with_capacity(raw.len() + pad);
    out.extend_from_slice(raw);
    for _ in 0..pad {
        out.push(b' ');
    }
    out
}

pub fn pack_aligned_rgb3(text: &str) -> Vec<[u8; 3]> {
    if text.is_empty() {
        return Vec::new();
    }
    let aligned = align_utf8_rgb3(text.as_bytes());
    aligned
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect()
}

pub fn decode_valid_utf8_prefix(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(e) => {
            let valid_up_to = e.valid_up_to();
            if e.error_len().is_none() {
                std::str::from_utf8(&bytes[..valid_up_to])
                    .unwrap_or("")
                    .to_string()
            } else {
                String::from_utf8_lossy(bytes).into_owned()
            }
        }
    }
}

#[inline]
fn log_softmax_at(logits: &[f32; V], target: usize) -> f32 {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0f32;
    for &v in logits.iter() {
        sum_exp += (v - max_v).exp();
    }
    (logits[target] - max_v) - sum_exp.ln()
}

#[inline]
pub fn l2_normalize_in_place(v: &mut [f32; E]) {
    let mut sq = 0.0f32;
    for &x in v.iter() {
        sq += x * x;
    }
    if sq > 1e-12 {
        let inv = 1.0 / sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[inline]
pub fn l2_normalize_slice_in_place(v: &mut [f32]) {
    let mut sq = 0.0f32;
    for &x in v.iter() {
        sq += x * x;
    }
    if sq > 1e-12 {
        let inv = 1.0 / sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[inline]
fn rms_norm_256_scalar(x: &[f32; E], weight: &[f32; E], out: &mut [f32; E]) {
    let mut sum_sq = 0.0f32;
    for &v in x.iter() {
        sum_sq += v * v;
    }
    let inv_rms = 1.0 / ((sum_sq / (E as f32)) + RMS_EPS).sqrt();
    for d in 0..E {
        out[d] = x[d] * inv_rms * weight[d];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);
    let hi32 = _mm_shuffle_ps::<0x55>(sum64, sum64);
    _mm_cvtss_f32(_mm_add_ss(sum64, hi32))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn rms_norm_256_avx2(x: &[f32; E], weight: &[f32; E], out: &mut [f32; E]) {
    use std::arch::x86_64::*;
    let x_ptr = x.as_ptr();
    let w_ptr = weight.as_ptr();
    let out_ptr = out.as_mut_ptr();

    let mut sum_vec = _mm256_setzero_ps();
    let simd_end = (E / 8) * 8;
    let mut d = 0;
    while d < simd_end {
        let vx = _mm256_loadu_ps(x_ptr.add(d));
        sum_vec = _mm256_fmadd_ps(vx, vx, sum_vec);
        d += 8;
    }
    let mut sum_sq = hsum256_ps(sum_vec);
    while d < E {
        let v = *x_ptr.add(d);
        sum_sq += v * v;
        d += 1;
    }

    let inv_rms = 1.0 / ((sum_sq / (E as f32)) + RMS_EPS).sqrt();
    let inv_rms_vec = _mm256_set1_ps(inv_rms);

    d = 0;
    while d < simd_end {
        let vx = _mm256_loadu_ps(x_ptr.add(d));
        let vw = _mm256_loadu_ps(w_ptr.add(d));
        let scaled = _mm256_mul_ps(_mm256_mul_ps(vx, inv_rms_vec), vw);
        _mm256_storeu_ps(out_ptr.add(d), scaled);
        d += 8;
    }
    while d < E {
        *out_ptr.add(d) = *x_ptr.add(d) * inv_rms * *w_ptr.add(d);
        d += 1;
    }
}

#[inline]
pub fn rms_norm_256(x: &[f32; E], weight: &[f32; E], out: &mut [f32; E]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe { rms_norm_256_avx2(x, weight, out) };
        return;
    }
    rms_norm_256_scalar(x, weight, out);
}

#[inline]
fn matvec_scalar(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    out[..rows].fill(0.0);
    matvec_add(w, cols, x, &mut out[..rows]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn matvec_avx2(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let w_ptr = w.as_ptr();
    let x_ptr = x.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let simd_end = (cols / 8) * 8;

    let mut r = 0;
    while r + 4 <= rows {
        let r0 = w_ptr.add(r * cols);
        let r1 = w_ptr.add((r + 1) * cols);
        let r2 = w_ptr.add((r + 2) * cols);
        let r3 = w_ptr.add((r + 3) * cols);

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let mut c = 0;
        while c < simd_end {
            let vx = _mm256_loadu_ps(x_ptr.add(c));
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(c)), vx, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(c)), vx, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(c)), vx, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(c)), vx, acc3);
            c += 8;
        }

        let mut s0 = hsum256_ps(acc0);
        let mut s1 = hsum256_ps(acc1);
        let mut s2 = hsum256_ps(acc2);
        let mut s3 = hsum256_ps(acc3);

        while c < cols {
            let xv = *x_ptr.add(c);
            s0 += *r0.add(c) * xv;
            s1 += *r1.add(c) * xv;
            s2 += *r2.add(c) * xv;
            s3 += *r3.add(c) * xv;
            c += 1;
        }

        *out_ptr.add(r) = s0;
        *out_ptr.add(r + 1) = s1;
        *out_ptr.add(r + 2) = s2;
        *out_ptr.add(r + 3) = s3;
        r += 4;
    }

    while r < rows {
        let row_ptr = w_ptr.add(r * cols);
        let mut acc = _mm256_setzero_ps();
        let mut c = 0;
        while c < simd_end {
            let vx = _mm256_loadu_ps(x_ptr.add(c));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(row_ptr.add(c)), vx, acc);
            c += 8;
        }
        let mut sum = hsum256_ps(acc);
        while c < cols {
            sum += *row_ptr.add(c) * *x_ptr.add(c);
            c += 1;
        }
        *out_ptr.add(r) = sum;
        r += 1;
    }
}

#[inline]
fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert!(x.len() >= cols);
    debug_assert!(out.len() >= rows);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        unsafe { matvec_avx2(w, rows, cols, x, out) };
        return;
    }
    matvec_scalar(w, rows, cols, x, out);
}

#[inline]
fn matvec_bias(w: &[f32], rows: usize, cols: usize, x: &[f32], bias: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    out[..rows].copy_from_slice(&bias[..rows]);
    matvec_add(w, cols, x, &mut out[..rows]);
}

#[inline]
fn matvec_add(w: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    let mut blocks = w.chunks_exact(4 * cols);
    let mut outputs = out.chunks_exact_mut(4);
    for (block, dst) in blocks.by_ref().zip(outputs.by_ref()) {
        let rows: [&[f32]; 4] = std::array::from_fn(|r| &block[r * cols..(r + 1) * cols]);
        let mut acc = [dst[0], dst[1], dst[2], dst[3]];
        // Vectorize independent rows without changing any row's summation order.
        for (c, &v) in x[..cols].iter().enumerate() {
            for r in 0..4 {
                acc[r] += rows[r][c] * v;
            }
        }
        dst.copy_from_slice(&acc);
    }
    for (row, dst) in blocks
        .remainder()
        .chunks_exact(cols)
        .zip(outputs.into_remainder())
    {
        let mut acc = *dst;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        *dst = acc;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matvec_matches_scalar_bits() {
        let mut rng = XorShift64::new(429847);
        for (rows, cols) in [(1, 7), (3, 9), (5, 11), (E, E), (2 * MF, E), (E, MF)] {
            let w: Vec<f32> = (0..rows * cols)
                .map(|_| rng.next_f32() * 2.0 - 1.0)
                .collect();
            let x: Vec<f32> = (0..cols).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let bias: Vec<f32> = (0..rows).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let mut actual = vec![0.0; rows];
            for biased in [false, true] {
                if biased {
                    matvec_bias(&w, rows, cols, &x, &bias, &mut actual);
                } else {
                    matvec_scalar(&w, rows, cols, &x, &mut actual);
                }
                for r in 0..rows {
                    let mut expected = if biased { bias[r] } else { 0.0 };
                    for c in 0..cols {
                        expected += w[r * cols + c] * x[c];
                    }
                    assert_eq!(
                        actual[r].to_bits(),
                        expected.to_bits(),
                        "{rows}x{cols} row {r}, bias={biased}"
                    );
                }
            }
        }

        let w = [16_777_216.0, 1.0, -16_777_216.0, 1.0].repeat(5);
        let mut actual = [0.0; 5];
        matvec_scalar(&w, 5, 4, &[1.0; 4], &mut actual);
        assert_eq!(actual.map(f32::to_bits), [1.0f32.to_bits(); 5]);
        matvec_bias(&w, 5, 4, &[1.0; 4], &[1.0; 5], &mut actual);
        assert_eq!(actual.map(f32::to_bits), [1.0f32.to_bits(); 5]);
    }

    fn test_model() -> Pnrlm4Model {
        let mut rng = XorShift64::new(123);
        let mut weights = |n| (0..n).map(|_| (rng.next_f32() - 0.5) * 0.1).collect();
        Pnrlm4Model {
            e0: weights(V * E),
            e1: weights(V * E),
            e2: weights(V * E),
            blocks: std::array::from_fn(|_| Pnrlm4Block {
                a: [0.5; E],
                n1: [1.0; E],
                n2: [1.0; E],
                wi: weights(E * E),
                wo: weights(E * E),
                u_kern: weights(NH * RK * HD),
                w_kern: weights(NH * RK * HD),
                wgu: weights(2 * MF * E),
                wd: weights(E * MF),
            }),
            nf: [1.0; E],
            cr: weights(V * E),
            cg: weights(V * E),
            wr: weights(V * E),
            br: [0.0; V],
            wg: weights(V * E),
            bg: [0.0; V],
            wb: weights(V * E),
            bb: [0.0; V],
        }
    }

    #[test]
    fn prefill_matches_individual_steps() {
        let model = test_model();
        let pixels = [[0, 255, 128], [12, 3, 9], [250, 42, 7], [8, 6, 5]];
        for n in [0, 1, pixels.len()] {
            for noise in [0.0, 0.035] {
                let mut reference = AgentState {
                    layers: [[0.125; E]; NL],
                };
                let mut state = reference.clone();
                let mut expected = [0.0; E];
                let seed = u64::MAX - 10;
                for (step, &rgb) in pixels[..n].iter().enumerate() {
                    expected = model.step_pixel_unscaled(
                        rgb,
                        &mut reference,
                        noise,
                        seed.wrapping_add(step as u64 * 7919),
                        17,
                    );
                }
                let actual =
                    model.encode_pixels_unscaled(&pixels[..n], &mut state, noise, seed, 17);
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
                for (a, b) in state.layers.iter().zip(&reference.layers) {
                    assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
                }
            }
        }
    }

    #[test]
    fn zero_pixel_budget_returns_empty() {
        let model = test_model();
        let engine = crate::swarm::SwarmEngine::new(&model, None);
        let cfg = crate::swarm::SwarmConfig {
            max_pixels: 0,
            ..Default::default()
        };
        for prompt in ["", "a", "ab", "abc"] {
            assert_eq!(
                engine.generate_with_non_shared_contexts(&[], prompt, &cfg),
                ""
            );
        }
    }

    fn deterministic_vec(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let f = ((s >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            v.push(f);
        }
        v
    }

    #[test]
    fn test_rms_norm_256_matches_scalar() {
        let xv = deterministic_vec(E, 42);
        let wv = deterministic_vec(E, 1337);
        let x: [f32; E] = xv.try_into().unwrap();
        let w: [f32; E] = wv.try_into().unwrap();

        let mut out_scalar = [0.0f32; E];
        let mut out_dispatch = [0.0f32; E];
        rms_norm_256_scalar(&x, &w, &mut out_scalar);
        rms_norm_256(&x, &w, &mut out_dispatch);

        for i in 0..E {
            assert!(
                (out_scalar[i] - out_dispatch[i]).abs() <= 1e-5,
                "rms_norm_256 mismatch at {i}: scalar={} dispatch={}",
                out_scalar[i],
                out_dispatch[i]
            );
        }
    }

    #[test]
    fn test_matvec_matches_scalar_aligned_and_unaligned() {
        let cases = [(1, 256), (1, 137), (512, 256), (512, 688), (7, 137)];
        for &(rows, cols) in &cases {
            let w = deterministic_vec(rows * cols, 7 + rows as u32 + cols as u32);
            let x = deterministic_vec(cols, 99 + cols as u32);
            let mut out_scalar = vec![0.0f32; rows];
            let mut out_dispatch = vec![0.0f32; rows];

            matvec_scalar(&w, rows, cols, &x, &mut out_scalar);
            matvec(&w, rows, cols, &x, &mut out_dispatch);

            for r in 0..rows {
                let tol = 1e-5 * out_scalar[r].abs().max(1.0);
                assert!(
                    (out_scalar[r] - out_dispatch[r]).abs() <= tol,
                    "matvec mismatch for ({rows}, {cols}) at row {r}: scalar={} dispatch={}",
                    out_scalar[r],
                    out_dispatch[r]
                );
            }
        }
    }
}
