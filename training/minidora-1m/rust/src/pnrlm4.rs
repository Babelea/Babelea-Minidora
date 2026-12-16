//! Dynamic-dimension PNRLM4ForByteRGB inference engine (supports E=128 1M, E=256 3.42M, etc.).
//! Zero external dependencies; O(1) recurrent state per agent; native 0-mod-3 RGB-3 alignment.

use crate::safetensors::SafeTensors;
use std::path::Path;

pub const V: usize = 256;

#[derive(Debug, Clone)]
pub struct ModelDims {
    pub e: usize,
    pub mf: usize,
    pub nl: usize,
    pub nh: usize,
    pub rk: usize,
    pub hd: usize,
}

pub struct Pnrlm4Block {
    pub a: Vec<f32>,   // [E] = sigmoid(la)
    pub n1: Vec<f32>,  // [E]
    pub n2: Vec<f32>,  // [E]
    pub wi: Vec<f32>,  // [E, E]
    pub wo: Vec<f32>,  // [E, E]
    pub u: Vec<f32>,   // [NH, RK, HD]
    pub w: Vec<f32>,   // [NH, RK, HD]
    pub wgu: Vec<f32>, // [2*MF, E]
    pub wd: Vec<f32>,  // [E, MF]
}

pub struct Pnrlm4Model {
    pub dims: ModelDims,
    pub e0: Vec<f32>, // [256, E]
    pub e1: Vec<f32>, // [256, E]
    pub e2: Vec<f32>, // [256, E]
    pub blks: Vec<Pnrlm4Block>,
    pub nf: Vec<f32>, // [E]
    pub cr: Vec<f32>, // [256, E]
    pub cg: Vec<f32>, // [256, E]
    pub wr: Vec<f32>, // [256, E]
    pub br: Vec<f32>, // [256]
    pub wg: Vec<f32>, // [256, E]
    pub bg: Vec<f32>, // [256]
    pub wb: Vec<f32>, // [256, E]
    pub bb: Vec<f32>, // [256]
}

#[derive(Debug, Clone)]
pub struct AgentState {
    pub layers: Vec<Vec<f32>>, // [NL][E]
}

impl AgentState {
    pub fn zeros(dims: &ModelDims) -> Self {
        Self {
            layers: (0..dims.nl).map(|_| vec![0.0f32; dims.e]).collect(),
        }
    }

    /// Linearly mixes another agent's recurrent state (`.bswarm` continuous latent fusion).
    pub fn add_scaled(&mut self, other: &AgentState, weight: f32) {
        for (dst, src) in self.layers.iter_mut().zip(other.layers.iter()) {
            for (d, s) in dst.iter_mut().zip(src.iter()) {
                *d += weight * *s;
            }
        }
    }
}

impl Pnrlm4Model {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let st = SafeTensors::load(path)?;
        let e = st
            .shape("nf")
            .and_then(|s| s.first().copied())
            .ok_or("missing 'nf' tensor")?;
        let wd_shape = st
            .shape("blks.0.wd")
            .ok_or("missing 'blks.0.wd' tensor")?;
        let mf = wd_shape[1];
        let u_shape = st
            .shape("blks.0.U")
            .ok_or("missing 'blks.0.U' tensor")?;
        let (nh, rk, hd) = (u_shape[0], u_shape[1], u_shape[2]);
        if nh * hd != e {
            return Err(format!("NH*HD ({nh}*{hd}) != E ({e})"));
        }
        let mut nl = 0usize;
        while st.shape(&format!("blks.{nl}.la")).is_some() {
            nl += 1;
        }
        if nl == 0 {
            return Err("no PNRLM4 blocks found".into());
        }

        let dims = ModelDims {
            e,
            mf,
            nl,
            nh,
            rk,
            hd,
        };

        let mut blks = Vec::with_capacity(nl);
        for l in 0..nl {
            let pfx = format!("blks.{l}.");
            let la = st.tensor_f32(&format!("{pfx}la"))?;
            let a = la.into_iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
            blks.push(Pnrlm4Block {
                a,
                n1: st.tensor_f32(&format!("{pfx}n1"))?,
                n2: st.tensor_f32(&format!("{pfx}n2"))?,
                wi: st.tensor_f32(&format!("{pfx}wi"))?,
                wo: st.tensor_f32(&format!("{pfx}wo"))?,
                u: st.tensor_f32(&format!("{pfx}U"))?,
                w: st.tensor_f32(&format!("{pfx}W"))?,
                wgu: st.tensor_f32(&format!("{pfx}wgu"))?,
                wd: st.tensor_f32(&format!("{pfx}wd"))?,
            });
        }

        Ok(Self {
            dims,
            e0: st.tensor_f32("e0")?,
            e1: st.tensor_f32("e1")?,
            e2: st.tensor_f32("e2")?,
            blks,
            nf: st.tensor_f32("nf")?,
            cr: st.tensor_f32("cr")?,
            cg: st.tensor_f32("cg")?,
            wr: st.tensor_f32("wr")?,
            br: st.tensor_f32("br")?,
            wg: st.tensor_f32("wg")?,
            bg: st.tensor_f32("bg")?,
            wb: st.tensor_f32("wb")?,
            bb: st.tensor_f32("bb")?,
        })
    }

    pub fn param_count(&self) -> usize {
        let d = &self.dims;
        let emb = 3 * V * d.e;
        let blk = d.nl * (3 * d.e + 2 * d.e * d.e + 2 * d.nh * d.rk * d.hd + 3 * d.e * d.mf);
        let head = d.e + 2 * V * d.e + 3 * (V * d.e + V);
        emb + blk + head
    }

    /// Advances the recurrent state by one 3-byte RGB pixel and returns final RMSNorm hidden `H`.
    pub fn step_pixel(&self, r: u8, g: u8, b: u8, state: &mut AgentState) -> Vec<f32> {
        let e = self.dims.e;
        let mf = self.dims.mf;
        let nh = self.dims.nh;
        let rk = self.dims.rk;
        let hd = self.dims.hd;

        let mut x = vec![0.0f32; e];
        let r_off = (r as usize) * e;
        let g_off = (g as usize) * e;
        let b_off = (b as usize) * e;
        for i in 0..e {
            x[i] = self.e0[r_off + i] + self.e1[g_off + i] + self.e2[b_off + i];
        }

        let mut xn = vec![0.0f32; e];
        let mut u_vec = vec![0.0f32; e];
        let mut gv = vec![0.0f32; 2 * mf];
        let mut ff = vec![0.0f32; mf];

        for (l, blk) in self.blks.iter().enumerate() {
            rms_norm_into(&x, &blk.n1, &mut xn);
            matvec(&blk.wi, &xn, &mut u_vec, e, e);

            let h_layer = &mut state.layers[l];
            for h in 0..nh {
                let h_off = h * hd;
                let mut q = [0.0f32; 8];
                for (r_idx, q_slot) in q.iter_mut().enumerate().take(rk) {
                    let u_off = (h * rk + r_idx) * hd;
                    let mut acc = 0.0f32;
                    for j in 0..hd {
                        acc += h_layer[h_off + j] * blk.u[u_off + j];
                    }
                    *q_slot = 0.8 * acc;
                }
                for d_idx in 0..hd {
                    let idx = h_off + d_idx;
                    let mut ht = u_vec[idx];
                    for (r_idx, &q_val) in q.iter().enumerate().take(rk) {
                        let w_off = (h * rk + r_idx) * hd;
                        ht += q_val * blk.w[w_off + d_idx];
                    }
                    let a_d = blk.a[idx];
                    h_layer[idx] = a_d * h_layer[idx] + (1.0 - a_d) * ht.tanh();
                }
            }

            // Residual + wo
            matvec_add(&blk.wo, h_layer, &mut x, e, e);

            // SwiGLU FFN
            rms_norm_into(&x, &blk.n2, &mut xn);
            matvec(&blk.wgu, &xn, &mut gv, 2 * mf, e);
            for i in 0..mf {
                let g_val = gv[i];
                let silu = g_val / (1.0 + (-g_val).exp());
                ff[i] = silu * gv[mf + i];
            }
            matvec_add(&blk.wd, &ff, &mut x, e, mf);
        }

        let mut h_out = vec![0.0f32; e];
        rms_norm_into(&x, &self.nf, &mut h_out);
        h_out
    }

    pub fn generate(
        &self,
        query: &str,
        max_pixels: usize,
        temp: f32,
        top_p: f32,
        rep_penalty: f32,
        seed: u64,
    ) -> (String, usize) {
        let prompt_bytes = align_babelea_prompt(query);
        let mut state = AgentState::zeros(&self.dims);
        let mut h_out = vec![0.0f32; self.dims.e];
        for &px in prompt_bytes.as_chunks::<3>().0 {
            h_out = self.step_pixel(px[0], px[1], px[2], &mut state);
        }

        let e = self.dims.e;
        let mut logits = [0.0f32; V];
        let mut rh = vec![0.0f32; e];
        let mut bh = vec![0.0f32; e];
        let mut out_bytes = Vec::with_capacity(max_pixels * 3);
        let mut rng_state = seed.max(1);
        let mut n_gen = 0usize;

        for _ in 0..max_pixels {
            matvec_bias(&self.wr, &self.br, &h_out, &mut logits, V, e);
            let r = sample_byte(&mut logits, &out_bytes, temp, top_p, rep_penalty, &mut rng_state);

            let cr_off = (r as usize) * e;
            for i in 0..e {
                rh[i] = h_out[i] + self.cr[cr_off + i];
            }
            matvec_bias(&self.wg, &self.bg, &rh, &mut logits, V, e);
            let g = sample_byte(&mut logits, &out_bytes, temp, top_p, rep_penalty, &mut rng_state);

            let cg_off = (g as usize) * e;
            for i in 0..e {
                bh[i] = rh[i] + self.cg[cg_off + i];
            }
            matvec_bias(&self.wb, &self.bb, &bh, &mut logits, V, e);
            let b = sample_byte(&mut logits, &out_bytes, temp, top_p, rep_penalty, &mut rng_state);

            out_bytes.extend_from_slice(&[r, g, b]);
            n_gen += 1;
            if out_bytes.windows(7).any(|w| w == b"<|end|>") {
                break;
            }
            h_out = self.step_pixel(r, g, b, &mut state);
        }

        let mut text = String::from_utf8_lossy(&out_bytes).into_owned();
        if let Some(pos) = text.find("<|end|>") {
            text.truncate(pos);
        }
        (text, n_gen)
    }
}

/// Aligns `{query}{spaces}\n### アシスタント:\n` to `0 mod 3` bytes (RGB-3 phase lock).
pub fn align_babelea_prompt(query: &str) -> Vec<u8> {
    let q = query.trim();
    for n_sp in 0..3 {
        let cand = format!("{q}{}\n### アシスタント:\n", " ".repeat(n_sp));
        if cand.len() % 3 == 0 {
            return cand.into_bytes();
        }
    }
    let mut bytes = format!("{q}\n### アシスタント:\n").into_bytes();
    while bytes.len() % 3 != 0 {
        bytes.push(b' ');
    }
    bytes
}

#[inline]
fn rms_norm_into(x: &[f32], w: &[f32], out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (x.len() as f32) + 1e-6).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn matvec(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

#[inline]
fn matvec_add(w: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] += acc;
    }
}

#[inline]
fn matvec_bias(w: &[f32], b: &[f32], x: &[f32], out: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = b[r];
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

fn sample_byte(
    logits: &mut [f32; V],
    recent: &[u8],
    temp: f32,
    top_p: f32,
    rep_penalty: f32,
    rng: &mut u64,
) -> u8 {
    if (rep_penalty - 1.0).abs() > 1e-6 && !recent.is_empty() {
        let start = recent.len().saturating_sub(24);
        let mut seen = [false; V];
        for &b in &recent[start..] {
            if !seen[b as usize] {
                seen[b as usize] = true;
                let v = &mut logits[b as usize];
                if *v > 0.0 {
                    *v /= rep_penalty;
                } else {
                    *v *= rep_penalty;
                }
            }
        }
    }
    if temp <= 0.0 {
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

    let inv_t = 1.0 / temp;
    let mut max_v = f32::NEG_INFINITY;
    for v in logits.iter_mut() {
        *v *= inv_t;
        if *v > max_v {
            max_v = *v;
        }
    }
    let mut pairs: [(usize, f32); V] = [(0, 0.0); V];
    let mut sum = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let p = (v - max_v).exp();
        pairs[i] = (i, p);
        sum += p;
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let threshold = top_p * sum;
    let mut cum = 0.0f32;
    let mut keep = 1usize;
    for (idx, &(_, p)) in pairs.iter().enumerate() {
        cum += p;
        keep = idx + 1;
        if cum >= threshold {
            break;
        }
    }

    // xorshift64*
    *rng ^= *rng >> 12;
    *rng ^= *rng << 25;
    *rng ^= *rng >> 27;
    let u = ((*rng).wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32);
    let mut target = u * cum;
    for &(tok, p) in &pairs[..keep] {
        target -= p;
        if target <= 0.0 {
            return tok as u8;
        }
    }
    pairs[0].0 as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_alignment_is_always_zero_mod_3() {
        for q in ["こんにちは", "a", "ab", "abc", "Rustの特徴を教えてください。"] {
            let aligned = align_babelea_prompt(q);
            assert_eq!(aligned.len() % 3, 0, "misaligned for {q}");
        }
    }

    #[test]
    fn swarm_state_mixing_accumulates_linearly() {
        let dims = ModelDims { e: 128, mf: 384, nl: 4, nh: 4, rk: 4, hd: 32 };
        let mut a = AgentState::zeros(&dims);
        let mut b = AgentState::zeros(&dims);
        b.layers[0][0] = 2.0;
        a.add_scaled(&b, 0.5);
        assert!((a.layers[0][0] - 1.0).abs() < 1e-6);
    }
}
