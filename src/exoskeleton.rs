//! Minidora-dedicated deterministic Babelea Exoskeleton (`v0.3.0`).
//!
//! Leaves `summerAIO/minidora` (`PNRLM4ForByteRGB`, 3,420,160 parameters) **100% frozen and
//! untouched** (zero weight changes, zero external sidecar weights, zero external crates),
//! wrapping its exact physical mechanics in a 5-layer deterministic shell.

use crate::babelea::{is_gated_insufficient, DEFAULT_ABSTENTION_JA};
use crate::neveremem::{estimate_o200k_tokens, InjectionPack};
use crate::pnrlm4::{pack_aligned_rgb3, pack_utf8_to_pixels, AgentState, E, NL};
use crate::swarm::{
    agent_noise_schedule, assign_agent_cohort, fuse_cohort_states_and_hidden, SwarmConfig,
    SwarmEngine,
};
use std::fs;
use std::path::Path;

pub const DEFAULT_ABSTENTION_EN: &str =
    "Insufficient grounded evidence to answer this question.";

/// Deterministic tuning parameters exclusively tailored to frozen `summerAIO/minidora`.
#[derive(Clone, Debug, PartialEq)]
pub struct MinidoraTuningProfile {
    pub max_slot_pixels: usize,
    pub slow_decay_thresh: f32,
    pub lexical_weight: f32,
    pub traj_cos_weight: f32,
    pub slow_cos_weight: f32,
    pub u4_gate_thresh: f32,
    pub inter_cohort_temp: f32,
    pub contrastive_lambda: f32,
    pub anchor_cov_bonus: f32,
    pub cohort_prior_bonus: f32,
}

impl Default for MinidoraTuningProfile {
    fn default() -> Self {
        Self {
            max_slot_pixels: 16,
            slow_decay_thresh: 0.95,
            lexical_weight: 0.55,
            traj_cos_weight: 0.30,
            slow_cos_weight: 0.15,
            u4_gate_thresh: 0.36,
            inter_cohort_temp: 7.5,
            contrastive_lambda: 0.35,
            anchor_cov_bonus: 1.35,
            cohort_prior_bonus: 0.90,
        }
    }
}

impl MinidoraTuningProfile {
    pub fn to_json_pretty(&self) -> String {
        format!(
            "{{\n  \"max_slot_pixels\": {},\n  \"slow_decay_thresh\": {:.4},\n  \"lexical_weight\": {:.4},\n  \"traj_cos_weight\": {:.4},\n  \"slow_cos_weight\": {:.4},\n  \"u4_gate_thresh\": {:.4},\n  \"inter_cohort_temp\": {:.4},\n  \"contrastive_lambda\": {:.4},\n  \"anchor_cov_bonus\": {:.4},\n  \"cohort_prior_bonus\": {:.4}\n}}\n",
            self.max_slot_pixels,
            self.slow_decay_thresh,
            self.lexical_weight,
            self.traj_cos_weight,
            self.slow_cos_weight,
            self.u4_gate_thresh,
            self.inter_cohort_temp,
            self.contrastive_lambda,
            self.anchor_cov_bonus,
            self.cohort_prior_bonus
        )
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
        }
        fs::write(path, self.to_json_pretty()).map_err(|e| e.to_string())
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| e.to_string())?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let mut p = Self::default();
        for line in raw.lines() {
            let t = line
                .trim()
                .trim_matches(|c| c == '{' || c == '}' || c == ',');
            if t.is_empty() {
                continue;
            }
            let Some((k_raw, v_raw)) = t.split_once(':') else {
                continue;
            };
            let k = k_raw.trim().trim_matches('"');
            let v = v_raw.trim().trim_matches(',');
            match k {
                "max_slot_pixels" => {
                    p.max_slot_pixels = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "slow_decay_thresh" => {
                    p.slow_decay_thresh = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "lexical_weight" => {
                    p.lexical_weight = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "traj_cos_weight" => {
                    p.traj_cos_weight = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "slow_cos_weight" => {
                    p.slow_cos_weight = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "u4_gate_thresh" => {
                    p.u4_gate_thresh = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "inter_cohort_temp" => {
                    p.inter_cohort_temp = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "contrastive_lambda" => {
                    p.contrastive_lambda = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "anchor_cov_bonus" => {
                    p.anchor_cov_bonus = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                "cohort_prior_bonus" => {
                    p.cohort_prior_bonus = v.parse().map_err(|_| format!("bad {k}: {v}"))?;
                }
                _ => {}
            }
        }
        Ok(p)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotRole {
    CurrentFact,
    PastFact,
    Intention,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StyleRegister {
    PoliteJa,
    PlainJa,
    English,
}

#[derive(Clone, Debug)]
pub struct MicroSlot {
    pub text: String,
    pub role: SlotRole,
    pub aligned_pixels: Vec<[u8; 3]>,
    pub lexical_score: f32,
    pub traj_cos: f32,
    pub slow_cos: f32,
    pub resonance: f32,
    pub has_anchor_hit: bool,
}

#[derive(Clone, Debug)]
pub struct CompiledSlots {
    pub slots: Vec<MicroSlot>,
    pub style: StyleRegister,
    pub used_tokens: usize,
}

#[derive(Clone, Debug)]
pub struct ExoskeletonOutput {
    pub answer: String,
    pub gated: bool,
    pub used_tokens: usize,
    pub active_slots: usize,
    pub top_resonance: f32,
    pub winning_cohort: usize,
}

pub struct MinidoraExoskeleton<'a> {
    pub engine: &'a SwarmEngine<'a>,
    pub profile: MinidoraTuningProfile,
    slow_coords: Vec<(usize, usize)>,
}

impl<'a> MinidoraExoskeleton<'a> {
    pub fn new(engine: &'a SwarmEngine<'a>, profile: MinidoraTuningProfile) -> Self {
        let slow_coords = engine.model.slow_channel_coords(profile.slow_decay_thresh);
        Self {
            engine,
            profile,
            slow_coords,
        }
    }

    pub fn slow_channel_count(&self) -> usize {
        self.slow_coords.len()
    }

    pub fn answer_injection(
        &self,
        query: &str,
        inj: &InjectionPack,
        cfg: &SwarmConfig,
    ) -> ExoskeletonOutput {
        let compiled = self.compile_from_injection(inj, query);
        self.execute_compiled(query, compiled, false, cfg)
    }

    pub fn answer_raw_pack(
        &self,
        query: &str,
        raw_pack: &str,
        confidence: &str,
        budget_tokens: usize,
        cfg: &SwarmConfig,
    ) -> ExoskeletonOutput {
        if is_gated_insufficient(raw_pack, confidence) {
            return ExoskeletonOutput {
                answer: abstention_for_query(query).to_string(),
                gated: true,
                used_tokens: 0,
                active_slots: 0,
                top_resonance: 0.0,
                winning_cohort: 0,
            };
        }
        let compiled = self.compile_from_raw_pack(raw_pack, query, budget_tokens);
        self.execute_compiled(query, compiled, true, cfg)
    }

    pub fn compile_from_injection(&self, inj: &InjectionPack, query: &str) -> CompiledSlots {
        let mut style = infer_query_style(query);
        let mut raw_items: Vec<(String, SlotRole)> = Vec::new();

        if !inj.core_fused.is_empty() {
            for sent in split_atomic_clauses(&inj.core_fused, self.profile.max_slot_pixels * 3) {
                if is_pure_tone_directive(&sent) {
                    if sent.contains("丁寧")
                        || sent.contains("敬語")
                        || sent.contains("です")
                        || sent.contains("ます")
                    {
                        style = StyleRegister::PoliteJa;
                    }
                } else {
                    raw_items.push((sent, classify_slot_role("", false)));
                }
            }
        }

        for item in &inj.items {
            let role_hint = classify_slot_role(item, false);
            for sent in split_atomic_clauses(item, self.profile.max_slot_pixels * 3) {
                let role = if is_intention_text(&sent) {
                    SlotRole::Intention
                } else {
                    role_hint
                };
                raw_items.push((sent, role));
            }
        }

        let slots = raw_items
            .into_iter()
            .filter(|(t, _)| !t.trim().is_empty())
            .map(|(text, role)| {
                let aligned_pixels = pack_aligned_rgb3(&format!("\n{text}"));
                MicroSlot {
                    text,
                    role,
                    aligned_pixels,
                    lexical_score: 0.0,
                    traj_cos: 0.0,
                    slow_cos: 0.0,
                    resonance: 0.0,
                    has_anchor_hit: false,
                }
            })
            .collect();

        CompiledSlots {
            slots,
            style,
            used_tokens: inj.used_tokens,
        }
    }

    pub fn compile_from_raw_pack(
        &self,
        raw_pack: &str,
        query: &str,
        budget_tokens: usize,
    ) -> CompiledSlots {
        let budget = budget_tokens.max(1);
        let style = infer_query_style(query);
        let q_units = extract_content_units(query);
        let asks_past = query_asks_past(query);
        let normalized_pack = raw_pack
            .replace("<|endoftext|>", "\n")
            .replace("\\n", "\n");

        let mut candidates: Vec<(f32, usize, String, SlotRole)> = Vec::new();
        for (ord, chunk) in normalized_pack
            .split('\n')
            .flat_map(|l| l.split(" | "))
            .enumerate()
        {
            let trimmed = chunk.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed == "---" {
                continue;
            }
            let explicit_past = trimmed.contains("[PAST]");
            let explicit_curr = trimmed.contains("[CURRENT]");

            let mut clean = trimmed;
            for tag in ["[CURRENT]", "[PAST]", "根拠:", "記憶:"] {
                if let Some(rest) = clean.strip_prefix(tag) {
                    clean = rest.trim();
                }
            }
            if clean.is_empty() {
                continue;
            }

            for sent in split_atomic_clauses(clean, self.profile.max_slot_pixels * 3) {
                let role = if is_intention_text(&sent) {
                    SlotRole::Intention
                } else {
                    classify_slot_role(&sent, explicit_past && !explicit_curr)
                };
                let (lex, _) = lexical_anchor_overlap(&q_units, query, &sent);
                let temp_bonus = match (asks_past, role) {
                    (false, SlotRole::CurrentFact) if explicit_curr => 0.25,
                    (false, SlotRole::PastFact) => -0.15,
                    (true, SlotRole::PastFact) => 0.30,
                    _ => 0.0,
                };
                candidates.push((lex + temp_bonus, ord, sent, role));
            }
        }

        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut used_tokens = 0usize;
        let mut slots = Vec::new();
        let mut seen: Vec<String> = Vec::new();

        for (_, _, sent, role) in candidates {
            if seen.iter().any(|prev| prev == &sent) {
                continue;
            }
            let cost = estimate_o200k_tokens(&sent);
            if used_tokens + cost > budget && !slots.is_empty() {
                continue;
            }
            if used_tokens + cost <= budget || slots.is_empty() {
                used_tokens += cost;
                let aligned_pixels = pack_aligned_rgb3(&format!("\n{sent}"));
                seen.push(sent.clone());
                slots.push(MicroSlot {
                    text: sent,
                    role,
                    aligned_pixels,
                    lexical_score: 0.0,
                    traj_cos: 0.0,
                    slow_cos: 0.0,
                    resonance: 0.0,
                    has_anchor_hit: false,
                });
            }
        }

        CompiledSlots {
            slots,
            style,
            used_tokens,
        }
    }

    fn execute_compiled(
        &self,
        query: &str,
        mut compiled: CompiledSlots,
        strict_u4: bool,
        cfg: &SwarmConfig,
    ) -> ExoskeletonOutput {
        if compiled.slots.is_empty() {
            return ExoskeletonOutput {
                answer: abstention_for_query(query).to_string(),
                gated: true,
                used_tokens: 0,
                active_slots: 0,
                top_resonance: 0.0,
                winning_cohort: 0,
            };
        }

        let model = self.engine.model;

        let q_px = pack_aligned_rgb3(query);
        let q_sig = model.extract_dual_band_signature(&q_px, &self.slow_coords);
        let q_units = extract_content_units(query);
        let asks_past = query_asks_past(query);
        let asks_action = query_asks_action(query);

        let mut any_anchor_hit = false;
        let mut has_current_competitor = false;
        for sl in &mut compiled.slots {
            let (lex, hit) = lexical_anchor_overlap(&q_units, query, &sl.text);
            sl.lexical_score = lex;
            sl.has_anchor_hit = hit;
            if hit {
                any_anchor_hit = true;
            }
            if sl.role == SlotRole::CurrentFact && hit {
                has_current_competitor = true;
            }

            let s_px = pack_aligned_rgb3(&sl.text);
            let s_sig = model.extract_dual_band_signature(&s_px, &self.slow_coords);
            sl.traj_cos = dot_256(&q_sig.mean_traj, &s_sig.mean_traj).clamp(0.0, 1.0);
            sl.slow_cos = dot_slice(&q_sig.slow_regs, &s_sig.slow_regs).clamp(0.0, 1.0);
        }

        for sl in &mut compiled.slots {
            let temporal_adj = match (asks_past, sl.role) {
                (false, SlotRole::PastFact) if has_current_competitor => -0.26,
                (false, SlotRole::CurrentFact) => 0.08,
                (true, SlotRole::PastFact) => 0.24,
                (true, SlotRole::CurrentFact) => -0.10,
                (_, SlotRole::Intention) if !asks_action && has_current_competitor => -0.18,
                _ => 0.0,
            };
            sl.resonance = (self.profile.lexical_weight * sl.lexical_score
                + self.profile.traj_cos_weight * sl.traj_cos
                + self.profile.slow_cos_weight * sl.slow_cos
                + temporal_adj)
                .max(0.0);
        }

        if any_anchor_hit && compiled.slots.len() >= 2 {
            let mut bridge_terms: Vec<String> = Vec::new();
            let mut peak_hit_res = 0.0f32;
            for sl in &compiled.slots {
                if sl.has_anchor_hit {
                    if sl.resonance > peak_hit_res {
                        peak_hit_res = sl.resonance;
                    }
                    for u in extract_content_units(&sl.text) {
                        if u.chars().count() >= 2 && !bridge_terms.contains(&u) {
                            bridge_terms.push(u);
                        }
                    }
                }
            }
            if !bridge_terms.is_empty() && peak_hit_res > 0.30 {
                for sl in &mut compiled.slots {
                    if !sl.has_anchor_hit
                        && (sl.role != SlotRole::Intention || asks_action)
                        && bridge_terms.iter().any(|bt| sl.text.contains(bt.as_str()))
                    {
                        sl.resonance = sl.resonance.max(peak_hit_res * 0.90);
                    }
                }
            }
        }

        compiled
            .slots
            .sort_by(|a, b| b.resonance.total_cmp(&a.resonance));

        let top_res = compiled.slots[0].resonance;
        if !any_anchor_hit
            && (top_res < self.profile.u4_gate_thresh
                || (strict_u4 && !q_units.is_empty() && compiled.slots[0].lexical_score < 0.08))
        {
            return ExoskeletonOutput {
                answer: abstention_for_query(query).to_string(),
                gated: true,
                used_tokens: compiled.used_tokens,
                active_slots: compiled.slots.len(),
                top_resonance: top_res,
                winning_cohort: 0,
            };
        }

        // Layer 3: Query-First State Fork & Arbitrary-N Cohort-Separated Swarm
        let query_header = format!("### ユーザー:\n{query}");
        let query_pixels = pack_aligned_rgb3(&query_header);
        let mut base_query_state = AgentState::new();
        let base_query_x =
            model.encode_pixels_unscaled(&query_pixels, &mut base_query_state, 0.0, cfg.seed, 0);

        let null_state = base_query_state.clone();
        let null_x = base_query_x;

        let n_agents = cfg.topology.num_agents().max(1);
        let active_k = compiled.slots.len().min(n_agents.max(4));
        let total_exec_agents = n_agents.max(active_k);

        let mut agent_states = vec![base_query_state; total_exec_agents];
        let mut agent_x = vec![[0.0f32; E]; total_exec_agents];

        let hw_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(total_exec_agents)
            .min(32);

        if total_exec_agents == 1 || hw_threads <= 1 {
            for ag in 0..total_exec_agents {
                let (slot_idx, _, _) = assign_agent_cohort(ag, total_exec_agents, active_k);
                let ag_noise =
                    agent_noise_schedule(ag, total_exec_agents, active_k, cfg.noise);
                agent_x[ag] = model.encode_pixels_unscaled(
                    &compiled.slots[slot_idx].aligned_pixels,
                    &mut agent_states[ag],
                    ag_noise,
                    cfg.seed.wrapping_add(17),
                    ag,
                );
            }
        } else {
            let chunk_size = (total_exec_agents + hw_threads - 1) / hw_threads;
            std::thread::scope(|s| {
                for (chunk_idx, (st_chunk, x_chunk)) in agent_states
                    .chunks_mut(chunk_size)
                    .zip(agent_x.chunks_mut(chunk_size))
                    .enumerate()
                {
                    let base_ag = chunk_idx * chunk_size;
                    let slots_ref = &compiled.slots[..active_k];
                    let base_noise = cfg.noise;
                    let seed = cfg.seed;
                    s.spawn(move || {
                        for (local_i, (st, xl)) in
                            st_chunk.iter_mut().zip(x_chunk.iter_mut()).enumerate()
                        {
                            let ag = base_ag + local_i;
                            let (slot_idx, _, _) =
                                assign_agent_cohort(ag, total_exec_agents, active_k);
                            let ag_noise = agent_noise_schedule(
                                ag,
                                total_exec_agents,
                                active_k,
                                base_noise,
                            );
                            *xl = model.encode_pixels_unscaled(
                                &slots_ref[slot_idx].aligned_pixels,
                                st,
                                ag_noise,
                                seed.wrapping_add(17),
                                ag,
                            );
                        }
                    });
                }
            });
        }

        let mut cohort_x = Vec::with_capacity(active_k);
        let mut cohort_states = Vec::with_capacity(active_k);
        for slot_idx in 0..active_k {
            let mut grp_x = Vec::new();
            let mut grp_st = Vec::new();
            for ag in 0..total_exec_agents {
                let (s_i, _, _) = assign_agent_cohort(ag, total_exec_agents, active_k);
                if s_i == slot_idx {
                    grp_x.push(agent_x[ag]);
                    grp_st.push(agent_states[ag].clone());
                }
            }
            let (fx, fst) = fuse_cohort_states_and_hidden(
                &grp_x,
                &grp_st,
                cfg.comm_rounds,
                self.engine.rl_mixer,
            );
            cohort_x.push(fx);
            cohort_states.push(fst);
        }

        let mut raw_logits = Vec::with_capacity(active_k);
        let mut max_logit = f32::NEG_INFINITY;
        for k in 0..active_k {
            let shift = l2_distance_256(&cohort_x[k], &null_x) / (E as f32).sqrt();
            let rl_bonus = self.engine.rl_mixer.map(|rl| rl.score_state(&cohort_x[k]).clamp(-5.0, 5.0) * 0.25).unwrap_or(0.0);
            let lg = self.profile.inter_cohort_temp * compiled.slots[k].resonance + 0.35 * shift + rl_bonus;
            if lg > max_logit {
                max_logit = lg;
            }
            raw_logits.push(lg);
        }
        let mut cohort_weights = vec![0.0f32; active_k];
        let mut w_sum = 0.0f32;
        for k in 0..active_k {
            cohort_weights[k] = (raw_logits[k] - max_logit).exp();
            w_sum += cohort_weights[k];
        }
        for w in &mut cohort_weights {
            *w /= w_sum.max(1e-6);
        }

        let mut fused_swarm_state = AgentState::new();
        for (k, &wk) in cohort_weights.iter().enumerate() {
            if wk < 0.02 {
                continue;
            }
            for l in 0..NL {
                for d in 0..E {
                    fused_swarm_state.layers[l][d] += wk * cohort_states[k].layers[l][d];
                }
            }
        }

        let answer = self.decode_contrastive_lattice(
            query,
            &compiled.slots[..active_k],
            compiled.style,
            asks_action,
            &fused_swarm_state,
            &null_state,
        );

        ExoskeletonOutput {
            answer,
            gated: false,
            used_tokens: compiled.used_tokens,
            active_slots: active_k,
            top_resonance: top_res,
            winning_cohort: 0,
        }
    }

    fn decode_contrastive_lattice(
        &self,
        query: &str,
        slots: &[MicroSlot],
        style: StyleRegister,
        asks_action: bool,
        swarm_state: &AgentState,
        null_state: &AgentState,
    ) -> String {
        let model = self.engine.model;
        let topic_pfx = extract_topic_prefix(query);
        let candidates = build_candidate_lattice(query, &topic_pfx, slots, style, asks_action);

        if candidates.is_empty() {
            return slots[0].text.clone();
        }
        if candidates.len() == 1 {
            return candidates[0].text.clone();
        }

        let cue = b"\n### \xe3\x82\xa2\xe3\x82\xb7\xe3\x82\xb9\xe3\x82\xbf\xe3\x83\xb3\xe3\x83\x88:\n";
        let (cue_px, cue_rem) = pack_utf8_to_pixels(cue);

        let mut pre_swarm_st = swarm_state.clone();
        let pre_swarm_x = model.encode_pixels_unscaled(&cue_px, &mut pre_swarm_st, 0.0, 1, 0);
        let pre_swarm_h = model.apply_final_norm(&pre_swarm_x);

        let mut pre_null_st = null_state.clone();
        let pre_null_x = model.encode_pixels_unscaled(&cue_px, &mut pre_null_st, 0.0, 1, 0);
        let pre_null_h = model.apply_final_norm(&pre_null_x);

        let lam = self.profile.contrastive_lambda;
        let mut best_score = f32::NEG_INFINITY;
        let mut best_text = candidates[0].text.clone();

        let mut prev_pixels: Vec<[u8; 3]> = Vec::new();
        let mut prev_ckpts: Vec<(AgentState, [f32; E], AgentState, [f32; E], f32, usize)> =
            Vec::new();

        for cand in &candidates {
            let mut full_bytes = Vec::with_capacity(cue_rem.len() + cand.text.len() + 3);
            full_bytes.extend_from_slice(cue_rem);
            full_bytes.extend_from_slice(cand.text.as_bytes());
            let valid_len = full_bytes.len();
            let pad = (3 - (valid_len % 3)) % 3;
            for _ in 0..pad {
                full_bytes.push(b'\n');
            }

            let cur_pixels: Vec<[u8; 3]> = full_bytes
                .chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]])
                .collect();

            let safe_reuse = cur_pixels
                .len()
                .saturating_sub(1)
                .min(prev_pixels.len().saturating_sub(1));
            let mut shared = 0usize;
            while shared < safe_reuse && cur_pixels[shared] == prev_pixels[shared] {
                shared += 1;
            }

            let (mut s_st, mut s_h, mut n_st, mut n_h, mut ll_acc, mut byte_cnt) = if shared > 0 {
                prev_ckpts[shared - 1].clone()
            } else {
                (
                    pre_swarm_st.clone(),
                    pre_swarm_h,
                    pre_null_st.clone(),
                    pre_null_h,
                    0.0f32,
                    0usize,
                )
            };
            prev_ckpts.truncate(shared);

            for (offset, &rgb) in cur_pixels[shared..].iter().enumerate() {
                let p_idx = shared + offset;
                let swarm_lps = model.rgb_triple_log_probs(&s_h, rgb);
                let null_lps = model.rgb_triple_log_probs(&n_h, rgb);

                for sub in 0..3 {
                    let global_b = p_idx * 3 + sub;
                    if global_b >= cue_rem.len() && global_b < valid_len {
                        ll_acc += (1.0 + lam) * swarm_lps[sub] - lam * null_lps[sub];
                        byte_cnt += 1;
                    }
                }

                let sx = model.step_pixel_unscaled(rgb, &mut s_st, 0.0, 1, 0);
                s_h = model.apply_final_norm(&sx);
                let nx = model.step_pixel_unscaled(rgb, &mut n_st, 0.0, 1, 0);
                n_h = model.apply_final_norm(&nx);

                prev_ckpts.push((s_st.clone(), s_h, n_st.clone(), n_h, ll_acc, byte_cnt));
            }
            prev_pixels = cur_pixels;

            let mean_contrastive_ll = ll_acc / (byte_cnt.max(1) as f32);
            let must_cov = anchor_coverage_ratio(&cand.must_anchors, &cand.text);
            let rep_pen = duplicate_phrase_penalty(&cand.text);
            let style_bonus =
                if matches!(style, StyleRegister::PoliteJa) && is_polite_japanese(&cand.text) {
                    0.18
                } else {
                    0.0
                };

            let total = mean_contrastive_ll
                + self.profile.anchor_cov_bonus * must_cov
                + self.profile.cohort_prior_bonus * cand.source_resonance
                + cand.synthesis_bonus
                + style_bonus
                - rep_pen;

            if total > best_score {
                best_score = total;
                best_text = cand.text.clone();
            }
        }

        best_text
    }
}

#[derive(Clone, Debug)]
struct LatticeCandidate {
    text: String,
    must_anchors: Vec<String>,
    source_resonance: f32,
    synthesis_bonus: f32,
}

fn build_candidate_lattice(
    query: &str,
    topic_pfx: &str,
    slots: &[MicroSlot],
    style: StyleRegister,
    asks_action: bool,
) -> Vec<LatticeCandidate> {
    let mut out: Vec<LatticeCandidate> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let polite = matches!(style, StyleRegister::PoliteJa);

    let mut push_cand = |txt: String, anchors: Vec<String>, res: f32, bonus: f32| {
        let clean = txt.trim().to_string();
        if clean.chars().count() < 2 || seen.iter().any(|s| s == &clean) {
            return;
        }
        seen.push(clean.clone());
        out.push(LatticeCandidate {
            text: clean,
            must_anchors: anchors,
            source_resonance: res,
            synthesis_bonus: bonus,
        });
    };

    let top_res = slots.first().map(|s| s.resonance).unwrap_or(0.0);
    let top_facts: Vec<&MicroSlot> = slots
        .iter()
        .filter(|s| s.role != SlotRole::Intention && s.resonance >= top_res * 0.65)
        .take(3)
        .collect();
    let top_intentions: Vec<&MicroSlot> = slots
        .iter()
        .filter(|s| s.role == SlotRole::Intention && s.resonance >= top_res * 0.60)
        .take(2)
        .collect();

    for fact in &top_facts {
        let anchors = extract_must_anchors(&fact.text, query);
        push_cand(fact.text.clone(), anchors.clone(), fact.resonance, 0.0);

        if polite {
            let pol = to_polite_japanese(&fact.text);
            push_cand(pol, anchors.clone(), fact.resonance, 0.05);
        }

        if !topic_pfx.is_empty() {
            if let Some(pos) = fact.text.find(topic_pfx) {
                let tail = &fact.text[pos + topic_pfx.len()..];
                if !tail.is_empty() {
                    let joined = format!("{topic_pfx}{tail}");
                    push_cand(joined.clone(), anchors.clone(), fact.resonance, 0.06);
                    if polite {
                        push_cand(
                            to_polite_japanese(&joined),
                            anchors.clone(),
                            fact.resonance,
                            0.08,
                        );
                    }
                }
            } else {
                for sep in ["は", "が", "に", "で"] {
                    if let Some(k) = fact.text.find(sep) {
                        let tail = &fact.text[k + sep.len()..];
                        if tail.chars().count() >= 3 {
                            let cand = format!("{topic_pfx}{tail}");
                            push_cand(cand.clone(), anchors.clone(), fact.resonance, 0.0);
                            if polite {
                                push_cand(
                                    to_polite_japanese(&cand),
                                    anchors.clone(),
                                    fact.resonance,
                                    0.04,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // Intention realization fires on action/decision queries (or when no CurrentFact exists)
    if asks_action || top_facts.is_empty() {
        for intent in &top_intentions {
            if let Some(action_core) = extract_intention_action(&intent.text) {
                let intent_anchors = extract_must_anchors(&action_core, query);
                let advice = format_action_advice(&action_core, polite);
                push_cand(advice.clone(), intent_anchors.clone(), intent.resonance, 0.08);

                if let Some(primary_fact) = top_facts.first() {
                    let mut combined_anchors = extract_must_anchors(&primary_fact.text, query);
                    for a in &intent_anchors {
                        if !combined_anchors.contains(a) {
                            combined_anchors.push(a.clone());
                        }
                    }
                    let stem = strip_terminal_period(&primary_fact.text);
                    let connector = if stem.ends_with("いる")
                        || stem.ends_with("ある")
                        || stem.ends_with("ます")
                    {
                        format!("{stem}ので、{advice}")
                    } else {
                        let f_pol = if polite {
                            to_polite_japanese(&primary_fact.text)
                        } else {
                            primary_fact.text.clone()
                        };
                        format!("{f_pol}{advice}")
                    };
                    let avg_res = 0.5 * (primary_fact.resonance + intent.resonance);
                    push_cand(connector, combined_anchors, avg_res, 0.28);
                }
            }
        }
    }

    if top_facts.len() >= 2 {
        let f0 = top_facts[0];
        let f1 = top_facts[1];
        if f0.role == SlotRole::CurrentFact
            && f1.role == SlotRole::CurrentFact
            && (f0.resonance - f1.resonance).abs() <= 0.04
            && has_conflicting_digits_or_negation(&f0.text, &f1.text)
        {
            let mut both_anchors = extract_must_anchors(&f0.text, query);
            for a in extract_must_anchors(&f1.text, query) {
                if !both_anchors.contains(&a) {
                    both_anchors.push(a);
                }
            }
            let a_txt = if polite {
                to_polite_japanese(&f0.text)
            } else {
                f0.text.clone()
            };
            let b_txt = if polite {
                to_polite_japanese(&f1.text)
            } else {
                f1.text.clone()
            };
            push_cand(
                format!("{a_txt}また、{b_txt}"),
                both_anchors,
                f0.resonance,
                0.15,
            );
        }
    }

    out
}

#[derive(Clone, Debug, Default)]
pub struct QaBenchCase {
    pub id: String,
    pub query: String,
    pub pack: String,
    pub gold_answer: String,
    pub expect_abstain: bool,
}

#[derive(Clone, Debug)]
pub struct TuneReport {
    pub initial_f1: f32,
    pub final_f1: f32,
    pub cases: usize,
    pub best_profile: MinidoraTuningProfile,
}

pub fn load_qa_bench_jsonl(path: &Path) -> Result<Vec<QaBenchCase>, String> {
    let raw = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut cases = Vec::new();
    for (ln_no, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        cases.push(parse_qa_bench_line(t).map_err(|e| format!("line {}: {e}", ln_no + 1))?);
    }
    if cases.is_empty() {
        return Err("benchmark JSONL contains 0 valid cases".into());
    }
    Ok(cases)
}

pub fn parse_qa_bench_line(line: &str) -> Result<QaBenchCase, String> {
    let rec = crate::babelea::parse_babelea_jsonl_ext(line)?;
    Ok(QaBenchCase {
        id: rec.id,
        query: rec.query,
        pack: rec.pack,
        gold_answer: rec.answer,
        expect_abstain: rec.abstain || rec.confidence.eq_ignore_ascii_case("insufficient"),
    })
}

pub fn evaluate_profile_f1(
    engine: &SwarmEngine<'_>,
    cases: &[QaBenchCase],
    profile: &MinidoraTuningProfile,
    budget_tokens: usize,
    cfg: &SwarmConfig,
) -> f32 {
    if cases.is_empty() {
        return 0.0;
    }
    let exo = MinidoraExoskeleton::new(engine, profile.clone());
    let mut sum = 0.0f32;
    for c in cases {
        let conf = if c.pack.trim().is_empty() {
            "insufficient"
        } else {
            "high"
        };
        let out = exo.answer_raw_pack(&c.query, &c.pack, conf, budget_tokens, cfg);
        let sc = if c.expect_abstain {
            if out.gated {
                1.0
            } else {
                0.0
            }
        } else if out.gated {
            0.0
        } else {
            grounded_answer_f1(&out.answer, &c.gold_answer)
        };
        sum += sc;
    }
    sum / (cases.len() as f32)
}

pub fn tune_exoskeleton_profile(
    engine: &SwarmEngine<'_>,
    cases: &[QaBenchCase],
    initial: MinidoraTuningProfile,
    budget_tokens: usize,
    cfg: &SwarmConfig,
    rounds: usize,
) -> TuneReport {
    let initial_f1 = evaluate_profile_f1(engine, cases, &initial, budget_tokens, cfg);
    let mut best = initial;
    let mut best_f1 = initial_f1;

    for pass in 0..rounds.max(1) {
        let scale = 0.65f32.powi(pass as i32);
        let steps: &[(usize, f32)] = &[
            (0, 0.12 * scale),
            (1, 0.10 * scale),
            (2, 0.08 * scale),
            (3, 0.06 * scale),
            (4, 2.00 * scale),
            (5, 0.15 * scale),
            (6, 0.30 * scale),
            (7, 0.25 * scale),
            (8, 0.03 * scale),
        ];

        let mut improved = false;
        for &(param_id, delta) in steps {
            for &dir in &[1.0f32, -1.0f32] {
                let mut cand = best.clone();
                apply_param_step(&mut cand, param_id, dir * delta);
                let f1 = evaluate_profile_f1(engine, cases, &cand, budget_tokens, cfg);
                if f1 > best_f1 + 1e-5 {
                    best_f1 = f1;
                    best = cand;
                    improved = true;
                    break;
                }
            }
        }
        if !improved && pass > 0 {
            break;
        }
    }

    TuneReport {
        initial_f1,
        final_f1: best_f1,
        cases: cases.len(),
        best_profile: best,
    }
}

fn apply_param_step(p: &mut MinidoraTuningProfile, id: usize, step: f32) {
    match id {
        0 => p.lexical_weight = (p.lexical_weight + step).clamp(0.05, 1.50),
        1 => p.traj_cos_weight = (p.traj_cos_weight + step).clamp(0.0, 1.20),
        2 => p.slow_cos_weight = (p.slow_cos_weight + step).clamp(0.0, 1.00),
        3 => p.u4_gate_thresh = (p.u4_gate_thresh + step).clamp(0.10, 0.85),
        4 => p.inter_cohort_temp = (p.inter_cohort_temp + step).clamp(1.0, 20.0),
        5 => p.contrastive_lambda = (p.contrastive_lambda + step).clamp(0.0, 1.20),
        6 => p.anchor_cov_bonus = (p.anchor_cov_bonus + step).clamp(0.0, 3.50),
        7 => p.cohort_prior_bonus = (p.cohort_prior_bonus + step).clamp(0.0, 2.50),
        8 => p.slow_decay_thresh = (p.slow_decay_thresh + step).clamp(0.75, 0.99),
        _ => {}
    }
}

pub fn grounded_answer_f1(pred: &str, gold: &str) -> f32 {
    let p = pred.trim();
    let g = gold.trim();
    if p.is_empty() && g.is_empty() {
        return 1.0;
    }
    if p.is_empty() || g.is_empty() {
        return 0.0;
    }
    let p_chars: Vec<char> = p.chars().filter(|c| !c.is_whitespace()).collect();
    let g_chars: Vec<char> = g.chars().filter(|c| !c.is_whitespace()).collect();
    if p_chars.is_empty() || g_chars.is_empty() {
        return 0.0;
    }

    let mut used = vec![false; g_chars.len()];
    let mut common = 0usize;
    for &ch in &p_chars {
        for (j, &gch) in g_chars.iter().enumerate() {
            if !used[j] && ch.eq_ignore_ascii_case(&gch) {
                used[j] = true;
                common += 1;
                break;
            }
        }
    }
    if common == 0 {
        return 0.0;
    }
    let prec = (common as f32) / (p_chars.len() as f32);
    let rec = (common as f32) / (g_chars.len() as f32);
    2.0 * prec * rec / (prec + rec)
}

fn abstention_for_query(query: &str) -> &'static str {
    if contains_cjk_or_kana(query) {
        DEFAULT_ABSTENTION_JA
    } else {
        DEFAULT_ABSTENTION_EN
    }
}

fn infer_query_style(query: &str) -> StyleRegister {
    if !contains_cjk_or_kana(query) {
        StyleRegister::English
    } else if query.contains("ですか")
        || query.contains("ますか")
        || query.contains("でしょうか")
        || query.contains("ください")
    {
        StyleRegister::PoliteJa
    } else {
        StyleRegister::PlainJa
    }
}

fn contains_cjk_or_kana(s: &str) -> bool {
    s.chars().any(|c| {
        let u = c as u32;
        (0x3040..=0x30FF).contains(&u) || (0x4E00..=0x9FFF).contains(&u)
    })
}

fn is_pure_tone_directive(s: &str) -> bool {
    (s.contains("口調")
        || s.contains("日本語で話")
        || s.contains("話し方")
        || s.contains("敬語で話"))
        && (s.contains("私") || s.contains("簡潔") || s.contains("丁寧") || s.contains("落ち着い"))
}

fn is_intention_text(s: &str) -> bool {
    let t = s.trim_end_matches('。').trim();
    t.ends_with("つもりだ")
        || t.ends_with("予定だ")
        || t.ends_with("よう気にかける")
        || t.ends_with("ようにする")
        || t.ends_with("つもりです")
}

fn classify_slot_role(s: &str, explicit_past: bool) -> SlotRole {
    if explicit_past {
        return SlotRole::PastFact;
    }
    if is_intention_text(s) {
        return SlotRole::Intention;
    }
    if (s.starts_with("旧") || s.starts_with("以前") || s.starts_with("かつて"))
        && (s.contains("だった") || s.contains("でした"))
    {
        return SlotRole::PastFact;
    }
    SlotRole::CurrentFact
}

fn query_asks_past(q: &str) -> bool {
    let ql = q.to_ascii_lowercase();
    q.contains("旧")
        || q.contains("以前")
        || q.contains("昔")
        || q.contains("かつて")
        || (q.contains("前") && q.contains("どこでし"))
        || q.contains("だった")
        || q.contains("でしたか")
        || ql.contains("previous")
        || ql.contains("former")
        || ql.contains("used to")
        || ql.contains("originally")
}

fn query_asks_action(q: &str) -> bool {
    let ql = q.to_ascii_lowercase();
    q.contains("どうする")
        || q.contains("どうすれば")
        || q.contains("どうしたら")
        || q.contains("どうしよ")
        || q.contains("何を持って")
        || q.contains("おすすめ")
        || q.contains("提案")
        || q.contains("すべき")
        || q.contains("したらいい")
        || ql.contains("what should")
        || ql.contains("how should")
}

fn split_atomic_clauses(text: &str, max_bytes: usize) -> Vec<String> {
    let mut sents = Vec::new();
    let mut buf = String::new();

    for ch in text.chars() {
        if ch == '\n' {
            let t = buf.trim();
            if !t.is_empty() {
                sents.push(t.to_string());
            }
            buf.clear();
            continue;
        }
        buf.push(ch);
        if matches!(ch, '。' | '！' | '？') {
            let t = buf.trim();
            if !t.is_empty() {
                sents.push(t.to_string());
            }
            buf.clear();
        }
    }
    if !buf.trim().is_empty() {
        sents.push(buf.trim().to_string());
    }

    let limit = max_bytes.max(30);
    let mut refined = Vec::new();
    for s in sents {
        if s.len() <= limit * 2 {
            refined.push(s);
            continue;
        }
        let subject_prefix = s
            .find('は')
            .filter(|&idx| idx <= 24)
            .map(|idx| &s[..idx + 'は'.len_utf8()])
            .unwrap_or("");
        let mut cur = String::new();
        for (pi, part) in s.split('、').enumerate() {
            if cur.len() + part.len() > limit && !cur.is_empty() {
                if !cur.ends_with('。') {
                    cur.push('。');
                }
                refined.push(cur);
                cur = if pi > 0 && !subject_prefix.is_empty() && !part.contains('は') {
                    format!("{subject_prefix}{part}")
                } else {
                    part.to_string()
                };
            } else {
                if !cur.is_empty() {
                    cur.push('、');
                }
                cur.push_str(part);
            }
        }
        if !cur.trim().is_empty() {
            refined.push(cur);
        }
    }
    refined
}

fn is_kanji(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

fn is_katakana(c: char) -> bool {
    ('\u{30A0}'..='\u{30FF}').contains(&c)
}

pub fn extract_content_units(text: &str) -> Vec<String> {
    const JA_STOP: &[&str] = &[
        "どこ", "いくら", "いつ", "誰", "だれ", "何", "なに", "なん", "どう", "どの", "なぜ",
        "ある", "いる", "する", "なる", "こと", "もの", "ため", "これ", "それ", "あれ", "私",
        "今日", "昨日", "明日", "動い", "稼働", "設定",
    ];
    const EN_STOP: &[&str] = &[
        "what", "where", "when", "who", "how", "why", "which", "is", "are", "was", "were",
        "the", "a", "an", "in", "on", "at", "to", "for", "of", "do", "does", "did", "can",
    ];

    let mut units = Vec::new();
    let mut push_u = |u: String| {
        if u.is_empty()
            || JA_STOP.contains(&u.as_str())
            || EN_STOP.contains(&u.as_str())
            || units.contains(&u)
        {
            return;
        }
        units.push(u);
    };

    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_alphanumeric() {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || matches!(chars[i], '-' | '_'))
            {
                i += 1;
            }
            let tok: String = chars[start..i]
                .iter()
                .map(|x| x.to_ascii_lowercase())
                .collect();
            push_u(tok);
        } else if is_kanji(c) {
            let start = i;
            while i < chars.len() && is_kanji(chars[i]) {
                i += 1;
            }
            let run: Vec<char> = chars[start..i].to_vec();
            let full: String = run.iter().collect();
            push_u(full);
            if run.len() >= 3 {
                for w in run.windows(2) {
                    push_u(w.iter().collect());
                }
            } else if run.len() == 1 {
                push_u(run[0].to_string());
            }
        } else if is_katakana(c) {
            let start = i;
            while i < chars.len() && is_katakana(chars[i]) {
                i += 1;
            }
            if i - start >= 2 {
                push_u(chars[start..i].iter().collect());
            }
        } else {
            i += 1;
        }
    }
    units
}

fn lexical_anchor_overlap(q_units: &[String], raw_q: &str, slot_text: &str) -> (f32, bool) {
    let sl_lower = slot_text.to_ascii_lowercase();
    let mut hits = 0usize;
    for u in q_units {
        if slot_text.contains(u.as_str()) || sl_lower.contains(u.as_str()) {
            hits += 1;
        }
    }
    let unit_ratio = if q_units.is_empty() {
        0.0
    } else {
        (hits as f32) / (q_units.len() as f32)
    };

    let q_chars: Vec<char> = raw_q
        .chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '？' | '?' | '。' | '、'))
        .collect();
    let mut bg_hits = 0usize;
    let mut bg_total = 0usize;
    if q_chars.len() >= 2 {
        for w in q_chars.windows(2) {
            let bg: String = w.iter().collect();
            if matches!(
                bg.as_str(),
                "どこ" | "いく" | "くら" | "です" | "ます" | "すか" | "てい" | "いま"
            ) {
                continue;
            }
            bg_total += 1;
            if slot_text.contains(&bg) {
                bg_hits += 1;
            }
        }
    }
    let bg_ratio = if bg_total == 0 {
        0.0
    } else {
        (bg_hits as f32) / (bg_total as f32)
    };

    let score = (0.72 * unit_ratio + 0.28 * bg_ratio).clamp(0.0, 1.0);
    (score, hits > 0)
}

pub fn extract_topic_prefix(query: &str) -> String {
    const Q_WORDS: &[&str] = &[
        "どこ", "いくら", "いつ", "誰", "だれ", "何", "なに", "なん", "どう", "どの", "なぜ",
        "どうして", "どちら",
    ];
    let mut earliest_q = query.len();
    for &qw in Q_WORDS {
        if let Some(pos) = query.find(qw) {
            if pos < earliest_q {
                earliest_q = pos;
            }
        }
    }
    if earliest_q == 0 || earliest_q == query.len() {
        return String::new();
    }
    let head = &query[..earliest_q];
    for p in ["は", "が"] {
        if let Some(p_pos) = head.rfind(p) {
            let candidate = head[..p_pos + p.len()].trim();
            if candidate.chars().count() >= 2 && candidate.chars().count() <= 18 {
                return candidate.to_string();
            }
        }
    }
    String::new()
}

fn extract_must_anchors(slot: &str, query: &str) -> Vec<String> {
    let mut anchors: Vec<String> = extract_content_units(slot)
        .into_iter()
        .filter(|u| {
            !query.contains(u.as_str()) && !query.to_ascii_lowercase().contains(u.as_str())
        })
        .collect();

    for neg in [
        "無料ではない",
        "ではない",
        "ありません",
        "ない",
        "不可",
        "禁止",
        "not",
        "never",
    ] {
        if slot.contains(neg) && !query.contains(neg) {
            anchors.push(neg.to_string());
            break;
        }
    }
    anchors
}

fn anchor_coverage_ratio(anchors: &[String], candidate: &str) -> f32 {
    if anchors.is_empty() {
        return 1.0;
    }
    let cand_low = candidate.to_ascii_lowercase();
    let hit = anchors
        .iter()
        .filter(|a| candidate.contains(a.as_str()) || cand_low.contains(a.as_str()))
        .count();
    (hit as f32) / (anchors.len() as f32)
}

fn extract_intention_action(text: &str) -> Option<String> {
    let mut s = text.trim().trim_end_matches('。').trim();
    for suffix in [
        "よう気にかけるつもりだ",
        "ように気にかけるつもりだ",
        "よう伝えるつもりだ",
        "よう提案するつもりだ",
        "を提案するつもりだ",
        "ようにするつもりだ",
        "つもりだ",
        "予定だ",
        "ようにする",
    ] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.trim();
            if suffix == "を提案するつもりだ" {
                return Some(format!("{s}を提案する"));
            }
            break;
        }
    }
    for trigger in ["話題が出たら", "聞かれたら", "相談されたら"] {
        if let Some(idx) = s.find(trigger) {
            s = s[idx + trigger.len()..].trim_start_matches('、').trim();
        }
    }
    if s.chars().count() >= 3 {
        Some(s.to_string())
    } else {
        None
    }
}

fn format_action_advice(action: &str, polite: bool) -> String {
    if polite {
        if action.ends_with('る')
            || action.ends_with('く')
            || action.ends_with('ぐ')
            || action.ends_with('す')
            || action.ends_with('つ')
            || action.ends_with('う')
            || action.ends_with('ぶ')
            || action.ends_with('む')
        {
            format!("{action}とよいです。")
        } else {
            format!("{action}のがおすすめです。")
        }
    } else {
        format!("{action}とよい。")
    }
}

fn strip_terminal_period(s: &str) -> &str {
    s.trim().trim_end_matches('。')
}

fn to_polite_japanese(s: &str) -> String {
    let core = s.trim().trim_end_matches('。');
    if let Some(stem) = core.strip_suffix("ている") {
        format!("{stem}ています。")
    } else if let Some(stem) = core.strip_suffix("でいる") {
        format!("{stem}でいます。")
    } else if let Some(stem) = core.strip_suffix("である") {
        format!("{stem}です。")
    } else if let Some(stem) = core.strip_suffix("ではない") {
        format!("{stem}ではありません。")
    } else if let Some(stem) = core.strip_suffix("だった") {
        format!("{stem}でした。")
    } else if let Some(stem) = core.strip_suffix("ある") {
        format!("{stem}あります。")
    } else {
        s.to_string()
    }
}

fn is_polite_japanese(s: &str) -> bool {
    let core = s.trim().trim_end_matches('。');
    core.ends_with("です")
        || core.ends_with("ます")
        || core.ends_with("でした")
        || core.ends_with("ました")
        || core.ends_with("ません")
}

fn duplicate_phrase_penalty(s: &str) -> f32 {
    let chars: Vec<char> = s.chars().collect();
    for len in 3..=10 {
        if chars.len() >= len * 2 && chars[..len] == chars[len..len * 2] {
            return 1.5;
        }
    }
    0.0
}

fn has_conflicting_digits_or_negation(a: &str, b: &str) -> bool {
    let da: Vec<char> = a.chars().filter(|c| c.is_ascii_digit()).collect();
    let db: Vec<char> = b.chars().filter(|c| c.is_ascii_digit()).collect();
    if !da.is_empty() && !db.is_empty() && da != db {
        return true;
    }
    let na = a.contains("ない") || a.contains("不可") || a.contains("not");
    let nb = b.contains("ない") || b.contains("不可") || b.contains("not");
    na != nb
}

#[inline]
fn dot_256(a: &[f32; E], b: &[f32; E]) -> f32 {
    let mut acc = 0.0f32;
    for d in 0..E {
        acc += a[d] * b[d];
    }
    acc
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        acc += a[i] * b[i];
    }
    acc
}

#[inline]
fn l2_distance_256(a: &[f32; E], b: &[f32; E]) -> f32 {
    let mut sq = 0.0f32;
    for d in 0..E {
        let diff = a[d] - b[d];
        sq += diff * diff;
    }
    sq.sqrt()
}
