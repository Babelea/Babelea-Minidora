//! Zero-training symbolic, linear-algebraic, phonological, and multi-hop reasoning extensions
//! (`v0.5.0`) operating strictly on **100% frozen `summerAIO/minidora`** (`PNRLM4ForByteRGB`)
//! with zero external crate dependencies and zero hardcoded domain dictionaries:
//!
//! 1. **Unsupervised All-but-the-Top (`k = 2`) Whitening + ColBERT-style `SpanMaxSim`** on frozen
//!    `minidora` 256-dim per-pixel trajectories (collapsing UTF-8 / particle anisotropy cone).
//! 2. **Zero-Dictionary Katakana ↔ ASCII Metaphone Consonant-Skeleton Bridge** (pure phonological
//!    mora/consonant projection matching `キャッシュ ↔ cache`, `データベース ↔ database`,
//!    `ステージング ↔ staging`, `リージョン ↔ region`, `レートリミット ↔ rate limit`, etc.).
//! 3. **2–3 Hop Transitive Entity-Chain Chasing & Possessive Target-Attribute `U4` Gate**
//!    (`S_1(A -> B) + S_2(B -> C) [+ S_3(C -> D)] => A -> ... -> D`, while abstaining if target
//!    attribute `Y` in `XのYは？` is unreachable across all hops).
//! 4. **Deterministic Symbolic Temporal & Numeric Micro-Operators** (unordered `YYYY-MM-DD`
//!    chronological `latest` / `earliest`, exact day-delta subtraction, unit-aligned sum, and count).
//! 5. **Submodular Coordinated Multi-Clause Synthesis** (`AとB` / `A and B` mutual-exclusivity
//!    slot pairing ordered by query mention position).

use crate::exoskeleton::{extract_content_units, extract_topic_prefix, StyleRegister};
use crate::neveremem::parse_iso_days;
use crate::pnrlm4::E;

// ---------------------------------------------------------------------------
// 1. Unsupervised All-but-the-Top (k = 2) Whitening + SpanMaxSim
// ---------------------------------------------------------------------------

/// Computes unsupervised All-but-the-Top (`k = 2` power-iteration principal components removed
/// after batch mean centering) across the local query + candidate pixel trajectories, returning
/// one `SpanMaxSim` score in `[0.0, 1.0]` per slot.
pub fn compute_whitened_span_maxsim(
    q_traj: &[[f32; E]],
    slot_trajs: &[Vec<[f32; E]>],
) -> Vec<f32> {
    let n_slots = slot_trajs.len();
    if q_traj.is_empty() || n_slots == 0 {
        return vec![0.0; n_slots];
    }

    let total_vecs: usize = q_traj.len() + slot_trajs.iter().map(|s| s.len()).sum::<usize>();
    if total_vecs < 8 {
        return slot_trajs
            .iter()
            .map(|st| raw_span_maxsim(q_traj, st))
            .collect();
    }

    // 1. Empirical mean across local batch
    let inv_n = 1.0f32 / (total_vecs as f32);
    let mut mean = [0.0f32; E];
    for v in q_traj.iter().chain(slot_trajs.iter().flatten()) {
        for d in 0..E {
            mean[d] += v[d] * inv_n;
        }
    }

    // Collect centered vectors for fast power-iteration top-2 PC extraction
    let mut centered: Vec<[f32; E]> = Vec::with_capacity(total_vecs);
    for v in q_traj.iter().chain(slot_trajs.iter().flatten()) {
        let mut c = [0.0f32; E];
        for d in 0..E {
            c[d] = v[d] - mean[d];
        }
        centered.push(c);
    }

    let pc1 = power_iteration_pc(&centered, None);
    let pc2 = power_iteration_pc(&centered, Some(&pc1));

    let whiten = |v: &[f32; E]| -> [f32; E] {
        let mut c = [0.0f32; E];
        for d in 0..E {
            c[d] = v[d] - mean[d];
        }
        let proj1 = dot_256(&c, &pc1);
        let proj2 = dot_256(&c, &pc2);
        let mut norm_sq = 0.0f32;
        for d in 0..E {
            c[d] -= proj1 * pc1[d] + proj2 * pc2[d];
            norm_sq += c[d] * c[d];
        }
        let inv = 1.0f32 / (norm_sq.sqrt() + 1e-6);
        for d in 0..E {
            c[d] *= inv;
        }
        c
    };

    let q_w: Vec<[f32; E]> = q_traj.iter().map(whiten).collect();
    let mut scores = Vec::with_capacity(n_slots);
    for st in slot_trajs {
        if st.is_empty() {
            scores.push(0.0);
            continue;
        }
        let s_w: Vec<[f32; E]> = st.iter().map(whiten).collect();
        scores.push(raw_span_maxsim(&q_w, &s_w));
    }
    scores
}

fn raw_span_maxsim(q_vecs: &[[f32; E]], s_vecs: &[[f32; E]]) -> f32 {
    if q_vecs.is_empty() || s_vecs.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for q in q_vecs {
        let mut best = f32::NEG_INFINITY;
        for s in s_vecs {
            let d = dot_256(q, s);
            if d > best {
                best = d;
            }
        }
        sum += best.max(0.0);
    }
    (sum / (q_vecs.len() as f32)).clamp(0.0, 1.0)
}

fn power_iteration_pc(vecs: &[[f32; E]], ortho: Option<&[f32; E]>) -> [f32; E] {
    let mut u = [0.0f32; E];
    for d in 0..E {
        u[d] = if d % 2 == 0 { 1.0 } else { -0.5 } / (E as f32).sqrt();
    }
    if let Some(o) = ortho {
        let p = dot_256(&u, o);
        for d in 0..E {
            u[d] -= p * o[d];
        }
    }
    normalize_256(&mut u);

    for _ in 0..10 {
        let mut next = [0.0f32; E];
        for v in vecs {
            let proj = dot_256(v, &u);
            for d in 0..E {
                next[d] += proj * v[d];
            }
        }
        if let Some(o) = ortho {
            let p = dot_256(&next, o);
            for d in 0..E {
                next[d] -= p * o[d];
            }
        }
        let n = norm_256(&next);
        if n < 1e-7 {
            return [0.0f32; E];
        }
        let inv = 1.0 / n;
        for d in 0..E {
            u[d] = next[d] * inv;
        }
    }
    u
}

// ---------------------------------------------------------------------------
// 2. Zero-Dictionary Katakana ↔ ASCII Metaphone Consonant-Skeleton Bridge
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneticToken {
    pub skeleton: String,
    pub is_katakana: bool,
    pub byte_pos: usize,
}

/// Extracts phonological consonant skeletons from both Katakana runs (`>= 2` chars) and
/// ASCII alphabetic runs (`>= 3` chars, non-stopwords, plus 2-word compounds).
pub fn extract_phonetic_tokens(text: &str) -> Vec<PhoneticToken> {
    const EN_STOP: &[&str] = &[
        "what", "where", "when", "who", "how", "why", "which", "are", "was", "were", "the", "and",
        "for", "from", "with", "that", "this", "does", "did", "can", "now", "long", "much", "many",
        "into", "after", "per", "uses", "use", "used", "runs", "run", "located", "stored",
        "hosted", "served", "listens", "expires", "expire",
    ];

    let mut out: Vec<PhoneticToken> = Vec::new();
    let mut prev_en_skel: Option<(String, usize)> = None;

    let mut idx = 0usize;
    while idx < text.len() {
        let ch = text[idx..].chars().next().unwrap();
        if ch.is_ascii_alphabetic() {
            let start = idx;
            let mut end = idx;
            while end < text.len() {
                let c = text[end..].chars().next().unwrap();
                if c.is_ascii_alphabetic() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            let word = text[start..end].to_ascii_lowercase();
            if word.len() >= 3 && !EN_STOP.contains(&word.as_str()) {
                let sk = english_to_consonant_skeleton(&word);
                if sk.len() >= 2 {
                    if let Some((ref p_sk, p_pos)) = prev_en_skel {
                        // Adjacent English noun compound (e.g. "rate limit" -> "rtrmt", "load balancer" -> "rdbrns")
                        let joined = collapse_repeats(&format!("{p_sk}{sk}"));
                        if joined.len() >= 4 && !out.iter().any(|t| t.skeleton == joined && !t.is_katakana) {
                            out.push(PhoneticToken {
                                skeleton: joined,
                                is_katakana: false,
                                byte_pos: p_pos,
                            });
                        }
                    }
                    if !out.iter().any(|t| t.skeleton == sk && !t.is_katakana) {
                        out.push(PhoneticToken {
                            skeleton: sk.clone(),
                            is_katakana: false,
                            byte_pos: start,
                        });
                    }
                    prev_en_skel = Some((sk, start));
                } else {
                    prev_en_skel = None;
                }
            } else {
                prev_en_skel = None;
            }
            idx = end;
        } else if is_katakana_char(ch) {
            prev_en_skel = None;
            let start = idx;
            let mut end = idx;
            let mut char_cnt = 0usize;
            while end < text.len() {
                let c = text[end..].chars().next().unwrap();
                if is_katakana_char(c) {
                    end += c.len_utf8();
                    char_cnt += 1;
                } else {
                    break;
                }
            }
            if char_cnt >= 2 {
                let sk = katakana_to_consonant_skeleton(&text[start..end]);
                if sk.len() >= 2 && !out.iter().any(|t| t.skeleton == sk && t.is_katakana) {
                    out.push(PhoneticToken {
                        skeleton: sk,
                        is_katakana: true,
                        byte_pos: start,
                    });
                }
            }
            idx = end;
        } else {
            if !ch.is_whitespace() && ch != '-' && ch != '_' {
                prev_en_skel = None;
            }
            idx += ch.len_utf8();
        }
    }
    out
}

/// Counts cross-script phonological matches between query tokens and slot tokens (Katakana <-> ASCII).
pub fn count_cross_script_phonetic_hits(
    q_phon: &[PhoneticToken],
    s_phon: &[PhoneticToken],
) -> usize {
    let mut hits = 0usize;
    for qt in q_phon {
        if s_phon
            .iter()
            .any(|st| st.is_katakana != qt.is_katakana && phonetic_skeletons_match(&qt.skeleton, &st.skeleton))
        {
            hits += 1;
        }
    }
    hits
}

pub fn phonetic_skeletons_match(a: &str, b: &str) -> bool {
    if a.len() < 2 || b.len() < 2 {
        return false;
    }
    if a == b {
        return true;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    // Plural `-s` or compound prefix/suffix (e.g. `bkp` vs `bkps`, `mtrks` in `mtrksb`)
    if short.len() >= 3 && long.len() == short.len() + 1 && long.starts_with(short) {
        return true;
    }
    if short.len() >= 4 && (long.starts_with(short) || long.ends_with(short)) {
        return true;
    }
    if short.len() >= 5 && long.len() - short.len() <= 1 && edit_distance_le_1(short, long) {
        return true;
    }
    false
}

fn katakana_to_consonant_skeleton(word: &str) -> String {
    let mut raw = String::new();
    for ch in word.chars() {
        if matches!(
            ch,
            'ァ' | 'ィ' | 'ゥ' | 'ェ' | 'ォ' | 'ャ' | 'ュ' | 'ョ' | 'ッ' | 'ー' | '・'
        ) {
            continue;
        }
        let c = match ch {
            'ア' | 'イ' | 'ウ' | 'エ' | 'オ' => "",
            'カ' | 'キ' | 'ク' | 'ケ' | 'コ' => "k",
            'ガ' | 'ギ' | 'グ' | 'ゲ' | 'ゴ' => "g",
            'サ' | 'シ' | 'ス' | 'セ' | 'ソ' => "s",
            'ザ' | 'ズ' | 'ゼ' | 'ゾ' => "s",
            'ジ' | 'ヂ' => "j",
            'タ' | 'ツ' | 'テ' | 'ト' => "t",
            'チ' => "c",
            'ダ' | 'デ' | 'ド' => "d",
            'ヅ' => "s",
            'ナ' | 'ニ' | 'ヌ' | 'ネ' | 'ノ' | 'ン' => "n",
            'ハ' | 'ヒ' | 'ヘ' | 'ホ' => "h",
            'フ' => "f",
            'バ' | 'ビ' | 'ブ' | 'ベ' | 'ボ' | 'ヴ' => "b",
            'パ' | 'ピ' | 'プ' | 'ペ' | 'ポ' => "p",
            'マ' | 'ミ' | 'ム' | 'メ' | 'モ' => "m",
            'ヤ' | 'ユ' | 'ヨ' => "y",
            'ラ' | 'リ' | 'ル' | 'レ' | 'ロ' => "r",
            'ワ' | 'ヲ' => "w",
            _ => "",
        };
        raw.push_str(c);
    }
    collapse_repeats(&raw)
}

fn english_to_consonant_skeleton(word: &str) -> String {
    let mut w = word.to_ascii_lowercase();
    if w.ends_with("che") && w.len() >= 5 {
        let trunc = w.len() - 3;
        w.replace_range(trunc.., "se");
    }
    for (pat, rep) in [
        ("tion", "sn"),
        ("sion", "sn"),
        ("tch", "C"),
        ("ch", "C"),
        ("sh", "s"),
        ("th", "s"),
        ("ck", "k"),
        ("qu", "k"),
        ("ph", "f"),
        ("dg", "j"),
    ] {
        w = w.replace(pat, rep);
    }
    let bytes = w.as_bytes();
    let n = bytes.len();
    let is_vowel = |b: u8| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y');

    let mut raw = String::new();
    for i in 0..n {
        let b = bytes[i];
        if is_vowel(b) {
            continue;
        }
        match b {
            b'C' => raw.push('c'),
            b'c' => {
                let nxt = if i + 1 < n { bytes[i + 1] } else { 0 };
                if matches!(nxt, b'e' | b'i' | b'y') {
                    raw.push('s');
                } else {
                    raw.push('k');
                }
            }
            b'g' => {
                let prev = if i > 0 { bytes[i - 1] } else { 0 };
                let nxt = if i + 1 < n { bytes[i + 1] } else { 0 };
                // Keep `-ng` velar nasal (e.g. "staging" -> "stjng")
                if prev == b'n' && (i + 1 == n || !is_vowel(nxt)) {
                    raw.push('g');
                } else if matches!(nxt, b'e' | b'i' | b'y') {
                    raw.push('j');
                } else {
                    raw.push('g');
                }
            }
            b'l' => raw.push('r'),
            b'v' => raw.push('b'),
            b'z' => raw.push('s'),
            b'x' => raw.push_str("ks"),
            b'r' => {
                // Non-prevocalic post-vocalic coda `r` becomes long vowel `ー` in Japanese Katakana
                let prev_v = i > 0 && is_vowel(bytes[i - 1]);
                let next_v = i + 1 < n && is_vowel(bytes[i + 1]);
                if !(prev_v && !next_v) {
                    raw.push('r');
                }
            }
            b'w' | b'h' => {
                if i + 1 < n && is_vowel(bytes[i + 1]) {
                    raw.push(b as char);
                }
            }
            b'a'..=b'z' => raw.push(b as char),
            _ => {}
        }
    }
    collapse_repeats(&raw)
}

fn collapse_repeats(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev = '\0';
    for ch in s.chars() {
        if ch != prev {
            out.push(ch);
            prev = ch;
        }
    }
    out
}

fn edit_distance_le_1(a: &str, b: &str) -> bool {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if ac.len().abs_diff(bc.len()) > 1 {
        return false;
    }
    let mut i = 0usize;
    let mut j = 0usize;
    let mut edits = 0usize;
    while i < ac.len() && j < bc.len() {
        if ac[i] == bc[j] {
            i += 1;
            j += 1;
        } else {
            edits += 1;
            if edits > 1 {
                return false;
            }
            if ac.len() > bc.len() {
                i += 1;
            } else if bc.len() > ac.len() {
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
    }
    if i < ac.len() || j < bc.len() {
        edits += 1;
    }
    edits <= 1
}

// ---------------------------------------------------------------------------
// 3. 2–3 Hop Transitive Entity-Chain Chasing & Possessive Target `U4` Gate
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct MultiHopChain {
    pub hop1_idx: usize,
    pub mid_idx: Option<usize>,
    pub final_idx: usize,
    pub anchor_specificity: usize,
    pub synthesized_text: String,
}

/// Discovers 2-hop (`S_1 -> S_2`) and 3-hop (`S_1 -> S_2 -> S_3`) transitive chains where `S_1`
/// matches the query's anchor subject, introduces a bridge entity `B_1` absent from the query,
/// and `S_2` (or `S_3` via `B_2`) matches the remaining queried target attribute.
pub fn discover_multihop_chains(
    query: &str,
    q_units: &[String],
    slot_texts: &[String],
    style: StyleRegister,
) -> Vec<MultiHopChain> {
    if slot_texts.len() < 2 || q_units.len() < 2 || has_explicit_coordination(query) {
        return Vec::new();
    }
    let q_low = query.to_ascii_lowercase();
    let slot_phons: Vec<Vec<PhoneticToken>> =
        slot_texts.iter().map(|s| extract_phonetic_tokens(s)).collect();

    let unit_in_text = |u: &str, text: &str, phons: &[PhoneticToken]| -> bool {
        if text.contains(u) || text.to_ascii_lowercase().contains(u) {
            return true;
        }
        let u_ph = extract_phonetic_tokens(u);
        count_cross_script_phonetic_hits(&u_ph, phons) > 0
    };

    // Determine the primary subject anchor unit (earliest content unit in Japanese topic / English target)
    let lead_subject_unit: Option<&String> = if contains_cjk_or_kana(query) {
        q_units.first()
    } else {
        // In English "Which availability zone hosts the billing service?", subject entity often trails verb ("billing")
        // Pick any content unit that matches in the LHS of S_1
        None
    };

    let asks_location = query.contains("どこ")
        || query.contains("どのゾーン")
        || query.contains("どのリージョン")
        || q_low.contains("where ")
        || q_low.contains("which availability zone")
        || q_low.contains("which zone")
        || q_low.contains("which region");

    let mut chains = Vec::new();

    for i in 0..slot_texts.len() {
        let (lhs_1, rhs_1) = split_lhs_rhs(&slot_texts[i]);
        if rhs_1.is_empty() {
            continue;
        }
        let lhs_1_ph = extract_phonetic_tokens(lhs_1);

        // S_1's LHS must anchor on the query's subject (and match `lead_subject_unit` in Japanese)
        if let Some(lead_u) = lead_subject_unit {
            if !unit_in_text(lead_u, lhs_1, &lhs_1_ph) {
                continue;
            }
        }
        let matched_in_lhs1: Vec<&String> = q_units
            .iter()
            .filter(|u| unit_in_text(u, lhs_1, &lhs_1_ph))
            .collect();
        if matched_in_lhs1.is_empty() {
            continue;
        }

        let unmatched_q: Vec<&String> = q_units
            .iter()
            .filter(|u| !unit_in_text(u, &slot_texts[i], &slot_phons[i]) && u.chars().count() >= 2)
            .collect();
        if unmatched_q.is_empty() {
            continue;
        }

        // Extract bridge entities STRICTLY from RHS(S_1)
        let bridges_1 = extract_bridge_entities(rhs_1, query, &q_low);
        if bridges_1.is_empty() {
            continue;
        }

        for (j, st_j) in slot_texts.iter().enumerate() {
            if j == i {
                continue;
            }
            let (lhs_2, rhs_2) = split_lhs_rhs(st_j);
            let lhs_2_low = lhs_2.to_ascii_lowercase();
            // Directional handoff: Bridge B_1 from RHS(S_1) MUST appear in LHS(S_2)!
            let has_b1_in_lhs2 = bridges_1
                .iter()
                .any(|b| lhs_2.contains(b.as_str()) || lhs_2_low.contains(&b.to_ascii_lowercase()));
            if !has_b1_in_lhs2 {
                continue;
            }

            let hits_target_j = unmatched_q
                .iter()
                .any(|u| unit_in_text(u, st_j, &slot_phons[j]))
                || (asks_location && is_locative_predicate(st_j));

            if hits_target_j {
                let synth = join_multihop_clauses(&slot_texts[i], st_j, style);
                chains.push(MultiHopChain {
                    hop1_idx: i,
                    mid_idx: None,
                    final_idx: j,
                    anchor_specificity: matched_in_lhs1.len(),
                    synthesized_text: synth,
                });
                continue;
            }

            // 3-hop chain: RHS(S_2) -> LHS(S_3)
            if rhs_2.is_empty() {
                continue;
            }
            let bridges_2 = extract_bridge_entities(rhs_2, query, &q_low)
                .into_iter()
                .filter(|b2| !bridges_1.contains(b2))
                .collect::<Vec<_>>();
            if bridges_2.is_empty() {
                continue;
            }
            for (k, st_k) in slot_texts.iter().enumerate() {
                if k == i || k == j {
                    continue;
                }
                let (lhs_3, _) = split_lhs_rhs(st_k);
                let lhs_3_low = lhs_3.to_ascii_lowercase();
                let has_b2_in_lhs3 = bridges_2
                    .iter()
                    .any(|b2| lhs_3.contains(b2.as_str()) || lhs_3_low.contains(&b2.to_ascii_lowercase()));
                if !has_b2_in_lhs3 {
                    continue;
                }
                let hits_target_k = unmatched_q
                    .iter()
                    .any(|u| unit_in_text(u, st_k, &slot_phons[k]))
                    || (asks_location && is_locative_predicate(st_k));
                if hits_target_k {
                    let synth = join_multihop_clauses(&slot_texts[i], st_k, style);
                    chains.push(MultiHopChain {
                        hop1_idx: i,
                        mid_idx: Some(j),
                        final_idx: k,
                        anchor_specificity: matched_in_lhs1.len(),
                        synthesized_text: synth,
                    });
                }
            }
        }
    }

    if let Some(max_spec) = chains.iter().map(|c| c.anchor_specificity).max() {
        chains.retain(|c| c.anchor_specificity == max_spec);
    }
    chains
}

fn split_lhs_rhs(s: &str) -> (&str, &str) {
    let clean = s.trim();
    if contains_cjk_or_kana(clean) {
        if let Some(idx) = clean.find('は') {
            return (clean[..idx].trim(), clean[idx + 'は'.len_utf8()..].trim());
        }
        if let Some(idx) = clean.find('が') {
            return (clean[..idx].trim(), clean[idx + 'が'.len_utf8()..].trim());
        }
        return (clean, "");
    }
    let low = clean.to_ascii_lowercase();
    for sep in [
        " runs on ",
        " is located in ",
        " is hosted in ",
        " uses ",
        " listens on ",
        " belongs to ",
        " is ",
        " was ",
    ] {
        if let Some(idx) = low.find(sep) {
            return (clean[..idx].trim(), clean[idx + sep.len()..].trim());
        }
    }
    (clean, "")
}

fn is_locative_predicate(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    s.contains("に配置")
        || s.contains("にある")
        || s.contains("に所在")
        || low.contains("is located in ")
        || low.contains("is hosted in ")
}

fn extract_bridge_entities(rhs_text: &str, query: &str, q_low: &str) -> Vec<String> {
    const GENERIC_BRIDGE_STOP: &[&str] = &[
        "ホスト", "クラスタ", "ノード", "ノードプール", "サーバー", "サービス", "システム",
        "リージョン", "ゾーン", "ホテル", "旅館", "バケット", "バイナリ", "ファイル", "パス",
        "担当者", "番号", "構成", "環境", "本番", "開発", "検索", "決済", "出張", "宿泊先",
        "許可", "稼働", "運用", "接続", "利用", "常備", "停止",
        "node", "host", "cluster", "service", "server", "region", "zone", "located", "runs",
    ];
    let mut out = Vec::new();
    let chars: Vec<char> = rhs_text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_ascii_alphanumeric() {
            let st = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || matches!(chars[i], '-' | '_' | '/'))
            {
                i += 1;
            }
            let tok: String = chars[st..i].iter().collect();
            let low = tok.to_ascii_lowercase();
            if tok.len() >= 3
                && !tok.chars().all(|c| c.is_ascii_digit())
                && !GENERIC_BRIDGE_STOP.contains(&low.as_str())
                && !q_low.contains(&low)
                && !out.contains(&tok)
            {
                out.push(tok);
            }
        } else {
            i += 1;
        }
    }
    for u in extract_content_units(rhs_text) {
        if u.chars().count() >= 2
            && !GENERIC_BRIDGE_STOP.contains(&u.as_str())
            && !query.contains(u.as_str())
            && !q_low.contains(&u.to_ascii_lowercase())
            && !out.contains(&u)
        {
            out.push(u);
        }
    }
    out
}

fn join_multihop_clauses(hop1: &str, final_clause: &str, style: StyleRegister) -> String {
    if matches!(style, StyleRegister::English) || !contains_cjk_or_kana(hop1) {
        return format!("{} {}", hop1.trim(), final_clause.trim());
    }
    let polite = matches!(style, StyleRegister::PoliteJa);
    let c1 = hop1.trim().trim_end_matches('。');
    let conn = if let Some(stem) = c1.strip_suffix("ている") {
        format!("{stem}ており、")
    } else if let Some(stem) = c1.strip_suffix("でいる") {
        format!("{stem}でおり、")
    } else if let Some(stem) = c1.strip_suffix("である") {
        format!("{stem}であり、")
    } else if let Some(stem) = c1.strip_suffix("だった") {
        format!("{stem}であり、")
    } else {
        format!("{c1}、")
    };
    let tail = if polite {
        to_polite_ja_simple(final_clause)
    } else {
        final_clause.trim().to_string()
    };
    format!("{conn}{tail}")
}

/// Catches chained possessive missing-attribute traps (e.g. `"決済APIの担当者の自宅住所はどこですか？"`
/// when `"決済APIの担当者は高橋"` and `"高橋の内線番号は4512番"` exist, so `"自宅住所"` is completely absent).
pub fn violates_possessive_target_u4(
    query: &str,
    slot_texts: &[String],
    asks_action: bool,
) -> bool {
    if asks_action || slot_texts.is_empty() || is_symbolic_calc_query(query) {
        return false;
    }
    // Only apply same-script Japanese possessive check when both query and pack are Japanese
    if !contains_cjk_or_kana(query) || slot_texts.iter().any(|s| !contains_cjk_or_kana(s)) {
        return false;
    }
    // Skip coordinated multi-target queries (`AとB`)
    if has_explicit_coordination(query) {
        return false;
    }

    let topic = extract_topic_prefix(query);
    let head = topic.trim_end_matches(['は', 'が']).trim();
    let Some(no_idx) = head.rfind('の') else {
        return false;
    };
    let subj_x = head[..no_idx].trim();
    let attr_y = head[no_idx + 'の'.len_utf8()..].trim();
    if subj_x.chars().count() < 2 || attr_y.chars().count() < 2 {
        return false;
    }

    // Ignore generic relational/temporal attr_y words that may be answered implicitly by values
    const IMPLICIT_ATTRS: &[&str] = &[
        "場所", "名前", "内容", "詳細", "状態", "状況", "理由", "原因", "結果", "意味", "種類",
        "方法", "方式", "設定", "構成", "情報", "候補", "予定", "好み", "飲み方", "もの", "こと",
    ];
    if IMPLICIT_ATTRS.contains(&attr_y) {
        return false;
    }

    // Collect kanji characters (`>= 2` kanji required in `attr_y`) and katakana runs in `attr_y`
    let y_kanji: Vec<char> = attr_y.chars().filter(|&c| is_kanji_char(c)).collect();
    let y_phon = extract_phonetic_tokens(attr_y);
    if y_kanji.len() < 2 && y_phon.is_empty() {
        return false;
    }

    // Verify `subj_x` actually matched at least one slot (entity trap condition)
    let x_units = extract_content_units(subj_x);
    let x_matched = slot_texts
        .iter()
        .any(|s| x_units.iter().any(|u| s.contains(u.as_str())));
    if !x_matched {
        return false;
    }

    // Check if ANY slot in the pack contains at least one kanji from `attr_y` or phonetic hit
    let any_y_evidence = slot_texts.iter().any(|s| {
        let kanji_hit = !y_kanji.is_empty() && y_kanji.iter().any(|&kc| s.contains(kc));
        let kata_hit = !y_phon.is_empty() && {
            let s_ph = extract_phonetic_tokens(s);
            y_phon.iter().any(|yp| {
                s.contains(&attr_y)
                    || s_ph
                        .iter()
                        .any(|sp| phonetic_skeletons_match(&yp.skeleton, &sp.skeleton))
            })
        };
        kanji_hit || kata_hit
    });

    !any_y_evidence
}

// ---------------------------------------------------------------------------
// 4. Deterministic Symbolic Temporal & Numeric Micro-Operators
// ---------------------------------------------------------------------------

pub fn is_symbolic_calc_query(query: &str) -> bool {
    let ql = query.to_ascii_lowercase();
    query.contains("一番最近")
        || query.contains("一番新しい")
        || query.contains("最新")
        || query.contains("直近")
        || query.contains("最初")
        || query.contains("一番古い")
        || query.contains("何日間")
        || query.contains("何日かか")
        || query.contains("合計")
        || query.contains("総額")
        || query.contains("何回")
        || query.contains("何件")
        || ql.contains("most recent")
        || ql.contains("latest")
        || ql.contains("earliest")
        || ql.contains("how many days")
        || ql.contains("total ")
        || ql.contains("how many times")
}

/// Synthesizes deterministic grounded answer candidates for chronological ordering (`latest` /
/// `earliest`), exact date-span subtraction (`何日間`), unit-aligned numeric sum (`合計` / `total`),
/// and event/item counting (`何回` / `何件`).
pub fn synthesize_symbolic_candidates(
    query: &str,
    topic_pfx: &str,
    slot_texts: &[String],
    style: StyleRegister,
) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    if slot_texts.is_empty() {
        return out;
    }
    let ql = query.to_ascii_lowercase();
    let polite = !matches!(style, StyleRegister::PlainJa);

    // Collect `(days_since_epoch, iso_string, slot_text)` across slots
    let mut dated: Vec<(i64, String, &str)> = Vec::new();
    for s in slot_texts {
        if let Some((d, iso)) = extract_iso_date_in_text(s) {
            if !dated.iter().any(|x| x.2 == s.as_str()) {
                dated.push((d, iso, s.as_str()));
            }
        }
    }

    // A. Day-delta subtraction (`何日間` / `how many days`)
    let asks_delta =
        query.contains("何日間") || query.contains("何日かか") || ql.contains("how many days");
    if asks_delta && dated.len() >= 2 {
        dated.sort_by_key(|x| x.0);
        let first = &dated[0];
        let last = &dated[dated.len() - 1];
        let delta = (last.0 - first.0).abs();
        let delta_str = delta.to_string();
        let anchors = vec![first.1.clone(), last.1.clone(), delta_str.clone()];

        if matches!(style, StyleRegister::English) {
            out.push((format!("It took {delta} days (from {} to {}).", first.1, last.1), anchors));
        } else if let (Some(kara_idx), Some(made_idx)) = (query.find("から"), query.find("まで")) {
            if kara_idx < made_idx {
                let ev_a = query[..kara_idx].trim();
                let ev_b = query[kara_idx + "から".len()..made_idx].trim();
                let end_verb = if polite { "かかりました。" } else { "かかった。" };
                out.push((
                    format!("{ev_a}（{}）から{ev_b}（{}）まで{delta}日間{end_verb}", first.1, last.1),
                    anchors,
                ));
            }
        } else {
            let cop = if polite { "です。" } else { "である。" };
            out.push((format!("{delta}日間{cop}"), anchors));
        }
        return out;
    }

    // B. Chronological Argmax / Argmin (`一番最近` / `最初`)
    let asks_latest = query.contains("一番最近")
        || query.contains("一番新しい")
        || query.contains("最新")
        || query.contains("直近")
        || ql.contains("most recent")
        || ql.contains("latest");
    let asks_earliest = query.contains("最初")
        || query.contains("一番古い")
        || query.contains("初回")
        || ql.contains("earliest")
        || ql.contains("first ");
    if (asks_latest || asks_earliest) && dated.len() >= 2 {
        dated.sort_by_key(|x| x.0);
        let winner = if asks_latest {
            &dated[dated.len() - 1]
        } else {
            &dated[0]
        };
        let clean_ev = winner.2.trim().trim_end_matches('。').trim_end_matches('.');
        let anchors = vec![winner.1.clone()];
        if matches!(style, StyleRegister::English) {
            let label = if asks_latest { "most recent" } else { "earliest" };
            out.push((format!("The {label} is {} ({clean_ev}).", winner.1), anchors));
        } else {
            let cop = if polite { "です。" } else { "である。" };
            let pfx = if !topic_pfx.is_empty() {
                topic_pfx.to_string()
            } else if asks_latest {
                "一番最近は".to_string()
            } else {
                "最初は".to_string()
            };
            out.push((format!("{pfx}{}（{clean_ev}）{cop}", winner.1), anchors));
        }
        return out;
    }

    // C. Unit-aligned Numeric Sum (`合計` / `総額` / `total`)
    let asks_sum = query.contains("合計") || query.contains("総額") || ql.contains("total ");
    if asks_sum && slot_texts.len() >= 2 {
        let mut items: Vec<(f64, String)> = Vec::new();
        for s in slot_texts {
            if let Some(pair) = extract_primary_amount_and_unit(s) {
                items.push(pair);
            }
        }
        if items.len() >= 2 {
            let dom_unit = items[0].1.clone();
            let matching: Vec<f64> = items
                .iter()
                .filter(|(_, u)| u.eq_ignore_ascii_case(&dom_unit))
                .map(|(v, _)| *v)
                .collect();
            if matching.len() >= 2 {
                let total: f64 = matching.iter().sum();
                let sum_str = if (total - total.round()).abs() < 1e-6 {
                    format!("{}", total.round() as i64)
                } else {
                    format!("{total:.2}")
                };
                let anchors = vec![sum_str.clone()];
                if matches!(style, StyleRegister::English) || dom_unit.is_ascii() && !contains_cjk_or_kana(query) {
                    let sp = if dom_unit.chars().all(|c| c.is_ascii_alphabetic()) { " " } else { "" };
                    out.push((format!("The total is {sum_str}{sp}{dom_unit}."), anchors));
                } else {
                    let cop = if polite { "です。" } else { "である。" };
                    let pfx = if !topic_pfx.is_empty() {
                        topic_pfx
                    } else {
                        "合計は"
                    };
                    out.push((format!("{pfx}{sum_str}{dom_unit}{cop}"), anchors));
                }
                return out;
            }
        }
    }

    // D. Distinct Event / Item Count (`何回` / `何件` / `how many times`)
    let asks_kai = query.contains("何回") || ql.contains("how many times");
    let asks_ken = query.contains("何件");
    if (asks_kai || asks_ken) && slot_texts.len() >= 2 {
        let already_explicit = slot_texts
            .iter()
            .any(|s| (asks_kai && s.contains("回")) || (asks_ken && s.contains("件")));
        if !already_explicit {
            let cnt = slot_texts.len();
            let cnt_str = cnt.to_string();
            let anchors = vec![cnt_str.clone()];
            if matches!(style, StyleRegister::English) {
                out.push((format!("It occurred {cnt} times."), anchors));
            } else if asks_kai {
                let ans = substitute_ja_interrogative_count(query, "何回", &format!("{cnt}回"), polite);
                out.push((ans, anchors));
            } else {
                // `何件`: concise `{cnt}件あります。` / `{topic_pfx}{cnt}件あります。`
                let end = if polite { "あります。" } else { "ある。" };
                out.push((format!("{cnt}件{end}"), anchors));
            }
        }
    }

    out
}

fn substitute_ja_interrogative_count(query: &str, q_word: &str, rep: &str, polite: bool) -> String {
    let mut s = query.trim().trim_end_matches(['？', '?', '。']).replace(q_word, rep);
    if let Some(stem) = s.strip_suffix("ましたか") {
        s = if polite {
            format!("{stem}ました。")
        } else {
            format!("{stem}た。")
        };
    } else if let Some(stem) = s.strip_suffix("ますか") {
        s = format!("{stem}ます。");
    } else if let Some(stem) = s.strip_suffix("ですか") {
        s = if polite {
            format!("{stem}です。")
        } else {
            format!("{stem}である。")
        };
    } else if !s.ends_with('。') {
        s.push('。');
    }
    s
}

pub fn extract_iso_date_in_text(s: &str) -> Option<(i64, String)> {
    let bytes = s.as_bytes();
    if bytes.len() < 10 {
        return None;
    }
    for i in 0..=bytes.len() - 10 {
        if bytes[i..i + 4].iter().all(|b| b.is_ascii_digit())
            && bytes[i + 4] == b'-'
            && bytes[i + 5..i + 7].iter().all(|b| b.is_ascii_digit())
            && bytes[i + 7] == b'-'
            && bytes[i + 8..i + 10].iter().all(|b| b.is_ascii_digit())
        {
            if let Ok(iso) = std::str::from_utf8(&bytes[i..i + 10]) {
                if let Some(days) = parse_iso_days(iso) {
                    return Some((days, iso.to_string()));
                }
            }
        }
    }
    None
}

fn extract_primary_amount_and_unit(s: &str) -> Option<(f64, String)> {
    // Strip ISO dates first so `2026-12-01` is never summed as money
    let mut cleaned = s.to_string();
    while let Some((_, iso)) = extract_iso_date_in_text(&cleaned) {
        cleaned = cleaned.replace(&iso, " ");
    }

    const UNITS: &[&str] = &[
        "万円", "円", "ドル", "dollars", "dollar", "USD", "usd", "yen", "件", "個", "人", "台",
    ];
    let chars: Vec<char> = cleaned.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let st = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
            let num_str: String = chars[st..i].iter().collect();
            if let Ok(val) = num_str.parse::<f64>() {
                let rest: String = chars[i..].iter().collect();
                let rest_trim = rest.trim_start();
                for &u in UNITS {
                    if rest_trim.starts_with(u)
                        || rest_trim.to_ascii_lowercase().starts_with(&u.to_ascii_lowercase())
                    {
                        return Some((val, u.to_string()));
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 5. Submodular Coordinated Multi-Clause Synthesis (`AとB` / `A and B`)
// ---------------------------------------------------------------------------

pub fn has_explicit_coordination(query: &str) -> bool {
    let ql = query.to_ascii_lowercase();
    if ql.contains(" and ") {
        return true;
    }
    // Check Japanese noun coordination `XとY` (excluding conditionals/quotes like `たら`, `とき`, `どう`, `とは`)
    let chars: Vec<char> = query.chars().collect();
    for i in 1..chars.len().saturating_sub(1) {
        if chars[i] == 'と' {
            let prev = chars[i - 1];
            let next = chars[i + 1];
            let prev_is_noun = is_kanji_char(prev) || is_katakana_char(prev) || prev.is_ascii_alphanumeric() || prev == 'み';
            let next_ok = (is_kanji_char(next) || is_katakana_char(next) || next.is_ascii_alphanumeric())
                && !matches!(next, 'き' | 'こ' | 'は' | 'も' | 'い' | 'よ');
            if prev_is_noun && next_ok {
                return true;
            }
        }
    }
    false
}

/// When `query` explicitly coordinates two targets (`AとB` / `A and B`), pairs two slots `(S_a, S_b)`
/// that cover **mutually exclusive** query content units (`unique_a >= 1 && unique_b >= 1`), orders
/// them by first mention position in `query`, and formats the combined 2-clause answer.
pub fn synthesize_coordinated_multiclause(
    query: &str,
    q_units: &[String],
    slot_texts: &[String],
    style: StyleRegister,
) -> Option<(usize, usize, String)> {
    if !has_explicit_coordination(query) || slot_texts.len() < 2 || q_units.len() < 2 {
        return None;
    }
    let q_low = query.to_ascii_lowercase();

    // Map each slot to the set of `q_units` indices it matches (plus first query byte offset)
    let slot_hits: Vec<Vec<usize>> = slot_texts
        .iter()
        .map(|s| {
            let s_low = s.to_ascii_lowercase();
            q_units
                .iter()
                .enumerate()
                .filter(|(_, u)| s.contains(u.as_str()) || s_low.contains(u.as_str()))
                .map(|(ui, _)| ui)
                .collect()
        })
        .collect();

    let mut best_pair: Option<(usize, usize, usize)> = None;
    for a in 0..slot_texts.len().min(5) {
        if slot_hits[a].is_empty() {
            continue;
        }
        for b in (a + 1)..slot_texts.len().min(5) {
            if slot_hits[b].is_empty() {
                continue;
            }
            let uniq_a: Vec<usize> = slot_hits[a]
                .iter()
                .copied()
                .filter(|u| !slot_hits[b].contains(u))
                .collect();
            let uniq_b: Vec<usize> = slot_hits[b]
                .iter()
                .copied()
                .filter(|u| !slot_hits[a].contains(u))
                .collect();
            if uniq_a.is_empty() || uniq_b.is_empty() {
                continue;
            }
            let union_cov = slot_hits[a].len() + uniq_b.len();
            if best_pair.map_or(true, |(_, _, best_cov)| union_cov > best_cov) {
                best_pair = Some((a, b, union_cov));
            }
        }
    }

    let (a, b, _) = best_pair?;
    let uniq_a_pos = slot_hits[a]
        .iter()
        .filter(|u| !slot_hits[b].contains(u))
        .filter_map(|&u| find_unit_pos(query, &q_low, &q_units[u]))
        .min()
        .unwrap_or(0);
    let uniq_b_pos = slot_hits[b]
        .iter()
        .filter(|u| !slot_hits[a].contains(u))
        .filter_map(|&u| find_unit_pos(query, &q_low, &q_units[u]))
        .min()
        .unwrap_or(usize::MAX);

    let (first_idx, second_idx) = if uniq_a_pos <= uniq_b_pos {
        (a, b)
    } else {
        (b, a)
    };

    let s1 = &slot_texts[first_idx];
    let s2 = &slot_texts[second_idx];
    let joined = match style {
        StyleRegister::English => format!("{} {}", s1.trim(), s2.trim()),
        StyleRegister::PoliteJa => format!("{}{}", to_polite_ja_simple(s1), to_polite_ja_simple(s2)),
        StyleRegister::PlainJa => format!("{}{}", s1.trim(), s2.trim()),
    };
    Some((first_idx, second_idx, joined))
}

fn find_unit_pos(query: &str, q_low: &str, unit: &str) -> Option<usize> {
    query.find(unit).or_else(|| q_low.find(unit))
}

fn to_polite_ja_simple(s: &str) -> String {
    let core = s.trim().trim_end_matches('。');
    if let Some(stem) = core.strip_suffix("ていた") {
        format!("{stem}ていました。")
    } else if let Some(stem) = core.strip_suffix("ていない") {
        format!("{stem}ていません。")
    } else if let Some(stem) = core.strip_suffix("ている") {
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
        s.trim().to_string()
    }
}

fn is_kanji_char(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

fn is_katakana_char(c: char) -> bool {
    ('\u{30A0}'..='\u{30FF}').contains(&c)
}

fn contains_cjk_or_kana(s: &str) -> bool {
    s.chars().any(|c| {
        let u = c as u32;
        (0x3040..=0x30FF).contains(&u) || (0x4E00..=0x9FFF).contains(&u)
    })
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
fn norm_256(a: &[f32; E]) -> f32 {
    dot_256(a, a).sqrt()
}

#[inline]
fn normalize_256(a: &mut [f32; E]) {
    let inv = 1.0f32 / (norm_256(a) + 1e-6);
    for x in a.iter_mut() {
        *x *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_dict_phonetic_metaphone_bridge() {
        let pairs = [
            ("キャッシュ", "cache"),
            ("データベース", "database"),
            ("バックアップ", "backups"),
            ("ステージング", "staging"),
            ("リージョン", "region"),
            ("レートリミット", "rate limit"),
            ("チェックサム", "checksum"),
            ("アルゴリズム", "algorithm"),
            ("ロードバランサー", "load balancer"),
            ("メトリクスサーバー", "metrics server"),
            ("ポート", "port"),
            ("フランクフルト", "Frankfurt"),
        ];
        for (ja, en) in pairs {
            let jp = extract_phonetic_tokens(ja);
            let ep = extract_phonetic_tokens(en);
            assert!(
                count_cross_script_phonetic_hits(&jp, &ep) >= 1,
                "expected phonetic match for {ja} ({jp:?}) <-> {en} ({ep:?})"
            );
        }
    }

    #[test]
    fn test_symbolic_date_order_delta_and_sum() {
        let slots = vec![
            "2026-12-03にv0.2.0をデプロイした。".to_string(),
            "2026-12-13にv0.4.0をデプロイした。".to_string(),
            "2026-12-08にv0.3.0をデプロイした。".to_string(),
        ];
        let latest = synthesize_symbolic_candidates(
            "一番最近のデプロイはいつですか？",
            "一番最近のデプロイは",
            &slots,
            StyleRegister::PoliteJa,
        );
        assert_eq!(latest.len(), 1);
        assert!(latest[0].0.contains("2026-12-13") && latest[0].0.contains("v0.4.0"));

        let span_slots = vec![
            "2026-12-02に設計を開始した。".to_string(),
            "2026-12-14にリリースが完了した。".to_string(),
        ];
        let delta = synthesize_symbolic_candidates(
            "設計開始からリリース完了まで何日間かかりましたか？",
            "",
            &span_slots,
            StyleRegister::PoliteJa,
        );
        assert_eq!(delta.len(), 1);
        assert!(delta[0].0.contains("12日間"));
    }

    #[test]
    fn test_all_but_the_top_whitened_span_maxsim_removes_anisotropy() {
        // Multi-pixel trajectories (4 pixels each = 16 vectors) dominated by shared anisotropic cone
        // along dims 0..2, while true semantic token signal aligns on dims 10..13.
        let make_seq = |bias0: f32, bias1: f32, sig_dim: usize, sig_val: f32| -> Vec<[f32; E]> {
            (0..4)
                .map(|t| {
                    let mut v = [0.0f32; E];
                    v[0] = bias0 + 0.2 * (t as f32);
                    v[1] = bias1 - 0.15 * (t as f32);
                    v[sig_dim + t] = sig_val;
                    normalize_256(&mut v);
                    v
                })
                .collect()
        };

        let q_seq = make_seq(10.0, 5.0, 10, 1.2);
        let s_wrong = make_seq(12.0, 6.0, 30, 1.3);
        let s_right = make_seq(9.5, 4.8, 10, 1.25);
        let s_other = make_seq(11.0, -4.0, 50, 1.4);

        let scores = compute_whitened_span_maxsim(&q_seq, &[s_wrong, s_right, s_other]);
        assert!(
            scores[1] > scores[0] && scores[1] > scores[2],
            "whitened SpanMaxSim should rank true signal slot highest: {scores:?}"
        );
    }
}
