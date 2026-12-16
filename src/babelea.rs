//! Native bridge to Babelea v0.2.0 (`babelea pipe` JSONL stream with `passthrough`, `slots`,
//! `synthesized`, `coverage`, `abstain_reason`, `<|endoftext|>` pack delimiter,
//! `--queries <queries.jsonl>` sidecar ID join, Minidora-dedicated deterministic Exoskeleton,
//! Byte-RGB Engram Copy-Pointer, Neveremem 100-token compressor, and `U4` gate).

use crate::engram::{build_aligned_assistant_prompt_for_model, DEFAULT_COPY_BOOST};
use crate::exoskeleton::{MinidoraExoskeleton, MinidoraTuningProfile};
use crate::neveremem::{compress_raw_pack_to_budget, DEFAULT_NEVEREMEM_BUDGET};
use crate::swarm::{SwarmConfig, SwarmEngine};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const INSUFFICIENT_MARKER: &str = "[EVIDENCE: INSUFFICIENT]";
pub const DEFAULT_ABSTENTION_JA: &str = "根拠情報が不足しているため判定できません。";
pub const MAX_JSON_DEPTH: usize = 128;

#[derive(Clone, Debug, Default)]
pub struct BabeleaPipeRecord {
    pub id: String,
    pub query: String,
    pub passthrough: bool,
    pub pack: String,
    pub slots: Vec<String>,
    pub confidence: String,
    pub coverage: f64,
    pub latency_us: u128,
    pub hits: usize,
    pub tokens: usize,
    pub answer: String,
    pub abstain: bool,
    pub abstain_reason: Option<String>,
    pub synthesized: Option<String>,
}

impl BabeleaPipeRecord {
    /// Effective pack text, reconstructing from `--emit-slots` if `pack` was omitted.
    pub fn effective_pack(&self) -> String {
        if !self.pack.is_empty() || self.slots.is_empty() {
            self.pack.clone()
        } else {
            self.slots.join("<|endoftext|>")
        }
    }

    /// True only when grounded evidence was required and insufficient (never true on `passthrough: true`).
    pub fn is_gated(&self) -> bool {
        if self.passthrough {
            return false;
        }
        self.abstain || is_gated_insufficient(&self.pack, &self.confidence)
    }
}

pub fn split_pack_into_non_shared_slots_with_budget(
    pack: &str,
    query: &str,
    max_slots: usize,
    budget_tokens: usize,
) -> (Vec<String>, usize) {
    let inj = compress_raw_pack_to_budget(pack, query, budget_tokens);
    let used = inj.used_tokens;
    (inj.to_non_shared_swarm_slots(max_slots.max(1)), used)
}

pub fn split_pack_into_non_shared_slots(pack: &str, max_slots: usize) -> Vec<String> {
    split_pack_into_non_shared_slots_with_budget(pack, "", max_slots, DEFAULT_NEVEREMEM_BUDGET).0
}

pub fn is_gated_insufficient(pack: &str, confidence: &str) -> bool {
    pack.trim_start().starts_with(INSUFFICIENT_MARKER)
        || confidence.eq_ignore_ascii_case("insufficient")
}

/// Answers a `BabeleaPipeRecord` from Babelea v0.2.0 (`pipe`), passing through conversational
/// queries (`passthrough: true`) directly to the Swarm generator without false `U4` abstention.
pub fn answer_babelea_record_with_profile(
    exo: &MinidoraExoskeleton<'_>,
    query: &str,
    rec: &BabeleaPipeRecord,
    budget_tokens: usize,
    cfg: &SwarmConfig,
) -> (String, bool, usize, f32) {
    if rec.passthrough {
        let aligned = build_aligned_assistant_prompt_for_model(exo.engine.model, query);
        let ans = exo.engine.generate_with_non_shared_contexts(&[], &aligned, cfg);
        return (ans, false, 0, 0.0);
    }
    if rec.is_gated() {
        return (DEFAULT_ABSTENTION_JA.to_string(), true, 0, 0.0);
    }
    let eff_pack = rec.effective_pack();
    let out = exo.answer_raw_pack(query, &eff_pack, &rec.confidence, budget_tokens, cfg);
    (out.answer, out.gated, out.used_tokens, out.top_resonance)
}

/// Answers a query grounded on a Babelea `.bpack` output using the Minidora-dedicated
/// 5-layer deterministic Exoskeleton (`MinidoraExoskeleton`) and `MinidoraTuningProfile`.
pub fn answer_babelea_pack_with_profile(
    engine: &SwarmEngine<'_>,
    query: &str,
    pack: &str,
    confidence: &str,
    budget_tokens: usize,
    profile: &MinidoraTuningProfile,
    cfg: &SwarmConfig,
) -> (String, bool, usize) {
    let exo = MinidoraExoskeleton::new(engine, profile.clone());
    let out = exo.answer_raw_pack(query, pack, confidence, budget_tokens, cfg);
    (out.answer, out.gated, out.used_tokens)
}

/// Answers a query grounded on a Babelea `.bpack` output (delimited by `<|endoftext|>`, `\n`, or ` | `),
/// compressed to `<= budget_tokens` (100 tokens) and synthesized via arbitrary-$N$ Swarm + `ByteEngramCursor`.
pub fn answer_babelea_pack_with_boost(
    engine: &SwarmEngine<'_>,
    query: &str,
    pack: &str,
    confidence: &str,
    budget_tokens: usize,
    copy_boost: f32,
    cfg: &SwarmConfig,
) -> (String, bool, usize) {
    if is_gated_insufficient(pack, confidence) {
        return (DEFAULT_ABSTENTION_JA.to_string(), true, 0);
    }
    let inj = compress_raw_pack_to_budget(pack, query, budget_tokens);
    let used_toks = inj.used_tokens;
    let max_slots = cfg.topology.max_non_shared_slots();
    let (core_premise, evidence_slots) = inj.to_grounded_evidence_slots(max_slots);
    let answer = engine.generate_grounded(&core_premise, &evidence_slots, query, cfg, copy_boost);
    (answer, false, used_toks)
}

pub fn answer_babelea_pack_with_budget(
    engine: &SwarmEngine<'_>,
    query: &str,
    pack: &str,
    confidence: &str,
    budget_tokens: usize,
    cfg: &SwarmConfig,
) -> (String, bool, usize) {
    answer_babelea_pack_with_profile(
        engine,
        query,
        pack,
        confidence,
        budget_tokens,
        &MinidoraTuningProfile::default(),
        cfg,
    )
}

pub fn answer_babelea_pack_engram_default(
    engine: &SwarmEngine<'_>,
    query: &str,
    pack: &str,
    confidence: &str,
    budget_tokens: usize,
    cfg: &SwarmConfig,
) -> (String, bool, usize) {
    answer_babelea_pack_with_boost(
        engine,
        query,
        pack,
        confidence,
        budget_tokens,
        DEFAULT_COPY_BOOST,
        cfg,
    )
}

pub fn answer_babelea_pack(
    engine: &SwarmEngine<'_>,
    query: &str,
    pack: &str,
    confidence: &str,
    cfg: &SwarmConfig,
) -> (String, bool) {
    let (ans, gated, _) = answer_babelea_pack_with_budget(
        engine,
        query,
        pack,
        confidence,
        DEFAULT_NEVEREMEM_BUDGET,
        cfg,
    );
    (ans, gated)
}

/// Loads a `queries.jsonl` (or plain line-per-query) sidecar file into `(id_map, ordered_list)`
/// so `babelea pipe ... < queries.jsonl | babelea-minidora pipe --weights ... --queries queries.jsonl`
/// pairs queries seamlessly.
pub fn load_queries_sidecar(path: &Path) -> Result<(HashMap<String, String>, Vec<String>), String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("failed to read queries file {}: {e}", path.display()))?;
    let mut by_id = HashMap::new();
    let mut ordered = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if t.starts_with('{') {
            if let Ok(rec) = parse_babelea_jsonl_line(t) {
                let id = if rec.id.is_empty() {
                    idx.to_string()
                } else {
                    rec.id
                };
                by_id.insert(id, rec.query.clone());
                ordered.push(rec.query);
                continue;
            }
        }
        by_id.insert(idx.to_string(), t.to_string());
        ordered.push(t.to_string());
    }
    Ok((by_id, ordered))
}

pub fn parse_babelea_jsonl_line(line: &str) -> Result<BabeleaPipeRecord, String> {
    parse_babelea_jsonl_ext(line)
}

/// Hardened zero-dependency parser for `babelea pipe` (v0.2.0) and `babelea-minidora tune` JSONL lines.
pub fn parse_babelea_jsonl_ext(line: &str) -> Result<BabeleaPipeRecord, String> {
    let trimmed = line.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err("expected JSON object line".into());
    }
    let bytes = trimmed.as_bytes();
    let mut i = 1usize;
    let mut rec = BabeleaPipeRecord::default();

    while i < bytes.len() {
        i = skip_ws(bytes, i);
        if i >= bytes.len() || bytes[i] == b'}' {
            break;
        }
        let (key, ni) = parse_json_str(bytes, i)?;
        i = skip_ws(bytes, ni);
        if i >= bytes.len() || bytes[i] != b':' {
            return Err("expected ':'".into());
        }
        i = skip_ws(bytes, i + 1);
        match key.as_str() {
            "id" => {
                if bytes[i] == b'"' {
                    let (v, next) = parse_json_str(bytes, i)?;
                    rec.id = v;
                    i = next;
                } else {
                    let (n, next) = parse_raw_token(bytes, i);
                    rec.id = n;
                    i = next;
                }
            }
            "query" => {
                let (v, next) = parse_json_str(bytes, i)?;
                rec.query = v;
                i = next;
            }
            "passthrough" => {
                let (tok, next) = parse_raw_token(bytes, i);
                rec.passthrough = tok.eq_ignore_ascii_case("true");
                i = next;
            }
            "pack" => {
                let (v, next) = parse_json_str(bytes, i)?;
                rec.pack = v;
                i = next;
            }
            "slots" => {
                let (arr, next) = parse_json_str_array(bytes, i)?;
                rec.slots = arr;
                i = next;
            }
            "confidence" => {
                let (v, next) = parse_json_str(bytes, i)?;
                rec.confidence = v;
                i = next;
            }
            "coverage" => {
                let (tok, next) = parse_raw_token(bytes, i);
                rec.coverage = tok.parse().unwrap_or(0.0);
                i = next;
            }
            "latency_us" => {
                let (tok, next) = parse_raw_token(bytes, i);
                rec.latency_us = tok.parse().unwrap_or(0);
                i = next;
            }
            "answer" | "gold" => {
                let (v, next) = parse_json_str(bytes, i)?;
                rec.answer = v;
                i = next;
            }
            "abstain" | "gated" => {
                let (tok, next) = parse_raw_token(bytes, i);
                rec.abstain = tok.eq_ignore_ascii_case("true");
                i = next;
            }
            "abstain_reason" => {
                let (opt, next) = parse_nullable_json_str(bytes, i)?;
                rec.abstain_reason = opt;
                i = next;
            }
            "synthesized" => {
                let (opt, next) = parse_nullable_json_str(bytes, i)?;
                rec.synthesized = opt;
                i = next;
            }
            "hits" => {
                let (tok, next) = parse_raw_token(bytes, i);
                rec.hits = tok.parse().unwrap_or(0);
                i = next;
            }
            "tokens" => {
                let (tok, next) = parse_raw_token(bytes, i);
                rec.tokens = tok.parse().unwrap_or(0);
                i = next;
            }
            _ => {
                i = skip_any_json_val(bytes, i, 0)?;
            }
        }
        i = skip_ws(bytes, i);
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
        }
    }
    Ok(rec)
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn parse_nullable_json_str(b: &[u8], i: usize) -> Result<(Option<String>, usize), String> {
    if i < b.len() && b[i] == b'"' {
        let (v, next) = parse_json_str(b, i)?;
        Ok((Some(v), next))
    } else {
        let (tok, next) = parse_raw_token(b, i);
        if tok == "null" {
            Ok((None, next))
        } else {
            Err("expected string or null".into())
        }
    }
}

fn parse_json_str_array(b: &[u8], mut i: usize) -> Result<(Vec<String>, usize), String> {
    if i >= b.len() || b[i] != b'[' {
        return Err("expected '['".into());
    }
    i += 1;
    let mut out = Vec::new();
    loop {
        i = skip_ws(b, i);
        if i >= b.len() {
            return Err("unterminated array".into());
        }
        if b[i] == b']' {
            return Ok((out, i + 1));
        }
        let (s, next) = parse_json_str(b, i)?;
        out.push(s);
        i = skip_ws(b, next);
        if i < b.len() && b[i] == b',' {
            i += 1;
        } else if i < b.len() && b[i] == b']' {
            return Ok((out, i + 1));
        } else {
            return Err("expected ',' or ']' in array".into());
        }
    }
}

fn parse_hex4(b: &[u8], start: usize) -> Result<u16, String> {
    if start + 4 > b.len() {
        return Err("truncated \\uXXXX escape".into());
    }
    let mut val = 0u16;
    for &ch in &b[start..start + 4] {
        let d = match ch {
            b'0'..=b'9' => (ch - b'0') as u16,
            b'a'..=b'f' => (ch - b'a' + 10) as u16,
            b'A'..=b'F' => (ch - b'A' + 10) as u16,
            _ => return Err("invalid hex digit in \\uXXXX escape".into()),
        };
        val = (val << 4) | d;
    }
    Ok(val)
}

fn parse_json_str(b: &[u8], mut i: usize) -> Result<(String, usize), String> {
    if i >= b.len() || b[i] != b'"' {
        return Err("expected string".into());
    }
    i += 1;
    let mut out = String::new();
    while i < b.len() {
        match b[i] {
            b'"' => return Ok((out, i + 1)),
            b'\\' => {
                i += 1;
                if i >= b.len() {
                    return Err("unterminated escape".into());
                }
                match b[i] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hi = parse_hex4(b, i + 1)?;
                        i += 4;
                        if (0xD800..=0xDBFF).contains(&hi) {
                            if i + 2 >= b.len() || b[i + 1] != b'\\' || b[i + 2] != b'u' {
                                return Err("unpaired high UTF-16 surrogate".into());
                            }
                            let lo = parse_hex4(b, i + 3)?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err("invalid low UTF-16 surrogate".into());
                            }
                            i += 6;
                            let cp = 0x10000 + (((hi as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                            let ch = char::from_u32(cp).ok_or("invalid surrogate scalar")?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&hi) {
                            return Err("unpaired low UTF-16 surrogate".into());
                        } else {
                            let ch = char::from_u32(hi as u32).ok_or("invalid unicode scalar")?;
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
                i += 1;
            }
            c if c < 0x20 => return Err("unescaped control character in JSON string".into()),
            _ => {
                let start = i;
                i += 1;
                while i < b.len() && b[i] != b'"' && b[i] != b'\\' && b[i] >= 0x20 {
                    i += 1;
                }
                let s = std::str::from_utf8(&b[start..i]).map_err(|e| e.to_string())?;
                out.push_str(s);
            }
        }
    }
    Err("unterminated string".into())
}

fn parse_raw_token(b: &[u8], mut i: usize) -> (String, usize) {
    let start = i;
    while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    (
        std::str::from_utf8(&b[start..i]).unwrap_or("").to_string(),
        i,
    )
}

fn skip_any_json_val(b: &[u8], mut i: usize, depth: usize) -> Result<usize, String> {
    if depth > MAX_JSON_DEPTH {
        return Err("JSON nesting depth exceeded".into());
    }
    if i >= b.len() {
        return Err("EOF".into());
    }
    match b[i] {
        b'"' => Ok(parse_json_str(b, i)?.1),
        b'{' | b'[' => {
            let open = b[i];
            let close = if open == b'{' { b'}' } else { b']' };
            i += 1;
            loop {
                i = skip_ws(b, i);
                if i >= b.len() {
                    return Err("unterminated container".into());
                }
                if b[i] == close {
                    return Ok(i + 1);
                }
                if open == b'{' {
                    let (_, ni) = parse_json_str(b, i)?;
                    i = skip_ws(b, ni);
                    if i >= b.len() || b[i] != b':' {
                        return Err("expected ':'".into());
                    }
                    i = skip_ws(b, i + 1);
                }
                i = skip_any_json_val(b, i, depth + 1)?;
                i = skip_ws(b, i);
                if i < b.len() && b[i] == b',' {
                    i += 1;
                } else if i < b.len() && b[i] == close {
                    return Ok(i + 1);
                } else {
                    return Err("expected ',' or closing delimiter".into());
                }
            }
        }
        _ => Ok(parse_raw_token(b, i).1),
    }
}
