//! Native bridge to Babelea (`babelea pipe` JSONL stream) routed through the
//! Minidora-dedicated deterministic Exoskeleton (`v0.3.0`), Neveremem 100-token
//! unlabeled compressor, dynamic $N$-agent cohort partitioning, and `U4` gate.

use crate::exoskeleton::{MinidoraExoskeleton, MinidoraTuningProfile};
use crate::neveremem::{compress_raw_pack_to_budget, DEFAULT_NEVEREMEM_BUDGET};
use crate::swarm::{SwarmConfig, SwarmEngine};

pub const INSUFFICIENT_MARKER: &str = "[EVIDENCE: INSUFFICIENT]";
pub const DEFAULT_ABSTENTION_JA: &str = "根拠情報が不足しているため判定できません。";

#[derive(Clone, Debug, Default)]
pub struct BabeleaPipeRecord {
    pub id: String,
    pub query: String,
    pub pack: String,
    pub confidence: String,
    pub hits: usize,
    pub tokens: usize,
    pub answer: String,
    pub abstain: bool,
}

/// Distills a pack into up to `max_slots` (scaled dynamically to `N` agents) Neveremem-compliant
/// unlabeled non-shared agent slots capped strictly at `budget_tokens` (default `100` tokens).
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

/// Checks Babelea's `U4` deterministic confidence gate before invoking neural generation.
pub fn is_gated_insufficient(pack: &str, confidence: &str) -> bool {
    pack.trim_start().starts_with(INSUFFICIENT_MARKER)
        || confidence.eq_ignore_ascii_case("insufficient")
}

/// Answers a query grounded on a pack using the Minidora-dedicated deterministic exoskeleton
/// (`MinidoraExoskeleton`) with a custom `MinidoraTuningProfile`.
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

/// Answers a query grounded on a pack compressed through the `<= budget_tokens` (100-token)
/// Minidora-dedicated deterministic exoskeleton.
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

pub fn parse_babelea_jsonl_line(line: &str) -> Result<BabeleaPipeRecord, String> {
    parse_babelea_jsonl_ext(line)
}

/// Minimal zero-dependency parser for `babelea pipe` and `babelea-minidora tune` JSONL lines.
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
            "pack" => {
                let (v, next) = parse_json_str(bytes, i)?;
                rec.pack = v;
                i = next;
            }
            "confidence" => {
                let (v, next) = parse_json_str(bytes, i)?;
                rec.confidence = v;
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
                i = skip_any_json_val(bytes, i)?;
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
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' if i + 4 < b.len() => {
                        let hex = std::str::from_utf8(&b[i + 1..i + 5]).unwrap_or("0000");
                        if let Ok(code) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                        i += 4;
                    }
                    other => out.push(other as char),
                }
                i += 1;
            }
            _ => {
                let start = i;
                i += 1;
                while i < b.len() && b[i] != b'"' && b[i] != b'\\' {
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

fn skip_any_json_val(b: &[u8], mut i: usize) -> Result<usize, String> {
    if i >= b.len() {
        return Err("EOF".into());
    }
    match b[i] {
        b'"' => Ok(parse_json_str(b, i)?.1),
        b'{' | b'[' => {
            let open = b[i];
            let close = if open == b'{' { b'}' } else { b']' };
            let mut depth = 1usize;
            i += 1;
            while i < b.len() && depth > 0 {
                if b[i] == b'"' {
                    i = parse_json_str(b, i)?.1;
                    continue;
                }
                if b[i] == open {
                    depth += 1;
                } else if b[i] == close {
                    depth -= 1;
                }
                i += 1;
            }
            Ok(i)
        }
        _ => Ok(parse_raw_token(b, i).1),
    }
}
