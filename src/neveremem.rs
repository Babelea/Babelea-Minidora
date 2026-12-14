//! Built-in **Neveremem** structural memory engine (`DEFAULT_BUDGET_TOKENS = 100`).
//!
//! Implements the deterministic Neveremem specification:
//! - `<memory-repo>/entries/<id>.md` with YAML frontmatter (`id`, `type`: `fact|episode|intention`,
//!   `subject`, `updated`, `event_date`, `salience`: `1..=5`, `status`: `active|done|dropped`,
//!   `related`, `parent`, `keywords`, `for`, `depth`: `surface|settled|core`, `pin`, `ttl_days`, `locked`).
//! - Frontmatter, headings, and meta-labels are **100% stripped** on injection; bodies enter as
//!   unlabeled first-person ground knowledge.
//! - 3-layer strict 100-token budget packing:
//!   1. `core` layer: up to 10 `depth: core` entries fused into a single seamless prose block.
//!   2. `relevant` layer: BM25 + related-graph expansion (`surface` prioritized over `settled`),
//!      with digit- and negation-preserving deduplication.
//!   3. `always` layer: `pin: true` (max 5) and active `intention`s (max 5).
//! - Deterministic `decay` (30d episode/depth sinking, 90d fact decay, TTL & `done`/`dropped` archiving)
//!   and `index` (`INDEX.md` <= 2,000 tokens + `index.json`) generation.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_NEVEREMEM_BUDGET: usize = 100;
pub const INDEX_TOKEN_BUDGET: usize = 2_000;
pub const MAX_CORE: usize = 10;
pub const MAX_RELATED: usize = 10;
pub const MAX_PINNED: usize = 5;
pub const MAX_INTENTIONS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryType {
    Fact,
    Episode,
    Intention,
}

impl EntryType {
    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "episode" => Self::Episode,
            "intention" => Self::Intention,
            _ => Self::Fact,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fact => "fact",
            Self::Episode => "episode",
            Self::Intention => "intention",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Depth {
    Surface = 0,
    Settled = 1,
    Core = 2,
}

impl Depth {
    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "settled" => Self::Settled,
            "core" => Self::Core,
            _ => Self::Surface,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Surface => "surface",
            Self::Settled => "settled",
            Self::Core => "core",
        }
    }
}

#[derive(Clone, Debug)]
pub struct MemoryEntry {
    pub id: String,
    pub path: PathBuf,
    pub etype: EntryType,
    pub subject: String,
    pub updated: String,
    pub event_date: String,
    pub decayed: String,
    pub salience: i32,
    pub status: String,
    pub related: Vec<String>,
    pub parent: String,
    pub keywords: Vec<String>,
    pub audience: String, // `for`
    pub depth: Depth,
    pub pin: bool,
    pub ttl_days: Option<i64>,
    pub locked: bool,
    pub body: String,
}

#[derive(Clone, Debug)]
pub struct InjectionPack {
    /// Seamless fused `core` prose (empty if no `core` entries exist).
    pub core_fused: String,
    /// Ordered unlabeled atomic sentences/bodies selected within the strict token budget.
    pub items: Vec<String>,
    pub typed_items: Vec<(String, EntryType)>,
    /// Total estimated `o200k_base`-aligned tokens across `core_fused` + `items` (never exceeds `budget`).
    pub used_tokens: usize,
    /// Entry IDs that contributed to this injection.
    pub selected_ids: Vec<String>,
}

impl InjectionPack {
    /// Renders the flat unlabeled ground-knowledge block (Neveremem `SPEC.md` single-reader view).
    pub fn to_unlabeled_prose(&self) -> String {
        let mut parts = Vec::new();
        if !self.core_fused.is_empty() {
            parts.push(self.core_fused.as_str());
        }
        for it in &self.items {
            parts.push(it.as_str());
        }
        parts.join("\n")
    }

    /// Distributes the <=100-token pack across up to `max_slots` (8) non-shared Swarm agent contexts.
    /// Every slot receives `core_fused` (if present) as shared environmental premise plus its own
    /// non-shared `fact` / `episode` / `intention` item—with **zero** meta-labels (`記憶:`, `根拠:`).
    pub fn to_non_shared_swarm_slots(&self, max_slots: usize) -> Vec<String> {
        let target = max_slots.max(1);
        if self.items.is_empty() {
            if self.core_fused.is_empty() {
                return Vec::new();
            }
            return vec![format!("{}\n", self.core_fused)];
        }
        let n_slots = target.min(self.items.len());
        let mut slots = vec![String::new(); n_slots];
        for s in &mut slots {
            if !self.core_fused.is_empty() {
                s.push_str(&self.core_fused);
                s.push('\n');
            }
        }
        for (idx, item) in self.items.iter().enumerate() {
            let bucket = idx % n_slots;
            slots[bucket].push_str(item);
            slots[bucket].push('\n');
        }
        slots
    }

    pub fn to_grounded_evidence_slots(&self, max_slots: usize) -> (String, Vec<(String, bool)>) {
        let target = max_slots.max(1);
        if self.typed_items.is_empty() {
            return (self.core_fused.clone(), Vec::new());
        }
        let n_slots = target.min(self.typed_items.len());
        let mut texts = vec![String::new(); n_slots];
        let mut elig = vec![false; n_slots];
        for (idx, (item, et)) in self.typed_items.iter().enumerate() {
            let b = idx % n_slots;
            if !texts[b].is_empty() {
                texts[b].push(' ');
            }
            texts[b].push_str(item);
            if *et != EntryType::Intention {
                elig[b] = true;
            }
        }
        (
            self.core_fused.clone(),
            texts.into_iter().zip(elig).collect(),
        )
    }
}

/// Conservative `o200k_base`-calibrated token estimator (zero external dependencies).
/// Guarantees strict budget enforcement (`<= 100` tokens) across Japanese CJK and English text.
pub fn estimate_o200k_tokens(text: &str) -> usize {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let mut tokens = 0usize;
    let mut ascii_run = 0usize;
    let mut cjk_kana_run = 0usize;

    let flush_runs = |a: &mut usize, c: &mut usize, tok: &mut usize| {
        if *a > 0 {
            // ~3.8 ASCII alnum chars per BPE subword, rounded up conservatively
            *tok += (*a + 3) / 4;
            *a = 0;
        }
        if *c > 0 {
            // In o200k_base, Japanese averages ~0.85-1.15 tokens/char; count 1.1x rounded up
            *tok += (*c * 11 + 9) / 10;
            *c = 0;
        }
    };

    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if cjk_kana_run > 0 {
                flush_runs(&mut ascii_run, &mut cjk_kana_run, &mut tokens);
            }
            ascii_run += 1;
        } else if is_cjk_or_kana(ch) {
            if ascii_run > 0 {
                flush_runs(&mut ascii_run, &mut cjk_kana_run, &mut tokens);
            }
            cjk_kana_run += 1;
        } else if ch.is_whitespace() {
            flush_runs(&mut ascii_run, &mut cjk_kana_run, &mut tokens);
        } else {
            flush_runs(&mut ascii_run, &mut cjk_kana_run, &mut tokens);
            tokens += 1;
        }
    }
    flush_runs(&mut ascii_run, &mut cjk_kana_run, &mut tokens);
    tokens.max(1)
}

/// Parses a single Neveremem Markdown entry (`---\nfrontmatter\n---\nbody`).
pub fn parse_entry_markdown(raw: &str, path: &Path) -> Result<MemoryEntry, String> {
    let normalized = raw.replace("\r\n", "\n");
    let rest = normalized
        .strip_prefix("---\n")
        .ok_or_else(|| format!("missing frontmatter opening '---' in {}", path.display()))?;
    let end_idx = rest
        .find("\n---\n")
        .or_else(|| rest.find("\n---"))
        .ok_or_else(|| format!("missing frontmatter closing '---' in {}", path.display()))?;
    let fm_text = &rest[..end_idx];
    let after_fm = &rest[end_idx + 4..];
    let body_raw = after_fm.strip_prefix('\n').unwrap_or(after_fm);

    let mut kv: HashMap<String, String> = HashMap::new();
    for line in fm_text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = l.split_once(':') {
            kv.insert(k.trim().to_string(), unquote(v.trim()));
        }
    }

    let fallback_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("entry")
        .to_string();
    let id = kv.remove("id").unwrap_or(fallback_id);
    let etype = EntryType::parse(kv.get("type").map(String::as_str).unwrap_or("fact"));
    let subject = kv.remove("subject").unwrap_or_else(|| "self".to_string());
    let updated = kv.remove("updated").unwrap_or_default();
    let event_date = kv.remove("event_date").unwrap_or_default();
    let decayed = kv.remove("decayed").unwrap_or_default();
    let salience = kv
        .get("salience")
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(3)
        .clamp(0, 5);
    let status = kv.remove("status").unwrap_or_else(|| "active".to_string());
    let related = kv
        .get("related")
        .map(|s| parse_bracket_list(s))
        .unwrap_or_default();
    let parent = kv.remove("parent").unwrap_or_default();
    let keywords = kv
        .get("keywords")
        .map(|s| parse_bracket_list(s))
        .unwrap_or_default();
    let audience = kv.remove("for").unwrap_or_default();
    let depth = Depth::parse(kv.get("depth").map(String::as_str).unwrap_or("surface"));
    let pin = kv
        .get("pin")
        .map(|s| s.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let ttl_days = kv.get("ttl_days").and_then(|s| s.parse::<i64>().ok());
    let locked = kv
        .get("locked")
        .map(|s| s.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let body = strip_headings_and_clean_body(body_raw, &event_date);

    Ok(MemoryEntry {
        id,
        path: path.to_path_buf(),
        etype,
        subject,
        updated,
        event_date,
        decayed,
        salience,
        status,
        related,
        parent,
        keywords,
        audience,
        depth,
        pin,
        ttl_days,
        locked,
        body,
    })
}

/// Serializes a `MemoryEntry` back to canonical Neveremem Markdown.
pub fn serialize_entry_markdown(e: &MemoryEntry) -> String {
    let mut out = String::from("---\n");
    out.push_str(&format!("id: {}\n", e.id));
    out.push_str(&format!("type: {}\n", e.etype.as_str()));
    out.push_str(&format!("subject: {}\n", e.subject));
    if !e.updated.is_empty() {
        out.push_str(&format!("updated: {}\n", e.updated));
    }
    if !e.event_date.is_empty() {
        out.push_str(&format!("event_date: {}\n", e.event_date));
    }
    if !e.decayed.is_empty() {
        out.push_str(&format!("decayed: {}\n", e.decayed));
    }
    out.push_str(&format!("salience: {}\n", e.salience));
    out.push_str(&format!("status: {}\n", e.status));
    out.push_str(&format!("related: [{}]\n", e.related.join(", ")));
    if !e.parent.is_empty() {
        out.push_str(&format!("parent: {}\n", e.parent));
    }
    if !e.keywords.is_empty() {
        out.push_str(&format!("keywords: [{}]\n", e.keywords.join(", ")));
    }
    if !e.audience.is_empty() {
        out.push_str(&format!("for: {}\n", e.audience));
    }
    if e.depth != Depth::Surface {
        out.push_str(&format!("depth: {}\n", e.depth.as_str()));
    }
    if e.pin {
        out.push_str("pin: true\n");
    }
    if let Some(ttl) = e.ttl_days {
        out.push_str(&format!("ttl_days: {ttl}\n"));
    }
    if e.locked {
        out.push_str("locked: true\n");
    }
    out.push_str("---\n\n");
    out.push_str(e.body.trim());
    out.push('\n');
    out
}

/// Loads all active entries from `<repo_dir>/entries/*.md` (ignoring `archive/`).
pub fn load_memory_repo(repo_dir: &Path) -> Result<Vec<MemoryEntry>, String> {
    let entries_dir = if repo_dir.join("entries").is_dir() {
        repo_dir.join("entries")
    } else {
        repo_dir.to_path_buf()
    };
    let rd = fs::read_dir(&entries_dir)
        .map_err(|e| format!("cannot read entries dir {}: {e}", entries_dir.display()))?;
    let mut paths: Vec<PathBuf> = rd
        .filter_map(|r| r.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("md"))
        .filter(|p| p.file_name().and_then(|s| s.to_str()) != Some("INDEX.md"))
        .collect();
    paths.sort();

    let mut entries = Vec::with_capacity(paths.len());
    for p in paths {
        let raw =
            fs::read_to_string(&p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
        if raw.starts_with("---\n") || raw.starts_with("---\r\n") {
            entries.push(parse_entry_markdown(&raw, &p)?);
        }
    }
    Ok(entries)
}

/// Performs Neveremem 3-layer deterministic retrieval and strict budget packing (`default = 100` tokens).
pub fn inject_within_budget(
    entries: &[MemoryEntry],
    query: &str,
    budget_tokens: usize,
    today_iso: Option<&str>,
    audience_filter: Option<&str>,
) -> InjectionPack {
    let budget = budget_tokens.max(1);
    let today_days = today_iso.and_then(parse_iso_days);

    // Filter eligible active entries (exclude done/dropped, expired TTL, wrong `for` audience)
    let active: Vec<&MemoryEntry> = entries
        .iter()
        .filter(|e| e.status == "active" && !e.body.is_empty())
        .filter(|e| {
            if let Some(aud) = audience_filter {
                e.audience.is_empty() || e.audience == aud
            } else {
                true
            }
        })
        .filter(|e| {
            if let (Some(ttl), Some(now_d), Some(upd_d)) =
                (e.ttl_days, today_days, parse_iso_days(&e.updated))
            {
                now_d - upd_d <= ttl
            } else {
                true
            }
        })
        .collect();

    let mut used_tokens = 0usize;
    let mut selected_ids = Vec::new();
    let mut dedup_pool: Vec<DedupSignature> = Vec::new();

    // 1. Layer 1 (`core`): Fuse up to MAX_CORE `depth == Core` entries (salience desc) into one seamless block
    let mut core_entries: Vec<&MemoryEntry> = active
        .iter()
        .copied()
        .filter(|e| e.depth == Depth::Core)
        .collect();
    core_entries.sort_by(|a, b| b.salience.cmp(&a.salience).then_with(|| a.id.cmp(&b.id)));
    core_entries.truncate(MAX_CORE);

    let mut core_sentences = Vec::new();
    for ce in core_entries {
        for sent in split_clean_sentences(&ce.body) {
            let cost = estimate_o200k_tokens(&sent);
            if used_tokens + cost <= budget {
                let sig = DedupSignature::from_text(&sent);
                if !is_near_duplicate(&sig, &dedup_pool) {
                    used_tokens += cost;
                    dedup_pool.push(sig);
                    core_sentences.push(sent);
                    if !selected_ids.contains(&ce.id) {
                        selected_ids.push(ce.id.clone());
                    }
                }
            }
        }
    }
    let core_fused = core_sentences.join("");

    // 2. Score non-core entries with BM25 + keyword OR-boost + related-graph 1-hop propagation
    let non_core: Vec<&MemoryEntry> = active
        .iter()
        .copied()
        .filter(|e| e.depth != Depth::Core)
        .collect();
    let bm25_map = score_entries_bm25(&non_core, query);

    // 3. Collect candidates in Neveremem priority tiers:
    //    - Relevant entries (`surface` prioritized ahead of `settled` when competing for budget, max 10)
    //    - Always-on `pin: true` (max 5) and active `intention` (max 5)
    let mut pinned: Vec<&MemoryEntry> = non_core.iter().copied().filter(|e| e.pin).collect();
    pinned.sort_by(|a, b| b.salience.cmp(&a.salience).then_with(|| a.id.cmp(&b.id)));
    pinned.truncate(MAX_PINNED);

    let mut intentions: Vec<&MemoryEntry> = non_core
        .iter()
        .copied()
        .filter(|e| e.etype == EntryType::Intention && !e.pin)
        .collect();
    intentions.sort_by(|a, b| {
        let sa = bm25_map.get(&a.id).copied().unwrap_or(0.0);
        let sb = bm25_map.get(&b.id).copied().unwrap_or(0.0);
        sb.total_cmp(&sa)
            .then_with(|| b.salience.cmp(&a.salience))
            .then_with(|| a.id.cmp(&b.id))
    });
    intentions.truncate(MAX_INTENTIONS);

    let mut relevant: Vec<(&MemoryEntry, f64)> = non_core
        .iter()
        .copied()
        .filter(|e| !e.pin && e.etype != EntryType::Intention)
        .filter_map(|e| {
            let s = bm25_map.get(&e.id).copied().unwrap_or(0.0);
            if s > 0.0 {
                // `surface` outranks `settled` at tight 100-token cap
                let depth_mult = if e.depth == Depth::Surface {
                    1.20
                } else {
                    0.90
                };
                let sal_mult = 1.0 + 0.06 * (e.salience as f64);
                Some((e, s * depth_mult * sal_mult))
            } else {
                None
            }
        })
        .collect();
    relevant.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.depth.cmp(&b.0.depth))
            .then_with(|| a.0.id.cmp(&b.0.id))
    });
    relevant.truncate(MAX_RELATED);

    // Order candidates: top query-matched relevant entries first so query recall hits 100-tok target,
    // interleaved with pinned & high-salience active intentions.
    let mut ordered_candidates: Vec<&MemoryEntry> = Vec::new();
    for p in &pinned {
        ordered_candidates.push(p);
    }
    for (re, _) in &relevant {
        if !ordered_candidates.iter().any(|x| x.id == re.id) {
            ordered_candidates.push(re);
        }
    }
    for it in &intentions {
        if !ordered_candidates.iter().any(|x| x.id == it.id) {
            ordered_candidates.push(it);
        }
    }

    let q_terms = tokenize_search(query);
    let mut items = Vec::new();
    let mut typed_items = Vec::new();

    for cand in ordered_candidates {
        if used_tokens >= budget {
            break;
        }
        // Rank individual sentences inside the entry by query overlap so 100-token budget packs focused facts
        let mut sents = split_clean_sentences(&cand.body);
        if sents.len() > 1 && !q_terms.is_empty() {
            sents.sort_by(|a, b| {
                let oa = sentence_overlap_score(a, &q_terms);
                let ob = sentence_overlap_score(b, &q_terms);
                ob.total_cmp(&oa)
            });
        }
        for sent in sents {
            let cost = estimate_o200k_tokens(&sent);
            if used_tokens + cost > budget {
                continue;
            }
            let sig = DedupSignature::from_text(&sent);
            if is_near_duplicate(&sig, &dedup_pool) {
                continue;
            }
            used_tokens += cost;
            dedup_pool.push(sig);
            typed_items.push((sent.clone(), cand.etype));
            items.push(sent);
            if !selected_ids.contains(&cand.id) {
                selected_ids.push(cand.id.clone());
            }
        }
    }

    InjectionPack {
        core_fused,
        items,
        typed_items,
        used_tokens,
        selected_ids,
    }
}

/// Distills an arbitrary raw text / Babelea pack string into strict `<= budget_tokens` (default 100)
/// Neveremem-compliant unlabeled sentences (stripping `[CURRENT]`, `[PAST]`, frontmatter, headings)
/// with digit- and negation-safe deduplication.
pub fn compress_raw_pack_to_budget(
    raw_pack: &str,
    query: &str,
    budget_tokens: usize,
) -> InjectionPack {
    let budget = budget_tokens.max(1);
    let q_terms = tokenize_search(query);

    let mut candidates: Vec<(f64, usize, String)> = Vec::new();
    let normalized_pack = raw_pack.replace("<|endoftext|>", "\n");
    for (ord, chunk) in normalized_pack
        .split('\n')
        .flat_map(|l| l.split(" | "))
        .enumerate()
    {
        let mut s = chunk.trim();
        for tag in ["[CURRENT]", "[PAST]", "根拠:", "記憶:"] {
            if let Some(rest) = s.strip_prefix(tag) {
                s = rest.trim();
            }
        }
        if s.is_empty() || s.starts_with('#') || s == "---" {
            continue;
        }
        let is_current = chunk.contains("[CURRENT]");
        for sent in split_clean_sentences(s) {
            let base =
                sentence_overlap_score(&sent, &q_terms) + if is_current { 0.35 } else { 0.0 };
            candidates.push((base, ord, sent));
        }
    }

    candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut used_tokens = 0usize;
    let mut items = Vec::new();
    let mut typed_items = Vec::new();
    let mut dedup_pool = Vec::new();

    for (_, _, sent) in candidates {
        let cost = estimate_o200k_tokens(&sent);
        if used_tokens + cost > budget {
            continue;
        }
        let sig = DedupSignature::from_text(&sent);
        if is_near_duplicate(&sig, &dedup_pool) {
            continue;
        }
        used_tokens += cost;
        dedup_pool.push(sig);
        typed_items.push((sent.clone(), EntryType::Fact));
        items.push(sent);
    }

    InjectionPack {
        core_fused: String::new(),
        items,
        typed_items,
        used_tokens,
        selected_ids: Vec::new(),
    }
}

/// Deterministic decay & archiving (`SPEC.md`: episode 30d -1 -> archive at 0; fact 90d -1 floor 1;
/// fact/episode 30d surface -> settled; `done`/`dropped` & expired `ttl_days` -> `archive/`).
pub fn apply_deterministic_decay(
    repo_dir: &Path,
    today_iso: &str,
) -> Result<(usize, usize), String> {
    let now_days = parse_iso_days(today_iso)
        .ok_or_else(|| format!("invalid ISO date '{today_iso}' (expected YYYY-MM-DD)"))?;
    let archive_dir = repo_dir.join("archive");
    let entries = load_memory_repo(repo_dir)?;

    let mut updated_count = 0usize;
    let mut archived_count = 0usize;

    for mut e in entries {
        if e.locked {
            continue;
        }
        let ref_date = if !e.decayed.is_empty() {
            &e.decayed
        } else {
            &e.updated
        };
        let elapsed_since_upd = parse_iso_days(&e.updated)
            .map(|d| now_days - d)
            .unwrap_or(0);
        let elapsed_since_dec = parse_iso_days(ref_date).map(|d| now_days - d).unwrap_or(0);

        let mut should_archive = false;
        if e.etype == EntryType::Intention && matches!(e.status.as_str(), "done" | "dropped") {
            should_archive = true;
        }
        if let Some(ttl) = e.ttl_days {
            if elapsed_since_upd > ttl {
                should_archive = true;
            }
        }

        let mut changed = false;
        if !should_archive {
            if matches!(e.etype, EntryType::Fact | EntryType::Episode)
                && e.depth == Depth::Surface
                && elapsed_since_upd >= 30
            {
                e.depth = Depth::Settled;
                changed = true;
            }
            match e.etype {
                EntryType::Episode if elapsed_since_dec >= 30 => {
                    let steps = (elapsed_since_dec / 30) as i32;
                    e.salience = (e.salience - steps).max(0);
                    e.decayed = today_iso.to_string();
                    changed = true;
                    if e.salience == 0 {
                        should_archive = true;
                    }
                }
                EntryType::Fact if elapsed_since_dec >= 90 => {
                    let steps = (elapsed_since_dec / 90) as i32;
                    e.salience = (e.salience - steps).max(1);
                    e.decayed = today_iso.to_string();
                    changed = true;
                }
                _ => {}
            }
        }

        if should_archive {
            fs::create_dir_all(&archive_dir).map_err(|err| err.to_string())?;
            let fname = e
                .path
                .file_name()
                .ok_or_else(|| "invalid entry filename".to_string())?;
            let dst = archive_dir.join(fname);
            fs::write(&dst, serialize_entry_markdown(&e)).map_err(|err| err.to_string())?;
            fs::remove_file(&e.path).map_err(|err| err.to_string())?;
            archived_count += 1;
        } else if changed {
            fs::write(&e.path, serialize_entry_markdown(&e)).map_err(|err| err.to_string())?;
            updated_count += 1;
        }
    }

    Ok((updated_count, archived_count))
}

/// Builds `INDEX.md` (<= 2,000 tokens, salience-sorted, title + type + subject only) and `index.json`.
pub fn build_repository_index(repo_dir: &Path) -> Result<usize, String> {
    let mut entries = load_memory_repo(repo_dir)?;
    entries.sort_by(|a, b| b.salience.cmp(&a.salience).then_with(|| a.id.cmp(&b.id)));

    let mut index_md = String::from("# INDEX\n\n");
    let mut used = estimate_o200k_tokens(&index_md);
    let mut by_subject: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut by_parent: BTreeMap<String, Vec<String>> = BTreeMap::new();

    let mut json_rows = Vec::with_capacity(entries.len());
    for e in &entries {
        let title = first_summary_line(&e.body);
        let line = format!(
            "- `{}` ({} / {}) — {}\n",
            e.id,
            e.etype.as_str(),
            e.subject,
            title
        );
        let c = estimate_o200k_tokens(&line);
        if used + c <= INDEX_TOKEN_BUDGET {
            index_md.push_str(&line);
            used += c;
        } else {
            by_subject
                .entry(e.subject.clone())
                .or_default()
                .push(line.clone());
        }
        if !e.parent.is_empty() {
            by_parent.entry(e.parent.clone()).or_default().push(line);
        }
        json_rows.push(format!(
            "  {{\"id\":\"{}\",\"type\":\"{}\",\"subject\":\"{}\",\"salience\":{},\"depth\":\"{}\",\"status\":\"{}\",\"pin\":{}}}",
            json_str_inner(&e.id),
            e.etype.as_str(),
            json_str_inner(&e.subject),
            e.salience,
            e.depth.as_str(),
            json_str_inner(&e.status),
            e.pin
        ));
    }

    fs::write(repo_dir.join("INDEX.md"), &index_md).map_err(|e| e.to_string())?;
    let index_json = format!("[\n{}\n]\n", json_rows.join(",\n"));
    fs::write(repo_dir.join("index.json"), index_json).map_err(|e| e.to_string())?;

    if !by_subject.is_empty() || !by_parent.is_empty() {
        let sub_root = repo_dir.join("index");
        fs::create_dir_all(&sub_root).map_err(|e| e.to_string())?;
        for (subj, lines) in by_subject {
            let safe = sanitize_rel_path(&subj);
            let p = sub_root.join(format!("subject-{safe}.md"));
            fs::write(p, lines.concat()).map_err(|e| e.to_string())?;
        }
        for (par, lines) in by_parent {
            let rel = sanitize_rel_path(&par);
            let p = sub_root.join(format!("{rel}.md"));
            if let Some(parent_dir) = p.parent() {
                fs::create_dir_all(parent_dir).map_err(|e| e.to_string())?;
            }
            fs::write(p, lines.concat()).map_err(|e| e.to_string())?;
        }
    }

    Ok(entries.len())
}

// ---------------------------------------------------------------------------
// Internal deterministic retrieval, temporal grounding, and dedup helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct DedupSignature {
    stems: BTreeSet<String>,
    digits: BTreeSet<String>,
    negations: BTreeSet<String>,
}

impl DedupSignature {
    fn from_text(s: &str) -> Self {
        let mut stems: BTreeSet<String> = tokenize_search(s).into_iter().collect();
        if stems.is_empty() {
            // Keep text with no search terms, deduplicating only exact normalized matches.
            stems.insert(s.trim().to_ascii_lowercase());
        }
        let mut digits = BTreeSet::new();
        let mut cur_num = String::new();
        for ch in s.chars() {
            if ch.is_ascii_digit() {
                cur_num.push(ch);
            } else if !cur_num.is_empty() {
                digits.insert(std::mem::take(&mut cur_num));
            }
        }
        if !cur_num.is_empty() {
            digits.insert(cur_num);
        }

        let lower = s.to_ascii_lowercase();
        let mut negations = BTreeSet::new();
        for pat in [
            " not ",
            " never ",
            " no ",
            "ない",
            "ません",
            "ず",
            "未",
            "非",
            "不",
        ] {
            if lower.contains(pat) || s.contains(pat) {
                negations.insert(pat.trim().to_string());
            }
        }
        Self {
            stems,
            digits,
            negations,
        }
    }
}

fn is_near_duplicate(cand: &DedupSignature, pool: &[DedupSignature]) -> bool {
    for prev in pool {
        // Digit conflict guard (`4 dollars` vs `8 dollars` must NEVER collapse)
        if !cand.digits.is_empty() && !prev.digits.is_empty() && cand.digits != prev.digits {
            continue;
        }
        // Negation conflict guard (`did enjoy` vs `did not enjoy` / `好き` vs `好きではない`)
        if cand.negations != prev.negations {
            continue;
        }
        let inter = cand.stems.intersection(&prev.stems).count();
        let denom = cand.stems.len().min(prev.stems.len()).max(1);
        if (inter as f64) / (denom as f64) >= 0.88 {
            return true;
        }
    }
    false
}

fn score_entries_bm25(entries: &[&MemoryEntry], query: &str) -> HashMap<String, f64> {
    let mut scores = HashMap::new();
    let q_terms = tokenize_search(query);
    if entries.is_empty() || q_terms.is_empty() {
        return scores;
    }

    let n_docs = entries.len() as f64;
    let mut doc_tfs: Vec<HashMap<String, usize>> = Vec::with_capacity(entries.len());
    let mut doc_lens: Vec<usize> = Vec::with_capacity(entries.len());
    let mut df: HashMap<String, usize> = HashMap::new();

    for e in entries {
        let mut combined = e.body.clone();
        for kw in &e.keywords {
            combined.push(' ');
            combined.push_str(kw);
        }
        if !e.event_date.is_empty() {
            combined.push(' ');
            combined.push_str(&e.event_date);
        }
        let toks = tokenize_search(&combined);
        doc_lens.push(toks.len().max(1));
        let mut tf = HashMap::new();
        let mut seen = HashSet::new();
        for t in toks {
            *tf.entry(t.clone()).or_insert(0) += 1;
            if seen.insert(t.clone()) {
                *df.entry(t).or_insert(0) += 1;
            }
        }
        doc_tfs.push(tf);
    }

    let avgdl = (doc_lens.iter().sum::<usize>() as f64 / n_docs).max(1.0);
    let k1 = 1.2f64;
    let b = 0.75f64;

    let mut base_scores = vec![0.0f64; entries.len()];
    for (idx, tf_map) in doc_tfs.iter().enumerate() {
        let dl = doc_lens[idx] as f64;
        let mut s = 0.0f64;
        for qt in &q_terms {
            if let Some(&f) = tf_map.get(qt) {
                let doc_freq = df.get(qt).copied().unwrap_or(1) as f64;
                let idf = ((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
                let num = (f as f64) * (k1 + 1.0);
                let den = (f as f64) + k1 * (1.0 - b + b * dl / avgdl);
                s += idf * (num / den);
            }
        }
        base_scores[idx] = s;
    }

    // 1-hop `related` graph propagation (0.25 bridge boost)
    let id_to_idx: HashMap<&str, usize> = entries
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.as_str(), i))
        .collect();
    let mut final_scores = base_scores.clone();
    for (idx, e) in entries.iter().enumerate() {
        if base_scores[idx] > 0.0 {
            for rel_id in &e.related {
                if let Some(&target_i) = id_to_idx.get(rel_id.as_str()) {
                    final_scores[target_i] += 0.25 * base_scores[idx];
                }
            }
        }
    }

    for (idx, e) in entries.iter().enumerate() {
        if final_scores[idx] > 0.0 {
            scores.insert(e.id.clone(), final_scores[idx]);
        }
    }
    scores
}

fn tokenize_search(text: &str) -> Vec<String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Script {
        Kanji,
        Katakana,
        Hiragana,
    }

    let mut out = Vec::new();
    let mut ascii_buf = String::new();
    let mut cjk_buf: Vec<char> = Vec::new();
    let mut cjk_script: Option<Script> = None;

    let flush_ascii = |buf: &mut String, out: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        let parts = split_camel_case(buf);
        if parts.len() > 1 {
            for p in &parts {
                out.push(stem_en_lite(&p.to_ascii_lowercase()));
            }
            out.push(stem_en_lite(&buf.to_ascii_lowercase()));
        } else {
            out.push(stem_en_lite(&buf.to_ascii_lowercase()));
        }
        buf.clear();
    };
    let flush_cjk = |buf: &mut Vec<char>, script: &mut Option<Script>, out: &mut Vec<String>| {
        if buf.len() == 1 {
            out.push(buf[0].to_string());
        } else if buf.len() >= 2 {
            for w in buf.windows(2) {
                let bi: String = w.iter().collect();
                if !is_jp_stop_bigram(&bi) {
                    out.push(bi);
                }
            }
            for &ch in buf.iter() {
                if is_kanji(ch) {
                    out.push(ch.to_string());
                }
            }
        }
        buf.clear();
        *script = None;
    };

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            flush_cjk(&mut cjk_buf, &mut cjk_script, &mut out);
            ascii_buf.push(ch);
        } else {
            let next_script = if is_kanji(ch) {
                Some(Script::Kanji)
            } else if is_katakana(ch) {
                Some(Script::Katakana)
            } else if is_hiragana(ch) {
                Some(Script::Hiragana)
            } else {
                None
            };
            if let Some(sc) = next_script {
                flush_ascii(&mut ascii_buf, &mut out);
                if cjk_script.is_some() && cjk_script != Some(sc) {
                    flush_cjk(&mut cjk_buf, &mut cjk_script, &mut out);
                }
                cjk_script = Some(sc);
                cjk_buf.push(ch);
            } else {
                flush_ascii(&mut ascii_buf, &mut out);
                flush_cjk(&mut cjk_buf, &mut cjk_script, &mut out);
            }
        }
    }
    flush_ascii(&mut ascii_buf, &mut out);
    flush_cjk(&mut cjk_buf, &mut cjk_script, &mut out);
    out
}

fn split_camel_case(s: &str) -> Vec<&str> {
    let bytes = s.as_bytes();
    if bytes.len() <= 1 {
        return vec![s];
    }
    let mut parts = Vec::new();
    let mut start = 0;
    for i in 1..bytes.len() {
        let prev = bytes[i - 1];
        let curr = bytes[i];
        let next = bytes.get(i + 1).copied();
        let is_boundary = (prev.is_ascii_lowercase() || prev.is_ascii_digit())
            && curr.is_ascii_uppercase()
            || (prev.is_ascii_uppercase()
                && curr.is_ascii_uppercase()
                && next.is_some_and(|n| n.is_ascii_lowercase()));
        if is_boundary {
            parts.push(&s[start..i]);
            start = i;
        }
    }
    parts.push(&s[start..]);
    parts
}

fn sentence_overlap_score(sent: &str, q_terms: &[String]) -> f64 {
    if q_terms.is_empty() {
        return 1.0;
    }
    let s_terms: HashSet<String> = tokenize_search(sent).into_iter().collect();
    let hits = q_terms.iter().filter(|qt| s_terms.contains(*qt)).count();
    hits as f64 / (q_terms.len() as f64)
}

fn split_clean_sentences(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in body.chars() {
        if ch == '\n' {
            let t = cur.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
            cur.clear();
            continue;
        }
        cur.push(ch);
        if matches!(ch, '。' | '！' | '？' | '!' | '?') {
            let t = cur.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
            cur.clear();
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

fn strip_headings_and_clean_body(body_raw: &str, event_date: &str) -> String {
    let mut lines = Vec::new();
    for line in body_raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let cleaned = t.strip_prefix("- ").unwrap_or(t).trim();
        if !cleaned.is_empty() {
            lines.push(resolve_relative_date_additive(cleaned, event_date));
        }
    }
    lines.join("\n")
}

/// Additive relative-date grounding (`yesterday` / `昨日` / `翌日`) when `event_date` is ISO `YYYY-MM-DD`.
fn resolve_relative_date_additive(line: &str, event_date: &str) -> String {
    if event_date.len() != 10 || line.contains(event_date) || line.contains('[') {
        return line.to_string();
    }
    let Some(base_days) = parse_iso_days(event_date) else {
        return line.to_string();
    };
    let lower = line.to_ascii_lowercase();
    let offset = if line.contains("一昨日") {
        Some(-2)
    } else if line.contains("明後日") || lower.contains("day after tomorrow") {
        Some(2)
    } else if line.contains("昨日") || lower.contains("yesterday") {
        Some(-1)
    } else if line.contains("明日") || line.contains("翌日") || lower.contains("tomorrow") {
        Some(1)
    } else if line.contains("今日") || line.contains("本日") || lower.contains("today") {
        Some(0)
    } else if line.contains("来週") || lower.contains("next week") {
        Some(7)
    } else if line.contains("先週") || lower.contains("last week") {
        Some(-7)
    } else if line.contains("来月") || lower.contains("next month") {
        Some(30)
    } else if line.contains("先月") || lower.contains("last month") {
        Some(-30)
    } else if line.contains("来年") || lower.contains("next year") {
        Some(365)
    } else if line.contains("去年") || line.contains("昨年") || lower.contains("last year") {
        Some(-365)
    } else {
        parse_relative_n_days(line, &lower)
    };

    if let Some(delta) = offset {
        let iso = days_to_iso(base_days + delta);
        format!("{line} [{iso}]")
    } else {
        line.to_string()
    }
}

fn stem_en_lite(w: &str) -> String {
    if w.len() <= 3 {
        return w.to_string();
    }
    if w.len() > 4 && (w.ends_with("ies") || w.ends_with("ied")) {
        return format!("{}y", &w[..w.len() - 3]);
    }
    for suf in [
        "ingly", "ation", "ment", "ness", "ings", "ing", "ed", "es", "ly", "er", "s",
    ] {
        if w.len() > suf.len() + 2 && w.ends_with(suf) {
            return w[..w.len() - suf.len()].to_string();
        }
    }
    w.to_string()
}

fn unquote(s: &str) -> String {
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

fn parse_bracket_list(s: &str) -> Vec<String> {
    let inner = s
        .trim()
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .unwrap_or(s);
    inner
        .split(',')
        .map(|item| unquote(item.trim()))
        .filter(|item| !item.is_empty())
        .collect()
}

fn is_hiragana(c: char) -> bool {
    ('\u{3040}'..='\u{309F}').contains(&c)
}

fn parse_relative_n_days(line: &str, lower: &str) -> Option<i64> {
    if let Some(idx) = line.find("日前") {
        let digits: String = line[..idx]
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if let Ok(n) = digits.parse::<i64>() {
            return Some(-n);
        }
    }
    if let Some(idx) = line.find("日後") {
        let digits: String = line[..idx]
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if let Ok(n) = digits.parse::<i64>() {
            return Some(n);
        }
    }
    if let Some(idx) = lower.find(" days ago") {
        let digits: String = lower[..idx]
            .trim_end()
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if let Ok(n) = digits.parse::<i64>() {
            return Some(-n);
        }
    }
    if let Some(idx) = lower.find("in ") {
        let rest = &lower[idx + 3..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() && rest[digits.len()..].starts_with(" days") {
            if let Ok(n) = digits.parse::<i64>() {
                return Some(n);
            }
        }
    }
    None
}

fn is_kanji(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

fn is_katakana(c: char) -> bool {
    ('\u{30a0}'..='\u{30ff}').contains(&c)
}

fn is_cjk_or_kana(c: char) -> bool {
    ('\u{3040}'..='\u{30ff}').contains(&c) || is_kanji(c)
}

fn is_jp_stop_bigram(bi: &str) -> bool {
    matches!(bi, "こと" | "もの" | "ため" | "これ" | "それ" | "よう")
}

fn first_summary_line(body: &str) -> String {
    let line = body.lines().next().unwrap_or("").trim();
    let chars: Vec<char> = line.chars().collect();
    if chars.len() > 40 {
        let head: String = chars[..40].iter().collect();
        format!("{head}…")
    } else {
        line.to_string()
    }
}

fn sanitize_rel_path(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '/' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

fn json_str_inner(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Converts ISO `YYYY-MM-DD` to days since 1970-01-01 (Howard Hinnant civil calendar algorithm).
pub fn parse_iso_days(s: &str) -> Option<i64> {
    let b = s.trim().as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let y: i64 = std::str::from_utf8(&b[0..4]).ok()?.parse().ok()?;
    let m: i64 = std::str::from_utf8(&b[5..7]).ok()?.parse().ok()?;
    let d: i64 = std::str::from_utf8(&b[8..10]).ok()?.parse().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let y_adj = y - if m <= 2 { 1 } else { 0 };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = y_adj - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

pub fn days_to_iso(days: i64) -> String {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenize_code_identifiers() {
        let camel = tokenize_search("getUserById");
        assert!(camel.contains(&"get".to_string()));
        assert!(camel.contains(&"user".to_string()));
        assert!(camel.contains(&"by".to_string()));
        assert!(camel.contains(&"id".to_string()));

        let acronym = tokenize_search("HTTPServer");
        assert!(acronym.contains(&"http".to_string()));
        assert!(acronym.contains(&"serv".to_string()) || acronym.contains(&"server".to_string()));

        let snake = tokenize_search("parse_iso_days");
        assert!(snake.contains(&"pars".to_string()) || snake.contains(&"parse".to_string()));
        assert!(snake.contains(&"iso".to_string()));
        assert!(snake.contains(&"day".to_string()) || snake.contains(&"days".to_string()));
    }

    #[test]
    fn test_tokenize_japanese_scripts() {
        let mixed = tokenize_search("食べる");
        assert!(mixed.contains(&"食".to_string()));
        assert!(mixed.contains(&"べる".to_string()));

        let kata_kanji = tokenize_search("メモリ検索");
        assert!(kata_kanji.contains(&"メモ".to_string()));
        assert!(kata_kanji.contains(&"モリ".to_string()));
        assert!(kata_kanji.contains(&"検索".to_string()));
    }

    #[test]
    fn test_relative_date_resolution() {
        assert_eq!(
            resolve_relative_date_additive("昨日バグを直した", "2026-12-14"),
            "昨日バグを直した [2026-12-13]"
        );
        assert_eq!(
            resolve_relative_date_additive("明後日にリリース", "2026-12-14"),
            "明後日にリリース [2026-12-16]"
        );
        assert_eq!(
            resolve_relative_date_additive("3日前から動いている", "2026-12-14"),
            "3日前から動いている [2026-12-11]"
        );
        assert_eq!(
            resolve_relative_date_additive("Fixed 5 days ago", "2026-12-14"),
            "Fixed 5 days ago [2026-12-09]"
        );
        assert_eq!(
            resolve_relative_date_additive("Deploy in 2 days", "2026-12-14"),
            "Deploy in 2 days [2026-12-16]"
        );
    }
}
