//! Zero-dependency multi-language AST symbol & directed call-graph distiller (`src/code_ast.rs`)
//! for `babelea-minidora ingest --code <dir_or_file>`.
//!
//! Supports Rust (`.rs`), Python (`.py`), TypeScript/JavaScript (`.ts`, `.tsx`, `.js`), and Go (`.go`):
//! - Preserves intact function signatures, struct/enum/interface fields, `impl` receiver types,
//!   constants, and doc summaries (eliminating `\n` sentence-shredding on source files).
//! - Resolves project-internal directed `caller -> callee` and `symbol -> referenced_type` edges.
//! - Writes module-partitioned Neveremem entries (`subject: code:<module>`) with 1-hop `related`
//!   links ready for Persistent Heterogeneous Specialist Swarm (`.bswarm`) assignment.

use crate::neveremem::{
    build_repository_index, load_memory_repo, serialize_entry_markdown, Depth, EntryType,
    MemoryEntry,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct CodeSymbol {
    pub id: String,
    pub module_tag: String,
    pub rel_file: String,
    pub kind: &'static str,
    pub qual_name: String,
    pub short_name: String,
    pub signature: String,
    pub doc_summary: String,
    pub raw_body: String,
    pub is_pub: bool,
    pub callees: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct CodeIngestReport {
    pub files_scanned: usize,
    pub symbols_extracted: usize,
    pub call_edges_linked: usize,
    pub total_active_entries: usize,
}

/// Scans `code_path` (single file or recursive directory), extracts symbols & directed call/type
/// edges, writes `entries/code-*.md` into `repo_dir`, and rebuilds `INDEX.md` + `index.json`.
pub fn ingest_codebase_to_repo(
    repo_dir: &Path,
    code_path: &Path,
    today_iso: &str,
) -> Result<CodeIngestReport, String> {
    if !code_path.exists() {
        return Err(format!("code path does not exist: {}", code_path.display()));
    }
    let entries_dir = repo_dir.join("entries");
    fs::create_dir_all(&entries_dir)
        .map_err(|e| format!("failed to create {}: {e}", entries_dir.display()))?;

    let root_base = if code_path.is_dir() {
        code_path
    } else {
        code_path.parent().unwrap_or_else(|| Path::new("."))
    };

    let mut files = Vec::new();
    collect_source_files(code_path, &mut files)?;
    files.sort();

    let mut symbols: Vec<CodeSymbol> = Vec::new();
    for fpath in &files {
        let Ok(src) = fs::read_to_string(fpath) else {
            continue;
        };
        let rel = fpath
            .strip_prefix(root_base)
            .unwrap_or(fpath)
            .to_string_lossy()
            .replace('\\', "/");
        let module_stem = fpath
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("mod")
            .to_ascii_lowercase();
        let module_tag = format!("code:{module_stem}");
        let ext = fpath.extension().and_then(|e| e.to_str()).unwrap_or("");
        match ext {
            "rs" => extract_rust_symbols(&src, &rel, &module_tag, &mut symbols),
            "py" => extract_python_symbols(&src, &rel, &module_tag, &mut symbols),
            "ts" | "tsx" | "js" | "go" => {
                extract_c_like_symbols(&src, &rel, &module_tag, ext, &mut symbols)
            }
            _ => {}
        }
    }

    // Build lookup of known project short_names -> indices (excluding ultra-generic names like `new`, `default`, `from`)
    const GENERIC_SYMS: &[&str] = &[
        "new", "default", "from", "into", "clone", "fmt", "len", "is_empty", "as_str", "parse",
        "build", "load", "run", "call", "main", "test",
    ];
    let mut name_to_ids: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for sym in &symbols {
        if sym.short_name.len() >= 3 && !GENERIC_SYMS.contains(&sym.short_name.as_str()) {
            name_to_ids
                .entry(sym.short_name.clone())
                .or_default()
                .push(sym.id.clone());
        }
    }

    let mut fn_names: BTreeSet<String> = BTreeSet::new();
    for sym in &symbols {
        if sym.kind == "fn" {
            fn_names.insert(sym.short_name.clone());
        }
    }
    let known_names: Vec<String> = name_to_ids.keys().cloned().collect();
    let mut call_edges_linked = 0usize;
    let mut related_map: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for sym in &mut symbols {
        let stripped_body = strip_line_comments(&sym.raw_body);
        let tokens = collect_identifier_set(&stripped_body);
        // Rank matched symbols: explicit `fn_call(` (priority 0) > `fn` symbol (1) > type/struct (2) > const (3)
        let mut matched: Vec<(u8, String)> = Vec::new();
        for cand in &known_names {
            if cand == &sym.short_name || !tokens.contains(cand.as_str()) {
                continue;
            }
            let is_invoked = stripped_body.contains(&format!("{cand}("))
                || stripped_body.contains(&format!("{cand}::<"));
            let prio = if is_invoked && fn_names.contains(cand) {
                0
            } else if is_invoked || fn_names.contains(cand) {
                1
            } else if cand.chars().all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit()) {
                3
            } else {
                2
            };
            matched.push((prio, cand.clone()));
        }
        matched.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut callees = Vec::new();
        let mut rel_ids = Vec::new();
        for (_, cand) in matched.into_iter().take(20) {
            callees.push(cand.clone());
            if let Some(target_ids) = name_to_ids.get(&cand) {
                for tid in target_ids {
                    if tid != &sym.id && !rel_ids.contains(tid) && rel_ids.len() < 24 {
                        rel_ids.push(tid.clone());
                        call_edges_linked += 1;
                    }
                }
            }
        }
        sym.callees = callees;
        related_map.insert(sym.id.clone(), rel_ids);
    }

    let existing = load_memory_repo(repo_dir).unwrap_or_default();
    let existing_by_id: BTreeMap<String, MemoryEntry> =
        existing.into_iter().map(|e| (e.id.clone(), e)).collect();

    for sym in &symbols {
        let path = entries_dir.join(format!("{}.md", sym.id));
        let mut body = format!("[{}] {}", sym.rel_file, sym.signature);
        if !sym.callees.is_empty() {
            body.push_str(&format!(" — calls: {}.", sym.callees.join(", ")));
        } else if !body.ends_with('.') {
            body.push('.');
        }
        if !sym.doc_summary.is_empty() {
            body.push(' ');
            body.push_str(&sym.doc_summary);
            if !body.ends_with('.') && !body.ends_with('。') {
                body.push('.');
            }
        }

        let mut keywords = vec![sym.qual_name.clone()];
        if sym.short_name != sym.qual_name {
            keywords.push(sym.short_name.clone());
        }
        for c in sym.callees.iter().take(4) {
            if !keywords.contains(c) {
                keywords.push(c.clone());
            }
        }

        let mut related = related_map.remove(&sym.id).unwrap_or_default();
        if let Some(prev) = existing_by_id.get(&sym.id) {
            for r in &prev.related {
                if !related.contains(r) && related.len() < 24 {
                    related.push(r.clone());
                }
            }
        }

        let salience = if sym.is_pub { 5 } else { 4 };
        let entry = MemoryEntry {
            id: sym.id.clone(),
            path: path.clone(),
            etype: EntryType::Fact,
            subject: sym.module_tag.clone(),
            updated: today_iso.to_string(),
            event_date: String::new(),
            decayed: String::new(),
            salience,
            status: "active".to_string(),
            related,
            parent: sym.rel_file.clone(),
            keywords,
            audience: String::new(),
            depth: Depth::Surface,
            pin: false,
            ttl_days: None,
            locked: false,
            body,
        };
        fs::write(&path, serialize_entry_markdown(&entry)).map_err(|e| e.to_string())?;
    }

    let total_active_entries = build_repository_index(repo_dir)?;
    Ok(CodeIngestReport {
        files_scanned: files.len(),
        symbols_extracted: symbols.len(),
        call_edges_linked,
        total_active_entries,
    })
}

fn collect_source_files(p: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if p.is_file() {
        if is_supported_code_file(p) {
            out.push(p.to_path_buf());
        }
        return Ok(());
    }
    let rd = fs::read_dir(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
    for ent in rd {
        let ent = ent.map_err(|e| e.to_string())?;
        let path = ent.path();
        let name = ent.file_name();
        let name_s = name.to_string_lossy();
        if path.is_dir() {
            if matches!(
                name_s.as_ref(),
                ".git" | "target" | "node_modules" | "__pycache__" | ".venv" | "dist" | "build"
            ) {
                continue;
            }
            collect_source_files(&path, out)?;
        } else if is_supported_code_file(&path) {
            out.push(path);
        }
    }
    Ok(())
}

fn is_supported_code_file(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|e| e.to_str()),
        Some("rs" | "py" | "ts" | "tsx" | "js" | "go")
    )
}

fn extract_rust_symbols(src: &str, rel_file: &str, module_tag: &str, out: &mut Vec<CodeSymbol>) {
    let lines: Vec<&str> = src.lines().collect();
    let mut i = 0usize;
    let mut doc_buf: Vec<String> = Vec::new();
    let mut current_impl: Option<(String, i32)> = None;
    let mut brace_depth: i32 = 0;

    while i < lines.len() {
        let raw_line = lines[i];
        let trimmed = raw_line.trim();

        // Stop before `#[cfg(test)]` unit-test module so production codebase symbols stay crisp
        if trimmed == "#[cfg(test)]" {
            break;
        }

        if let Some(doc) = trimmed.strip_prefix("///") {
            let d = doc.trim();
            if !d.is_empty() && doc_buf.is_empty() {
                doc_buf.push(d.to_string());
            }
            i += 1;
            continue;
        }
        if trimmed.starts_with("#[") || trimmed.starts_with("//") || trimmed.is_empty() {
            if trimmed.is_empty() {
                doc_buf.clear();
            }
            i += 1;
            continue;
        }

        let line_delta = brace_delta(trimmed);

        // Track `impl TypeName {` blocks
        if trimmed.starts_with("impl") && trimmed.contains('{') && !trimmed.contains(" for ") {
            if let Some(ty) = parse_rust_impl_target(trimmed) {
                current_impl = Some((ty, brace_depth));
            }
            brace_depth += line_delta;
            doc_buf.clear();
            i += 1;
            continue;
        }

        let is_pub = trimmed.starts_with("pub ");
        let clean_vis = strip_rust_vis(trimmed);

        if let Some(rest) = clean_vis.strip_prefix("const ") {
            if let Some(colon) = rest.find(':') {
                let name = rest[..colon].trim();
                if is_ident(name) {
                    let sig = collapse_ws(trimmed.trim_end_matches(';'));
                    push_symbol(
                        out,
                        module_tag,
                        rel_file,
                        "const",
                        name.to_string(),
                        name.to_string(),
                        sig,
                        doc_buf.join(" "),
                        String::new(),
                        is_pub,
                    );
                }
            }
            brace_depth += line_delta;
            doc_buf.clear();
            i += 1;
            continue;
        }

        if clean_vis.starts_with("struct ") || clean_vis.starts_with("enum ") {
            let kind = if clean_vis.starts_with("struct ") {
                "struct"
            } else {
                "enum"
            };
            let after_kw = clean_vis[kind.len()..].trim();
            let name = take_ident(after_kw);
            if !name.is_empty() {
                let (block_text, end_line) = collect_braced_item(&lines, i);
                let compact_sig = summarize_rust_type_decl(&block_text);
                let doc = doc_buf.join(" ");
                doc_buf.clear();
                push_symbol(
                    out,
                    module_tag,
                    rel_file,
                    kind,
                    name.clone(),
                    name,
                    compact_sig,
                    doc,
                    block_text,
                    is_pub,
                );
                for ln in &lines[i..=end_line] {
                    brace_depth += brace_delta(ln);
                }
                if let Some((_, impl_d)) = current_impl {
                    if brace_depth <= impl_d {
                        current_impl = None;
                    }
                }
                i = end_line + 1;
                continue;
            }
        }

        let fn_rest = clean_vis
            .strip_prefix("fn ")
            .or_else(|| clean_vis.strip_prefix("unsafe fn "))
            .or_else(|| clean_vis.strip_prefix("async fn "));
        if let Some(after_fn) = fn_rest {
            let name = take_ident(after_fn);
            if !name.is_empty() {
                let (block_text, end_line) = collect_braced_item(&lines, i);
                let header = block_text
                    .split('{')
                    .next()
                    .unwrap_or(trimmed)
                    .trim();
                let qual_name = if let Some((ref ty, _)) = current_impl {
                    format!("{ty}::{name}")
                } else {
                    name.clone()
                };
                let mut sig = collapse_ws(header);
                if let Some((ref ty, _)) = current_impl {
                    let needle = format!("fn {name}");
                    let rep = format!("fn {ty}::{name}");
                    sig = sig.replacen(&needle, &rep, 1);
                }
                let body_only = block_text
                    .find('{')
                    .map(|p| block_text[p..].to_string())
                    .unwrap_or_default();
                let doc = doc_buf.join(" ");
                doc_buf.clear();
                push_symbol(
                    out,
                    module_tag,
                    rel_file,
                    "fn",
                    qual_name,
                    name,
                    sig,
                    doc,
                    body_only,
                    is_pub,
                );
                for ln in &lines[i..=end_line] {
                    brace_depth += brace_delta(ln);
                }
                if let Some((_, impl_d)) = current_impl {
                    if brace_depth <= impl_d {
                        current_impl = None;
                    }
                }
                i = end_line + 1;
                continue;
            }
        }

        brace_depth += line_delta;
        if let Some((_, impl_d)) = current_impl {
            if brace_depth <= impl_d {
                current_impl = None;
            }
        }
        doc_buf.clear();
        i += 1;
    }
}

fn extract_python_symbols(src: &str, rel_file: &str, module_tag: &str, out: &mut Vec<CodeSymbol>) {
    let lines: Vec<&str> = src.lines().collect();
    let mut current_class: Option<(String, usize)> = None;
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            i += 1;
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if let Some((_, c_ind)) = current_class {
            if indent <= c_ind && !trimmed.starts_with("def ") {
                current_class = None;
            }
        }

        if let Some(rest) = trimmed.strip_prefix("class ") {
            let name = take_ident(rest);
            if !name.is_empty() {
                current_class = Some((name.clone(), indent));
                let sig = collapse_ws(trimmed.trim_end_matches(':'));
                push_symbol(
                    out,
                    module_tag,
                    rel_file,
                    "class",
                    name.clone(),
                    name,
                    sig,
                    String::new(),
                    String::new(),
                    !trimmed.starts_with("class _"),
                );
            }
            i += 1;
            continue;
        }

        if let Some(rest) = trimmed
            .strip_prefix("def ")
            .or_else(|| trimmed.strip_prefix("async def "))
        {
            let name = take_ident(rest);
            if !name.is_empty() {
                let mut end = i + 1;
                let mut body = String::new();
                while end < lines.len() {
                    let l2 = lines[end];
                    let t2 = l2.trim();
                    if !t2.is_empty() && !t2.starts_with('#') && (l2.len() - l2.trim_start().len()) <= indent {
                        break;
                    }
                    body.push_str(l2);
                    body.push('\n');
                    end += 1;
                }
                let qual = if let Some((ref cls, c_ind)) = current_class {
                    if indent > c_ind {
                        format!("{cls}.{name}")
                    } else {
                        name.clone()
                    }
                } else {
                    name.clone()
                };
                let sig = collapse_ws(trimmed.trim_end_matches(':'));
                push_symbol(
                    out,
                    module_tag,
                    rel_file,
                    "fn",
                    qual,
                    name.clone(),
                    sig,
                    String::new(),
                    body,
                    !name.starts_with('_'),
                );
                i = end;
                continue;
            }
        }
        i += 1;
    }
}

fn extract_c_like_symbols(
    src: &str,
    rel_file: &str,
    module_tag: &str,
    _ext: &str,
    out: &mut Vec<CodeSymbol>,
) {
    let lines: Vec<&str> = src.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        let clean = trimmed
            .strip_prefix("export ")
            .unwrap_or(trimmed)
            .strip_prefix("default ")
            .unwrap_or(trimmed)
            .strip_prefix("async ")
            .unwrap_or(trimmed);
        for (kw, kind) in [
            ("function ", "fn"),
            ("func ", "fn"),
            ("class ", "class"),
            ("interface ", "interface"),
            ("type ", "type"),
        ] {
            if let Some(rest) = clean.strip_prefix(kw) {
                let target = if kw == "func " && rest.starts_with('(') {
                    rest.find(')').map(|p| rest[p + 1..].trim()).unwrap_or(rest)
                } else {
                    rest
                };
                let name = take_ident(target);
                if !name.is_empty() {
                    let (block_text, end_line) = collect_braced_item(&lines, i);
                    let sig = collapse_ws(block_text.split('{').next().unwrap_or(trimmed));
                    push_symbol(
                        out,
                        module_tag,
                        rel_file,
                        kind,
                        name.clone(),
                        name,
                        sig,
                        String::new(),
                        block_text,
                        trimmed.starts_with("export ") || kw == "func ",
                    );
                    i = end_line;
                    break;
                }
            }
        }
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn push_symbol(
    out: &mut Vec<CodeSymbol>,
    module_tag: &str,
    rel_file: &str,
    kind: &'static str,
    qual_name: String,
    short_name: String,
    signature: String,
    doc_summary: String,
    raw_body: String,
    is_pub: bool,
) {
    let mut hash: u32 = 0x811c_9dc5;
    for &b in format!("{rel_file}:{qual_name}").as_bytes() {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    let slug: String = qual_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .split('-')
        .filter(|s| !s.is_empty())
        .take(3)
        .collect::<Vec<_>>()
        .join("-");
    let mod_short = module_tag.trim_start_matches("code:");
    let id = format!("code-{mod_short}-{slug}-{:04x}", hash & 0xffff);

    out.push(CodeSymbol {
        id,
        module_tag: module_tag.to_string(),
        rel_file: rel_file.to_string(),
        kind,
        qual_name,
        short_name,
        signature,
        doc_summary,
        raw_body,
        is_pub,
        callees: Vec::new(),
    });
}

fn collect_braced_item(lines: &[&str], start: usize) -> (String, usize) {
    let mut buf = String::new();
    let mut depth: i32 = 0;
    let mut saw_open = false;
    let mut idx = start;
    while idx < lines.len() {
        let ln = lines[idx];
        buf.push_str(ln);
        buf.push('\n');
        let d = brace_delta(ln);
        if ln.contains('{') {
            saw_open = true;
        }
        depth += d;
        if saw_open && depth <= 0 {
            return (buf, idx);
        }
        if !saw_open && ln.trim_end().ends_with(';') {
            return (buf, idx);
        }
        idx += 1;
    }
    (buf, lines.len().saturating_sub(1))
}

fn summarize_rust_type_decl(block: &str) -> String {
    let mut parts = Vec::new();
    let mut header = String::new();
    let mut in_body = false;
    for raw in block.lines() {
        let t = raw.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with("#[") {
            continue;
        }
        let no_comment = t.split("//").next().unwrap_or(t).trim();
        if !in_body {
            if let Some(pos) = no_comment.find('{') {
                header.push(' ');
                header.push_str(no_comment[..pos].trim());
                in_body = true;
                let after = no_comment[pos + 1..].trim().trim_end_matches('}').trim();
                if !after.is_empty() {
                    parts.push(after.to_string());
                }
            } else {
                header.push(' ');
                header.push_str(no_comment);
            }
        } else if no_comment != "}" {
            let clean = no_comment.trim_end_matches(',').trim();
            if !clean.is_empty() && parts.len() < 10 {
                parts.push(clean.to_string());
            }
        }
    }
    let h = collapse_ws(&header);
    if parts.is_empty() {
        h.trim_end_matches(';').to_string()
    } else {
        format!("{h} {{ {} }}", parts.join(", "))
    }
}

fn strip_rust_vis(s: &str) -> &str {
    if let Some(r) = s.strip_prefix("pub(crate) ") {
        r.trim_start()
    } else if let Some(r) = s.strip_prefix("pub(super) ") {
        r.trim_start()
    } else if let Some(r) = s.strip_prefix("pub ") {
        r.trim_start()
    } else {
        s
    }
}

fn parse_rust_impl_target(line: &str) -> Option<String> {
    let before_brace = line.split('{').next()?.trim();
    let mut rest = before_brace.strip_prefix("impl")?.trim();
    if rest.starts_with('<') {
        let close = rest.find('>')?;
        rest = rest[close + 1..].trim();
    }
    let ident = take_ident(rest);
    if ident.is_empty() {
        None
    } else {
        Some(ident)
    }
}

fn brace_delta(line: &str) -> i32 {
    let code = line.split("//").next().unwrap_or(line);
    let mut d = 0i32;
    for ch in code.chars() {
        if ch == '{' {
            d += 1;
        } else if ch == '}' {
            d -= 1;
        }
    }
    d
}

fn strip_line_comments(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ln in s.lines() {
        let code = ln.split("//").next().unwrap_or(ln);
        out.push_str(code);
        out.push('\n');
    }
    out
}

fn collect_identifier_set(s: &str) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_ascii_alphabetic() || chars[i] == '_' {
            let st = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            if i - st >= 3 {
                set.insert(chars[st..i].iter().collect());
            }
        } else {
            i += 1;
        }
    }
    set
}

fn take_ident(s: &str) -> String {
    s.chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect()
}

fn is_ident(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_rust_symbols_and_call_graph() {
        let tmp = std::env::temp_dir().join(format!("babelea_code_ast_{}", std::process::id()));
        let src_dir = tmp.join("src");
        let mem_dir = tmp.join("mem");
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&src_dir).unwrap();

        fs::write(
            src_dir.join("engine.rs"),
            r#"
/// Fast state container.
pub struct EngineState {
    pub count: usize,
}

impl EngineState {
    /// Steps the engine forward.
    pub fn step_forward(&mut self, delta: usize) -> usize {
        compute_kernel(self.count, delta)
    }
}

pub fn compute_kernel(a: usize, b: usize) -> usize {
    a + b
}
"#,
        )
        .unwrap();

        let rep = ingest_codebase_to_repo(&mem_dir, &src_dir, "2026-12-15").unwrap();
        assert_eq!(rep.files_scanned, 1);
        assert_eq!(rep.symbols_extracted, 3);
        assert!(rep.call_edges_linked >= 1);

        let entries = load_memory_repo(&mem_dir).unwrap();
        let step_entry = entries
            .iter()
            .find(|e| e.body.contains("EngineState::step_forward"))
            .unwrap();
        assert_eq!(step_entry.subject, "code:engine");
        assert!(
            step_entry.body.contains("calls: compute_kernel"),
            "unexpected body: {}",
            step_entry.body
        );
        assert!(!step_entry.related.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }
}
