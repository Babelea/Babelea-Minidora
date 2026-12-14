//! `babelea-minidora`: Zero-dependency Rust Swarm Reader (`single` / `3/8` / `3/8/8`)
//! powered by a built-in **Neveremem 100-token deterministic memory engine** and
//! `summerAIO/minidora` (`PNRLM4ForByteRGB`, 3,420,160 shared parameters).

pub mod babelea;
pub mod neveremem;
pub mod pnrlm4;
pub mod safetensors;
pub mod swarm;

#[cfg(test)]
mod tests {
    use super::babelea::{
        is_gated_insufficient, parse_babelea_jsonl_line, split_pack_into_non_shared_slots,
        INSUFFICIENT_MARKER,
    };
    use super::neveremem::{
        days_to_iso, estimate_o200k_tokens, inject_within_budget, parse_entry_markdown,
        parse_iso_days, Depth, EntryType, DEFAULT_NEVEREMEM_BUDGET,
    };
    use super::pnrlm4::{pack_utf8_to_pixels, rms_norm_256, XorShift64, E};
    use super::safetensors::SafeTensors;
    use super::swarm::{zero_shot_fuse_eight, SwarmMode};
    use std::path::Path;

    #[test]
    fn test_utf8_pixel_packing_japanese() {
        let text = "雨が降ったら";
        let (px, rem) = pack_utf8_to_pixels(text.as_bytes());
        assert_eq!(px.len(), 6);
        assert!(rem.is_empty());

        let text_rem = "雨a";
        let (px2, rem2) = pack_utf8_to_pixels(text_rem.as_bytes());
        assert_eq!(px2.len(), 1);
        assert_eq!(rem2, b"a");
    }

    #[test]
    fn test_safetensors_f32_roundtrip() {
        let header = r#"{"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"__metadata__":{"format":"pt"}}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        for v in [1.5f32, -2.0, 3.25, 4.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let st = SafeTensors::from_bytes(&buf).expect("parse safetensors");
        assert_eq!(st.total_params(), 4);
        let t = st.require("a", &[2, 2]).expect("tensor a");
        assert_eq!(t, &[1.5, -2.0, 3.25, 4.0]);
    }

    #[test]
    fn test_neveremem_frontmatter_stripping_and_temporal_grounding() {
        let md = "\
---
id: trip-kyoto
type: episode
subject: counterpart
updated: 2026-12-10
event_date: 2026-12-10
salience: 4
status: active
related: [likes-spicy]
depth: surface
---

# 見出しは剥がされる
昨日京都の宿を予約した。
";
        let entry = parse_entry_markdown(md, Path::new("entries/trip-kyoto.md")).unwrap();
        assert_eq!(entry.id, "trip-kyoto");
        assert_eq!(entry.etype, EntryType::Episode);
        assert_eq!(entry.depth, Depth::Surface);
        assert!(!entry.body.contains("見出し"));
        assert!(!entry.body.contains("id:"));
        // Relative date `昨日` grounded additively against `2026-12-10` -> `[2026-12-09]`
        assert!(
            entry.body.contains("[2026-12-09]"),
            "unexpected body: {}",
            entry.body
        );
    }

    #[test]
    fn test_neveremem_strict_100_token_budget_and_core_fusion() {
        let core1 = parse_entry_markdown(
            "---\nid: c1\ntype: fact\nsubject: self\nupdated: 2026-12-14\nsalience: 5\nstatus: active\nrelated: []\ndepth: core\n---\n私は落ち着いた口調で話す。\n",
            Path::new("c1.md"),
        )
        .unwrap();
        let core2 = parse_entry_markdown(
            "---\nid: c2\ntype: fact\nsubject: self\nupdated: 2026-12-14\nsalience: 4\nstatus: active\nrelated: []\ndepth: core\n---\n舞台は愛知県の豊田である。\n",
            Path::new("c2.md"),
        )
        .unwrap();
        let mut entries = vec![core1, core2];
        for i in 0..12 {
            let md = format!(
                "---\nid: f{i}\ntype: fact\nsubject: counterpart\nupdated: 2026-12-14\nsalience: 3\nstatus: active\nrelated: []\n---\n京都旅行の第{i}候補として嵐山の温泉旅館を検討している。\n"
            );
            entries.push(parse_entry_markdown(&md, Path::new("f.md")).unwrap());
        }
        let intent = parse_entry_markdown(
            "---\nid: int1\ntype: intention\nsubject: self\nupdated: 2026-12-14\nsalience: 5\nstatus: active\nrelated: []\n---\n次に京都の話題が出たら嵐山の宿を提案するつもりだ。\n",
            Path::new("int1.md"),
        )
        .unwrap();
        entries.push(intent);

        let pack = inject_within_budget(
            &entries,
            "京都旅行の宿はどこにする？",
            DEFAULT_NEVEREMEM_BUDGET,
            Some("2026-12-14"),
            None,
        );

        assert!(
            pack.used_tokens <= DEFAULT_NEVEREMEM_BUDGET,
            "exceeded 100-tok budget: {}",
            pack.used_tokens
        );
        // Core entries fused seamlessly with no newline separator between them
        assert_eq!(
            pack.core_fused,
            "私は落ち着いた口調で話す。舞台は愛知県の豊田である。"
        );
        let prose = pack.to_unlabeled_prose();
        assert!(!prose.contains("記憶:"));
        assert!(!prose.contains("根拠:"));
        assert!(estimate_o200k_tokens(&prose) <= DEFAULT_NEVEREMEM_BUDGET);

        let slots = pack.to_non_shared_swarm_slots(8);
        assert!(!slots.is_empty() && slots.len() <= 8);
    }

    #[test]
    fn test_neveremem_digit_and_negation_conflict_not_deduped() {
        let e1 = parse_entry_markdown(
            "---\nid: p1\ntype: fact\nsubject: world\nupdated: 2026-12-14\nsalience: 4\nstatus: active\nrelated: []\n---\n博物館の入館料は4ドルである。\n",
            Path::new("p1.md"),
        )
        .unwrap();
        let e2 = parse_entry_markdown(
            "---\nid: p2\ntype: fact\nsubject: world\nupdated: 2026-12-14\nsalience: 4\nstatus: active\nrelated: []\n---\n博物館の入館料は8ドルである。\n",
            Path::new("p2.md"),
        )
        .unwrap();
        let e3 = parse_entry_markdown(
            "---\nid: p3\ntype: fact\nsubject: world\nupdated: 2026-12-14\nsalience: 4\nstatus: active\nrelated: []\n---\n博物館の入館料は無料ではない。\n",
            Path::new("p3.md"),
        )
        .unwrap();

        let pack = inject_within_budget(&[e1, e2, e3], "博物館の入館料", 100, None, None);
        assert_eq!(
            pack.items.len(),
            3,
            "conflicting digits/negations must survive dedup"
        );
    }

    #[test]
    fn test_iso_calendar_roundtrip() {
        let d = parse_iso_days("2026-12-14").unwrap();
        assert_eq!(days_to_iso(d), "2026-12-14");
        assert_eq!(days_to_iso(d - 1), "2026-12-13");
    }

    #[test]
    fn test_babelea_pack_unlabeled_100_tok_slot_splitting() {
        let pack = "[CURRENT] サーバー移転先は東京リージョン\n[PAST] 旧拠点は大阪リージョン\n予算上限は月額5万円 | 担当者は佐藤";
        let slots = split_pack_into_non_shared_slots(pack, 8);
        assert_eq!(slots.len(), 4);
        for s in &slots {
            assert!(!s.contains("[CURRENT]"));
            assert!(!s.contains("根拠:"));
        }
    }

    #[test]
    fn test_u4_insufficient_gate() {
        assert!(is_gated_insufficient(
            &format!("{INSUFFICIENT_MARKER}\nsome fallback"),
            "high"
        ));
        assert!(is_gated_insufficient("normal pack", "insufficient"));
        assert!(!is_gated_insufficient("[CURRENT] valid fact", "high"));
    }

    #[test]
    fn test_parse_babelea_pipe_jsonl() {
        let line = r#"{"id":"q-42","query":"移転先は？","pack":"[CURRENT] 東京リージョンへ移行","tokens":14,"hits":2,"confidence":"high","coverage":0.950,"latency_us":180}"#;
        let rec = parse_babelea_jsonl_line(line).expect("valid jsonl");
        assert_eq!(rec.id, "q-42");
        assert_eq!(rec.query, "移転先は？");
        assert_eq!(rec.hits, 2);
    }

    #[test]
    fn test_zero_shot_consensus_suppresses_outlier() {
        let mut group = [[0.0f32; E]; 8];
        for i in 0..7 {
            group[i][0] = 1.0;
        }
        group[7][1] = -10.0;
        let fused = zero_shot_fuse_eight(&group, 2);
        assert!(fused[0] > 0.85);
        assert!(fused[1].abs() < 0.25);
    }

    #[test]
    fn test_swarm_mode_parsing_and_norms() {
        assert_eq!(SwarmMode::parse("3/8").unwrap(), SwarmMode::Swarm3x8);
        assert_eq!(SwarmMode::parse("3/8/8").unwrap().num_agents(), 64);

        let mut rng = XorShift64::new(7);
        let mut x = [0.0f32; E];
        let w = [1.0f32; E];
        for v in &mut x {
            *v = rng.next_f32() * 2.0 - 1.0;
        }
        let mut out = [0.0f32; E];
        rms_norm_256(&x, &w, &mut out);
        let mean_sq: f32 = out.iter().map(|v| v * v).sum::<f32>() / (E as f32);
        assert!((mean_sq - 1.0).abs() < 1e-3);
    }
}
