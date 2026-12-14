//! `babelea-minidora`: Zero-dependency Rust Swarm Reader supporting **arbitrary agent counts
//! (`N = 1 .. ∞`)**, powered by a built-in **Neveremem 100-token deterministic memory engine**
//! and `summerAIO/minidora` (`PNRLM4ForByteRGB`, 3,420,160 shared parameters).

pub mod babelea;
pub mod engram;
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
    use super::swarm::{
        agent_noise_schedule, assign_agent_cohort, balanced_cluster_ranges,
        linear_time_cosine_centrality, zero_shot_fuse_slice, RlConsensusMixer, SwarmTopology,
    };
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
        assert!(entry.body.contains("[2026-12-09]"));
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

        let pack = inject_within_budget(
            &entries,
            "京都旅行の宿はどこにする？",
            DEFAULT_NEVEREMEM_BUDGET,
            Some("2026-12-14"),
            None,
        );

        assert!(pack.used_tokens <= DEFAULT_NEVEREMEM_BUDGET);
        assert_eq!(
            pack.core_fused,
            "私は落ち着いた口調で話す。舞台は愛知県の豊田である。"
        );
        let prose = pack.to_unlabeled_prose();
        assert!(estimate_o200k_tokens(&prose) <= DEFAULT_NEVEREMEM_BUDGET);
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
        assert_eq!(pack.items.len(), 3);
    }

    #[test]
    fn test_iso_calendar_roundtrip() {
        let d = parse_iso_days("2026-12-14").unwrap();
        assert_eq!(days_to_iso(d), "2026-12-14");
        assert_eq!(days_to_iso(d - 1), "2026-12-13");
    }

    #[test]
    fn test_babelea_pack_unlabeled_slot_splitting_arbitrary_n() {
        let pack = "[CURRENT] A\n[CURRENT] B\n[CURRENT] C\n[CURRENT] D\n[CURRENT] E";
        let slots_3 = split_pack_into_non_shared_slots(pack, 3);
        assert_eq!(slots_3.len(), 3);
        let slots_50 = split_pack_into_non_shared_slots(pack, 50);
        assert_eq!(slots_50.len(), 5);
    }

    #[test]
    fn test_babelea_pack_preserves_text_without_search_terms() {
        let slots = split_pack_into_non_shared_slots("おはよう\nこんにちは\nおはよう", 8);
        assert_eq!(slots, vec!["おはよう\n", "こんにちは\n"]);
    }

    #[test]
    fn test_u4_insufficient_gate_and_jsonl() {
        assert!(is_gated_insufficient(INSUFFICIENT_MARKER, "high"));
        let line = r#"{"id":"q-1","query":"Q","pack":"P","tokens":5,"hits":1,"confidence":"high"}"#;
        let rec = parse_babelea_jsonl_line(line).unwrap();
        assert_eq!(rec.id, "q-1");
    }

    #[test]
    fn test_linear_time_centrality_matches_exact_quadratic_for_any_n() {
        let mut rng = XorShift64::new(1234);
        for n in [2usize, 5, 17, 73] {
            let mut vecs = vec![[0.0f32; E]; n];
            for v in &mut vecs {
                for x in v.iter_mut() {
                    *x = rng.next_f32() * 2.0 - 1.0;
                }
            }
            let mut fast = vec![0.0f32; n];
            linear_time_cosine_centrality(&vecs, &mut fast);

            // Brute-force O(N^2) pairwise cosine centrality
            let mut unit = vec![[0.0f32; E]; n];
            for i in 0..n {
                let norm = vecs[i].iter().map(|x| x * x).sum::<f32>().sqrt() + 1e-6;
                for d in 0..E {
                    unit[i][d] = vecs[i][d] / norm;
                }
            }
            for i in 0..n {
                let mut s = 0.0f32;
                for j in 0..n {
                    let dot: f32 = (0..E).map(|d| unit[i][d] * unit[j][d]).sum();
                    s += dot;
                }
                let exact = s / (n as f32);
                assert!(
                    (fast[i] - exact).abs() < 1e-5,
                    "N={n} i={i}: fast={} exact={exact}",
                    fast[i]
                );
            }
        }
    }

    #[test]
    fn test_arbitrary_swarm_topologies_and_balanced_prime_trees() {
        assert_eq!(SwarmTopology::parse("1").unwrap().num_agents(), 1);
        assert_eq!(SwarmTopology::parse("17").unwrap().num_agents(), 17);
        assert_eq!(SwarmTopology::parse("flat:100").unwrap().num_agents(), 100);
        assert_eq!(
            SwarmTopology::parse("auto:250:10").unwrap().num_agents(),
            250
        );
        assert_eq!(SwarmTopology::parse("12x5").unwrap().num_agents(), 60);
        assert_eq!(SwarmTopology::parse("4x4x4").unwrap().num_agents(), 64);
        assert_eq!(SwarmTopology::parse("3/8/8").unwrap().num_agents(), 64);

        // Prime N=17 with fanout=8 partitions into [6, 6, 5] (no 1-agent orphan!)
        let ranges = balanced_cluster_ranges(17, 8);
        let sizes: Vec<usize> = ranges.iter().map(|(s, e)| e - s).collect();
        assert_eq!(sizes, vec![5, 6, 6]);

        // Size-invariant RlConsensusMixer works on N=1, N=3, N=19, N=100
        let mixer = RlConsensusMixer {
            w_score: vec![0.01; E],
            w_gate: vec![0.0; E * E],
            w_msg: vec![0.0; E * E],
            temperature: 4.0,
        };
        for m in [1usize, 3, 19, 100] {
            let mut group = vec![[0.0f32; E]; m];
            for i in 0..m {
                group[i][0] = 1.0;
            }
            if m >= 5 {
                group[m - 1][0] = 0.0;
                group[m - 1][1] = -10.0; // outlier
            }
            let z_out = zero_shot_fuse_slice(&group, 2);
            let rl_out = mixer.fuse_slice(&group, 2);
            assert!(z_out[0] > 0.80);
            assert!(rl_out[0] > 0.80);
        }
    }

    #[test]
    fn test_cohort_assignment_and_anchor_noise_schedule() {
        // 19 agents across 4 memory slots: every slot gets 4-5 agents, and rank 0 of each slot has noise=0.0
        let mut anchors = 0;
        for ag in 0..19 {
            let (slot, rank, clen) = assign_agent_cohort(ag, 19, 4);
            assert!(slot < 4);
            assert!(clen >= 4);
            let n = agent_noise_schedule(ag, 19, 4, 0.04);
            if rank == 0 {
                assert_eq!(n, 0.0);
                anchors += 1;
            } else {
                assert!(n > 0.0);
            }
        }
        assert_eq!(anchors, 4);

        let w = [1.0f32; E];
        let x = [0.5f32; E];
        let mut out = [0.0f32; E];
        rms_norm_256(&x, &w, &mut out);
        let mean_sq: f32 = out.iter().map(|v| v * v).sum::<f32>() / (E as f32);
        assert!((mean_sq - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_babelea_endoftext_delimiter_and_rgb_alignment() {
        let bpack_out = "本番サーバーは東京へ移行した。<|endoftext|>旧サーバーは大阪であった。";
        let inj = super::neveremem::compress_raw_pack_to_budget(bpack_out, "本番サーバー", 100);
        assert_eq!(inj.items.len(), 2);
        assert!(!inj.items[0].contains("endoftext"));
        for q in ["雨が降ったら？", "APIのリージョンは？", "x"] {
            let p = super::engram::build_aligned_assistant_prompt(q);
            assert_eq!(p.len() % 3, 0);
        }
    }
}
