//! Babelea — a knowledge layer one level above RAG.
//!
//! Pipeline stages, core types, and contracts from SPEC.md (v0.2).
//! Write time: sentence atomization, normalization, date resolution,
//! rule-based entity typing, and automatic supersession. Query time:
//! deterministic surprisal retrieval, bridge expansion, submodular
//! packing, and canonical serialization, all in token space. The
//! reader is a replaceable component behind the [`reader::Reader`]
//! trait.

pub mod atomize;
pub mod babelea;
pub mod code_ast;
pub mod engram;
pub mod exoskeleton;
pub mod pnrlm4;
pub mod safetensors;
pub mod stigmergy;
pub mod swarm;
pub mod vocab_layer;
pub mod bpack;
pub mod code;
pub mod derive;
pub mod entities;
pub mod fact;
pub mod federated;
pub mod index;
pub mod ingest;
pub mod memory;
pub mod neveremem;
pub mod normalize;
pub mod overlay;
pub mod pack;
pub mod reader;
pub mod reasoning;
pub mod repack;
pub mod resolve;
pub mod retrieve;
pub mod serialize;
pub mod serve;
pub mod store;
pub mod text_norm;
pub mod tokenizer;
pub mod tune;

use fact::TokenId;
use index::Index;
use pack::{pack as run_pack, Pack, PackConfig};
use reader::Reader;
use retrieve::candidates_for_query;
use serialize::{serialize, serialize_with_titles};
use store::Store;
use tokenizer::Tokenizer;

/// End-to-end query: retrieve -> bridge-expand -> pack -> serialize ->
/// reader. The store snapshot is pinned at entry; if the store changes
/// mid-query the answer is still computed against the pinned version's
/// data, because facts are read through values already selected.
pub fn answer_query<R: Reader, T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    reader: &R,
    query_text: &str,
    cfg: &PackConfig,
) -> String {
    let _snapshot = store.snapshot();
    let query_tokens: Vec<TokenId> = tokenizer.encode_text(query_text);

    // Anchor-weighted seeds plus specificity-scored bridge facts
    // (SPEC §12.5), the shared candidate pipeline.
    let (scored, _seeds) = candidates_for_query(store, index, tokenizer, query_text, &[], 64);

    let packed: Pack = run_pack(store, index, tokenizer, &query_tokens, &scored, cfg);
    let tokens = if cfg.serialize_fact_titles {
        serialize_with_titles(store, &packed, tokenizer.delimiter(), tokenizer)
    } else {
        serialize(store, &packed, tokenizer.delimiter())
    };
    reader.answer(&query_tokens, &tokens)
}

#[cfg(test)]
mod minidora_tests {
    use super::babelea::{
        is_gated_insufficient, parse_babelea_jsonl_line, split_pack_into_non_shared_slots,
        INSUFFICIENT_MARKER,
    };
    use super::exoskeleton::{
        extract_content_units, extract_topic_prefix, grounded_answer_f1, parse_qa_bench_line,
        MinidoraExoskeleton, MinidoraTuningProfile, SlotRole, StyleRegister,
    };
    use super::neveremem::{
        days_to_iso, estimate_o200k_tokens, inject_within_budget, parse_entry_markdown,
        parse_iso_days, Depth, EntryType, InjectionPack, DEFAULT_NEVEREMEM_BUDGET,
    };
    use super::pnrlm4::{
        align_utf8_rgb3, decode_valid_utf8_prefix, pack_aligned_rgb3, pack_utf8_to_pixels,
        rms_norm_256, Pnrlm4Block, Pnrlm4Model, WeightBuf, XorShift64, E, HD, MF, NH, NL, RK, V,
    };
    use super::safetensors::SafeTensors;
    use super::swarm::{
        agent_noise_schedule, assign_agent_cohort, balanced_cluster_ranges,
        linear_time_cosine_centrality, zero_shot_fuse_slice, RlConsensusMixer, SwarmConfig,
        SwarmEngine, SwarmTopology,
    };
    use std::path::Path;

    fn dummy_frozen_minidora() -> Pnrlm4Model {
        let mut blocks_vec = Vec::with_capacity(NL);
        for l in 0..NL {
            let mut a = [0.22f32; E];
            for d in 0..6 {
                a[d + l] = 0.985;
            }
            blocks_vec.push(Pnrlm4Block {
                a,
                n1: [1.0; E],
                n2: [1.0; E],
                wi: WeightBuf::F32(vec![0.01; E * E]),
                wo: WeightBuf::F32(vec![0.01; E * E]),
                u_kern: vec![0.01; NH * RK * HD],
                w_kern: vec![0.01; NH * RK * HD],
                wgu: WeightBuf::F32(vec![0.01; 2 * MF * E]),
                wd: WeightBuf::F32(vec![0.01; E * MF]),
            });
        }
        Pnrlm4Model {
            e0: vec![0.02; V * E],
            e1: vec![0.02; V * E],
            e2: vec![0.02; V * E],
            blocks: blocks_vec.try_into().unwrap(),
            nf: [1.0; E],
            gla_adapter: None,
            cr: vec![0.01; V * E],
            cg: vec![0.01; V * E],
            wr: vec![0.01; V * E],
            br: [0.0; V],
            wg: vec![0.01; V * E],
            bg: [0.0; V],
            wb: vec![0.01; V * E],
            bb: [0.0; V],
        }
    }

    #[test]
    fn test_utf8_pixel_packing_and_lossless_rgb3_alignment() {
        let text = "雨が降ったら";
        let (px, rem) = pack_utf8_to_pixels(text.as_bytes());
        assert_eq!(px.len(), 6);
        assert!(rem.is_empty());

        let mixed = "入館料は8ドルである。";
        assert_ne!(mixed.len() % 3, 0);
        let aligned = align_utf8_rgb3(mixed.as_bytes());
        assert_eq!(aligned.len() % 3, 0);
        let recovered = std::str::from_utf8(&aligned).unwrap().trim_end();
        assert_eq!(recovered, mixed);
        assert_eq!(pack_aligned_rgb3(mixed).len() * 3, aligned.len());

        let full = "東京".as_bytes();
        let chopped = &full[..5];
        assert_eq!(decode_valid_utf8_prefix(chopped), "東");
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

        assert!(pack.used_tokens <= DEFAULT_NEVEREMEM_BUDGET);
        assert_eq!(
            pack.core_fused,
            "私は落ち着いた口調で話す。舞台は愛知県の豊田である。"
        );
        let prose = pack.to_unlabeled_prose();
        assert!(!prose.contains("記憶:"));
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
        let pack = "[CURRENT] サーバー移転先は東京リージョン\n[PAST] 旧拠点は大阪リージョン\n予算上限は月額5万円 | 担当者は佐藤";
        let slots = split_pack_into_non_shared_slots(pack, 16);
        assert_eq!(slots.len(), 4);
        for s in &slots {
            assert!(!s.contains("[CURRENT]"));
            assert!(!s.contains("根拠:"));
        }
    }

    #[test]
    fn test_babelea_pack_preserves_text_without_search_terms() {
        let slots = split_pack_into_non_shared_slots("おはよう\nこんにちは\nおはよう", 8);
        assert_eq!(slots, vec!["おはよう\n", "こんにちは\n"]);
    }

    #[test]
    fn test_u4_insufficient_gate_and_jsonl() {
        assert!(is_gated_insufficient(INSUFFICIENT_MARKER, "high"));
        let line = r#"{"id":"q-1","query":"Q","pack":"P","tokens":5,"hits":1,"confidence":"high","answer":"A","abstain":false}"#;
        let rec = parse_babelea_jsonl_line(line).unwrap();
        assert_eq!(rec.id, "q-1");
        assert_eq!(rec.answer, "A");
        assert!(!rec.abstain);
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
                assert!((fast[i] - exact).abs() < 1e-5);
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
        assert_eq!(SwarmTopology::parse("3/8/8").unwrap().num_agents(), 64);

        let ranges = balanced_cluster_ranges(17, 8);
        let sizes: Vec<usize> = ranges.iter().map(|(s, e)| e - s).collect();
        assert_eq!(sizes, vec![5, 6, 6]);

        let mixer = RlConsensusMixer {
            w_score: vec![0.01; E],
            w_gate: vec![0.0; E * E],
            w_msg: vec![0.0; E * E],
            temperature: 4.0,
        };
        for m in [1usize, 3, 19, 100] {
            let mut group = vec![[0.0f32; E]; m];
            for item in &mut group {
                item[0] = 1.0;
            }
            if m >= 5 {
                group[m - 1][0] = 0.0;
                group[m - 1][1] = -10.0;
            }
            let z_out = zero_shot_fuse_slice(&group, 2);
            let rl_out = mixer.fuse_slice(&group, 2);
            assert!(z_out[0] > 0.80);
            assert!(rl_out[0] > 0.80);
        }
    }

    #[test]
    fn test_cohort_assignment_and_anchor_noise_schedule() {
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
    fn test_exoskeleton_tone_separation_temporal_polarity_and_arbitrary_n() {
        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let profile = MinidoraTuningProfile::default();
        let json = profile.to_json_pretty();
        assert_eq!(MinidoraTuningProfile::from_json_str(&json).unwrap(), profile);

        let exo = MinidoraExoskeleton::new(&engine, profile);
        assert_eq!(exo.slow_channel_count(), 24);

        let inj = InjectionPack {
            core_fused: "私は簡潔で落ち着いた丁寧な日本語で話す。舞台は愛知県の豊田である。".into(),
            items: vec![
                "玄関の傘立てに青い折りたたみ傘を常備している。".into(),
                "雨の日の外出の話題が出たら折りたたみ傘を持っていくよう気にかけるつもりだ。".into(),
            ],
            typed_items: vec![
                (
                    "玄関の傘立てに青い折りたたみ傘を常備している。".into(),
                    EntryType::Fact,
                ),
                (
                    "雨の日の外出の話題が出たら折りたたみ傘を持っていくよう気にかけるつもりだ。".into(),
                    EntryType::Intention,
                ),
            ],
            settled_flags: vec![false, false],
            used_tokens: 80,
            selected_ids: vec!["c1".into(), "f1".into(), "i1".into()],
        };
        let compiled = exo.compile_from_injection(&inj, "雨が降ったらどうする？");
        assert_eq!(compiled.style, StyleRegister::PoliteJa);
        assert!(!compiled
            .slots
            .iter()
            .any(|s| s.text.contains("日本語で話す")));
        assert!(compiled
            .slots
            .iter()
            .any(|s| s.role == SlotRole::Intention));

        let cfg = SwarmConfig {
            topology: SwarmTopology::parse("17").unwrap(),
            ..Default::default()
        };

        let loc_ans = exo.answer_injection("傘はどこにありますか？", &inj, &cfg);
        assert!(
            loc_ans.answer.contains("玄関の傘立て"),
            "got: {}",
            loc_ans.answer
        );

        let pack = "[CURRENT] 本番環境は東京リージョンで稼働している。<|endoftext|>[PAST] 旧環境は大阪リージョンだった。";
        let curr_ans = exo.answer_raw_pack("本番環境はどこで動いていますか？", pack, "high", 100, &cfg);
        assert!(!curr_ans.gated);
        assert!(
            curr_ans.answer.contains("東京リージョン"),
            "got: {}",
            curr_ans.answer
        );

        let past_ans = exo.answer_raw_pack("旧環境はどこでしたか？", pack, "high", 100, &cfg);
        assert!(!past_ans.gated);
        assert!(
            past_ans.answer.contains("大阪リージョン"),
            "got: {}",
            past_ans.answer
        );

        let u4_out = exo.answer_raw_pack("火星の重力加速度はいくつですか？", pack, "high", 100, &cfg);
        assert!(u4_out.gated);
    }

    #[test]
    fn test_topic_prefix_and_bench_metrics() {
        assert_eq!(
            extract_topic_prefix("本番環境はどこで動いていますか？"),
            "本番環境は"
        );
        assert_eq!(
            extract_topic_prefix("博物館の入館料はいくらですか？"),
            "博物館の入館料は"
        );
        let units = extract_content_units("雨が降ったらどうする？");
        assert!(units.contains(&"雨".to_string()));
        assert!(
            grounded_answer_f1(
                "本番環境は東京リージョンです。",
                "本番環境は東京リージョンで稼働しています。"
            ) > 0.65
        );

        let case = parse_qa_bench_line(
            r#"{"id":"b1","query":"Q","pack":"P","answer":"A","abstain":false}"#,
        )
        .unwrap();
        assert_eq!(case.gold_answer, "A");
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

    #[test]
    fn test_hybrid_fusion_attribute_u4_gate_and_ingest_e2e() {
        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let exo = MinidoraExoskeleton::new_hybrid(&engine, MinidoraTuningProfile::default());
        let cfg = SwarmConfig::default();

        // Entity-shared missing-attribute U4 trap: shares "本番環境" & "東京リージョン",
        // but asks for monthly cost (price/digit) absent from the pack.
        let pack = "本番環境は東京リージョンで稼働している。";
        let trap = exo.answer_raw_pack("本番環境の月額コストはいくらですか？", pack, "high", 100, &cfg);
        assert!(trap.gated, "expected U4 abstention on missing price attribute, got: {}", trap.answer);

        // E2E write-time ingest -> temporal supersession -> hybrid answer
        let tmp = std::env::temp_dir().join(format!("babelea_hybrid_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let opts1 = super::neveremem::IngestOptions {
            today_iso: "2026-12-10".into(),
            ..Default::default()
        };
        super::neveremem::ingest_raw_text_to_repo(
            &tmp,
            "私は丁寧な日本語で話す。本番環境は大阪リージョンで稼働している。",
            &opts1,
        )
        .unwrap();

        let opts2 = super::neveremem::IngestOptions {
            today_iso: "2026-12-14".into(),
            ..Default::default()
        };
        let rep2 = super::neveremem::ingest_raw_text_to_repo(
            &tmp,
            "昨日、本番環境は東京リージョンへ移行した。",
            &opts2,
        )
        .unwrap();
        assert_eq!(rep2.superseded_ids.len(), 1);

        let entries = super::neveremem::load_memory_repo(&tmp).unwrap();
        let inj = inject_within_budget(&entries, "本番環境はどこですか？", 100, Some("2026-12-14"), None);
        let ans = exo.answer_injection("本番環境はどこですか？", &inj, &cfg);
        assert!(!ans.gated);
        assert!(ans.answer.contains("東京リージョン"), "got: {}", ans.answer);
        let past_inj = inject_within_budget(&entries, "以前の本番環境はどこでしたか？", 100, Some("2026-12-14"), None);
        let past_ans = exo.answer_injection("以前の本番環境はどこでしたか？", &past_inj, &cfg);
        assert!(past_ans.answer.contains("大阪リージョン"), "got past: {}", past_ans.answer);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_v050_zero_training_xscript_multihop_symbolic_and_multiclause() {
        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let exo = MinidoraExoskeleton::new_hybrid(&engine, MinidoraTuningProfile::default());
        let cfg = SwarmConfig::default();

        // 1. Cross-script Katakana <-> English without dictionary
        let xs = exo.answer_raw_pack(
            "キャッシュの有効期間は何秒ですか？",
            "Auth tokens expire after 24 hours.<|endoftext|>User profile cache expires in 300 seconds.",
            "high",
            100,
            &cfg,
        );
        assert!(!xs.gated);
        assert!(xs.answer.contains("300 seconds"), "got: {}", xs.answer);

        // 2. 3-hop directional chain (S1 -> S2 -> S3) + missing possessive attribute U4 trap
        let hop3 = exo.answer_raw_pack(
            "バッチ処理ワーカーのGPU構成は何ですか？",
            "バッチ処理ワーカーはクラスタ k8s-batch-east で動いている。\nk8s-batch-east はノードプール pool-g5 に属している。\npool-g5 のGPU構成は NVIDIA A10G である。\npool-c6 の構成は CPU 専用である。",
            "high",
            100,
            &cfg,
        );
        assert!(!hop3.gated);
        assert!(hop3.answer.contains("NVIDIA A10G"), "got: {}", hop3.answer);

        let hop_u4 = exo.answer_raw_pack(
            "決済APIの担当者の自宅住所はどこですか？",
            "決済APIの担当者は高橋である。\n高橋の内線番号は4512番である。",
            "high",
            100,
            &cfg,
        );
        assert!(hop_u4.gated, "expected possessive U4 abstention, got: {}", hop_u4.answer);

        // 3. Symbolic day-delta & coordinated multi-clause synthesis
        let calc = exo.answer_raw_pack(
            "設計開始からリリース完了まで何日間かかりましたか？",
            "2026-12-02に設計を開始した。\n2026-12-14にリリースが完了した。",
            "high",
            100,
            &cfg,
        );
        assert!(calc.answer.contains("12日間"), "got: {}", calc.answer);

        let multi = exo.answer_raw_pack(
            "白波会館の開館時間と休館日を教えてください。",
            "白波会館の開館時間は午前9時から午後5時までである。\n駐車場は南側にある。\n白波会館の休館日は毎週月曜日である。",
            "high",
            100,
            &cfg,
        );
        assert!(
            multi.answer.contains("午前9時") && multi.answer.contains("毎週月曜日") && !multi.answer.contains("南側"),
            "got: {}",
            multi.answer
        );
    }

    #[test]
    fn test_v060_dual_8m_gla_comm_model_superposition_and_hybrid_qa() {
        use super::engram::build_aligned_assistant_prompt_for_model;
        use super::pnrlm4::{GlaAdapterBlock, GlaCommAdapter, AF_CONV_K, AF_MLP};

        let mut model = dummy_frozen_minidora();
        assert_eq!(model.param_count(), 3_420_160);
        assert_eq!(model.state_bytes_per_agent(), 4_096);

        let af_blocks: Vec<GlaAdapterBlock> = (0..4)
            .map(|_| GlaAdapterBlock {
                norm_conv_w: [1.0; E],
                norm_conv_b: [0.0; E],
                conv_w: vec![0.01; E * AF_CONV_K],
                conv_b: [0.0; E],
                conv_gate_w: WeightBuf::F32(vec![0.01; E * E]),
                conv_gate_b: [0.0; E],
                norm_mix_w: [1.0; E],
                norm_mix_b: [0.0; E],
                qkvg_w: WeightBuf::F32(vec![0.01; 4 * E * E]),
                decay_proj_w: vec![0.01; NH * E],
                decay_proj_b: [0.0; NH],
                proj_w: WeightBuf::F32(vec![0.01; E * E]),
                norm_mlp_w: [1.0; E],
                norm_mlp_b: [0.0; E],
                w_gate_w: WeightBuf::F32(vec![0.01; AF_MLP * E]),
                w_gate_b: vec![0.0; AF_MLP],
                w_up_w: WeightBuf::F32(vec![0.01; AF_MLP * E]),
                w_up_b: vec![0.0; AF_MLP],
                w_down_w: WeightBuf::F32(vec![0.01; E * AF_MLP]),
                w_down_b: [0.0; E],
            })
            .collect();
        model.gla_adapter = Some(GlaCommAdapter {
            blocks: af_blocks,
            router_logits: vec![0.0, 0.0, 0.0, 3.0],
            router_weights: vec![0.0429, 0.0429, 0.0429, 0.8713],
            router_norm_w: [1.0; E],
            router_norm_b: [0.0; E],
        });

        assert!(model.has_gla_adapter());
        assert_eq!(model.arch_name(), "MiniDoraGLACommModel");
        assert_eq!(model.param_count(), 8_172_068);
        assert_eq!(model.state_bytes_per_agent(), 159_744); // 156 KiB

        let p_json = build_aligned_assistant_prompt_for_model(&model, "こんにちは");
        assert_eq!(p_json.len() % 3, 0);
        assert!(p_json.starts_with("{\"user\": \"こんにちは\","));
        assert!(p_json.ends_with("\"assistant\": \""));

        let engine = SwarmEngine::new(&model, None);
        let exo = MinidoraExoskeleton::new_hybrid(&engine, MinidoraTuningProfile::default());
        let cfg = SwarmConfig {
            topology: SwarmTopology::parse("7").unwrap(),
            ..Default::default()
        };

        let ans = exo.answer_raw_pack(
            "本番環境はどこで動いていますか？",
            "[PAST] 旧本番環境は大阪リージョンだった。<|endoftext|>[CURRENT] 本番環境は東京リージョンで稼働している。",
            "high",
            100,
            &cfg,
        );
        assert!(!ans.gated);
        assert!(ans.answer.contains("東京リージョン"), "got: {}", ans.answer);
    }

    #[test]
    fn test_babelea_v020_passthrough_and_slots_jsonl_bridge() {
        use super::babelea::{answer_babelea_record_with_profile, parse_babelea_jsonl_line};
        let pt_line = r#"{"id":"c1","query":"こんにちは、元気ですか？","passthrough":true,"pack":"","tokens":0,"hits":0,"confidence":"insufficient","coverage":0.000,"latency_us":42,"abstain":false,"abstain_reason":null,"synthesized":null}"#;
        let rec = parse_babelea_jsonl_line(pt_line).unwrap();
        assert!(rec.passthrough);
        assert!(!rec.is_gated(), "passthrough=true must never trigger U4 abstention");

        let model = dummy_frozen_minidora();
        let engine = SwarmEngine::new(&model, None);
        let exo = MinidoraExoskeleton::new_hybrid(&engine, MinidoraTuningProfile::default());
        let cfg = SwarmConfig {
            max_pixels: 3,
            ..Default::default()
        };
        let (ans, gated, used_toks, _) =
            answer_babelea_record_with_profile(&exo, &rec.query, &rec, 100, &cfg);
        assert!(!gated);
        assert_eq!(used_toks, 0);
        assert_ne!(ans, super::babelea::DEFAULT_ABSTENTION_JA);

        let slots_line = r#"{"id":"c2","query":"決済DBは？","passthrough":false,"pack":"","slots":["決済DBはAegisDBです。","ポートは15432です。"],"tokens":18,"hits":2,"confidence":"high","coverage":0.850,"latency_us":120}"#;
        let rec2 = parse_babelea_jsonl_line(slots_line).unwrap();
        assert_eq!(rec2.slots.len(), 2);
        assert!(rec2.effective_pack().contains("<|endoftext|>"));
        assert!(!rec2.is_gated());
    }
}
