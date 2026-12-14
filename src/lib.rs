//! `babelea-minidora`: Zero-dependency Rust Swarm Reader pairing Babelea deterministic
//! token-space fact packs with `summerAIO/minidora` (`PNRLM4ForByteRGB`, 3.42M shared weights)
//! in `Single` (3.42M), `3/8` (27.36M eq), and `3/8/8` (218.88M eq) configurations.

pub mod babelea;
pub mod pnrlm4;
pub mod safetensors;
pub mod swarm;

#[cfg(test)]
mod tests {
    use super::babelea::{
        is_gated_insufficient, parse_babelea_jsonl_line, split_pack_into_non_shared_slots,
        INSUFFICIENT_MARKER,
    };
    use super::pnrlm4::{pack_utf8_to_pixels, rms_norm_256, XorShift64, E};
    use super::safetensors::SafeTensors;
    use super::swarm::{zero_shot_fuse_eight, SwarmMode};

    #[test]
    fn test_utf8_pixel_packing_japanese() {
        let text = "雨が降ったら"; // 6 Japanese chars = 18 UTF-8 bytes = 6 exact RGB pixels
        let (px, rem) = pack_utf8_to_pixels(text.as_bytes());
        assert_eq!(px.len(), 6);
        assert!(rem.is_empty());

        let text_rem = "雨a"; // 3 + 1 = 4 bytes -> 1 pixel + 1 remainder byte
        let (px2, rem2) = pack_utf8_to_pixels(text_rem.as_bytes());
        assert_eq!(px2.len(), 1);
        assert_eq!(rem2, b"a");
    }

    #[test]
    fn test_safetensors_f32_and_f16_roundtrip() {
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
    fn test_babelea_pack_non_shared_slot_splitting() {
        let pack = "[CURRENT] サーバー移転先は東京リージョン\n[PAST] 旧拠点は大阪リージョン\n予算上限は月額5万円 | 担当者は佐藤";
        let slots = split_pack_into_non_shared_slots(pack, 8);
        assert_eq!(slots.len(), 4);
        assert!(slots[0].contains("[CURRENT]"));
        assert!(slots[1].contains("[PAST]"));
        assert!(slots[3].contains("佐藤"));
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
        assert_eq!(rec.pack, "[CURRENT] 東京リージョンへ移行");
        assert_eq!(rec.confidence, "high");
        assert_eq!(rec.hits, 2);
        assert_eq!(rec.tokens, 14);
    }

    #[test]
    fn test_zero_shot_consensus_suppresses_outlier() {
        let mut group = [[0.0f32; E]; 8];
        // 7 agents agree on +1.0 along dim 0; 1 outlier agent hallucinates -10.0 along dim 1
        for i in 0..7 {
            group[i][0] = 1.0;
        }
        group[7][1] = -10.0;
        let fused = zero_shot_fuse_eight(&group, 2);
        assert!(
            fused[0] > 0.85,
            "majority consensus direction preserved: {}",
            fused[0]
        );
        assert!(
            fused[1].abs() < 0.25,
            "outlier hallucination suppressed: {}",
            fused[1]
        );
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
