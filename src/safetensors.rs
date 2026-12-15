//! Zero-dependency `.safetensors` parser & IEEE-754 FP16/BF16 codec supporting `F32`, `F16`
//! (with x86_64 `F16C` SIMD conversion and compact `u16` retention), and `BF16` tensors.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageDtype {
    F32,
    F16,
    BF16,
}

impl StorageDtype {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
        }
    }

    pub fn byte_width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorData {
    pub dtype: StorageDtype,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    /// Retained raw IEEE-754 binary16 words when the on-disk tensor was `F16`, enabling
    /// half-bandwidth in-memory `F16C + AVX2` matrix-vector execution without re-quantizing.
    pub raw_f16: Option<Vec<u16>>,
}

impl TensorData {
    pub fn numel(&self) -> usize {
        self.data.len()
    }
}

#[derive(Debug)]
pub struct SafeTensors {
    pub tensors: HashMap<String, TensorData>,
    pub file_bytes: usize,
}

impl SafeTensors {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes =
            fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 {
            return Err("safetensors file too short (< 8 bytes)".into());
        }
        let header_len = u64::from_le_bytes(
            bytes[0..8]
                .try_into()
                .map_err(|_| "invalid header length")?,
        ) as usize;
        let body_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| "header length overflow".to_string())?;
        if bytes.len() < body_offset {
            return Err("safetensors truncated inside header".into());
        }
        let header_str = std::str::from_utf8(&bytes[8..body_offset])
            .map_err(|e| format!("invalid UTF-8 header: {e}"))?;
        let entries = parse_safetensors_header(header_str)?;
        let body = &bytes[body_offset..];

        let mut tensors = HashMap::with_capacity(entries.len());
        for (name, meta) in entries {
            if meta.end > body.len() || meta.start > meta.end {
                return Err(format!("invalid data_offsets for tensor {name}"));
            }
            let raw = &body[meta.start..meta.end];
            let expected_elems: usize = meta.shape.iter().product();
            let (dtype, data, raw_f16) = match meta.dtype.as_str() {
                "F32" => {
                    if raw.len() != expected_elems * 4 {
                        return Err(format!(
                            "tensor {name} byte size mismatch: got {}, expected {}",
                            raw.len(),
                            expected_elems * 4
                        ));
                    }
                    let f32s = raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    (StorageDtype::F32, f32s, None)
                }
                "F16" => {
                    if raw.len() != expected_elems * 2 {
                        return Err(format!(
                            "tensor {name} F16 byte size mismatch: got {}, expected {}",
                            raw.len(),
                            expected_elems * 2
                        ));
                    }
                    let u16s: Vec<u16> = raw
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    let f32s = f16_slice_to_f32(&u16s);
                    (StorageDtype::F16, f32s, Some(u16s))
                }
                "BF16" => {
                    if raw.len() != expected_elems * 2 {
                        return Err(format!(
                            "tensor {name} BF16 byte size mismatch: got {}, expected {}",
                            raw.len(),
                            expected_elems * 2
                        ));
                    }
                    let f32s = raw
                        .chunks_exact(2)
                        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect();
                    (StorageDtype::BF16, f32s, None)
                }
                other => return Err(format!("unsupported dtype {other} for tensor {name}")),
            };
            tensors.insert(
                name,
                TensorData {
                    dtype,
                    shape: meta.shape,
                    data,
                    raw_f16,
                },
            );
        }
        Ok(Self {
            tensors,
            file_bytes: bytes.len(),
        })
    }

    pub fn require(&self, name: &str, expected_shape: &[usize]) -> Result<&[f32], String> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if t.shape != expected_shape {
            return Err(format!(
                "tensor '{name}' shape mismatch: got {:?}, expected {:?}",
                t.shape, expected_shape
            ));
        }
        Ok(&t.data)
    }

    /// Returns the original `F16` (`u16`) slice if `name` was stored on disk as `F16`.
    pub fn get_raw_f16(&self, name: &str, expected_shape: &[usize]) -> Result<Option<&[u16]>, String> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if t.shape != expected_shape {
            return Err(format!(
                "tensor '{name}' shape mismatch: got {:?}, expected {:?}",
                t.shape, expected_shape
            ));
        }
        Ok(t.raw_f16.as_deref())
    }

    pub fn total_params(&self) -> usize {
        self.tensors.values().map(|t| t.numel()).sum()
    }

    pub fn dtype_counts(&self) -> (usize, usize, usize) {
        let mut n_f32 = 0usize;
        let mut n_f16 = 0usize;
        let mut n_bf16 = 0usize;
        for t in self.tensors.values() {
            match t.dtype {
                StorageDtype::F32 => n_f32 += 1,
                StorageDtype::F16 => n_f16 += 1,
                StorageDtype::BF16 => n_bf16 += 1,
            }
        }
        (n_f32, n_f16, n_bf16)
    }

    pub fn dtype_summary(&self) -> String {
        let (n32, n16, nbf) = self.dtype_counts();
        let mut parts = Vec::new();
        if n16 > 0 {
            parts.push(format!("F16={n16}"));
        }
        if nbf > 0 {
            parts.push(format!("BF16={nbf}"));
        }
        if n32 > 0 {
            parts.push(format!("F32={n32}"));
        }
        parts.join(", ")
    }
}

#[derive(Debug)]
struct RawMeta {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let f_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127u32 - 14;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(f_bits)
}

/// IEEE-754 round-to-nearest-even `f32 -> f16` (`u16`) conversion.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant != 0 {
            return sign | 0x7e00;
        }
        return sign | 0x7c00;
    }

    let unbias = exp - 127 + 15;
    if unbias >= 0x1f {
        return sign | 0x7c00;
    }
    if unbias <= 0 {
        if unbias < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - unbias) as u32;
        let half_mant = (full_mant >> shift) as u16;
        let round_bit = (full_mant >> (shift - 1)) & 1;
        let sticky = full_mant & ((1u32 << (shift - 1)) - 1);
        let add = if round_bit != 0 && (sticky != 0 || (half_mant & 1) != 0) {
            1u16
        } else {
            0u16
        };
        return sign | (half_mant + add);
    }

    let half_exp = (unbias as u16) << 10;
    let half_mant = (mant >> 13) as u16;
    let round_bit = (mant >> 12) & 1;
    let sticky = mant & 0x0fff;
    let add = if round_bit != 0 && (sticky != 0 || (half_mant & 1) != 0) {
        1u16
    } else {
        0u16
    };
    sign.wrapping_add(half_exp + half_mant + add)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c", enable = "avx")]
unsafe fn f16_slice_to_f32_f16c(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let simd_end = (n / 8) * 8;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i < simd_end {
        let vh = _mm_loadu_si128(sp.add(i) as *const __m128i);
        let vf = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(dp.add(i), vf);
        i += 8;
    }
    while i < n {
        *dp.add(i) = f16_to_f32(*sp.add(i));
        i += 1;
    }
}

pub fn f16_slice_to_f32(src: &[u16]) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") && std::arch::is_x86_feature_detected!("avx") {
        unsafe { f16_slice_to_f32_f16c(src, &mut out) };
        return out;
    }
    for (d, &s) in out.iter_mut().zip(src.iter()) {
        *d = f16_to_f32(s);
    }
    out
}

pub fn f32_slice_to_f16(src: &[f32]) -> Vec<u16> {
    src.iter().map(|&v| f32_to_f16(v)).collect()
}

fn parse_safetensors_header(s: &str) -> Result<Vec<(String, RawMeta)>, String> {
    let bytes = s.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if i >= bytes.len() || bytes[i] != b'{' {
        return Err("expected '{' at start of safetensors header".into());
    }
    i += 1;
    let mut out = Vec::new();
    loop {
        i = skip_ws(bytes, i);
        if i >= bytes.len() {
            return Err("unexpected EOF in safetensors header".into());
        }
        if bytes[i] == b'}' {
            break;
        }
        let (key, next_i) = parse_str(bytes, i)?;
        i = skip_ws(bytes, next_i);
        if i >= bytes.len() || bytes[i] != b':' {
            return Err(format!("expected ':' after key {key}"));
        }
        i = skip_ws(bytes, i + 1);
        if key == "__metadata__" {
            i = skip_json_value(bytes, i)?;
        } else {
            let (meta, next_m) = parse_tensor_meta(bytes, i)?;
            out.push((key, meta));
            i = next_m;
        }
        i = skip_ws(bytes, i);
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
        }
    }
    Ok(out)
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn parse_str(b: &[u8], mut i: usize) -> Result<(String, usize), String> {
    if i >= b.len() || b[i] != b'"' {
        return Err("expected '\"'".into());
    }
    i += 1;
    let mut s = String::new();
    while i < b.len() {
        match b[i] {
            b'"' => return Ok((s, i + 1)),
            b'\\' => {
                i += 1;
                if i >= b.len() {
                    return Err("unterminated escape".into());
                }
                match b[i] {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    other => s.push(other as char),
                }
                i += 1;
            }
            _ => {
                let start = i;
                i += 1;
                while i < b.len() && b[i] != b'"' && b[i] != b'\\' {
                    i += 1;
                }
                let chunk = std::str::from_utf8(&b[start..i]).map_err(|e| e.to_string())?;
                s.push_str(chunk);
            }
        }
    }
    Err("unterminated string".into())
}

fn parse_usize(b: &[u8], mut i: usize) -> Result<(usize, usize), String> {
    i = skip_ws(b, i);
    let start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if start == i {
        return Err("expected integer".into());
    }
    let val = std::str::from_utf8(&b[start..i])
        .map_err(|e| e.to_string())?
        .parse::<usize>()
        .map_err(|e| e.to_string())?;
    Ok((val, i))
}

fn parse_usize_array(b: &[u8], mut i: usize) -> Result<(Vec<usize>, usize), String> {
    i = skip_ws(b, i);
    if i >= b.len() || b[i] != b'[' {
        return Err("expected '['".into());
    }
    i += 1;
    let mut arr = Vec::new();
    loop {
        i = skip_ws(b, i);
        if i >= b.len() {
            return Err("unterminated array".into());
        }
        if b[i] == b']' {
            return Ok((arr, i + 1));
        }
        let (v, next_i) = parse_usize(b, i)?;
        arr.push(v);
        i = skip_ws(b, next_i);
        if i < b.len() && b[i] == b',' {
            i += 1;
        }
    }
}

fn skip_json_value(b: &[u8], mut i: usize) -> Result<usize, String> {
    i = skip_ws(b, i);
    if i >= b.len() {
        return Err("unexpected EOF skipping value".into());
    }
    match b[i] {
        b'"' => Ok(parse_str(b, i)?.1),
        b'{' | b'[' => {
            let open = b[i];
            let close = if open == b'{' { b'}' } else { b']' };
            let mut depth = 1usize;
            i += 1;
            while i < b.len() && depth > 0 {
                if b[i] == b'"' {
                    i = parse_str(b, i)?.1;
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
        _ => {
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
            {
                i += 1;
            }
            Ok(i)
        }
    }
}

fn parse_tensor_meta(b: &[u8], mut i: usize) -> Result<(RawMeta, usize), String> {
    if i >= b.len() || b[i] != b'{' {
        return Err("expected '{' in tensor meta".into());
    }
    i += 1;
    let mut dtype = None;
    let mut shape = None;
    let mut offsets = None;
    loop {
        i = skip_ws(b, i);
        if i >= b.len() {
            return Err("unexpected EOF in tensor meta".into());
        }
        if b[i] == b'}' {
            i += 1;
            break;
        }
        let (field, next_i) = parse_str(b, i)?;
        i = skip_ws(b, next_i);
        if i >= b.len() || b[i] != b':' {
            return Err("expected ':' in tensor meta".into());
        }
        i = skip_ws(b, i + 1);
        match field.as_str() {
            "dtype" => {
                let (s, ni) = parse_str(b, i)?;
                dtype = Some(s);
                i = ni;
            }
            "shape" => {
                let (arr, ni) = parse_usize_array(b, i)?;
                shape = Some(arr);
                i = ni;
            }
            "data_offsets" => {
                let (arr, ni) = parse_usize_array(b, i)?;
                if arr.len() != 2 {
                    return Err("data_offsets must have 2 elements".into());
                }
                offsets = Some((arr[0], arr[1]));
                i = ni;
            }
            _ => {
                i = skip_json_value(b, i)?;
            }
        }
        i = skip_ws(b, i);
        if i < b.len() && b[i] == b',' {
            i += 1;
        }
    }
    let (start, end) = offsets.ok_or_else(|| "missing data_offsets".to_string())?;
    Ok((
        RawMeta {
            dtype: dtype.ok_or_else(|| "missing dtype".to_string())?,
            shape: shape.ok_or_else(|| "missing shape".to_string())?,
            start,
            end,
        },
        i,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_and_bf16_safetensors_and_codec_roundtrip() {
        let vals = [0.0f32, -0.0, 1.0, -1.5, 0.00012, 65504.0, -42.25, 1e-6];
        let u16s = f32_slice_to_f16(&vals);
        let rec = f16_slice_to_f32(&u16s);
        for (&orig, &got) in vals.iter().zip(rec.iter()) {
            let tol = orig.abs() * 2e-3 + 1e-6;
            assert!((orig - got).abs() <= tol, "orig={orig} got={got}");
        }

        let header = r#"{"h":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]}}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
        buf.extend_from_slice(header.as_bytes());
        for v in [1.5f32, -2.0, 0.25, 8.0] {
            buf.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        for v in [3.0f32, -4.5f32] {
            let bf = (v.to_bits() >> 16) as u16;
            buf.extend_from_slice(&bf.to_le_bytes());
        }
        let st = SafeTensors::from_bytes(&buf).unwrap();
        assert_eq!(st.require("h", &[2, 2]).unwrap(), &[1.5, -2.0, 0.25, 8.0]);
        assert!(st.get_raw_f16("h", &[2, 2]).unwrap().is_some());
        assert_eq!(st.require("b", &[2]).unwrap(), &[3.0, -4.5]);
        assert_eq!(st.dtype_counts(), (0, 1, 1));
    }
}
