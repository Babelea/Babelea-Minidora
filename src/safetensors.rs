//! Zero-dependency `.safetensors` parser supporting F32 and F16 tensors.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl TensorData {
    pub fn numel(&self) -> usize {
        self.data.len()
    }
}

#[derive(Debug)]
pub struct SafeTensors {
    pub tensors: HashMap<String, TensorData>,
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
            let data = match meta.dtype.as_str() {
                "F32" => {
                    if raw.len() != expected_elems * 4 {
                        return Err(format!(
                            "tensor {name} byte size mismatch: got {}, expected {}",
                            raw.len(),
                            expected_elems * 4
                        ));
                    }
                    raw.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                }
                "F16" => {
                    if raw.len() != expected_elems * 2 {
                        return Err(format!(
                            "tensor {name} F16 byte size mismatch: got {}, expected {}",
                            raw.len(),
                            expected_elems * 2
                        ));
                    }
                    raw.chunks_exact(2)
                        .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect()
                }
                other => return Err(format!("unsupported dtype {other} for tensor {name}")),
            };
            tensors.insert(
                name,
                TensorData {
                    shape: meta.shape,
                    data,
                },
            );
        }
        Ok(Self { tensors })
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

    pub fn total_params(&self) -> usize {
        self.tensors.values().map(|t| t.numel()).sum()
    }
}

#[derive(Debug)]
struct RawMeta {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

fn f16_to_f32(bits: u16) -> f32 {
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

/// Minimal recursive-free JSON parser tailored to flat `.safetensors` headers.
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
