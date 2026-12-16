//! Minimal zero-dependency SafeTensors (F32 / F16) reader.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

pub struct SafeTensors {
    pub meta: HashMap<String, TensorMeta>,
    data: Vec<u8>,
}

impl SafeTensors {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read(path.as_ref()).map_err(|e| format!("read failed: {e}"))?;
        if raw.len() < 8 {
            return Err("file too short for safetensors header".into());
        }
        let hdr_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        if 8 + hdr_len > raw.len() {
            return Err("invalid safetensors header length".into());
        }
        let hdr_str = std::str::from_utf8(&raw[8..8 + hdr_len])
            .map_err(|e| format!("header utf8 error: {e}"))?;
        let meta = parse_header_json(hdr_str)?;
        let data = raw[8 + hdr_len..].to_vec();
        Ok(Self { meta, data })
    }

    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let m = self
            .meta
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        let slice = self
            .data
            .get(m.start..m.end)
            .ok_or_else(|| format!("tensor '{name}' out of bounds"))?;
        match m.dtype.as_str() {
            "F32" => {
                let mut out = Vec::with_capacity(slice.len() / 4);
                for &ch in slice.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(ch));
                }
                Ok(out)
            }
            "F16" => {
                let mut out = Vec::with_capacity(slice.len() / 2);
                for &ch in slice.as_chunks::<2>().0 {
                    out.push(f16_to_f32(u16::from_le_bytes(ch)));
                }
                Ok(out)
            }
            other => Err(format!("unsupported dtype '{other}' for '{name}'")),
        }
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.meta.get(name).map(|m| m.shape.as_slice())
    }
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    let fbits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(fbits)
}

/// Zero-dependency parser for the flat SafeTensors JSON header.
fn parse_header_json(s: &str) -> Result<HashMap<String, TensorMeta>, String> {
    let bytes = s.as_bytes();
    let mut i = 0;
    skip_ws(bytes, &mut i);
    expect_byte(bytes, &mut i, b'{')?;
    let mut out = HashMap::new();

    loop {
        skip_ws(bytes, &mut i);
        if i < bytes.len() && bytes[i] == b'}' {
            break;
        }
        let key = parse_str(bytes, &mut i)?;
        skip_ws(bytes, &mut i);
        expect_byte(bytes, &mut i, b':')?;
        skip_ws(bytes, &mut i);

        if key == "__metadata__" {
            skip_value(bytes, &mut i)?;
        } else {
            expect_byte(bytes, &mut i, b'{')?;
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut start = 0usize;
            let mut end = 0usize;
            loop {
                skip_ws(bytes, &mut i);
                if i < bytes.len() && bytes[i] == b'}' {
                    i += 1;
                    break;
                }
                let fk = parse_str(bytes, &mut i)?;
                skip_ws(bytes, &mut i);
                expect_byte(bytes, &mut i, b':')?;
                skip_ws(bytes, &mut i);
                match fk.as_str() {
                    "dtype" => dtype = parse_str(bytes, &mut i)?,
                    "shape" => shape = parse_usize_array(bytes, &mut i)?,
                    "data_offsets" => {
                        let offs = parse_usize_array(bytes, &mut i)?;
                        if offs.len() != 2 {
                            return Err("data_offsets must have 2 elements".into());
                        }
                        start = offs[0];
                        end = offs[1];
                    }
                    _ => skip_value(bytes, &mut i)?,
                }
                skip_ws(bytes, &mut i);
                if i < bytes.len() && bytes[i] == b',' {
                    i += 1;
                }
            }
            out.insert(
                key,
                TensorMeta {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        skip_ws(bytes, &mut i);
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
        }
    }
    Ok(out)
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
}

fn expect_byte(b: &[u8], i: &mut usize, expected: u8) -> Result<(), String> {
    if *i < b.len() && b[*i] == expected {
        *i += 1;
        Ok(())
    } else {
        Err(format!("expected '{}' at offset {}", expected as char, *i))
    }
}

fn parse_str(b: &[u8], i: &mut usize) -> Result<String, String> {
    expect_byte(b, i, b'"')?;
    let mut s = String::new();
    while *i < b.len() {
        let c = b[*i];
        *i += 1;
        if c == b'"' {
            return Ok(s);
        }
        if c == b'\\' && *i < b.len() {
            let esc = b[*i];
            *i += 1;
            s.push(esc as char);
        } else {
            s.push(c as char);
        }
    }
    Err("unterminated string".into())
}

fn parse_usize_array(b: &[u8], i: &mut usize) -> Result<Vec<usize>, String> {
    expect_byte(b, i, b'[')?;
    let mut vals = Vec::new();
    loop {
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b']' {
            *i += 1;
            return Ok(vals);
        }
        let start = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        let num_str = std::str::from_utf8(&b[start..*i]).map_err(|e| e.to_string())?;
        let val: usize = num_str.parse().map_err(|e| format!("bad int '{num_str}': {e}"))?;
        vals.push(val);
        skip_ws(b, i);
        if *i < b.len() && b[*i] == b',' {
            *i += 1;
        }
    }
}

fn skip_value(b: &[u8], i: &mut usize) -> Result<(), String> {
    skip_ws(b, i);
    if *i >= b.len() {
        return Err("unexpected eof".into());
    }
    match b[*i] {
        b'"' => {
            let _ = parse_str(b, i)?;
        }
        b'{' => {
            *i += 1;
            let mut depth = 1usize;
            while *i < b.len() && depth > 0 {
                match b[*i] {
                    b'"' => {
                        let _ = parse_str(b, i)?;
                    }
                    b'{' => {
                        depth += 1;
                        *i += 1;
                    }
                    b'}' => {
                        depth -= 1;
                        *i += 1;
                    }
                    _ => *i += 1,
                }
            }
        }
        b'[' => {
            *i += 1;
            let mut depth = 1usize;
            while *i < b.len() && depth > 0 {
                match b[*i] {
                    b'"' => {
                        let _ = parse_str(b, i)?;
                    }
                    b'[' => {
                        depth += 1;
                        *i += 1;
                    }
                    b']' => {
                        depth -= 1;
                        *i += 1;
                    }
                    _ => *i += 1,
                }
            }
        }
        _ => {
            while *i < b.len() && !matches!(b[*i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                *i += 1;
            }
        }
    }
    Ok(())
}
