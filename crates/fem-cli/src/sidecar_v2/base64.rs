//! 最小 base64 编解码（协议 v2 的 `f64le-base64` / `u32le-base64` 结果列）。
//!
//! 只实现标准字母表（`A-Za-z0-9+/`，`=` 填充），避免为 sidecar 引入新依赖。
//! 结果是**位模式**的无损传输：NaN / ±Infinity / -0 与内核结果逐位一致。

const ENCODE_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

#[allow(dead_code)]
fn decode_char(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// 标准 base64 编码（带 `=` 填充）。
pub fn encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | bytes[i + 2] as u32;
        out.push(ENCODE_TABLE[((n >> 18) & 63) as usize] as char);
        out.push(ENCODE_TABLE[((n >> 12) & 63) as usize] as char);
        out.push(ENCODE_TABLE[((n >> 6) & 63) as usize] as char);
        out.push(ENCODE_TABLE[(n & 63) as usize] as char);
        i += 3;
    }
    match bytes.len() - i {
        1 => {
            let n = (bytes[i] as u32) << 16;
            out.push(ENCODE_TABLE[((n >> 18) & 63) as usize] as char);
            out.push(ENCODE_TABLE[((n >> 12) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
            out.push(ENCODE_TABLE[((n >> 18) & 63) as usize] as char);
            out.push(ENCODE_TABLE[((n >> 12) & 63) as usize] as char);
            out.push(ENCODE_TABLE[((n >> 6) & 63) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// 标准 base64 解码；非法字符 / 长度不合法返回 `None`。
#[allow(dead_code)]
pub fn decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if bytes.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for chunk in bytes.chunks(4) {
        let mut vals = [0u8; 4];
        let mut pad = 0;
        for (k, &c) in chunk.iter().enumerate() {
            if c == b'=' {
                pad += 1;
                vals[k] = 0;
            } else {
                if pad > 0 {
                    return None;
                }
                vals[k] = decode_char(c)?;
            }
        }
        if pad > 2 {
            return None;
        }
        let n = ((vals[0] as u32) << 18)
            | ((vals[1] as u32) << 12)
            | ((vals[2] as u32) << 6)
            | vals[3] as u32;
        out.push(((n >> 16) & 0xff) as u8);
        if pad < 2 {
            out.push(((n >> 8) & 0xff) as u8);
        }
        if pad < 1 {
            out.push((n & 0xff) as u8);
        }
    }
    Some(out)
}

/// f64 列 → 小端位模式 base64。
pub fn encode_f64(values: &[f64]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    encode(&bytes)
}

/// u32 列 → 小端位模式 base64。
pub fn encode_u32(values: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    encode(&bytes)
}

/// base64 → f64（测试与对拍用）。
#[allow(dead_code)]
pub fn decode_f64(text: &str) -> Option<Vec<f64>> {
    let bytes = decode(text)?;
    if bytes.len() % 8 != 0 {
        return None;
    }
    Some(
        bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect(),
    )
}

/// base64 → u32（测试与对拍用）。
#[allow(dead_code)]
pub fn decode_u32(text: &str) -> Option<Vec<u32>> {
    let bytes = decode(text)?;
    if bytes.len() % 4 != 0 {
        return None;
    }
    Some(
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_known_vectors() {
        assert_eq!(encode(b""), "");
        assert_eq!(encode(b"f"), "Zg==");
        assert_eq!(encode(b"fo"), "Zm8=");
        assert_eq!(encode(b"foo"), "Zm9v");
        assert_eq!(encode(b"foobar"), "Zm9vYmFy");
        for text in ["", "f", "fo", "foo", "foobar", "binary\0data"] {
            assert_eq!(decode(&encode(text.as_bytes())).unwrap(), text.as_bytes());
        }
    }

    #[test]
    fn rejects_malformed() {
        assert!(decode("abc").is_none());
        assert!(decode("ab!d").is_none());
        assert!(decode("a===").is_none());
    }

    #[test]
    fn preserves_special_f64_bits() {
        let values = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 0.0, 1.5];
        let back = decode_f64(&encode_f64(&values)).unwrap();
        for (a, b) in values.iter().zip(back.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "bit pattern must round-trip");
        }
        // 结果列不得使用 JSON 十进制：特殊值仍然可无损传输。
        assert!(!encode_f64(&values).is_empty());
    }

    #[test]
    fn round_trips_u32() {
        let values = [0u32, 1, 255, 256, u32::MAX];
        assert_eq!(decode_u32(&encode_u32(&values)).unwrap(), values);
    }
}
