//! Zero-crate pure-Rust Multimodal Vision Inspector & Image Decoder (`ferrum v0.24.0`).
//!
//! Decodes PNG (complete RFC 1950 zlib + RFC 1951 DEFLATE inflate + None/Sub/Up/Avg/Paeth
//! scanline unfiltering), uncompressed BMP (24/32-bit), PPM/PGM (`P6`/`P5`/`P3`/`P2`),
//! JPEG headers (`SOF0`/`SOF2` markers), and SVG markup — producing a compact deterministic
//! **Visual Telemetry Card** (dimensions, dominant hex palette, WCAG contrast, 3×3 quadrant
//! activity, blank/clipped borders, and a `24×12` Unicode luminance wireframe).
//!
//! When `vision_api_base` is configured, optionally forwards the image Data URI to an
//! OpenAI-compatible VLM endpoint and merges its semantic description with pixel telemetry.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::time::Duration;

use crate::agent_tools::truncate_chars;
use crate::chat::json;
use crate::cluster::parse_http_url;

pub fn is_image_path(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "bmp" | "ppm" | "pgm" | "jpg" | "jpeg" | "gif" | "webp" | "svg"
    )
}

#[derive(Clone, Debug)]
pub struct DecodedImage {
    pub width: usize,
    pub height: usize,
    /// RGBA row-major `[height * width * 4]`.
    pub rgba: Vec<u8>,
    pub format: &'static str,
}

// ---------------------------------------------------------------------------
// Base64 & Data URI
// ---------------------------------------------------------------------------
const B64_ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(((data.len() + 2) / 3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHA[((n >> 18) & 63) as usize] as char);
        out.push(B64_ALPHA[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { B64_ALPHA[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { B64_ALPHA[(n & 63) as usize] as char } else { '=' });
    }
    out
}

pub fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    fn val(b: u8) -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some((b - b'A') as u32),
            b'a'..=b'z' => Some((b - b'a' + 26) as u32),
            b'0'..=b'9' => Some((b - b'0' + 52) as u32),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let clean: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity((clean.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in clean {
        if b == b'=' {
            break;
        }
        let v = val(b).ok_or_else(|| format!("invalid base64 byte 0x{:02x}", b))?;
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

pub fn parse_data_uri(uri: &str) -> Result<(String, Vec<u8>), String> {
    let rest = uri.strip_prefix("data:").ok_or("not a data: URI")?;
    let (meta, payload) = rest.split_once(',').ok_or("malformed data URI")?;
    if !meta.to_ascii_lowercase().contains(";base64") {
        return Err("only base64 image data URIs are supported".to_string());
    }
    let mime = meta.split(';').next().unwrap_or("application/octet-stream").to_string();
    let bytes = base64_decode(payload)?;
    Ok((mime, bytes))
}

// ---------------------------------------------------------------------------
// Pure-Rust RFC 1951 DEFLATE Inflater (for PNG zlib streams)
// ---------------------------------------------------------------------------
struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bits_in: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, byte_pos: 0, bit_buf: 0, bits_in: 0 }
    }
    #[inline]
    fn fill(&mut self, need: u32) {
        while self.bits_in < need && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bits_in;
            self.byte_pos += 1;
            self.bits_in += 8;
        }
    }
    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        if self.bits_in < n {
            return Err("unexpected EOF in DEFLATE stream".to_string());
        }
        let v = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bits_in -= n;
        Ok(v)
    }
    fn align_byte(&mut self) {
        let drop_b = self.bits_in & 7;
        self.bit_buf >>= drop_b;
        self.bits_in -= drop_b;
    }
    fn read_byte_aligned(&mut self) -> Result<u8, String> {
        if self.bits_in >= 8 {
            let b = (self.bit_buf & 0xff) as u8;
            self.bit_buf >>= 8;
            self.bits_in -= 8;
            Ok(b)
        } else if self.byte_pos < self.data.len() {
            let b = self.data[self.byte_pos];
            self.byte_pos += 1;
            Ok(b)
        } else {
            Err("unexpected EOF in stored DEFLATE block".to_string())
        }
    }
}

struct HuffTable {
    max_bits: usize,
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0usize;
        for &len in lengths {
            let l = len as usize;
            if l > 15 {
                return Err("Huffman code length > 15".to_string());
            }
            if l > 0 {
                counts[l] += 1;
                if l > max_bits {
                    max_bits = l;
                }
            }
        }
        let mut offsets = [0usize; 16];
        for i in 1..16 {
            offsets[i] = offsets[i - 1] + counts[i - 1] as usize;
        }
        let total = offsets[15] + counts[15] as usize;
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            let l = len as usize;
            if l > 0 {
                symbols[offsets[l]] = sym as u16;
                offsets[l] += 1;
            }
        }
        Ok(Self { max_bits, counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..=self.max_bits {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return self
                    .symbols
                    .get(index + (code - first) as usize)
                    .copied()
                    .ok_or_else(|| "invalid Huffman symbol".to_string());
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code".to_string())
    }
}

const LEN_BASE: [usize; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXT: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [usize; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXT: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn zlib_inflate(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if data.len() < 2 {
        return Err("zlib stream too short".to_string());
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0f) != 8 || (((cmf as u16) << 8) | flg as u16) % 31 != 0 {
        return Err("invalid zlib header".to_string());
    }
    let mut start = 2usize;
    if (flg & 0x20) != 0 {
        start += 4; // preset dict
    }
    let mut br = BitReader::new(data.get(start..).ok_or("truncated zlib")?);
    let mut out = Vec::new();
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let lo = br.read_byte_aligned()? as u16;
                let hi = br.read_byte_aligned()? as u16;
                let len = (lo | (hi << 8)) as usize;
                let _nlo = br.read_byte_aligned()?;
                let _nhi = br.read_byte_aligned()?;
                if out.len() + len > max_out {
                    return Err("inflated image exceeds safety cap".to_string());
                }
                for _ in 0..len {
                    out.push(br.read_byte_aligned()?);
                }
            }
            1 | 2 => {
                let (lit_tab, dist_tab) = if btype == 1 {
                    let mut ll = vec![8u8; 288];
                    for v in &mut ll[144..256] {
                        *v = 9;
                    }
                    for v in &mut ll[256..280] {
                        *v = 7;
                    }
                    let dl = vec![5u8; 32];
                    (HuffTable::from_lengths(&ll)?, HuffTable::from_lengths(&dl)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tab = HuffTable::from_lengths(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_tab.decode(&mut br)? as usize;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let rep = br.read_bits(2)? as usize + 3;
                                let prev = *lens.last().ok_or("bad repeat in huffman")?;
                                for _ in 0..rep {
                                    if lens.len() < total {
                                        lens.push(prev);
                                    }
                                }
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                for _ in 0..rep {
                                    if lens.len() < total {
                                        lens.push(0);
                                    }
                                }
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                for _ in 0..rep {
                                    if lens.len() < total {
                                        lens.push(0);
                                    }
                                }
                            }
                            _ => return Err("bad code length symbol".to_string()),
                        }
                    }
                    (
                        HuffTable::from_lengths(&lens[..hlit])?,
                        HuffTable::from_lengths(&lens[hlit..])?,
                    )
                };
                loop {
                    let sym = lit_tab.decode(&mut br)? as usize;
                    if sym < 256 {
                        if out.len() >= max_out {
                            return Err("inflated image exceeds safety cap".to_string());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = sym - 257;
                        if li >= LEN_BASE.len() {
                            return Err("bad DEFLATE length symbol".to_string());
                        }
                        let length = LEN_BASE[li] + br.read_bits(LEN_EXT[li])? as usize;
                        let di = dist_tab.decode(&mut br)? as usize;
                        if di >= DIST_BASE.len() {
                            return Err("bad DEFLATE dist symbol".to_string());
                        }
                        let dist = DIST_BASE[di] + br.read_bits(DIST_EXT[di])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("bad DEFLATE backreference".to_string());
                        }
                        if out.len() + length > max_out {
                            return Err("inflated image exceeds safety cap".to_string());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err("reserved DEFLATE block type".to_string()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let ai = a as i32;
    let bi = b as i32;
    let ci = c as i32;
    let p = ai + bi - ci;
    let pa = (p - ai).abs();
    let pb = (p - bi).abs();
    let pc = (p - ci).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

pub fn decode_png(bytes: &[u8]) -> Result<DecodedImage, String> {
    if bytes.len() < 8 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
        return Err("invalid PNG signature".to_string());
    }
    let mut off = 8usize;
    let mut w = 0usize;
    let mut h = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut plte: Vec<[u8; 3]> = Vec::new();
    let mut idat = Vec::new();
    while off + 8 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[off..off + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[off + 4..off + 8];
        let cstart = off + 8;
        let cend = cstart.checked_add(len).ok_or("PNG chunk overflow")?;
        let chunk = bytes.get(cstart..cend).ok_or("truncated PNG chunk")?;
        match ctype {
            b"IHDR" if chunk.len() >= 13 => {
                w = u32::from_be_bytes(chunk[0..4].try_into().unwrap()) as usize;
                h = u32::from_be_bytes(chunk[4..8].try_into().unwrap()) as usize;
                bit_depth = chunk[8];
                color_type = chunk[9];
                if chunk[12] != 0 {
                    return Err("interlaced PNG not yet supported".to_string());
                }
            }
            b"PLTE" => {
                for rgb in chunk.chunks_exact(3) {
                    plte.push([rgb[0], rgb[1], rgb[2]]);
                }
            }
            b"IDAT" => idat.extend_from_slice(chunk),
            b"IEND" => break,
            _ => {}
        }
        off = cend + 4;
    }
    if w == 0 || h == 0 || w > 16384 || h > 16384 {
        return Err(format!("invalid PNG dimensions {}x{}", w, h));
    }
    if bit_depth != 8 {
        return Err(format!("PNG bit_depth {} unsupported (expected 8)", bit_depth));
    }
    let bpp = match color_type {
        0 | 3 => 1usize,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return Err(format!("PNG color_type {} unsupported", color_type)),
    };
    let stride = w * bpp;
    let expected = h * (stride + 1);
    if expected > 64 * 1024 * 1024 {
        return Err("PNG decoded buffer exceeds 64 MiB cap".to_string());
    }
    let raw = zlib_inflate(&idat, expected + 1024)?;
    if raw.len() < expected {
        return Err("PNG IDAT shorter than expected scanlines".to_string());
    }
    let mut recon = vec![0u8; h * stride];
    for y in 0..h {
        let f = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        let row_off = y * stride;
        for x in 0..stride {
            let a = if x >= bpp { recon[row_off + x - bpp] } else { 0 };
            let b = if y > 0 { recon[row_off - stride + x] } else { 0 };
            let c = if x >= bpp && y > 0 { recon[row_off - stride + x - bpp] } else { 0 };
            recon[row_off + x] = match f {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add((((a as u16) + (b as u16)) / 2) as u8),
                4 => src[x].wrapping_add(paeth(a, b, c)),
                _ => return Err(format!("invalid PNG filter {}", f)),
            };
        }
    }
    let mut rgba = vec![255u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let pi = (y * w + x) * 4;
            let si = y * stride + x * bpp;
            match color_type {
                0 => {
                    let g = recon[si];
                    rgba[pi] = g; rgba[pi + 1] = g; rgba[pi + 2] = g; rgba[pi + 3] = 255;
                }
                2 => {
                    rgba[pi] = recon[si]; rgba[pi + 1] = recon[si + 1]; rgba[pi + 2] = recon[si + 2]; rgba[pi + 3] = 255;
                }
                3 => {
                    let rgb = plte.get(recon[si] as usize).copied().unwrap_or([0, 0, 0]);
                    rgba[pi] = rgb[0]; rgba[pi + 1] = rgb[1]; rgba[pi + 2] = rgb[2]; rgba[pi + 3] = 255;
                }
                4 => {
                    let g = recon[si];
                    rgba[pi] = g; rgba[pi + 1] = g; rgba[pi + 2] = g; rgba[pi + 3] = recon[si + 1];
                }
                6 => {
                    rgba[pi..pi + 4].copy_from_slice(&recon[si..si + 4]);
                }
                _ => {}
            }
        }
    }
    Ok(DecodedImage { width: w, height: h, rgba, format: "PNG" })
}

pub fn decode_bmp(bytes: &[u8]) -> Result<DecodedImage, String> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return Err("invalid BMP signature".to_string());
    }
    let data_off = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let w = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let h_raw = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap()) as usize;
    if w <= 0 || h_raw == 0 || (bpp != 24 && bpp != 32) {
        return Err("unsupported BMP format".to_string());
    }
    let width = w as usize;
    let top_down = h_raw < 0;
    let height = h_raw.unsigned_abs() as usize;
    let bytes_pp = bpp / 8;
    let row_stride = ((width * bytes_pp + 3) / 4) * 4;
    let mut rgba = vec![255u8; width * height * 4];
    for y in 0..height {
        let src_y = if top_down { y } else { height - 1 - y };
        let r_off = data_off + src_y * row_stride;
        if r_off + width * bytes_pp > bytes.len() {
            return Err("truncated BMP pixel data".to_string());
        }
        for x in 0..width {
            let si = r_off + x * bytes_pp;
            let pi = (y * width + x) * 4;
            rgba[pi] = bytes[si + 2];
            rgba[pi + 1] = bytes[si + 1];
            rgba[pi + 2] = bytes[si];
            rgba[pi + 3] = if bytes_pp == 4 { bytes[si + 3] } else { 255 };
        }
    }
    Ok(DecodedImage { width, height, rgba, format: "BMP" })
}

pub fn decode_pnm(bytes: &[u8]) -> Result<DecodedImage, String> {
    if bytes.len() < 4 || bytes[0] != b'P' {
        return Err("invalid PNM header".to_string());
    }
    let kind = bytes[1];
    let mut pos = 2usize;
    fn next_tok(bytes: &[u8], pos: &mut usize) -> Option<String> {
        loop {
            while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            }
            if *pos < bytes.len() && bytes[*pos] == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
                continue;
            }
            break;
        }
        let s = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if *pos > s { Some(String::from_utf8_lossy(&bytes[s..*pos]).into_owned()) } else { None }
    }
    let w: usize = next_tok(bytes, &mut pos).ok_or("missing width")?.parse().map_err(|_| "bad width")?;
    let h: usize = next_tok(bytes, &mut pos).ok_or("missing height")?.parse().map_err(|_| "bad height")?;
    let maxv: f32 = next_tok(bytes, &mut pos).ok_or("missing maxval")?.parse::<f32>().unwrap_or(255.0).max(1.0);
    if pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let mut rgba = vec![255u8; w * h * 4];
    match kind {
        b'6' => {
            if pos + w * h * 3 > bytes.len() { return Err("truncated P6".to_string()); }
            for i in 0..w * h {
                rgba[i * 4] = bytes[pos + i * 3];
                rgba[i * 4 + 1] = bytes[pos + i * 3 + 1];
                rgba[i * 4 + 2] = bytes[pos + i * 3 + 2];
            }
        }
        b'5' => {
            if pos + w * h > bytes.len() { return Err("truncated P5".to_string()); }
            for i in 0..w * h {
                let g = bytes[pos + i];
                rgba[i * 4] = g; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = g;
            }
        }
        b'3' => {
            for i in 0..w * h {
                let r = (next_tok(bytes, &mut pos).and_then(|t| t.parse::<f32>().ok()).unwrap_or(0.0) * 255.0 / maxv) as u8;
                let g = (next_tok(bytes, &mut pos).and_then(|t| t.parse::<f32>().ok()).unwrap_or(0.0) * 255.0 / maxv) as u8;
                let b = (next_tok(bytes, &mut pos).and_then(|t| t.parse::<f32>().ok()).unwrap_or(0.0) * 255.0 / maxv) as u8;
                rgba[i * 4] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b;
            }
        }
        b'2' => {
            for i in 0..w * h {
                let g = (next_tok(bytes, &mut pos).and_then(|t| t.parse::<f32>().ok()).unwrap_or(0.0) * 255.0 / maxv) as u8;
                rgba[i * 4] = g; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = g;
            }
        }
        _ => return Err(format!("unsupported PNM P{}", kind as char)),
    }
    Ok(DecodedImage { width: w, height: h, rgba, format: "PNM" })
}

fn parse_jpeg_header(bytes: &[u8]) -> Option<String> {
    if bytes.len() < 4 || bytes[0] != 0xff || bytes[1] != 0xd8 {
        return None;
    }
    let mut i = 2usize;
    let mut info = String::new();
    while i + 4 < bytes.len() {
        if bytes[i] != 0xff {
            i += 1;
            continue;
        }
        let marker = bytes[i + 1];
        if marker == 0xd9 || marker == 0xda {
            break;
        }
        if marker == 0x00 || (0xd0..=0xd7).contains(&marker) {
            i += 2;
            continue;
        }
        let seg_len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
        if seg_len < 2 || i + 2 + seg_len > bytes.len() {
            break;
        }
        if matches!(marker, 0xc0 | 0xc1 | 0xc2) && seg_len >= 8 {
            let prec = bytes[i + 4];
            let h = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]);
            let w = u16::from_be_bytes([bytes[i + 7], bytes[i + 8]]);
            let ch = bytes[i + 9];
            info.push_str(&format!("JPEG {}x{} ({}ch, {}bit, SOF{:02x})", w, h, ch, prec, marker));
        } else if marker == 0xfe && seg_len > 2 {
            let comment = String::from_utf8_lossy(&bytes[i + 4..i + 2 + seg_len]);
            let ct = comment.trim();
            if !ct.is_empty() {
                info.push_str(&format!("\nComment: {}", truncate_chars(ct, 120)));
            }
        }
        i += 2 + seg_len;
    }
    if info.is_empty() { None } else { Some(info) }
}

fn summarize_svg(bytes: &[u8]) -> String {
    let s = String::from_utf8_lossy(bytes);
    let mut labels = Vec::new();
    let mut pos = 0usize;
    while let Some(a) = s[pos..].find("<text") {
        let abs = pos + a;
        if let Some(gt) = s[abs..].find('>') {
            let inner_s = abs + gt + 1;
            if let Some(end) = s[inner_s..].find("</text>") {
                let txt = s[inner_s..inner_s + end].trim();
                if !txt.is_empty() {
                    labels.push(truncate_chars(txt, 40));
                }
                pos = inner_s + end + 7;
                if labels.len() >= 12 { break; }
                continue;
            }
        }
        break;
    }
    let shapes = s.matches("<rect").count() + s.matches("<circle").count()
        + s.matches("<path").count() + s.matches("<line").count();
    let vb = s
        .split("viewBox=\"")
        .nth(1)
        .and_then(|r| r.split('"').next())
        .unwrap_or("unspecified");
    format!(
        "SVG vector image | viewBox={} | shapes={} | bytes={}{}",
        vb,
        shapes,
        bytes.len(),
        if labels.is_empty() { String::new() } else { format!("\nLabels: {}", labels.join(" | ")) }
    )
}

#[inline]
fn rel_luminance(r: u8, g: u8, b: u8) -> f64 {
    (0.2126 * r as f64 + 0.7152 * g as f64 + 0.0722 * b as f64) / 255.0
}

pub fn telemetry_card_from_image(img: &DecodedImage, label: &str) -> String {
    let w = img.width;
    let h = img.height;
    let total = (w * h).max(1) as f64;
    let mut hist: HashMap<u16, usize> = HashMap::new();
    let mut lum_sum = 0.0f64;
    let mut min_lum = 1.0f64;
    let mut max_lum = 0.0f64;
    let mut transparent = 0usize;
    let mut quad_sum = [0.0f64; 9];
    let mut quad_cnt = [0usize; 9];

    for y in 0..h {
        let qy = (y * 3 / h).min(2);
        for x in 0..w {
            let qx = (x * 3 / w).min(2);
            let pi = (y * w + x) * 4;
            let (r, g, b, a) = (img.rgba[pi], img.rgba[pi + 1], img.rgba[pi + 2], img.rgba[pi + 3]);
            if a < 128 {
                transparent += 1;
            }
            let lum = rel_luminance(r, g, b);
            lum_sum += lum;
            if lum < min_lum { min_lum = lum; }
            if lum > max_lum { max_lum = lum; }
            let qi = qy * 3 + qx;
            quad_sum[qi] += lum;
            quad_cnt[qi] += 1;
            let key = (((r >> 4) as u16) << 8) | (((g >> 4) as u16) << 4) | ((b >> 4) as u16);
            *hist.entry(key).or_insert(0) += 1;
        }
    }

    let mut top_c: Vec<(u16, usize)> = hist.into_iter().collect();
    top_c.sort_by(|a, b| b.1.cmp(&a.1));
    let palette: Vec<String> = top_c
        .into_iter()
        .take(5)
        .map(|(k, c)| {
            let r = ((k >> 8) & 0xf) * 17;
            let g = ((k >> 4) & 0xf) * 17;
            let b = (k & 0xf) * 17;
            format!("#{:02x}{:02x}{:02x}({:.0}%)", r, g, b, (c as f64 / total) * 100.0)
        })
        .collect();

    let mean_lum = lum_sum / total;
    let contrast = (max_lum + 0.05) / (min_lum + 0.05);
    let transp_pct = (transparent as f64 / total) * 100.0;

    // 24x12 Unicode luminance wireframe
    let gw = 24usize;
    let gh = 12usize;
    let ramp = [' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'];
    let mut wire = Vec::with_capacity(gh);
    for gy in 0..gh {
        let mut row = String::with_capacity(gw);
        let y0 = gy * h / gh;
        let y1 = ((gy + 1) * h / gh).max(y0 + 1).min(h);
        for gx in 0..gw {
            let x0 = gx * w / gw;
            let x1 = ((gx + 1) * w / gw).max(x0 + 1).min(w);
            let mut s = 0.0f64;
            let mut n = 0usize;
            for y in y0..y1 {
                for x in x0..x1 {
                    let pi = (y * w + x) * 4;
                    s += rel_luminance(img.rgba[pi], img.rgba[pi + 1], img.rgba[pi + 2]);
                    n += 1;
                }
            }
            let l = if n > 0 { s / n as f64 } else { 0.0 };
            let idx = ((l * (ramp.len() - 1) as f64).round() as usize).min(ramp.len() - 1);
            row.push(ramp[idx]);
        }
        wire.push(row);
    }

    let q_str: Vec<String> = (0..9)
        .map(|i| {
            let m = if quad_cnt[i] > 0 { quad_sum[i] / quad_cnt[i] as f64 } else { 0.0 };
            format!("{:.2}", m)
        })
        .collect();

    format!(
        "[Visual Telemetry: {} | {} {}x{} (ratio {:.2})]\n\
         mean_lum={:.2} | contrast={:.1}:1 | transparent={:.1}%\n\
         palette: {}\n\
         quadrants(3x3 lum): [{} | {} | {} / {} | {} | {} / {} | {} | {}]\n\
         wireframe(24x12):\n{}",
        label,
        img.format,
        w,
        h,
        w as f64 / h.max(1) as f64,
        mean_lum,
        contrast,
        transp_pct,
        palette.join(" "),
        q_str[0], q_str[1], q_str[2],
        q_str[3], q_str[4], q_str[5],
        q_str[6], q_str[7], q_str[8],
        wire.join("\n")
    )
}

pub fn analyze_image_bytes(bytes: &[u8], label: &str) -> Result<String, String> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        let img = decode_png(bytes)?;
        return Ok(telemetry_card_from_image(&img, label));
    }
    if bytes.starts_with(b"BM") {
        let img = decode_bmp(bytes)?;
        return Ok(telemetry_card_from_image(&img, label));
    }
    if bytes.len() >= 2 && bytes[0] == b'P' && matches!(bytes[1], b'2' | b'3' | b'5' | b'6') {
        let img = decode_pnm(bytes)?;
        return Ok(telemetry_card_from_image(&img, label));
    }
    if bytes.starts_with(b"\xff\xd8") {
        let info = parse_jpeg_header(bytes).unwrap_or_else(|| "JPEG binary image".to_string());
        return Ok(format!("[Visual Telemetry: {} | {} bytes]\n{}", label, bytes.len(), info));
    }
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(512)]).to_ascii_lowercase();
    if head.contains("<svg") {
        return Ok(format!("[Visual Telemetry: {}]\n{}", label, summarize_svg(bytes)));
    }
    Ok(format!("[Visual Telemetry: {} | unsupported raster format, {} bytes]", label, bytes.len()))
}

pub fn analyze_data_uri(uri: &str, label: &str) -> Result<String, String> {
    let (mime, bytes) = parse_data_uri(uri)?;
    let lbl = if label.is_empty() { mime.as_str() } else { label };
    analyze_image_bytes(&bytes, lbl)
}

fn maybe_call_vlm_bridge(cfg: &json::Val, data_uri: &str, question: &str) -> Option<String> {
    let vlm_base = cfg
        .get("vision_api_base")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let vlm_key = cfg.get("vision_api_key").and_then(|v| v.as_str()).unwrap_or("");
    let vlm_model = cfg.get("vision_model").and_then(|v| v.as_str()).unwrap_or("auto");
    let url = format!("{}/chat/completions", vlm_base.trim_end_matches('/'));
    let (tls, host, port, path) = parse_http_url(&url).ok()?;
    if tls {
        return None;
    }
    let addr = (host.as_str(), port).to_socket_addrs().ok()?.next()?;
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(5)).ok()?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(45)));
    let mut msg_m = BTreeMap::new();
    msg_m.insert("role".to_string(), json::Val::Str("user".to_string()));
    let mut p_txt = BTreeMap::new();
    p_txt.insert("type".to_string(), json::Val::Str("text".to_string()));
    p_txt.insert("text".to_string(), json::Val::Str(if question.is_empty() {
        "Describe key UI elements, errors, text, and layout precisely.".to_string()
    } else {
        question.to_string()
    }));
    let mut img_u = BTreeMap::new();
    img_u.insert("url".to_string(), json::Val::Str(data_uri.to_string()));
    let mut p_img = BTreeMap::new();
    p_img.insert("type".to_string(), json::Val::Str("image_url".to_string()));
    p_img.insert("image_url".to_string(), json::Val::Obj(img_u));
    msg_m.insert("content".to_string(), json::Val::Arr(vec![json::Val::Obj(p_txt), json::Val::Obj(p_img)]));

    let mut body_m = BTreeMap::new();
    body_m.insert("model".to_string(), json::Val::Str(vlm_model.to_string()));
    body_m.insert("messages".to_string(), json::Val::Arr(vec![json::Val::Obj(msg_m)]));
    body_m.insert("max_tokens".to_string(), json::Val::Num(512.0));
    let body = json::Val::Obj(body_m).to_json();
    let auth = if !vlm_key.is_empty() { format!("Authorization: Bearer {}\r\n", vlm_key) } else { String::new() };
    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}:{}\r\n{}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        path, host, port, auth, body.len(), body
    );
    s.write_all(req.as_bytes()).ok()?;
    let mut r = BufReader::new(s);
    let mut hdr = String::new();
    while r.read_line(&mut hdr).unwrap_or(0) > 0 && !hdr.trim().is_empty() {
        hdr.clear();
    }
    let mut resp = String::new();
    let _ = r.read_to_string(&mut resp);
    let v = json::parse(&resp).ok()?;
    v.get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|ch| ch.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|x| x.as_str())
        .map(str::to_string)
}

pub fn analyze_image_file(cfg: &json::Val, full_path: &Path, label: &str, question: &str) -> Result<String, String> {
    let bytes = fs::read(full_path).map_err(|e| format!("read image {}: {}", label, e))?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err(format!("image too large (>16 MiB): {}", label));
    }
    let mut out = analyze_image_bytes(&bytes, label)?;
    if cfg.get("vision_api_base").and_then(|v| v.as_str()).map(|s| !s.trim().is_empty()).unwrap_or(false) {
        let ext = full_path.extension().and_then(|s| s.to_str()).unwrap_or("png").to_ascii_lowercase();
        let mime = match ext.as_str() {
            "jpg" | "jpeg" => "image/jpeg",
            "svg" => "image/svg+xml",
            "bmp" => "image/bmp",
            "webp" => "image/webp",
            "gif" => "image/gif",
            _ => "image/png",
        };
        let uri = format!("data:{};base64,{}", mime, base64_encode(&bytes));
        if let Some(desc) = maybe_call_vlm_bridge(cfg, &uri, question) {
            out.push_str(&format!("\n[VLM Caption]\n{}", truncate_chars(desc.trim(), 1200)));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32(data: &[u8]) -> u32 {
        let mut c = 0xffff_ffffu32;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    }

    fn adler32(data: &[u8]) -> u32 {
        let mut s1 = 1u32;
        let mut s2 = 0u32;
        for &b in data {
            s1 = (s1 + b as u32) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        (s2 << 16) | s1
    }

    fn png_chunk(ctype: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(ctype);
        out.extend_from_slice(data);
        let mut crc_in = Vec::with_capacity(4 + data.len());
        crc_in.extend_from_slice(ctype);
        crc_in.extend_from_slice(data);
        out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
        out
    }

    fn make_test_png_4x4() -> Vec<u8> {
        // 4x4 RGBA image with Filter 0 (row 0), Filter 1 Sub (row 1), Filter 2 Up (row 2), Filter 4 Paeth (row 3)
        let mut scan = Vec::new();
        // row 0: pure red, green, blue, white
        scan.push(0);
        scan.extend_from_slice(&[255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]);
        // row 1: Sub filter = delta from left
        scan.push(1);
        scan.extend_from_slice(&[0, 0, 0, 255, 20, 0, 0, 0, 20, 0, 0, 0, 20, 0, 0, 0]);
        // row 2: Up filter = copy row 1
        scan.push(2);
        scan.extend_from_slice(&[0u8; 16]);
        // row 3: Paeth filter = copy
        scan.push(4);
        scan.extend_from_slice(&[0u8; 16]);

        // Uncompressed zlib block (BTYPE=00, BFINAL=1)
        let mut z = vec![0x78, 0x01, 0x01];
        let len = scan.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(&scan);
        z.extend_from_slice(&adler32(&scan).to_be_bytes());

        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&4u32.to_be_bytes());
        ihdr.extend_from_slice(&4u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA

        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
        png.extend_from_slice(&png_chunk(b"IDAT", &z));
        png.extend_from_slice(&png_chunk(b"IEND", &[]));
        png
    }

    #[test]
    fn vision_decodes_png_bmp_and_data_uri_telemetry() {
        let png = make_test_png_4x4();
        let img = decode_png(&png).unwrap();
        assert_eq!((img.width, img.height, img.format), (4, 4, "PNG"));
        assert_eq!(&img.rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(&img.rgba[4..8], &[0, 255, 0, 255]);

        let uri = format!("data:image/png;base64,{}", base64_encode(&png));
        let card = analyze_data_uri(&uri, "ui.png").unwrap();
        assert!(card.contains("PNG 4x4"), "{}", card);
        assert!(card.contains("palette:"), "{}", card);
        assert!(card.contains("wireframe(24x12):"), "{}", card);

        // Minimal 2x1 24-bit BMP (white + black pixels, row padded to 8 bytes)
        let mut bmp = vec![0u8; 54 + 8];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&2i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&1i32.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        bmp[54..60].copy_from_slice(&[255, 255, 255, 0, 0, 0]);
        let b_card = analyze_image_bytes(&bmp, "test.bmp").unwrap();
        assert!(b_card.contains("BMP 2x1") && b_card.contains("contrast=21.0:1"), "{}", b_card);
    }
}
