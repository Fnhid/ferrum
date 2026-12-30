//! Zero-dependency async 3-layer Token-Recycling Flywheel Collector (`ferrum v0.18.0`):
//!   - Layer 1 (`mtp_hardneg-000..003.bin`): compact binary speculative/MTP mismatch records
//!     (`magic = b"FRMF"`, `ver = 1`) for on-policy self-distillation.
//!   - Layer 2 (`trajectories-000..007.jsonl`): unified PC/lab turn schema v1 JSONL with
//!     automatic `gold` / `rejected` classification, privacy redaction, and `ferrum flywheel export`
//!     deduplication + DPO pairing (gracefully emits 0 pairs with exit 0 when none exist).
//!   - Layer 3 (`vocab_freq.txt`): lock-free atomic token frequency table feeding `build_mtp_shortlist`
//!     to promote observed high-frequency domain tokens inside the 64K draft shortlist.
//!
//! All producer calls are strictly non-blocking (bounded queue cap = 256, drop-on-full counter)
//! so HTTP streaming and GPU decode incur zero disk I/O latency.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::chat::json;
use crate::quant::{f16_to_f32, f32_to_f16};

pub const FLYWHEEL_MAGIC: &[u8; 4] = b"FRMF";
pub const FLYWHEEL_HARDNEG_VER: u32 = 1;
const QUEUE_CAP: usize = 256;
const TRAJ_SHARDS: usize = 8;
const HARDNEG_SHARDS: usize = 4;
const VOCAB_FLUSH_EVERY_TURNS: u64 = 64;
const VOCAB_TOP_K: usize = 32768;

#[derive(Clone, Debug)]
pub struct FlywheelConfig {
    pub dir: PathBuf,
    pub max_mb: u64,
    pub vocab_size: usize,
}

#[derive(Clone, Debug)]
pub struct FlywheelTurnRecord {
    pub req_id: String,
    pub model: String,
    pub arch: String,
    pub multi_gpu: String,
    pub conv_prefix_hash: String,
    pub prompt_hash: String,
    pub messages_json: String,
    pub has_tools: bool,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cache_tokens: usize,
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls_json: String,
    pub finish_reason: String,
    pub pp_tps: f64,
    pub tg_tps: f64,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub started_in_think: bool,
    pub rescued_tool_call: bool,
}

pub enum FlywheelEvent {
    SpecMismatch {
        ts: u64,
        ctx_tail: Vec<u32>,
        cur_tok: u32,
        drafts: Vec<u32>,
        verified: Vec<u32>,
        accepted: u8,
        d1_margin: f32,
        d2_margin: f32,
    },
    TurnComplete(FlywheelTurnRecord),
    Flush(Arc<(Mutex<bool>, Condvar)>),
    Shutdown,
}

struct SharedState {
    dir: PathBuf,
    max_mb: u64,
    queue: Mutex<VecDeque<FlywheelEvent>>,
    cv: Condvar,
    stop: AtomicBool,
    vocab_counts: Vec<AtomicU32>,
    tokens_prompt: AtomicU64,
    tokens_completion: AtomicU64,
    gold_turns: AtomicU64,
    rejected_turns: AtomicU64,
    draft_proposed: AtomicU64,
    draft_accepted: AtomicU64,
    hardneg_records: AtomicU64,
    dropped_events: AtomicU64,
    disk_bytes: AtomicU64,
    turns_since_vocab_flush: AtomicU64,
    vocab_unique: AtomicU64,
}

pub struct FlywheelCollector {
    shared: Arc<SharedState>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn fnv1a_hex(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{:016x}", h)
}

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'+' | b'/' | b'=')
}

/// Redact secrets (`Bearer ...`, `sk-...`, `api_key=...` / `"api_key":"..."`) and
/// Tailscale `100.x.y.z` CGNAT IPs before persisting trajectory text.
pub fn redact_flywheel_text(input: &str) -> String {
    let mut s = input.to_string();
    // 1. Bearer <token>
    s = redact_after_prefix(&s, "Bearer ", "<redacted>");
    s = redact_after_prefix(&s, "bearer ", "<redacted>");
    // 2. sk-... API keys
    s = redact_sk_tokens(&s);
    // 3. "api_key":"..." or api_key=...
    s = redact_api_key_kv(&s);
    // 4. Tailscale 100.x.y.z IPs
    s = redact_tailscale_ips(&s);
    s
}

fn redact_after_prefix(s: &str, prefix: &str, repl: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut pos = 0usize;
    while let Some(rel) = s[pos..].find(prefix) {
        let abs = pos + rel;
        out.push_str(&s[pos..abs]);
        out.push_str(prefix);
        let tok_start = abs + prefix.len();
        let bytes = s.as_bytes();
        let mut tok_end = tok_start;
        while tok_end < bytes.len() && is_token_char(bytes[tok_end]) {
            tok_end += 1;
        }
        if tok_end > tok_start && !s[tok_start..tok_end].starts_with('<') {
            out.push_str(repl);
            pos = tok_end;
        } else {
            pos = tok_start;
        }
    }
    out.push_str(&s[pos..]);
    out
}

fn redact_sk_tokens(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 12 < bytes.len()
            && bytes[i] == b's'
            && bytes[i + 1] == b'k'
            && bytes[i + 2] == b'-'
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
        {
            let mut j = i + 3;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'-' || bytes[j] == b'_') {
                j += 1;
            }
            if j - (i + 3) >= 12 {
                out.push_str("sk-<redacted>");
                i = j;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn redact_api_key_kv(s: &str) -> String {
    let lower = s.to_ascii_lowercase();
    let mut out = String::with_capacity(s.len());
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find("api_key") {
        let abs = pos + rel;
        let after_key = abs + 7;
        out.push_str(&s[pos..after_key]);
        let bytes = s.as_bytes();
        let mut j = after_key;
        if j < bytes.len() && bytes[j] == b'"' {
            j += 1;
        }
        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
            j += 1;
        }
        if j < bytes.len() && (bytes[j] == b':' || bytes[j] == b'=') {
            j += 1;
            while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
                j += 1;
            }
            out.push_str(&s[after_key..j]);
            if j < bytes.len() && bytes[j] == b'"' {
                out.push('"');
                j += 1;
                let vs = j;
                while j < bytes.len() && bytes[j] != b'"' {
                    j += 1;
                }
                if j > vs && !s[vs..j].starts_with('<') {
                    out.push_str("<redacted>");
                } else {
                    out.push_str(&s[vs..j]);
                }
                pos = j;
                continue;
            } else {
                let vs = j;
                while j < bytes.len() && is_token_char(bytes[j]) {
                    j += 1;
                }
                if j > vs && !s[vs..j].starts_with('<') {
                    out.push_str("<redacted>");
                } else {
                    out.push_str(&s[vs..j]);
                }
                pos = j;
                continue;
            }
        }
        pos = after_key;
    }
    out.push_str(&s[pos..]);
    out
}

fn redact_tailscale_ips(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 7 <= bytes.len()
            && &bytes[i..i + 4] == b"100."
            && (i == 0 || !bytes[i - 1].is_ascii_digit())
        {
            let mut j = i + 4;
            let mut octets = [100u32, 0, 0, 0];
            let mut ok = true;
            for oi in 1..4 {
                let ds = j;
                let mut val = 0u32;
                while j < bytes.len() && bytes[j].is_ascii_digit() && j - ds < 3 {
                    val = val * 10 + (bytes[j] - b'0') as u32;
                    j += 1;
                }
                if j == ds || val > 255 {
                    ok = false;
                    break;
                }
                octets[oi] = val;
                if oi < 3 {
                    if j < bytes.len() && bytes[j] == b'.' {
                        j += 1;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && (j == bytes.len() || !bytes[j].is_ascii_digit()) && octets[1] >= 64 && octets[1] <= 127 {
                out.push_str("<ts-ip>");
                i = j;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Classify a completed turn as `"gold"` or `"rejected"` with a machine-readable reason.
pub fn classify_turn_quality(
    content: &str,
    reasoning: &str,
    eval_n: usize,
    finish_reason: &str,
    tool_calls_json: &str,
    started_in_think: bool,
    rescued_tool_call: bool,
) -> (&'static str, &'static str) {
    if content.contains('\u{FFFD}') || reasoning.contains('\u{FFFD}') {
        return ("rejected", "ufffd");
    }
    if eval_n == 0 || (content.trim().is_empty() && reasoning.trim().is_empty() && (tool_calls_json.is_empty() || tool_calls_json == "[]")) {
        return ("rejected", "empty");
    }
    if rescued_tool_call {
        return ("rejected", "rescued_tool_call");
    }
    if finish_reason == "length" {
        let open_think = content.contains("<think>") && !content.contains("</think>");
        let unclosed_started = started_in_think && !reasoning.is_empty() && content.trim().is_empty();
        if open_think || unclosed_started {
            return ("rejected", "unclosed_think_length");
        }
    }
    if finish_reason != "stop" && finish_reason != "tool_calls" {
        return ("rejected", "finish_reason");
    }
    if !tool_calls_json.is_empty() && tool_calls_json != "[]" {
        match json::parse(tool_calls_json) {
            Ok(json::Val::Arr(arr)) => {
                for tc in arr {
                    let Some(arg_s) = tc.get("function").and_then(|f| f.get("arguments")).and_then(|x| x.as_str()) else {
                        return ("rejected", "malformed_tool_call");
                    };
                    match json::parse(arg_s) {
                        Ok(json::Val::Obj(_)) => {}
                        _ => return ("rejected", "malformed_tool_args"),
                    }
                }
            }
            _ => return ("rejected", "malformed_tool_json"),
        }
    }
    ("gold", "")
}

fn traj_shard_path(dir: &Path, idx: usize) -> PathBuf {
    dir.join(format!("trajectories-{:03}.jsonl", idx))
}

fn hardneg_shard_path(dir: &Path, idx: usize) -> PathBuf {
    dir.join(format!("mtp_hardneg-{:03}.bin", idx))
}

fn dir_data_bytes(dir: &Path) -> u64 {
    let mut sum = 0u64;
    for i in 0..TRAJ_SHARDS {
        if let Ok(m) = fs::metadata(traj_shard_path(dir, i)) {
            sum += m.len();
        }
    }
    for i in 0..HARDNEG_SHARDS {
        if let Ok(m) = fs::metadata(hardneg_shard_path(dir, i)) {
            sum += m.len();
        }
    }
    if let Ok(m) = fs::metadata(dir.join("vocab_freq.txt")) {
        sum += m.len();
    }
    sum
}

fn encode_hardneg_record(
    ts: u64,
    ctx_tail: &[u32],
    cur_tok: u32,
    drafts: &[u32],
    verified: &[u32],
    accepted: u8,
    d1_margin: f32,
    d2_margin: f32,
) -> Vec<u8> {
    let ctx_len = ctx_tail.len().min(32);
    let n_draft = drafts.len().min(16);
    let n_ver = verified.len().min(17);
    let mut buf = Vec::with_capacity(24 + (ctx_len + n_draft + n_ver) * 4);
    buf.extend_from_slice(FLYWHEEL_MAGIC);
    buf.extend_from_slice(&FLYWHEEL_HARDNEG_VER.to_le_bytes());
    buf.extend_from_slice(&ts.to_le_bytes());
    buf.extend_from_slice(&(ctx_len as u16).to_le_bytes());
    buf.push(n_draft as u8);
    buf.push(accepted);
    buf.push(n_ver as u8);
    buf.push(0u8);
    buf.extend_from_slice(&f32_to_f16(d1_margin).to_le_bytes());
    buf.extend_from_slice(&f32_to_f16(d2_margin).to_le_bytes());
    buf.extend_from_slice(&cur_tok.to_le_bytes());
    for &id in &ctx_tail[ctx_tail.len().saturating_sub(ctx_len)..] {
        buf.extend_from_slice(&id.to_le_bytes());
    }
    for &id in &drafts[..n_draft] {
        buf.extend_from_slice(&id.to_le_bytes());
    }
    for &id in &verified[..n_ver] {
        buf.extend_from_slice(&id.to_le_bytes());
    }
    buf
}

fn count_hardneg_records_in_file(path: &Path) -> u64 {
    let Ok(mut f) = File::open(path) else {
        return 0;
    };
    let mut buf = Vec::new();
    if f.read_to_end(&mut buf).is_err() {
        return 0;
    }
    let mut pos = 0usize;
    let mut count = 0u64;
    while pos + 30 <= buf.len() {
        if &buf[pos..pos + 4] != FLYWHEEL_MAGIC {
            break;
        }
        let ver = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap());
        if ver != FLYWHEEL_HARDNEG_VER {
            break;
        }
        let ctx_len = u16::from_le_bytes(buf[pos + 16..pos + 18].try_into().unwrap()) as usize;
        let n_draft = buf[pos + 18] as usize;
        let n_ver = buf[pos + 20] as usize;
        let rec_len = 30 + (ctx_len + n_draft + n_ver) * 4;
        if pos + rec_len > buf.len() {
            break;
        }
        pos += rec_len;
        count += 1;
    }
    count
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct HardnegRecord {
    pub ts: u64,
    pub ctx_tail: Vec<u32>,
    pub cur_tok: u32,
    pub drafts: Vec<u32>,
    pub verified: Vec<u32>,
    pub accepted: u8,
    pub d1_margin: f32,
    pub d2_margin: f32,
}

/// Read `FRMF` v1 binary speculative mismatch records from `mtp_hardneg-000..003.bin`,
/// sorted ascending by timestamp and optionally capped to the most recent `max_records`.
pub fn read_hardneg_records(dir: &Path, max_records: usize) -> Result<Vec<HardnegRecord>, String> {
    let mut recs = Vec::new();
    for i in 0..HARDNEG_SHARDS {
        let path = hardneg_shard_path(dir, i);
        if !path.is_file() {
            continue;
        }
        let mut f = File::open(&path).map_err(|e| format!("open {}: {}", path.display(), e))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| format!("read {}: {}", path.display(), e))?;
        let mut pos = 0usize;
        while pos + 30 <= buf.len() {
            if &buf[pos..pos + 4] != FLYWHEEL_MAGIC {
                break;
            }
            let ver = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap());
            if ver != FLYWHEEL_HARDNEG_VER {
                break;
            }
            let ts = u64::from_le_bytes(buf[pos + 8..pos + 16].try_into().unwrap());
            let ctx_len = u16::from_le_bytes(buf[pos + 16..pos + 18].try_into().unwrap()) as usize;
            let n_draft = buf[pos + 18] as usize;
            let accepted = buf[pos + 19];
            let n_ver = buf[pos + 20] as usize;
            let d1_margin = f16_to_f32(u16::from_le_bytes(buf[pos + 22..pos + 24].try_into().unwrap()));
            let d2_margin = f16_to_f32(u16::from_le_bytes(buf[pos + 24..pos + 26].try_into().unwrap()));
            let cur_tok = u32::from_le_bytes(buf[pos + 26..pos + 30].try_into().unwrap());
            let rec_len = 30 + (ctx_len + n_draft + n_ver) * 4;
            if pos + rec_len > buf.len() {
                break;
            }
            let mut off = pos + 30;
            let mut read_ids = |n: usize| -> Vec<u32> {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()));
                    off += 4;
                }
                v
            };
            let ctx_tail = read_ids(ctx_len);
            let drafts = read_ids(n_draft);
            let verified = read_ids(n_ver);
            recs.push(HardnegRecord {
                ts,
                ctx_tail,
                cur_tok,
                drafts,
                verified,
                accepted,
                d1_margin,
                d2_margin,
            });
            pos += rec_len;
        }
    }
    recs.sort_by_key(|r| r.ts);
    if max_records > 0 && recs.len() > max_records {
        let drop_n = recs.len() - max_records;
        recs.drain(0..drop_n);
    }
    Ok(recs)
}

fn hash_u32_slice(ids: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Write `FRMF` v1 binary speculative mismatch records cleanly into shard 0 of `dir`.
pub fn write_hardneg_records_to_dir(dir: &Path, recs: &[HardnegRecord]) -> Result<u64, String> {
    fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
    let path = hardneg_shard_path(dir, 0);
    let f = File::create(&path).map_err(|e| format!("create {}: {}", path.display(), e))?;
    let mut w = BufWriter::with_capacity(64 * 1024, f);
    let mut written = 0u64;
    for r in recs {
        let ctx_len = r.ctx_tail.len().min(u16::MAX as usize);
        let n_draft = r.drafts.len().min(u8::MAX as usize);
        let n_ver = r.verified.len().min(u8::MAX as usize);
        w.write_all(FLYWHEEL_MAGIC).map_err(|e| e.to_string())?;
        w.write_all(&FLYWHEEL_HARDNEG_VER.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&r.ts.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(ctx_len as u16).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&[n_draft as u8, r.accepted, n_ver as u8, 0]).map_err(|e| e.to_string())?;
        w.write_all(&f32_to_f16(r.d1_margin).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&f32_to_f16(r.d2_margin).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&r.cur_tok.to_le_bytes()).map_err(|e| e.to_string())?;
        for &id in &r.ctx_tail[..ctx_len] {
            w.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for &id in &r.drafts[..n_draft] {
            w.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        for &id in &r.verified[..n_ver] {
            w.write_all(&id.to_le_bytes()).map_err(|e| e.to_string())?;
        }
        written += 1;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(written)
}

/// Deduplicated, context-stratified hard-negative sampling for unbiased MTP distillation.
/// Deduplicates identical `(ctx_hash, cur_tok, accepted, pos_tok, neg_tok)` tuples, caps each
/// context prefix bucket (`first 16 tokens`) to `max_per_ctx`, and interleaves distinct buckets
/// round-robin so held-out `80/20` splits evaluate generalization across unseen contexts.
pub fn read_hardneg_records_stratified(
    dir: &Path,
    max_records: usize,
    max_per_ctx: usize,
) -> Result<Vec<HardnegRecord>, String> {
    let all = read_hardneg_records(dir, 0)?;
    if all.is_empty() {
        return Ok(Vec::new());
    }
    let cap = max_per_ctx.max(1);
    let mut seen: std::collections::HashSet<(u64, u32, u8, u32, u32)> = std::collections::HashSet::new();
    let mut buckets: BTreeMap<u64, Vec<HardnegRecord>> = BTreeMap::new();
    for r in all {
        let acc = r.accepted as usize;
        if r.ctx_tail.is_empty() || acc >= r.drafts.len() || acc >= r.verified.len() {
            continue;
        }
        let pos_tok = r.verified[acc];
        let neg_tok = r.drafts[acc];
        if pos_tok == neg_tok {
            continue;
        }
        let ctx_hash = hash_u32_slice(&r.ctx_tail);
        if !seen.insert((ctx_hash, r.cur_tok, r.accepted, pos_tok, neg_tok)) {
            continue;
        }
        let prefix_len = r.ctx_tail.len().min(16);
        let bucket_key = hash_u32_slice(&r.ctx_tail[..prefix_len]);
        let b = buckets.entry(bucket_key).or_default();
        if b.len() < cap {
            b.push(r);
        }
    }
    let mut ordered_buckets: Vec<VecDeque<HardnegRecord>> =
        buckets.into_values().map(VecDeque::from).collect();
    let mut out = Vec::new();
    loop {
        let mut progressed = false;
        for b in &mut ordered_buckets {
            if let Some(rec) = b.pop_front() {
                out.push(rec);
                progressed = true;
                if max_records > 0 && out.len() >= max_records {
                    return Ok(out);
                }
            }
        }
        if !progressed {
            break;
        }
    }
    Ok(out)
}

/// Merge & deduplicate `FRMF` v1 `mtp_hardneg-*.bin` shards from multiple hosts into `out_dir`.
pub fn merge_hardneg_dirs(
    src_dirs: &[PathBuf],
    out_dir: &Path,
    max_per_ctx: usize,
) -> Result<json::Val, String> {
    let mut seen: std::collections::HashSet<(u64, u32, u8, u32, u32)> = std::collections::HashSet::new();
    let mut buckets: BTreeMap<u64, Vec<HardnegRecord>> = BTreeMap::new();
    let mut total_in = 0usize;
    let cap = max_per_ctx.max(1);
    for sd in src_dirs {
        let Ok(recs) = read_hardneg_records(sd, 0) else { continue };
        total_in += recs.len();
        for r in recs {
            let acc = r.accepted as usize;
            if r.ctx_tail.is_empty() || acc >= r.drafts.len() || acc >= r.verified.len() {
                continue;
            }
            let pos_tok = r.verified[acc];
            let neg_tok = r.drafts[acc];
            if pos_tok == neg_tok {
                continue;
            }
            let ctx_hash = hash_u32_slice(&r.ctx_tail);
            if !seen.insert((ctx_hash, r.cur_tok, r.accepted, pos_tok, neg_tok)) {
                continue;
            }
            let prefix_len = r.ctx_tail.len().min(16);
            let bucket_key = hash_u32_slice(&r.ctx_tail[..prefix_len]);
            let b = buckets.entry(bucket_key).or_default();
            if b.len() < cap {
                b.push(r);
            }
        }
    }
    let ctx_buckets = buckets.len();
    let mut merged = Vec::new();
    let mut queues: Vec<VecDeque<HardnegRecord>> = buckets.into_values().map(VecDeque::from).collect();
    loop {
        let mut progressed = false;
        for q in &mut queues {
            if let Some(r) = q.pop_front() {
                merged.push(r);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    let written = write_hardneg_records_to_dir(out_dir, &merged)?;
    let mut m = BTreeMap::new();
    m.insert("sources".to_string(), json::Val::Num(src_dirs.len() as f64));
    m.insert("records_in".to_string(), json::Val::Num(total_in as f64));
    m.insert("context_buckets".to_string(), json::Val::Num(ctx_buckets as f64));
    m.insert("records_out".to_string(), json::Val::Num(written as f64));
    m.insert("out_dir".to_string(), json::Val::Str(out_dir.to_string_lossy().into_owned()));
    Ok(json::Val::Obj(m))
}

fn open_append_writer(path: &Path) -> Option<(BufWriter<File>, u64)> {
    let len = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let f = OpenOptions::new().create(true).append(true).open(path).ok()?;
    Some((BufWriter::with_capacity(64 * 1024, f), len))
}

fn open_truncate_writer(path: &Path) -> Option<BufWriter<File>> {
    let f = File::create(path).ok()?;
    Some(BufWriter::with_capacity(64 * 1024, f))
}

fn pick_start_shard(dir: &Path, count: usize, is_traj: bool) -> usize {
    let mut best_idx = 0usize;
    let mut best_time = SystemTime::UNIX_EPOCH;
    for i in 0..count {
        let p = if is_traj { traj_shard_path(dir, i) } else { hardneg_shard_path(dir, i) };
        if let Ok(m) = fs::metadata(&p) {
            if let Ok(mt) = m.modified() {
                if mt >= best_time {
                    best_time = mt;
                    best_idx = i;
                }
            }
        }
    }
    best_idx
}

fn format_turn_jsonl(rec: &FlywheelTurnRecord, quality: &str, reason: &str) -> String {
    let mut m = BTreeMap::new();
    m.insert("schema".to_string(), json::Val::Num(1.0));
    m.insert("ts".to_string(), json::Val::Num(unix_now() as f64));
    m.insert("req_id".to_string(), json::Val::Str(rec.req_id.clone()));
    m.insert("model".to_string(), json::Val::Str(rec.model.clone()));
    m.insert("arch".to_string(), json::Val::Str(rec.arch.clone()));
    m.insert("multi_gpu".to_string(), json::Val::Str(rec.multi_gpu.clone()));
    m.insert("conv_prefix_hash".to_string(), json::Val::Str(rec.conv_prefix_hash.clone()));
    m.insert("prompt_hash".to_string(), json::Val::Str(rec.prompt_hash.clone()));
    let msgs_val = json::parse(&redact_flywheel_text(&rec.messages_json))
        .unwrap_or_else(|_| json::Val::Arr(Vec::new()));
    m.insert("messages".to_string(), msgs_val);
    m.insert("has_tools".to_string(), json::Val::Bool(rec.has_tools));
    m.insert("prompt_tokens".to_string(), json::Val::Num(rec.prompt_tokens as f64));
    m.insert("completion_tokens".to_string(), json::Val::Num(rec.completion_tokens as f64));
    m.insert("cache_tokens".to_string(), json::Val::Num(rec.cache_tokens as f64));
    m.insert("reasoning_content".to_string(), json::Val::Str(redact_flywheel_text(&rec.reasoning_content)));
    m.insert("content".to_string(), json::Val::Str(redact_flywheel_text(&rec.content)));
    let tc_val = if rec.tool_calls_json.is_empty() {
        json::Val::Arr(Vec::new())
    } else {
        json::parse(&redact_flywheel_text(&rec.tool_calls_json))
            .unwrap_or_else(|_| json::Val::Arr(Vec::new()))
    };
    m.insert("tool_calls".to_string(), tc_val);
    m.insert("finish_reason".to_string(), json::Val::Str(rec.finish_reason.clone()));
    m.insert("pp_tps".to_string(), json::Val::Num((rec.pp_tps * 100.0).round() / 100.0));
    m.insert("tg_tps".to_string(), json::Val::Num((rec.tg_tps * 100.0).round() / 100.0));
    m.insert("draft_proposed".to_string(), json::Val::Num(rec.draft_proposed as f64));
    m.insert("draft_accepted".to_string(), json::Val::Num(rec.draft_accepted as f64));
    m.insert("quality".to_string(), json::Val::Str(quality.to_string()));
    m.insert("reject_reason".to_string(), json::Val::Str(reason.to_string()));
    let mut line = json::Val::Obj(m).to_json();
    line.push('\n');
    line
}

fn load_vocab_freq_into(path: &Path, counts: &[AtomicU32]) -> u64 {
    let Some(rows) = load_vocab_freq(path) else {
        return 0;
    };
    let mut loaded = 0u64;
    for (id, c) in rows {
        if (id as usize) < counts.len() && c > 0 {
            counts[id as usize].store(c.min(u32::MAX as u64) as u32, Ordering::Relaxed);
            loaded += 1;
        }
    }
    loaded
}

fn flush_vocab_freq(dir: &Path, counts: &[AtomicU32]) -> u64 {
    let mut nonzero: Vec<(u32, u32)> = Vec::new();
    for (id, cell) in counts.iter().enumerate() {
        let c = cell.load(Ordering::Relaxed);
        if c > 0 {
            nonzero.push((id as u32, c));
        }
    }
    let uniq = nonzero.len() as u64;
    if nonzero.is_empty() {
        return 0;
    }
    nonzero.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    nonzero.truncate(VOCAB_TOP_K);
    let mut out = String::with_capacity(nonzero.len() * 14 + 64);
    out.push_str("# ferrum vocab freq v1\n");
    for (id, c) in nonzero {
        out.push_str(&format!("{} {}\n", id, c));
    }
    let dst = dir.join("vocab_freq.txt");
    let tmp = dir.join("vocab_freq.txt.tmp");
    if fs::write(&tmp, out).is_ok() {
        let _ = fs::rename(&tmp, &dst);
    }
    uniq
}

/// Load `<flywheel-dir>/vocab_freq.txt` (`<token_id> <count>` per line, `#` comments ignored).
pub fn load_vocab_freq(path: &Path) -> Option<Vec<(u32, u64)>> {
    let text = fs::read_to_string(path).ok()?;
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut it = line.split_whitespace();
        let (Some(a), Some(b)) = (it.next(), it.next()) else {
            continue;
        };
        if let (Ok(id), Ok(c)) = (a.parse::<u32>(), b.parse::<u64>()) {
            if c > 0 {
                out.push((id, c));
            }
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

impl FlywheelCollector {
    pub fn start(cfg: FlywheelConfig) -> Result<Arc<Self>, String> {
        fs::create_dir_all(&cfg.dir)
            .map_err(|e| format!("flywheel create_dir {}: {}", cfg.dir.display(), e))?;
        let max_mb = cfg.max_mb.max(8);
        let mut vocab_counts = Vec::with_capacity(cfg.vocab_size);
        for _ in 0..cfg.vocab_size {
            vocab_counts.push(AtomicU32::new(0));
        }
        let init_vocab_uniq = load_vocab_freq_into(&cfg.dir.join("vocab_freq.txt"), &vocab_counts);
        let init_disk = dir_data_bytes(&cfg.dir);
        let mut init_hn = 0u64;
        for i in 0..HARDNEG_SHARDS {
            init_hn += count_hardneg_records_in_file(&hardneg_shard_path(&cfg.dir, i));
        }
        let shared = Arc::new(SharedState {
            dir: cfg.dir.clone(),
            max_mb,
            queue: Mutex::new(VecDeque::with_capacity(QUEUE_CAP)),
            cv: Condvar::new(),
            stop: AtomicBool::new(false),
            vocab_counts,
            tokens_prompt: AtomicU64::new(0),
            tokens_completion: AtomicU64::new(0),
            gold_turns: AtomicU64::new(0),
            rejected_turns: AtomicU64::new(0),
            draft_proposed: AtomicU64::new(0),
            draft_accepted: AtomicU64::new(0),
            hardneg_records: AtomicU64::new(init_hn),
            dropped_events: AtomicU64::new(0),
            disk_bytes: AtomicU64::new(init_disk),
            turns_since_vocab_flush: AtomicU64::new(0),
            vocab_unique: AtomicU64::new(init_vocab_uniq),
        });
        let s_bg = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("ferrum-flywheel".to_string())
            .spawn(move || writer_loop(s_bg))
            .map_err(|e| format!("flywheel spawn worker: {}", e))?;
        Ok(Arc::new(Self {
            shared,
            worker: Mutex::new(Some(handle)),
        }))
    }

    /// Lock-free atomic update for draft totals and generated token frequency histogram.
    #[inline]
    pub fn record_spec_stats(&self, proposed: usize, accepted: usize, out_toks: &[u32]) {
        if proposed > 0 {
            self.shared.draft_proposed.fetch_add(proposed as u64, Ordering::Relaxed);
            self.shared.draft_accepted.fetch_add(accepted as u64, Ordering::Relaxed);
        }
        self.record_tokens(out_toks);
    }

    #[inline]
    pub fn record_tokens(&self, toks: &[u32]) {
        let len = self.shared.vocab_counts.len();
        for &id in toks {
            let idx = id as usize;
            if idx < len {
                #[allow(deprecated)]
                let _ = self.shared.vocab_counts[idx].fetch_update(
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                    |v| v.checked_add(1),
                );
            }
        }
    }

    /// Non-blocking enqueue for Layer 1 speculative mismatch hard-negatives.
    pub fn try_record_spec_mismatch(
        &self,
        ctx_tail: Vec<u32>,
        cur_tok: u32,
        drafts: Vec<u32>,
        verified: Vec<u32>,
        accepted: u8,
        d1_margin: f32,
        d2_margin: f32,
    ) {
        self.try_push(FlywheelEvent::SpecMismatch {
            ts: unix_now(),
            ctx_tail,
            cur_tok,
            drafts,
            verified,
            accepted,
            d1_margin,
            d2_margin,
        });
    }

    /// Non-blocking enqueue for Layer 2 completed turn trajectories.
    pub fn try_record_turn(&self, rec: FlywheelTurnRecord) {
        self.try_push(FlywheelEvent::TurnComplete(rec));
    }

    fn try_push(&self, ev: FlywheelEvent) {
        if self.shared.stop.load(Ordering::Relaxed) {
            return;
        }
        let Ok(mut q) = self.shared.queue.try_lock() else {
            self.shared.dropped_events.fetch_add(1, Ordering::Relaxed);
            return;
        };
        if q.len() >= QUEUE_CAP {
            self.shared.dropped_events.fetch_add(1, Ordering::Relaxed);
            return;
        }
        q.push_back(ev);
        self.shared.cv.notify_one();
    }

    /// Drain queued events, flush buffered writers, and atomically update `vocab_freq.txt`.
    pub fn flush(&self) {
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        {
            let mut q = self.shared.queue.lock().unwrap();
            q.push_back(FlywheelEvent::Flush(Arc::clone(&done)));
            self.shared.cv.notify_one();
        }
        let (mu, cv) = &*done;
        let g = mu.lock().unwrap();
        let _ = cv.wait_timeout_while(g, Duration::from_secs(5), |finished| !*finished);
    }

    pub fn status_json(&self) -> json::Val {
        let qlen = self.shared.queue.lock().map(|q| q.len()).unwrap_or(0);
        let mut m = BTreeMap::new();
        m.insert("enabled".to_string(), json::Val::Bool(true));
        m.insert("dir".to_string(), json::Val::Str(self.shared.dir.to_string_lossy().into_owned()));
        m.insert("max_mb".to_string(), json::Val::Num(self.shared.max_mb as f64));
        m.insert("disk_bytes".to_string(), json::Val::Num(self.shared.disk_bytes.load(Ordering::Relaxed) as f64));
        m.insert("tokens_prompt".to_string(), json::Val::Num(self.shared.tokens_prompt.load(Ordering::Relaxed) as f64));
        m.insert("tokens_completion".to_string(), json::Val::Num(self.shared.tokens_completion.load(Ordering::Relaxed) as f64));
        m.insert("gold_turns".to_string(), json::Val::Num(self.shared.gold_turns.load(Ordering::Relaxed) as f64));
        m.insert("rejected_turns".to_string(), json::Val::Num(self.shared.rejected_turns.load(Ordering::Relaxed) as f64));
        m.insert("draft_proposed".to_string(), json::Val::Num(self.shared.draft_proposed.load(Ordering::Relaxed) as f64));
        m.insert("draft_accepted".to_string(), json::Val::Num(self.shared.draft_accepted.load(Ordering::Relaxed) as f64));
        m.insert("hardneg_records".to_string(), json::Val::Num(self.shared.hardneg_records.load(Ordering::Relaxed) as f64));
        m.insert("vocab_unique".to_string(), json::Val::Num(self.shared.vocab_unique.load(Ordering::Relaxed) as f64));
        m.insert("dropped_events".to_string(), json::Val::Num(self.shared.dropped_events.load(Ordering::Relaxed) as f64));
        m.insert("queue_len".to_string(), json::Val::Num(qlen as f64));
        json::Val::Obj(m)
    }
}

impl Drop for FlywheelCollector {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        {
            if let Ok(mut q) = self.shared.queue.lock() {
                q.push_back(FlywheelEvent::Shutdown);
                self.shared.cv.notify_all();
            }
        }
        if let Ok(mut g) = self.worker.lock() {
            if let Some(h) = g.take() {
                let _ = h.join();
            }
        }
    }
}

fn writer_loop(s: Arc<SharedState>) {
    let total_cap = s.max_mb.saturating_mul(1024 * 1024);
    let traj_shard_cap = ((total_cap * 3 / 4) / (TRAJ_SHARDS as u64)).max(1024 * 1024);
    let hn_shard_cap = ((total_cap / 4) / (HARDNEG_SHARDS as u64)).max(1024 * 1024);

    let mut traj_idx = pick_start_shard(&s.dir, TRAJ_SHARDS, true);
    let (mut traj_w, mut traj_len) = open_append_writer(&traj_shard_path(&s.dir, traj_idx))
        .map(|(w, l)| (Some(w), l))
        .unwrap_or((None, 0));

    let mut hn_idx = pick_start_shard(&s.dir, HARDNEG_SHARDS, false);
    let (mut hn_w, mut hn_len) = open_append_writer(&hardneg_shard_path(&s.dir, hn_idx))
        .map(|(w, l)| (Some(w), l))
        .unwrap_or((None, 0));

    let flush_writers = |tw: &mut Option<BufWriter<File>>, hw: &mut Option<BufWriter<File>>| {
        if let Some(w) = tw.as_mut() {
            let _ = w.flush();
        }
        if let Some(w) = hw.as_mut() {
            let _ = w.flush();
        }
        let uniq = flush_vocab_freq(&s.dir, &s.vocab_counts);
        s.vocab_unique.store(uniq, Ordering::Relaxed);
        s.disk_bytes.store(dir_data_bytes(&s.dir), Ordering::Relaxed);
    };

    loop {
        let ev = {
            let mut q = s.queue.lock().unwrap();
            while q.is_empty() && !s.stop.load(Ordering::Relaxed) {
                let (nq, _) = s.cv.wait_timeout(q, Duration::from_secs(2)).unwrap();
                q = nq;
                if q.is_empty() {
                    if let Some(w) = traj_w.as_mut() {
                        let _ = w.flush();
                    }
                    if let Some(w) = hn_w.as_mut() {
                        let _ = w.flush();
                    }
                }
            }
            match q.pop_front() {
                Some(e) => e,
                None => break,
            }
        };

        match ev {
            FlywheelEvent::SpecMismatch { ts, ctx_tail, cur_tok, drafts, verified, accepted, d1_margin, d2_margin } => {
                let rec = encode_hardneg_record(ts, &ctx_tail, cur_tok, &drafts, &verified, accepted, d1_margin, d2_margin);
                if hn_len + rec.len() as u64 > hn_shard_cap {
                    if let Some(w) = hn_w.as_mut() {
                        let _ = w.flush();
                    }
                    hn_idx = (hn_idx + 1) % HARDNEG_SHARDS;
                    hn_w = open_truncate_writer(&hardneg_shard_path(&s.dir, hn_idx));
                    hn_len = 0;
                    s.disk_bytes.store(dir_data_bytes(&s.dir), Ordering::Relaxed);
                }
                if let Some(w) = hn_w.as_mut() {
                    if w.write_all(&rec).is_ok() {
                        hn_len += rec.len() as u64;
                        s.hardneg_records.fetch_add(1, Ordering::Relaxed);
                        s.disk_bytes.fetch_add(rec.len() as u64, Ordering::Relaxed);
                    }
                }
            }
            FlywheelEvent::TurnComplete(rec) => {
                let (quality, reason) = classify_turn_quality(
                    &rec.content,
                    &rec.reasoning_content,
                    rec.completion_tokens,
                    &rec.finish_reason,
                    &rec.tool_calls_json,
                    rec.started_in_think,
                    rec.rescued_tool_call,
                );
                let line = format_turn_jsonl(&rec, quality, reason);
                let blen = line.len() as u64;
                if traj_len + blen > traj_shard_cap {
                    if let Some(w) = traj_w.as_mut() {
                        let _ = w.flush();
                    }
                    traj_idx = (traj_idx + 1) % TRAJ_SHARDS;
                    traj_w = open_truncate_writer(&traj_shard_path(&s.dir, traj_idx));
                    traj_len = 0;
                    s.disk_bytes.store(dir_data_bytes(&s.dir), Ordering::Relaxed);
                }
                if let Some(w) = traj_w.as_mut() {
                    if w.write_all(line.as_bytes()).is_ok() {
                        traj_len += blen;
                        s.tokens_prompt.fetch_add(rec.prompt_tokens as u64, Ordering::Relaxed);
                        s.tokens_completion.fetch_add(rec.completion_tokens as u64, Ordering::Relaxed);
                        if quality == "gold" {
                            s.gold_turns.fetch_add(1, Ordering::Relaxed);
                        } else {
                            s.rejected_turns.fetch_add(1, Ordering::Relaxed);
                        }
                        s.disk_bytes.fetch_add(blen, Ordering::Relaxed);
                    }
                }
                let tc = s.turns_since_vocab_flush.fetch_add(1, Ordering::Relaxed) + 1;
                if tc % VOCAB_FLUSH_EVERY_TURNS == 0 {
                    let uniq = flush_vocab_freq(&s.dir, &s.vocab_counts);
                    s.vocab_unique.store(uniq, Ordering::Relaxed);
                }
            }
            FlywheelEvent::Flush(done) => {
                flush_writers(&mut traj_w, &mut hn_w);
                let (mu, cv) = &*done;
                if let Ok(mut g) = mu.lock() {
                    *g = true;
                    cv.notify_all();
                }
            }
            FlywheelEvent::Shutdown => {
                flush_writers(&mut traj_w, &mut hn_w);
                break;
            }
        }
    }
    flush_writers(&mut traj_w, &mut hn_w);
}

/// Summarize on-disk flywheel shards for `ferrum flywheel status`.
pub fn summarize_dir(dir: &Path, max_mb: u64) -> json::Val {
    let mut gold = 0u64;
    let mut rej = 0u64;
    let mut tp = 0u64;
    let mut tc = 0u64;
    for i in 0..TRAJ_SHARDS {
        let p = traj_shard_path(dir, i);
        let Ok(f) = File::open(&p) else { continue; };
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if let Ok(v) = json::parse(&line) {
                match v.get("quality").and_then(|x| x.as_str()) {
                    Some("gold") => gold += 1,
                    Some("rejected") => rej += 1,
                    _ => {}
                }
                tp += v.get("prompt_tokens").and_then(|x| x.as_usize()).unwrap_or(0) as u64;
                tc += v.get("completion_tokens").and_then(|x| x.as_usize()).unwrap_or(0) as u64;
            }
        }
    }
    let mut hn = 0u64;
    for i in 0..HARDNEG_SHARDS {
        hn += count_hardneg_records_in_file(&hardneg_shard_path(dir, i));
    }
    let vu = load_vocab_freq(&dir.join("vocab_freq.txt")).map(|v| v.len() as u64).unwrap_or(0);
    let mut m = BTreeMap::new();
    m.insert("dir".to_string(), json::Val::Str(dir.to_string_lossy().into_owned()));
    m.insert("max_mb".to_string(), json::Val::Num(max_mb as f64));
    m.insert("disk_bytes".to_string(), json::Val::Num(dir_data_bytes(dir) as f64));
    m.insert("tokens_prompt".to_string(), json::Val::Num(tp as f64));
    m.insert("tokens_completion".to_string(), json::Val::Num(tc as f64));
    m.insert("gold_turns".to_string(), json::Val::Num(gold as f64));
    m.insert("rejected_turns".to_string(), json::Val::Num(rej as f64));
    m.insert("hardneg_records".to_string(), json::Val::Num(hn as f64));
    m.insert("vocab_unique".to_string(), json::Val::Num(vu as f64));
    json::Val::Obj(m)
}

/// Export deduplicated `sft_chatml.jsonl`, paired `dpo_pairs.jsonl` (0 lines if none), and `manifest.json`.
pub fn export_dataset(dir: &Path, out_dir: &Path) -> Result<json::Val, String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("create_dir {}: {}", out_dir.display(), e))?;
    let mut seen: std::collections::HashSet<(String, String)> = std::collections::HashSet::new();
    let mut rows: Vec<(u64, String, String, String, json::Val)> = Vec::new();
    for i in 0..TRAJ_SHARDS {
        let p = traj_shard_path(dir, i);
        let Ok(f) = File::open(&p) else { continue; };
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            let Ok(v) = json::parse(&line) else { continue; };
            let ph = v.get("prompt_hash").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let cph = v.get("conv_prefix_hash").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let content = v.get("content").and_then(|x| x.as_str()).unwrap_or("");
            let reason = v.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("");
            let ch = fnv1a_hex(&format!("{}\n{}", reason, content));
            if !seen.insert((ph.clone(), ch)) {
                continue;
            }
            let ts = v.get("ts").and_then(|x| x.as_usize()).unwrap_or(0) as u64;
            rows.push((ts, cph, ph, v.get("quality").and_then(|x| x.as_str()).unwrap_or("").to_string(), v));
        }
    }
    rows.sort_by_key(|r| r.0);

    let sft_path = out_dir.join("sft_chatml.jsonl");
    let mut sft_w = BufWriter::new(File::create(&sft_path).map_err(|e| e.to_string())?);
    let mut sft_n = 0u64;
    let mut rej_by_prefix: HashMap<String, Vec<(u64, json::Val)>> = HashMap::new();
    let mut dpo_pairs: Vec<String> = Vec::new();

    for (ts, cph, ph, qual, v) in rows {
        let pair_key = if !cph.is_empty() { cph } else { ph };
        if qual == "gold" {
            let mut msgs = v
                .get("messages")
                .and_then(|x| x.as_arr())
                .map(|s| s.to_vec())
                .unwrap_or_default();
            let mut asst = BTreeMap::new();
            asst.insert("role".to_string(), json::Val::Str("assistant".to_string()));
            asst.insert("content".to_string(), json::Val::Str(v.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string()));
            if let Some(rc) = v.get("reasoning_content").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                asst.insert("reasoning_content".to_string(), json::Val::Str(rc.to_string()));
            }
            if let Some(tcs) = v.get("tool_calls").and_then(|x| x.as_arr()).filter(|a| !a.is_empty()) {
                asst.insert("tool_calls".to_string(), json::Val::Arr(tcs.to_vec()));
            }
            msgs.push(json::Val::Obj(asst.clone()));
            let mut rec = BTreeMap::new();
            rec.insert("messages".to_string(), json::Val::Arr(msgs));
            if let Some(m) = v.get("model") {
                rec.insert("model".to_string(), m.clone());
            }
            let _ = writeln!(sft_w, "{}", json::Val::Obj(rec).to_json());
            sft_n += 1;

            if let Some(rejs) = rej_by_prefix.remove(&pair_key) {
                for (_, rv) in rejs {
                    let mut pair = BTreeMap::new();
                    pair.insert("conv_prefix_hash".to_string(), json::Val::Str(pair_key.clone()));
                    pair.insert("messages".to_string(), v.get("messages").cloned().unwrap_or_else(|| json::Val::Arr(Vec::new())));
                    pair.insert("chosen".to_string(), json::Val::Str(v.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string()));
                    pair.insert("rejected".to_string(), json::Val::Str(rv.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string()));
                    pair.insert("reject_reason".to_string(), rv.get("reject_reason").cloned().unwrap_or_else(|| json::Val::Str(String::new())));
                    dpo_pairs.push(json::Val::Obj(pair).to_json());
                }
            }
        } else if qual == "rejected" && !pair_key.is_empty() {
            rej_by_prefix.entry(pair_key).or_default().push((ts, v));
        }
    }
    sft_w.flush().map_err(|e| e.to_string())?;

    let dpo_path = out_dir.join("dpo_pairs.jsonl");
    let mut dpo_w = BufWriter::new(File::create(&dpo_path).map_err(|e| e.to_string())?);
    for line in &dpo_pairs {
        let _ = writeln!(dpo_w, "{}", line);
    }
    dpo_w.flush().map_err(|e| e.to_string())?;

    let mut hn_n = 0u64;
    for i in 0..HARDNEG_SHARDS {
        hn_n += count_hardneg_records_in_file(&hardneg_shard_path(dir, i));
    }
    let mut man = BTreeMap::new();
    man.insert("schema".to_string(), json::Val::Num(1.0));
    man.insert("exported_at".to_string(), json::Val::Num(unix_now() as f64));
    man.insert("source_dir".to_string(), json::Val::Str(dir.to_string_lossy().into_owned()));
    man.insert("sft_count".to_string(), json::Val::Num(sft_n as f64));
    man.insert("dpo_count".to_string(), json::Val::Num(dpo_pairs.len() as f64));
    man.insert("hardneg_records".to_string(), json::Val::Num(hn_n as f64));
    man.insert("sft_file".to_string(), json::Val::Str(sft_path.to_string_lossy().into_owned()));
    man.insert("dpo_file".to_string(), json::Val::Str(dpo_path.to_string_lossy().into_owned()));
    let man_val = json::Val::Obj(man);
    fs::write(out_dir.join("manifest.json"), man_val.to_json()).map_err(|e| e.to_string())?;
    Ok(man_val)
}

/// Mix configuration for `ferrum flywheel mix` (unified multi-host PC + lab trajectory mixer).
#[derive(Clone, Debug)]
pub struct MixSource {
    pub label: String,
    pub path: PathBuf,
}

#[derive(Clone, Debug)]
pub struct MixConfig {
    pub sources: Vec<MixSource>,
    pub out_dir: PathBuf,
    pub val_ratio: f64,
    pub max_sft: Option<usize>,
    pub max_domain_share: f64,
    pub ko_min_ratio: f64,
    pub tool_boost: f64,
    pub seed: u64,
}

impl Default for MixConfig {
    fn default() -> Self {
        Self {
            sources: Vec::new(),
            out_dir: PathBuf::from("flywheel_mix"),
            val_ratio: 0.10,
            max_sft: None,
            max_domain_share: 0.60,
            ko_min_ratio: 0.15,
            tool_boost: 1.5,
            seed: 42,
        }
    }
}

pub fn parse_mix_source(raw: &str) -> MixSource {
    let s = raw.trim();
    if let Some((lbl, path_s)) = s.split_once('=') {
        let lt = lbl.trim();
        let pt = path_s.trim();
        if !lt.is_empty()
            && !pt.is_empty()
            && lt.len() <= 32
            && !lt.contains('/')
            && !lt.contains('\\')
            && !lt.contains(':')
        {
            return MixSource {
                label: lt.to_string(),
                path: PathBuf::from(pt),
            };
        }
    }
    let pb = PathBuf::from(s);
    let label = pb
        .file_stem()
        .and_then(|x| x.to_str())
        .filter(|x| !x.is_empty())
        .unwrap_or("src")
        .to_string();
    MixSource { label, path: pb }
}

#[derive(Clone, Debug)]
struct MixedTurn {
    source_label: String,
    ts: u64,
    pair_key: String,
    resp_hash: String,
    messages: Vec<json::Val>,
    reasoning_content: String,
    content: String,
    tool_calls: Vec<json::Val>,
    quality: String,
    reject_reason: String,
    model: String,
    bucket: &'static str,
}

fn contains_hangul(s: &str) -> bool {
    s.chars().any(|ch| {
        let c = ch as u32;
        (0xAC00..=0xD7A3).contains(&c)
            || (0x3130..=0x318F).contains(&c)
            || (0x1100..=0x11FF).contains(&c)
    })
}

fn classify_domain_bucket(
    messages: &[json::Val],
    content: &str,
    has_tools: bool,
    tool_calls: &[json::Val],
) -> &'static str {
    if has_tools || !tool_calls.is_empty() {
        return "tool_use";
    }
    if content.contains("<tool_call>") || content.contains("\"tool_calls\"") {
        return "tool_use";
    }
    let mut all_user = String::new();
    for m in messages {
        if let Some(c) = m.get("content").and_then(|x| x.as_str()) {
            all_user.push_str(c);
            all_user.push('\n');
        }
    }
    if contains_hangul(content) || contains_hangul(&all_user) {
        return "korean";
    }
    let has_code = content.contains("```")
        || ["fn ", "pub fn ", "impl ", "struct ", "def ", "class ", "#include", "SELECT "]
            .iter()
            .any(|k| content.contains(k));
    if has_code {
        return "code";
    }
    "general"
}

fn redact_json_val(v: &json::Val) -> json::Val {
    match v {
        json::Val::Str(s) => json::Val::Str(redact_flywheel_text(s)),
        json::Val::Arr(arr) => json::Val::Arr(arr.iter().map(redact_json_val).collect()),
        json::Val::Obj(obj) => {
            let mut m = BTreeMap::new();
            for (k, val) in obj {
                m.insert(k.clone(), redact_json_val(val));
            }
            json::Val::Obj(m)
        }
        other => other.clone(),
    }
}

fn parse_mixed_turn_from_json(v: &json::Val, source_label: &str, fallback_ts: u64) -> Option<MixedTurn> {
    let ts = v
        .get("ts")
        .and_then(|x| x.as_f64())
        .map(|x| x.max(0.0) as u64)
        .unwrap_or(fallback_ts);
    let model = v
        .get("model")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();

    let (mut messages, content_raw, reasoning_raw, tool_calls_raw, finish_opt, qual_opt, rej_opt, has_tools_flag, cph, ph) =
        if v.get("messages").is_some() && (v.get("content").is_some() || v.get("quality").is_some() || v.get("schema").is_some()) {
            // Schema 1: Flywheel v1 turn record
            let msgs = v
                .get("messages")
                .and_then(|x| x.as_arr())
                .map(|a| a.to_vec())
                .unwrap_or_default();
            let c = v.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let r = v.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let tcs = v
                .get("tool_calls")
                .and_then(|x| x.as_arr())
                .map(|a| a.to_vec())
                .unwrap_or_default();
            let fr = v.get("finish_reason").and_then(|x| x.as_str()).map(|s| s.to_string());
            let q = v.get("quality").and_then(|x| x.as_str()).map(|s| s.to_string());
            let rr = v.get("reject_reason").and_then(|x| x.as_str()).map(|s| s.to_string());
            let ht = v.get("has_tools").and_then(|x| x.as_bool()).unwrap_or(!tcs.is_empty());
            let cph = v.get("conv_prefix_hash").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let ph = v.get("prompt_hash").and_then(|x| x.as_str()).unwrap_or("").to_string();
            (msgs, c, r, tcs, fr, q, rr, ht, cph, ph)
        } else if let Some(arr) = v.get("messages").and_then(|x| x.as_arr()) {
            // Schema 2: Exported ChatML {"messages": [...]}
            if arr.is_empty() {
                return None;
            }
            let last = arr.last()?;
            if last.get("role").and_then(|x| x.as_str()) == Some("assistant") {
                let msgs = arr[..arr.len() - 1].to_vec();
                let c = last.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let r = last.get("reasoning_content").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let tcs = last
                    .get("tool_calls")
                    .and_then(|x| x.as_arr())
                    .map(|a| a.to_vec())
                    .unwrap_or_default();
                let ht = !tcs.is_empty()
                    || msgs.iter().any(|m| m.get("role").and_then(|x| x.as_str()) == Some("tool"));
                let cph = v.get("conv_prefix_hash").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let ph = v.get("prompt_hash").and_then(|x| x.as_str()).unwrap_or("").to_string();
                (msgs, c, r, tcs, None, None, None, ht, cph, ph)
            } else {
                return None;
            }
        } else if let Some(conv) = v.get("conversations").and_then(|x| x.as_arr()) {
            // Schema 3b: ShareGPT legacy {"conversations": [{"from"/"role", "value"/"content"}]}
            let mut msgs = Vec::with_capacity(conv.len());
            for item in conv {
                let role_raw = item
                    .get("role")
                    .or_else(|| item.get("from"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("user");
                let role = match role_raw {
                    "human" => "user",
                    "gpt" | "bot" | "model" => "assistant",
                    other => other,
                };
                let text = item
                    .get("content")
                    .or_else(|| item.get("value"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("");
                let mut m = BTreeMap::new();
                m.insert("role".to_string(), json::Val::Str(role.to_string()));
                m.insert("content".to_string(), json::Val::Str(text.to_string()));
                if let Some(tcs) = item.get("tool_calls") {
                    m.insert("tool_calls".to_string(), tcs.clone());
                }
                msgs.push(json::Val::Obj(m));
            }
            if msgs.is_empty() || msgs.last()?.get("role").and_then(|x| x.as_str()) != Some("assistant") {
                return None;
            }
            let last = msgs.pop()?;
            let c = last.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let tcs = last
                .get("tool_calls")
                .and_then(|x| x.as_arr())
                .map(|a| a.to_vec())
                .unwrap_or_default();
            let ht = !tcs.is_empty()
                || msgs.iter().any(|m| m.get("role").and_then(|x| x.as_str()) == Some("tool"));
            (msgs, c, String::new(), tcs, None, None, None, ht, String::new(), String::new())
        } else if v.get("prompt").is_some() || v.get("input").is_some() {
            // Schema 3a: Legacy harness archive {"prompt"/"input", "response"/"output", "tool_calls"?}
            let ptxt = v
                .get("prompt")
                .or_else(|| v.get("input"))
                .and_then(|x| x.as_str())
                .unwrap_or("");
            let rtxt = v
                .get("response")
                .or_else(|| v.get("output"))
                .and_then(|x| x.as_str())
                .unwrap_or("");
            let rcnt = v
                .get("reasoning_content")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let tcs = v
                .get("tool_calls")
                .and_then(|x| x.as_arr())
                .map(|a| a.to_vec())
                .unwrap_or_default();
            let mut um = BTreeMap::new();
            um.insert("role".to_string(), json::Val::Str("user".to_string()));
            um.insert("content".to_string(), json::Val::Str(ptxt.to_string()));
            let msgs = vec![json::Val::Obj(um)];
            let ht = v.get("has_tools").and_then(|x| x.as_bool()).unwrap_or(!tcs.is_empty());
            let fr = v.get("finish_reason").and_then(|x| x.as_str()).map(|s| s.to_string());
            let q = v.get("quality").and_then(|x| x.as_str()).map(|s| s.to_string());
            (msgs, rtxt.to_string(), rcnt, tcs, fr, q, None, ht, String::new(), String::new())
        } else {
            return None;
        };

    // Normalize & redact every string field.
    for m in &mut messages {
        *m = redact_json_val(m);
    }
    let content = redact_flywheel_text(&content_raw);
    let reasoning_content = redact_flywheel_text(&reasoning_raw);
    let tool_calls: Vec<json::Val> = tool_calls_raw.iter().map(redact_json_val).collect();
    let tool_calls_json = if tool_calls.is_empty() {
        "[]".to_string()
    } else {
        json::Val::Arr(tool_calls.clone()).to_json()
    };
    let finish_reason = finish_opt.unwrap_or_else(|| {
        if !tool_calls.is_empty() {
            "tool_calls".to_string()
        } else {
            "stop".to_string()
        }
    });
    let eval_n = if content.trim().is_empty() && reasoning_content.trim().is_empty() && tool_calls.is_empty() {
        0
    } else {
        1
    };
    let (cls_q, cls_r) = classify_turn_quality(
        &content,
        &reasoning_content,
        eval_n,
        &finish_reason,
        &tool_calls_json,
        false,
        false,
    );
    let (quality, reject_reason) = if let Some(q) = qual_opt {
        if cls_q == "rejected" {
            ("rejected".to_string(), cls_r.to_string())
        } else if q == "gold" || q == "rejected" {
            (q, rej_opt.unwrap_or_default())
        } else {
            (cls_q.to_string(), cls_r.to_string())
        }
    } else {
        (cls_q.to_string(), cls_r.to_string())
    };
    let prompt_json = json::Val::Arr(messages.clone()).to_json();
    let pair_key = if !cph.is_empty() {
        cph
    } else if !ph.is_empty() {
        ph
    } else {
        fnv1a_hex(&prompt_json)
    };
    let resp_hash = fnv1a_hex(&format!("{}\n{}\n{}", reasoning_content, content, tool_calls_json));
    let bucket = classify_domain_bucket(&messages, &content, has_tools_flag, &tool_calls);

    Some(MixedTurn {
        source_label: source_label.to_string(),
        ts,
        pair_key,
        resp_hash,
        messages,
        reasoning_content,
        content,
        tool_calls,
        quality,
        reject_reason,
        model,
        bucket,
    })
}

fn turn_to_sft_jsonl(t: &MixedTurn) -> String {
    let mut msgs = t.messages.clone();
    let mut asst = BTreeMap::new();
    asst.insert("role".to_string(), json::Val::Str("assistant".to_string()));
    asst.insert("content".to_string(), json::Val::Str(t.content.clone()));
    if !t.reasoning_content.is_empty() {
        asst.insert("reasoning_content".to_string(), json::Val::Str(t.reasoning_content.clone()));
    }
    if !t.tool_calls.is_empty() {
        asst.insert("tool_calls".to_string(), json::Val::Arr(t.tool_calls.clone()));
    }
    msgs.push(json::Val::Obj(asst));
    let mut rec = BTreeMap::new();
    rec.insert("messages".to_string(), json::Val::Arr(msgs));
    rec.insert("source".to_string(), json::Val::Str(t.source_label.clone()));
    rec.insert("bucket".to_string(), json::Val::Str(t.bucket.to_string()));
    rec.insert("pair_key".to_string(), json::Val::Str(t.pair_key.clone()));
    if !t.model.is_empty() {
        rec.insert("model".to_string(), json::Val::Str(t.model.clone()));
    }
    json::Val::Obj(rec).to_json()
}

fn hash_unit_f64(s: &str) -> f64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    ((h >> 11) as f64) / ((1u64 << 53) as f64)
}

/// Mix multi-host Flywheel shard directories and legacy PC/lab harness JSONL files into a
/// deduplicated, redacted, skew-rebalanced train/val dataset (`sft_train.jsonl`, `sft_val.jsonl`,
/// `dpo_pairs.jsonl`, `vocab_freq_merged.txt`, `mtp_hardneg_merged.bin`, `mix_manifest.json`).
pub fn mix_trajectories(cfg: &MixConfig) -> Result<json::Val, String> {
    if cfg.sources.is_empty() {
        return Err("mix requires at least one --source".to_string());
    }
    fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("create_dir {}: {}", cfg.out_dir.display(), e))?;

    let mut all_turns: Vec<MixedTurn> = Vec::new();
    let mut per_source_in: BTreeMap<String, u64> = BTreeMap::new();
    let mut vocab_merged: HashMap<u32, u64> = HashMap::new();
    let mut hardneg_all: Vec<HardnegRecord> = Vec::new();
    let mut fallback_ts = 1u64;

    for src in &cfg.sources {
        if src.path.is_dir() {
            let mut traj_files: Vec<PathBuf> = Vec::new();
            if let Ok(rd) = fs::read_dir(&src.path) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if let Some(nm) = p.file_name().and_then(|s| s.to_str()) {
                        if nm.starts_with("trajectories") && nm.ends_with(".jsonl") && p.is_file() {
                            traj_files.push(p);
                        }
                    }
                }
            }
            traj_files.sort();
            for tf in traj_files {
                let Ok(f) = File::open(&tf) else { continue; };
                for line in BufReader::new(f).lines().map_while(Result::ok) {
                    let lt = line.trim();
                    if lt.is_empty() { continue; }
                    if let Ok(v) = json::parse(lt) {
                        if let Some(t) = parse_mixed_turn_from_json(&v, &src.label, fallback_ts) {
                            fallback_ts += 1;
                            *per_source_in.entry(src.label.clone()).or_insert(0) += 1;
                            all_turns.push(t);
                        }
                    }
                }
            }
            if let Some(vf) = load_vocab_freq(&src.path.join("vocab_freq.txt")) {
                for (id, c) in vf {
                    *vocab_merged.entry(id).or_insert(0) += c;
                }
            }
            if let Ok(hns) = read_hardneg_records(&src.path, 0) {
                hardneg_all.extend(hns);
            }
        } else if src.path.is_file() {
            let f = File::open(&src.path)
                .map_err(|e| format!("open {}: {}", src.path.display(), e))?;
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                let lt = line.trim();
                if lt.is_empty() { continue; }
                if let Ok(v) = json::parse(lt) {
                    if let Some(t) = parse_mixed_turn_from_json(&v, &src.label, fallback_ts) {
                        fallback_ts += 1;
                        *per_source_in.entry(src.label.clone()).or_insert(0) += 1;
                        all_turns.push(t);
                    }
                }
            }
        } else {
            return Err(format!("mix source not found: {}", src.path.display()));
        }
    }

    all_turns.sort_by_key(|t| t.ts);

    // 1. Cross-host deduplication & DPO pairing.
    let mut seen: std::collections::HashSet<(String, String)> = std::collections::HashSet::new();
    let mut dedup_dropped = 0u64;
    let mut gold_turns: Vec<MixedTurn> = Vec::new();
    let mut rej_by_prefix: HashMap<String, Vec<MixedTurn>> = HashMap::new();
    let mut dpo_pairs: Vec<String> = Vec::new();

    for t in all_turns {
        if !seen.insert((t.pair_key.clone(), t.resp_hash.clone())) {
            dedup_dropped += 1;
            continue;
        }
        if t.quality == "gold" {
            if let Some(rejs) = rej_by_prefix.remove(&t.pair_key) {
                for rv in rejs {
                    let chosen_txt = if t.content.trim().is_empty() && !t.tool_calls.is_empty() {
                        json::Val::Arr(t.tool_calls.clone()).to_json()
                    } else {
                        t.content.clone()
                    };
                    let rej_txt = if rv.content.trim().is_empty() && !rv.tool_calls.is_empty() {
                        json::Val::Arr(rv.tool_calls.clone()).to_json()
                    } else {
                        rv.content.clone()
                    };
                    if chosen_txt.trim().is_empty() || rej_txt.trim().is_empty() || chosen_txt == rej_txt {
                        continue;
                    }
                    let mut pair = BTreeMap::new();
                    pair.insert("conv_prefix_hash".to_string(), json::Val::Str(t.pair_key.clone()));
                    pair.insert("messages".to_string(), json::Val::Arr(t.messages.clone()));
                    pair.insert("chosen".to_string(), json::Val::Str(chosen_txt));
                    pair.insert("rejected".to_string(), json::Val::Str(rej_txt));
                    pair.insert("chosen_source".to_string(), json::Val::Str(t.source_label.clone()));
                    pair.insert("rejected_source".to_string(), json::Val::Str(rv.source_label.clone()));
                    pair.insert("reject_reason".to_string(), json::Val::Str(rv.reject_reason.clone()));
                    dpo_pairs.push(json::Val::Obj(pair).to_json());
                }
            }
            gold_turns.push(t);
        } else if t.quality == "rejected" && !t.pair_key.is_empty() {
            rej_by_prefix.entry(t.pair_key.clone()).or_default().push(t);
        }
    }

    // 2. Bucket & skew-rebalance gold turns.
    let bucket_order = ["tool_use", "korean", "code", "general"];
    let mut by_bucket: BTreeMap<&'static str, Vec<MixedTurn>> = BTreeMap::new();
    let mut buckets_before: BTreeMap<String, u64> = BTreeMap::new();
    for b in bucket_order {
        by_bucket.insert(b, Vec::new());
    }
    for t in gold_turns {
        *buckets_before.entry(t.bucket.to_string()).or_insert(0) += 1;
        by_bucket.entry(t.bucket).or_default().push(t);
    }
    let total_gold_dedup: usize = by_bucket.values().map(|v| v.len()).sum();
    for items in by_bucket.values_mut() {
        items.sort_by(|a, b| {
            let ha = fnv1a_hex(&format!("{}|{}|{}", cfg.seed, a.pair_key, a.resp_hash));
            let hb = fnv1a_hex(&format!("{}|{}|{}", cfg.seed, b.pair_key, b.resp_hash));
            ha.cmp(&hb)
        });
    }

    let max_share = cfg.max_domain_share.clamp(0.25, 1.0);
    if max_share < 0.9999 {
        // Iteratively cap any bucket exceeding `max_share` of total when other buckets are non-empty.
        for _ in 0..4 {
            let tot: usize = by_bucket.values().map(|v| v.len()).sum();
            let mut changed = false;
            for &b in &bucket_order {
                let len = by_bucket.get(b).map(|v| v.len()).unwrap_or(0);
                let other = tot.saturating_sub(len);
                if other == 0 || len == 0 {
                    continue;
                }
                let cap = ((max_share * (other as f64)) / (1.0 - max_share)).floor().max(1.0) as usize;
                if len > cap {
                    if let Some(vec) = by_bucket.get_mut(b) {
                        vec.truncate(cap);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    let mut selected: Vec<MixedTurn> = Vec::new();
    let available_after_share: usize = by_bucket.values().map(|v| v.len()).sum();
    if let Some(limit) = cfg.max_sft {
        if limit < available_after_share && limit > 0 {
            let mut taken: BTreeMap<&'static str, usize> = BTreeMap::new();
            let mut rem = limit;
            // Reserve Korean floor first if available.
            let ko_avail = by_bucket.get("korean").map(|v| v.len()).unwrap_or(0);
            let ko_want = ((limit as f64) * cfg.ko_min_ratio.clamp(0.0, 1.0)).ceil() as usize;
            let ko_take = ko_want.min(ko_avail).min(rem);
            taken.insert("korean", ko_take);
            rem -= ko_take;
            // Distribute remaining budget weighted by `tool_boost` for tool_use.
            while rem > 0 {
                let mut progressed = false;
                let weights: [(&str, f64); 4] = [
                    ("tool_use", cfg.tool_boost.max(1.0)),
                    ("korean", 1.0),
                    ("code", 1.0),
                    ("general", 1.0),
                ];
                let mut best_b: Option<&'static str> = None;
                let mut best_score = f64::INFINITY;
                for (b, w) in weights {
                    let av = by_bucket.get(b).map(|v| v.len()).unwrap_or(0);
                    let cur = *taken.get(b).unwrap_or(&0);
                    if cur >= av {
                        continue;
                    }
                    let max_b = ((limit as f64) * max_share).ceil().max(1.0) as usize;
                    if max_share < 0.9999 && cur >= max_b && available_after_share > max_b {
                        continue;
                    }
                    let sc = (cur as f64) / w;
                    if sc < best_score {
                        best_score = sc;
                        best_b = Some(b);
                    }
                }
                if let Some(b) = best_b {
                    *taken.entry(b).or_insert(0) += 1;
                    rem -= 1;
                    progressed = true;
                }
                if !progressed {
                    // Relax max_share cap if no bucket could absorb remaining slots.
                    for &b in &bucket_order {
                        let av = by_bucket.get(b).map(|v| v.len()).unwrap_or(0);
                        let cur = *taken.get(b).unwrap_or(&0);
                        if cur < av && rem > 0 {
                            *taken.entry(b).or_insert(0) += 1;
                            rem -= 1;
                            progressed = true;
                            break;
                        }
                    }
                }
                if !progressed {
                    break;
                }
            }
            for &b in &bucket_order {
                let take = *taken.get(b).unwrap_or(&0);
                if let Some(mut vec) = by_bucket.remove(b) {
                    vec.truncate(take);
                    selected.extend(vec);
                }
            }
        } else {
            for &b in &bucket_order {
                if let Some(vec) = by_bucket.remove(b) {
                    selected.extend(vec);
                }
            }
        }
    } else {
        for &b in &bucket_order {
            if let Some(vec) = by_bucket.remove(b) {
                selected.extend(vec);
            }
        }
    }
    let skew_capped = total_gold_dedup.saturating_sub(selected.len()) as u64;

    let mut buckets_after: BTreeMap<String, u64> = BTreeMap::new();
    let mut per_source_out: BTreeMap<String, u64> = BTreeMap::new();
    for t in &selected {
        *buckets_after.entry(t.bucket.to_string()).or_insert(0) += 1;
        *per_source_out.entry(t.source_label.clone()).or_insert(0) += 1;
    }

    // 3. Leak-free deterministic prefix-grouped train/val split.
    let mut groups: BTreeMap<String, Vec<MixedTurn>> = BTreeMap::new();
    for t in selected {
        groups.entry(t.pair_key.clone()).or_default().push(t);
    }
    let val_ratio = cfg.val_ratio.clamp(0.0, 0.5);
    let mut train_groups: Vec<(f64, Vec<MixedTurn>)> = Vec::new();
    let mut val_groups: Vec<(f64, Vec<MixedTurn>)> = Vec::new();
    for (pk, items) in groups {
        let u = hash_unit_f64(&format!("{}|split|{}", cfg.seed, pk));
        if val_ratio > 0.0 && u < val_ratio {
            val_groups.push((u, items));
        } else {
            train_groups.push((u, items));
        }
    }
    if val_ratio > 0.0 && train_groups.len() + val_groups.len() >= 2 {
        if val_groups.is_empty() {
            train_groups.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            if let Some(g) = train_groups.drain(0..1).next() {
                val_groups.push(g);
            }
        } else if train_groups.is_empty() {
            val_groups.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            if let Some(g) = val_groups.drain(0..1).next() {
                train_groups.push(g);
            }
        }
    }

    let train_path = cfg.out_dir.join("sft_train.jsonl");
    let val_path = cfg.out_dir.join("sft_val.jsonl");
    let mut train_w = BufWriter::new(File::create(&train_path).map_err(|e| e.to_string())?);
    let mut val_w = BufWriter::new(File::create(&val_path).map_err(|e| e.to_string())?);
    let mut sft_train_n = 0u64;
    let mut sft_val_n = 0u64;
    for (_, items) in train_groups {
        for t in items {
            let _ = writeln!(train_w, "{}", turn_to_sft_jsonl(&t));
            sft_train_n += 1;
        }
    }
    for (_, items) in val_groups {
        for t in items {
            let _ = writeln!(val_w, "{}", turn_to_sft_jsonl(&t));
            sft_val_n += 1;
        }
    }
    train_w.flush().map_err(|e| e.to_string())?;
    val_w.flush().map_err(|e| e.to_string())?;

    let dpo_path = cfg.out_dir.join("dpo_pairs.jsonl");
    let mut dpo_w = BufWriter::new(File::create(&dpo_path).map_err(|e| e.to_string())?);
    for line in &dpo_pairs {
        let _ = writeln!(dpo_w, "{}", line);
    }
    dpo_w.flush().map_err(|e| e.to_string())?;

    // 4. Merge vocab frequencies.
    let mut vf_rows: Vec<(u32, u64)> = vocab_merged.into_iter().filter(|&(_, c)| c > 0).collect();
    vf_rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    vf_rows.truncate(VOCAB_TOP_K);
    let vocab_path = cfg.out_dir.join("vocab_freq_merged.txt");
    let mut vf_txt = String::with_capacity(vf_rows.len() * 14 + 64);
    vf_txt.push_str("# ferrum vocab freq merged v1\n");
    for (id, c) in &vf_rows {
        vf_txt.push_str(&format!("{} {}\n", id, c));
    }
    fs::write(&vocab_path, vf_txt).map_err(|e| e.to_string())?;

    // 5. Deduplicate & merge FRMF v1 hard-negatives.
    hardneg_all.sort_by_key(|r| r.ts);
    let mut hn_seen: std::collections::HashSet<(u64, u32, u8, Vec<u32>, Vec<u32>, Vec<u32>)> =
        std::collections::HashSet::new();
    let hn_path = cfg.out_dir.join("mtp_hardneg_merged.bin");
    let mut hn_w = BufWriter::new(File::create(&hn_path).map_err(|e| e.to_string())?);
    let mut hn_written = 0u64;
    for r in hardneg_all {
        let key = (r.ts, r.cur_tok, r.accepted, r.ctx_tail.clone(), r.drafts.clone(), r.verified.clone());
        if hn_seen.insert(key) {
            let enc = encode_hardneg_record(
                r.ts, &r.ctx_tail, r.cur_tok, &r.drafts, &r.verified, r.accepted, r.d1_margin, r.d2_margin,
            );
            hn_w.write_all(&enc).map_err(|e| e.to_string())?;
            hn_written += 1;
        }
    }
    hn_w.flush().map_err(|e| e.to_string())?;

    let to_obj = |m: &BTreeMap<String, u64>| -> json::Val {
        let mut o = BTreeMap::new();
        for (k, &v) in m {
            o.insert(k.clone(), json::Val::Num(v as f64));
        }
        json::Val::Obj(o)
    };
    let mut man = BTreeMap::new();
    man.insert("schema".to_string(), json::Val::Num(1.0));
    man.insert("mixed_at".to_string(), json::Val::Num(unix_now() as f64));
    man.insert("sources_in".to_string(), to_obj(&per_source_in));
    man.insert("sources_out".to_string(), to_obj(&per_source_out));
    man.insert("buckets_before".to_string(), to_obj(&buckets_before));
    man.insert("buckets_after".to_string(), to_obj(&buckets_after));
    man.insert("sft_train_count".to_string(), json::Val::Num(sft_train_n as f64));
    man.insert("sft_val_count".to_string(), json::Val::Num(sft_val_n as f64));
    man.insert("dpo_count".to_string(), json::Val::Num(dpo_pairs.len() as f64));
    man.insert("hardneg_records".to_string(), json::Val::Num(hn_written as f64));
    man.insert("vocab_unique".to_string(), json::Val::Num(vf_rows.len() as f64));
    man.insert("dedup_dropped".to_string(), json::Val::Num(dedup_dropped as f64));
    man.insert("skew_capped".to_string(), json::Val::Num(skew_capped as f64));
    man.insert("sft_train_file".to_string(), json::Val::Str(train_path.to_string_lossy().into_owned()));
    man.insert("sft_val_file".to_string(), json::Val::Str(val_path.to_string_lossy().into_owned()));
    man.insert("dpo_file".to_string(), json::Val::Str(dpo_path.to_string_lossy().into_owned()));
    man.insert("vocab_file".to_string(), json::Val::Str(vocab_path.to_string_lossy().into_owned()));
    man.insert("hardneg_file".to_string(), json::Val::Str(hn_path.to_string_lossy().into_owned()));
    let man_val = json::Val::Obj(man);
    fs::write(cfg.out_dir.join("mix_manifest.json"), man_val.to_json())
        .map_err(|e| e.to_string())?;
    Ok(man_val)
}

fn post_flush_http(port: u16) -> Result<String, String> {
    let addr = format!("127.0.0.1:{}", port);
    let mut s = TcpStream::connect(&addr).map_err(|e| format!("connect {}: {}", addr, e))?;
    let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
    let req = format!(
        "POST /v1/flywheel/flush HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}",
        port
    );
    s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    let mut resp = String::new();
    s.read_to_string(&mut resp).map_err(|e| e.to_string())?;
    let body = resp.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or(&resp);
    Ok(body.to_string())
}

pub fn run_cli(args: &[String]) -> i32 {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("status");
    let mut dir = std::env::var("FERRUM_FLYWHEEL_DIR")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("flywheel"));
    let mut out_dir = dir.join("export");
    let mut port: Option<u16> = None;
    let mut max_mb = std::env::var("FERRUM_FLYWHEEL_MAX_MB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(512);
    let mut mix_cfg = MixConfig::default();
    let mut merge_srcs: Vec<PathBuf> = Vec::new();
    let mut max_per_ctx = 8usize;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" | "-d" if i + 1 < args.len() => {
                i += 1;
                dir = PathBuf::from(&args[i]);
            }
            "--src" if i + 1 < args.len() => {
                i += 1;
                merge_srcs.push(PathBuf::from(&args[i]));
            }
            "--max-per-ctx" if i + 1 < args.len() => {
                i += 1;
                max_per_ctx = args[i].parse().unwrap_or(max_per_ctx).max(1);
            }
            "--source" if i + 1 < args.len() => {
                i += 1;
                mix_cfg.sources.push(parse_mix_source(&args[i]));
            }
            "--sources" if i + 1 < args.len() => {
                i += 1;
                for part in args[i].split(',') {
                    if !part.trim().is_empty() {
                        mix_cfg.sources.push(parse_mix_source(part));
                        merge_srcs.push(PathBuf::from(part.trim()));
                    }
                }
            }
            "--out" | "-o" if i + 1 < args.len() => {
                i += 1;
                out_dir = PathBuf::from(&args[i]);
                mix_cfg.out_dir = out_dir.clone();
            }
            "--val-ratio" if i + 1 < args.len() => {
                i += 1;
                mix_cfg.val_ratio = args[i].parse().unwrap_or(mix_cfg.val_ratio);
            }
            "--max-sft" if i + 1 < args.len() => {
                i += 1;
                mix_cfg.max_sft = args[i].parse().ok();
            }
            "--max-domain-share" if i + 1 < args.len() => {
                i += 1;
                mix_cfg.max_domain_share = args[i].parse().unwrap_or(mix_cfg.max_domain_share);
            }
            "--ko-min-ratio" if i + 1 < args.len() => {
                i += 1;
                mix_cfg.ko_min_ratio = args[i].parse().unwrap_or(mix_cfg.ko_min_ratio);
            }
            "--tool-boost" if i + 1 < args.len() => {
                i += 1;
                mix_cfg.tool_boost = args[i].parse().unwrap_or(mix_cfg.tool_boost);
            }
            "--seed" if i + 1 < args.len() => {
                i += 1;
                mix_cfg.seed = args[i].parse().unwrap_or(mix_cfg.seed);
            }
            "--port" | "-p" if i + 1 < args.len() => {
                i += 1;
                port = args[i].parse().ok();
            }
            "--max-mb" if i + 1 < args.len() => {
                i += 1;
                max_mb = args[i].parse().unwrap_or(max_mb);
            }
            _ => {}
        }
        i += 1;
    }
    match sub {
        "status" => {
            println!("{}", summarize_dir(&dir, max_mb).to_json());
            0
        }
        "export" => match export_dataset(&dir, &out_dir) {
            Ok(v) => {
                println!("{}", v.to_json());
                0
            }
            Err(e) => {
                eprintln!("ferrum flywheel export: {}", e);
                1
            }
        },
        "mix" => match mix_trajectories(&mix_cfg) {
            Ok(v) => {
                println!("{}", v.to_json());
                0
            }
            Err(e) => {
                eprintln!("ferrum flywheel mix: {}", e);
                1
            }
        },
        "merge-hardneg" => {
            if merge_srcs.is_empty() {
                merge_srcs.push(dir.clone());
            }
            match merge_hardneg_dirs(&merge_srcs, &out_dir, max_per_ctx) {
                Ok(v) => {
                    println!("{}", v.to_json());
                    0
                }
                Err(e) => {
                    eprintln!("ferrum flywheel merge-hardneg: {}", e);
                    1
                }
            }
        }
        "flush" => {
            if let Some(p) = port {
                match post_flush_http(p) {
                    Ok(body) => {
                        println!("{}", body);
                        0
                    }
                    Err(e) => {
                        eprintln!("ferrum flywheel flush: {}", e);
                        1
                    }
                }
            } else {
                println!("{}", summarize_dir(&dir, max_mb).to_json());
                0
            }
        }
        _ => {
            eprintln!(
                "Usage: ferrum flywheel <status|export|flush|mix|merge-hardneg> [--dir DIR] [--src DIR] [--source [label=]PATH] [--sources A,B] [--max-per-ctx N] [--out OUT_DIR] [--port N]"
            );
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flywheel_redaction_and_quality_classification() {
        let fake_sk = format!("{}1234567890abcdef1234", "sk-");
        let fake_ip = format!("{}.{}.{}.{}", 100, 88, 12, 34);
        let raw = format!(
            "auth Bearer abc123.def_456 key={} \"api_key\":\"secret99\" host={} public=8.8.8.8",
            fake_sk, fake_ip
        );
        let red = redact_flywheel_text(&raw);
        assert!(!red.contains("abc123"), "bearer leaked: {red}");
        assert!(!red.contains("1234567890abcdef"), "sk leaked: {red}");
        assert!(!red.contains("secret99"), "api_key leaked: {red}");
        assert!(!red.contains(&fake_ip), "ts-ip leaked: {red}");
        assert!(red.contains("8.8.8.8"), "non-ts ip over-redacted: {red}");

        assert_eq!(classify_turn_quality("ok", "", 4, "stop", "[]", false, false).0, "gold");
        assert_eq!(classify_turn_quality("bad\u{FFFD}", "", 4, "stop", "[]", false, false), ("rejected", "ufffd"));
        assert_eq!(classify_turn_quality("", "", 0, "stop", "[]", false, false), ("rejected", "empty"));
        assert_eq!(classify_turn_quality("<think>cut", "", 20, "length", "[]", false, false), ("rejected", "unclosed_think_length"));
        assert_eq!(classify_turn_quality("ok", "", 5, "stop", "[]", false, true), ("rejected", "rescued_tool_call"));
        assert_eq!(
            classify_turn_quality("", "", 8, "tool_calls", r#"[{"function":{"name":"f","arguments":"{\"a\":1}"}}]"#, false, false).0,
            "gold"
        );
        assert_eq!(
            classify_turn_quality("", "", 8, "tool_calls", r#"[{"function":{"name":"f","arguments":"bad"}}]"#, false, false),
            ("rejected", "malformed_tool_args")
        );
    }

    #[test]
    fn flywheel_collector_rotation_hardneg_and_export_with_and_without_dpo() {
        let base = std::env::temp_dir().join(format!("ferrum_fw_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let cfg = FlywheelConfig {
            dir: base.clone(),
            max_mb: 8,
            vocab_size: 128,
        };
        let fw = FlywheelCollector::start(cfg).unwrap();
        fw.record_spec_stats(3, 1, &[7, 7, 42]);
        fw.try_record_spec_mismatch(vec![1, 2, 3], 4, vec![5, 6, 7], vec![5, 9], 1, 0.8, 0.3);
        let mk = |req_id: &str, cph: &str, ph: &str, content: &str, fr: &str| FlywheelTurnRecord {
            req_id: req_id.to_string(),
            model: "qwen4-test".to_string(),
            arch: "qwen4exp".to_string(),
            multi_gpu: "single".to_string(),
            conv_prefix_hash: cph.to_string(),
            prompt_hash: ph.to_string(),
            messages_json: r#"[{"role":"user","content":"hi Bearer secretTok1"}]"#.to_string(),
            has_tools: false,
            prompt_tokens: 10,
            completion_tokens: 5,
            cache_tokens: 2,
            reasoning_content: "step".to_string(),
            content: content.to_string(),
            tool_calls_json: "[]".to_string(),
            finish_reason: fr.to_string(),
            pp_tps: 300.0,
            tg_tps: 100.0,
            draft_proposed: 3,
            draft_accepted: 1,
            started_in_think: false,
            rescued_tool_call: false,
        };
        // Only gold first -> verify export emits 0 DPO pairs gracefully.
        fw.try_record_turn(mk("r1", "p1", "h1", "good answer", "stop"));
        fw.try_record_turn(mk("r1dup", "p1", "h1", "good answer", "stop"));
        fw.flush();
        let out0 = base.join("exp0");
        let man0 = export_dataset(&base, &out0).unwrap();
        assert_eq!(man0.get("sft_count").and_then(|x| x.as_usize()), Some(1));
        assert_eq!(man0.get("dpo_count").and_then(|x| x.as_usize()), Some(0));
        assert_eq!(man0.get("hardneg_records").and_then(|x| x.as_usize()), Some(1));
        assert_eq!(fs::read_to_string(out0.join("dpo_pairs.jsonl")).unwrap(), "");
        let sft_txt = fs::read_to_string(out0.join("sft_chatml.jsonl")).unwrap();
        assert!(!sft_txt.contains("secretTok1"));

        // Now add rejected + subsequent gold sharing prefix hash -> 1 DPO pair!
        fw.try_record_turn(mk("r2", "p2", "h2", "bad\u{FFFD} answer", "stop"));
        fw.try_record_turn(mk("r3", "p2", "h3", "fixed answer", "stop"));
        fw.flush();
        let vf = load_vocab_freq(&base.join("vocab_freq.txt")).unwrap();
        assert_eq!(vf[0], (7, 2));
        assert_eq!(vf[1], (42, 1));
        let out1 = base.join("exp1");
        let man1 = export_dataset(&base, &out1).unwrap();
        assert_eq!(man1.get("sft_count").and_then(|x| x.as_usize()), Some(2));
        assert_eq!(man1.get("dpo_count").and_then(|x| x.as_usize()), Some(1));
        let st = fw.status_json();
        assert_eq!(st.get("hardneg_records").and_then(|x| x.as_usize()), Some(1));
        assert_eq!(st.get("draft_accepted").and_then(|x| x.as_usize()), Some(1));

        drop(fw);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn v021_flywheel_multi_host_mixer_skew_cap_dpo_and_leak_free_split() {
        let base = std::env::temp_dir().join(format!("ferrum_v021_mix_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let pc_dir = base.join("pc_fw");
        let lab_dir = base.join("lab_fw");
        let legacy_file = base.join("legacy.jsonl");
        let out_dir = base.join("mixed");
        fs::create_dir_all(&base).unwrap();

        let mk_turn = |req_id: &str, cph: &str, ph: &str, msg: &str, content: &str, fr: &str, tc: &str, has_tools: bool| FlywheelTurnRecord {
            req_id: req_id.to_string(),
            model: "qwen4".to_string(),
            arch: "qwen4exp".to_string(),
            multi_gpu: "single".to_string(),
            conv_prefix_hash: cph.to_string(),
            prompt_hash: ph.to_string(),
            messages_json: format!(r#"[{{"role":"user","content":"{}"}}]"#, msg),
            has_tools,
            prompt_tokens: 10,
            completion_tokens: 8,
            cache_tokens: 0,
            reasoning_content: String::new(),
            content: content.to_string(),
            tool_calls_json: tc.to_string(),
            finish_reason: fr.to_string(),
            pp_tps: 200.0,
            tg_tps: 90.0,
            draft_proposed: 2,
            draft_accepted: 1,
            started_in_think: false,
            rescued_tool_call: false,
        };

        // PC: 20 general turns (skew), 2 tool_use turns, 1 rejected turn (secret + U+FFFD)
        let fw_pc = FlywheelCollector::start(FlywheelConfig { dir: pc_dir.clone(), max_mb: 8, vocab_size: 64 }).unwrap();
        fw_pc.record_spec_stats(2, 1, &[5, 5, 9]);
        fw_pc.try_record_spec_mismatch(vec![1, 2], 3, vec![4], vec![5], 0, 0.2, 0.0);
        for i in 0..20 {
            fw_pc.try_record_turn(mk_turn(&format!("g{}", i), &format!("pg{}", i), &format!("hg{}", i), "ok?", &format!("plain reply {} Bearer secretPC", i), "stop", "[]", false));
        }
        fw_pc.try_record_turn(mk_turn("t1", "pt1", "ht1", "list", "", "tool_calls", r#"[{"function":{"name":"ls","arguments":"{\"path\":\".\"}"}}]"#, true));
        fw_pc.try_record_turn(mk_turn("dpo_r", "shared_pref", "hr1", "fix", "broken\u{FFFD} answer", "stop", "[]", false));
        fw_pc.flush();
        drop(fw_pc);

        // lab: duplicate of g0 (cross-host dedup), 2 korean turns, matching gold for shared_pref (cross-host DPO!)
        let fw_lab = FlywheelCollector::start(FlywheelConfig { dir: lab_dir.clone(), max_mb: 8, vocab_size: 64 }).unwrap();
        fw_lab.record_spec_stats(2, 1, &[5, 11]);
        fw_lab.try_record_spec_mismatch(vec![1, 2], 3, vec![4], vec![5], 0, 0.2, 0.0); // dup hardneg
        fw_lab.try_record_spec_mismatch(vec![2, 3], 4, vec![6], vec![7], 0, 0.3, 0.0);
        fw_lab.try_record_turn(mk_turn("g0dup", "pg0", "hg0", "ok?", "plain reply 0 Bearer secretPC", "stop", "[]", false));
        fw_lab.try_record_turn(mk_turn("ko1", "pko1", "hko1", "안녕", "안녕하세요 반갑습니다.", "stop", "[]", false));
        fw_lab.try_record_turn(mk_turn("ko2", "pko2", "hko2", "설명해줘", "텐서 병렬화 설명입니다.", "stop", "[]", false));
        std::thread::sleep(std::time::Duration::from_millis(1100)); // ensure gold ts >= rejected ts for DPO ordering
        fw_lab.try_record_turn(mk_turn("dpo_g", "shared_pref", "hr2", "fix", "fixed clean answer", "stop", "[]", false));
        fw_lab.flush();
        drop(fw_lab);

        // Legacy PC/lab harness archive schema (missing quality/schema fields)
        let fake_ip = format!("{}.{}.{}.{}", 100, 90, 1, 2);
        let legacy_lines = format!(
            "{{\"prompt\":\"legacy tool {}\",\"output\":\"\",\"tool_calls\":[{{\"function\":{{\"name\":\"read\",\"arguments\":\"{{\\\"p\\\":\\\"a\\\"}}\"}}}}]}}\n\
             {{\"conversations\":[{{\"from\":\"human\",\"value\":\"hello\"}},{{\"from\":\"gpt\",\"value\":\"fn main() {{}}\"}}]}}\n",
            fake_ip
        );
        fs::write(&legacy_file, legacy_lines).unwrap();

        let man = mix_trajectories(&MixConfig {
            sources: vec![
                MixSource { label: "pc".to_string(), path: pc_dir },
                MixSource { label: "lab".to_string(), path: lab_dir },
                MixSource { label: "legacy".to_string(), path: legacy_file },
            ],
            out_dir: out_dir.clone(),
            val_ratio: 0.25,
            max_sft: None,
            max_domain_share: 0.60,
            ko_min_ratio: 0.15,
            tool_boost: 1.5,
            seed: 42,
        }).unwrap();

        assert!(man.get("dedup_dropped").and_then(|x| x.as_usize()).unwrap_or(0) >= 1);
        assert!(man.get("skew_capped").and_then(|x| x.as_usize()).unwrap_or(0) >= 1, "man={}", man.to_json());
        assert_eq!(man.get("dpo_count").and_then(|x| x.as_usize()), Some(1), "expected cross-host DPO pair");
        assert_eq!(man.get("hardneg_records").and_then(|x| x.as_usize()), Some(2), "expected deduped hardnegs");
        let after = man.get("buckets_after").unwrap();
        let tot_after = man.get("sft_train_count").and_then(|x| x.as_usize()).unwrap()
            + man.get("sft_val_count").and_then(|x| x.as_usize()).unwrap();
        let gen_after = after.get("general").and_then(|x| x.as_usize()).unwrap_or(0);
        let tool_after = after.get("tool_use").and_then(|x| x.as_usize()).unwrap_or(0);
        let ko_after = after.get("korean").and_then(|x| x.as_usize()).unwrap_or(0);
        assert_eq!(tool_after, 2, "expected both flywheel + legacy tool_use kept");
        assert_eq!(ko_after, 2, "expected both korean turns kept");
        assert!((gen_after as f64) / (tot_after as f64) <= 0.65, "skew cap failed: {}/{}", gen_after, tot_after);

        // Verify redaction and leak-free prefix split.
        let train_txt = fs::read_to_string(out_dir.join("sft_train.jsonl")).unwrap();
        let val_txt = fs::read_to_string(out_dir.join("sft_val.jsonl")).unwrap();
        assert!(!train_txt.contains("secretPC") && !val_txt.contains("secretPC"));
        assert!(!train_txt.contains(&fake_ip) && !val_txt.contains(&fake_ip));
        let mut train_pks = std::collections::HashSet::new();
        for ln in train_txt.lines().filter(|l| !l.trim().is_empty()) {
            let v = json::parse(ln).unwrap();
            train_pks.insert(v.get("pair_key").unwrap().as_str().unwrap().to_string());
        }
        for ln in val_txt.lines().filter(|l| !l.trim().is_empty()) {
            let v = json::parse(ln).unwrap();
            let pk = v.get("pair_key").unwrap().as_str().unwrap();
            assert!(!train_pks.contains(pk), "prefix leak detected for {pk}");
        }

        // Verify merged vocab frequencies (token 5 summed 2+1=3).
        let vf = load_vocab_freq(&out_dir.join("vocab_freq_merged.txt")).unwrap();
        assert_eq!(vf[0], (5, 3));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn v024_hardneg_stratified_dedup_and_merge() {
        let base = std::env::temp_dir().join(format!("ferrum_v024_hn_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let d1 = base.join("host_a");
        let d2 = base.join("host_b");
        let out = base.join("merged");
        let mk = |ts: u64, ctx: Vec<u32>, cur: u32, d: u32, v: u32| HardnegRecord {
            ts, ctx_tail: ctx, cur_tok: cur, drafts: vec![d], verified: vec![v], accepted: 0, d1_margin: 0.2, d2_margin: 0.0,
        };
        // Host A: 6 records on context 1 (2 exact duplicates) + 1 record on context 2
        let recs_a = vec![
            mk(1, vec![1, 2, 3], 10, 20, 30),
            mk(2, vec![1, 2, 3], 10, 20, 30), // dup
            mk(3, vec![1, 2, 3], 11, 21, 31),
            mk(4, vec![1, 2, 3], 12, 22, 32),
            mk(5, vec![1, 2, 3], 13, 23, 33),
            mk(6, vec![9, 8, 7], 10, 20, 30),
        ];
        // Host B: 1 dup of Host A + 1 new context 3
        let recs_b = vec![
            mk(7, vec![9, 8, 7], 10, 20, 30), // cross-host dup
            mk(8, vec![5, 5, 5], 10, 20, 30),
        ];
        write_hardneg_records_to_dir(&d1, &recs_a).unwrap();
        write_hardneg_records_to_dir(&d2, &recs_b).unwrap();

        // Cap 2 per ctx bucket on host_a -> yields 2 from ctx1 + 1 from ctx2 = 3 unique interleaved!
        let strat = read_hardneg_records_stratified(&d1, 10, 2).unwrap();
        assert_eq!(strat.len(), 3, "got {:?}", strat);

        let rep = merge_hardneg_dirs(&[d1, d2], &out, 2).unwrap();
        assert_eq!(rep.get("context_buckets").and_then(|v| v.as_usize()), Some(3));
        assert_eq!(rep.get("records_out").and_then(|v| v.as_usize()), Some(4));
        let _ = fs::remove_dir_all(&base);
    }
}
