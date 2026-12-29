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
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" | "-d" if i + 1 < args.len() => {
                i += 1;
                dir = PathBuf::from(&args[i]);
            }
            "--out" | "-o" if i + 1 < args.len() => {
                i += 1;
                out_dir = PathBuf::from(&args[i]);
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
            eprintln!("Usage: ferrum flywheel <status|export|flush> [--dir DIR] [--out OUT_DIR] [--port N]");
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
}
