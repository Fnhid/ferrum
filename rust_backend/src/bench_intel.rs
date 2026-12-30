//! Deterministic zero-LLM-judge cognitive intelligence benchmark (`ferrum bench-intel`, `ferrum v0.25.0`).
//!
//! Built-in 24-task catalog across 6 categories (4 tasks each):
//!   1. `math_logic`          — exact `[ANS:...]` multi-step arithmetic / CRT / bitmask / rate puzzles
//!   2. `code_bugfix`         — semantic fix verification + delimiter balance (+ optional `--exec-verify`)
//!   3. `algorithm_synthesis` — structural invariants + delimiter balance (+ optional `--exec-verify`)
//!   4. `tool_aci`            — OpenAI chat-with-tools call name, JSON args, required keys, zero extra keys
//!   5. `long_needle_state`   — multi-event override / rollback / supersedes chains
//!   6. `korean_reasoning`    — Korean causal deduction + Hangul > 0 + CJK Han == 0 + U+FFFD == 0
//!
//! Supports both live HTTP (`--url http://127.0.0.1:8080`) and zero-HTTP in-process (`-m model.gguf`).

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::agent_tools::{headless_command, http_request, run_process_with_timeout};
use crate::chat::json;
use crate::hybrid::{parse_tensor_split, parse_tensor_split_weights, BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode};
use crate::kv_cache::KvQuant;
use crate::lora::{parse_lora_scaled_args, LoraSpec};
use crate::model::{LoadOptions, Model, SpecType};
use crate::server::{complete_chat_value, ServerState};

#[derive(Clone, Debug)]
pub enum VerifySpec {
    ExactAns {
        expected: String,
        forbidden: Vec<String>,
    },
    CodeFix {
        lang: &'static str,
        must_contain_all: Vec<&'static str>,
        must_contain_any: Vec<&'static str>,
        must_not_contain: Vec<&'static str>,
        exec_harness: &'static str,
    },
    ToolCall {
        expected_name: &'static str,
        required_keys: Vec<&'static str>,
        allowed_keys: Vec<&'static str>,
        must_contain_kv: Vec<(&'static str, &'static str)>,
    },
    KoreanLogic {
        must_contain_any: Vec<&'static str>,
        must_contain_all: Vec<&'static str>,
    },
}

#[derive(Clone, Debug)]
pub struct IntelTask {
    pub id: String,
    pub category: String,
    pub prompt: String,
    pub tools_json: Option<String>,
    pub verify: VerifySpec,
    pub max_tokens: usize,
}

#[derive(Clone, Debug)]
pub struct TaskResult {
    pub id: String,
    pub category: String,
    pub passed: bool,
    pub exec_verified: bool,
    pub ufffd: usize,
    pub cjk_leak: usize,
    pub tg_tps: f64,
    pub pp_tps: f64,
    pub cache_tokens: usize,
    pub eval_tokens: usize,
    pub candidates_evaluated: usize,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub struct CategoryStat {
    pub category: String,
    pub passed: usize,
    pub total: usize,
    pub pct: f64,
    pub mean_tg: f64,
    pub mean_cache_tok: f64,
}

#[derive(Clone, Debug)]
pub struct BenchIntelReport {
    pub best_of: String,
    pub passed: usize,
    pub total: usize,
    pub score_pct: f64,
    pub ufffd_total: usize,
    pub cjk_leak_total: usize,
    pub mean_tg_tps: f64,
    pub mean_pp_tps: f64,
    pub candidates_generated_total: usize,
    pub elapsed_s: f64,
    pub categories: Vec<CategoryStat>,
    pub results: Vec<TaskResult>,
}

impl BenchIntelReport {
    pub fn to_json(&self) -> String {
        let mut root = BTreeMap::new();
        root.insert("best_of".into(), json::Val::Str(self.best_of.clone()));
        root.insert("passed".into(), json::Val::Num(self.passed as f64));
        root.insert("total".into(), json::Val::Num(self.total as f64));
        root.insert("score_pct".into(), json::Val::Num((self.score_pct * 100.0).round() / 100.0));
        root.insert("ufffd_total".into(), json::Val::Num(self.ufffd_total as f64));
        root.insert("cjk_leak_total".into(), json::Val::Num(self.cjk_leak_total as f64));
        root.insert("mean_tg_tps".into(), json::Val::Num((self.mean_tg_tps * 100.0).round() / 100.0));
        root.insert("mean_pp_tps".into(), json::Val::Num((self.mean_pp_tps * 100.0).round() / 100.0));
        root.insert(
            "candidates_generated_total".into(),
            json::Val::Num(self.candidates_generated_total as f64),
        );
        root.insert("elapsed_s".into(), json::Val::Num((self.elapsed_s * 100.0).round() / 100.0));
        let cats: Vec<json::Val> = self
            .categories
            .iter()
            .map(|c| {
                let mut m = BTreeMap::new();
                m.insert("category".into(), json::Val::Str(c.category.clone()));
                m.insert("passed".into(), json::Val::Num(c.passed as f64));
                m.insert("total".into(), json::Val::Num(c.total as f64));
                m.insert("pct".into(), json::Val::Num((c.pct * 100.0).round() / 100.0));
                m.insert("mean_tg".into(), json::Val::Num((c.mean_tg * 100.0).round() / 100.0));
                m.insert("mean_cache_tok".into(), json::Val::Num((c.mean_cache_tok * 10.0).round() / 10.0));
                json::Val::Obj(m)
            })
            .collect();
        root.insert("categories".into(), json::Val::Arr(cats));
        let tasks: Vec<json::Val> = self
            .results
            .iter()
            .map(|r| {
                let mut m = BTreeMap::new();
                m.insert("id".into(), json::Val::Str(r.id.clone()));
                m.insert("category".into(), json::Val::Str(r.category.clone()));
                m.insert("passed".into(), json::Val::Bool(r.passed));
                m.insert("exec_verified".into(), json::Val::Bool(r.exec_verified));
                m.insert("ufffd".into(), json::Val::Num(r.ufffd as f64));
                m.insert("cjk_leak".into(), json::Val::Num(r.cjk_leak as f64));
                m.insert("tg_tps".into(), json::Val::Num((r.tg_tps * 100.0).round() / 100.0));
                m.insert("pp_tps".into(), json::Val::Num((r.pp_tps * 100.0).round() / 100.0));
                m.insert("cache_tokens".into(), json::Val::Num(r.cache_tokens as f64));
                m.insert("eval_tokens".into(), json::Val::Num(r.eval_tokens as f64));
                m.insert("candidates_evaluated".into(), json::Val::Num(r.candidates_evaluated as f64));
                m.insert("reason".into(), json::Val::Str(r.reason.clone()));
                json::Val::Obj(m)
            })
            .collect();
        root.insert("results".into(), json::Val::Arr(tasks));
        json::Val::Obj(root).to_json()
    }

    pub fn format_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "ferrum bench-intel (best_of={}, elapsed={:.1}s, candidates={})\n",
            self.best_of, self.elapsed_s, self.candidates_generated_total
        ));
        out.push_str("category             | pass  | pct     | mean_tg   | cache_tok\n");
        out.push_str("---------------------+-------+---------+-----------+----------\n");
        for c in &self.categories {
            out.push_str(&format!(
                "{:<20} | {:>2}/{:<2} | {:>6.1}% | {:>9.2} | {:>9.1}\n",
                c.category, c.passed, c.total, c.pct, c.mean_tg, c.mean_cache_tok
            ));
        }
        out.push_str("---------------------+-------+---------+-----------+----------\n");
        out.push_str(&format!(
            "OVERALL              | {:>2}/{:<2} | {:>6.1}% | {:>9.2} | ufffd={} cjk_leak={}\n",
            self.passed, self.total, self.score_pct, self.mean_tg_tps, self.ufffd_total, self.cjk_leak_total
        ));
        out
    }
}

pub fn visible_answer(raw: &str) -> &str {
    if let Some(pos) = raw.rfind("</think>") {
        raw[pos + "</think>".len()..].trim()
    } else {
        raw.trim()
    }
}

#[inline]
fn is_cjk_han(ch: char) -> bool {
    matches!(ch as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF)
}

#[inline]
fn is_hangul(ch: char) -> bool {
    matches!(ch as u32, 0xAC00..=0xD7A3 | 0x1100..=0x11FF | 0x3130..=0x318F)
}

/// Extract `[ANS:<inner>]` from `vis` (using the last occurrence).
pub fn extract_ans_tag(vis: &str) -> Option<String> {
    let tag = "[ANS:";
    let start = vis.rfind(tag)?;
    let rest = &vis[start + tag.len()..];
    let end = rest.find(']')?;
    let val = rest[..end].trim();
    if val.is_empty() {
        None
    } else {
        Some(val.to_string())
    }
}

fn trailing_number(vis: &str) -> Option<String> {
    let mut best: Option<String> = None;
    let mut cur = String::new();
    for ch in vis.chars() {
        if ch.is_ascii_digit() || (ch == '-' && cur.is_empty()) {
            cur.push(ch);
        } else {
            if !cur.is_empty() && cur != "-" {
                best = Some(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if !cur.is_empty() && cur != "-" {
        best = Some(cur);
    }
    best
}

/// Lightweight balanced delimiter & string literal checker for generated code blocks.
pub fn has_balanced_delimiters(code: &str) -> bool {
    let bytes = code.as_bytes();
    let mut stack: Vec<u8> = Vec::new();
    let mut i = 0usize;
    let mut in_str: Option<u8> = None;
    let mut in_line_cmt = false;
    let mut in_block_cmt = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_line_cmt {
            if b == b'\n' {
                in_line_cmt = false;
            }
            i += 1;
            continue;
        }
        if in_block_cmt {
            if b == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                in_block_cmt = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if let Some(q) = in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == q {
                in_str = None;
            }
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'/' {
                in_line_cmt = true;
                i += 2;
                continue;
            }
            if bytes[i + 1] == b'*' {
                in_block_cmt = true;
                i += 2;
                continue;
            }
        }
        if b == b'#' {
            in_line_cmt = true;
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = Some(b'"');
            i += 1;
            continue;
        }
        // Only treat `'` as char/string quote when not a Rust lifetime like `'a` or `'static`.
        if b == b'\'' {
            if i + 2 < bytes.len() && bytes[i + 1] != b'\\' && bytes[i + 2] == b'\'' {
                i += 3;
                continue;
            }
            if i + 3 < bytes.len() && bytes[i + 1] == b'\\' && bytes[i + 3] == b'\'' {
                i += 4;
                continue;
            }
            i += 1;
            continue;
        }
        match b {
            b'(' | b'[' | b'{' => stack.push(b),
            b')' => {
                if stack.pop() != Some(b'(') {
                    return false;
                }
            }
            b']' => {
                if stack.pop() != Some(b'[') {
                    return false;
                }
            }
            b'}' => {
                if stack.pop() != Some(b'{') {
                    return false;
                }
            }
            _ => {}
        }
        i += 1;
    }
    in_str.is_none() && !in_block_cmt && stack.is_empty()
}

/// Extract the best matching fenced code block body: if `hint` is provided, prefer the
/// first fenced block containing `hint` (and not starting with `fn main(` when `hint`
/// doesn't request `fn main`). Otherwise fall back to the longest fenced block.
pub fn extract_code_block_with_hint(vis: &str, hint: Option<&str>) -> String {
    let mut blocks: Vec<String> = Vec::new();
    let mut rest = vis;
    while let Some(a) = rest.find("```") {
        let after = &rest[a + 3..];
        let body_start = after.find('\n').map(|p| p + 1).unwrap_or(0);
        let after_lang = &after[body_start..];
        let Some(b) = after_lang.find("```") else {
            break;
        };
        let block = after_lang[..b].trim();
        if !block.is_empty() {
            blocks.push(block.to_string());
        }
        rest = &after_lang[b + 3..];
    }
    if blocks.is_empty() {
        return vis.trim().to_string();
    }
    if let Some(h) = hint.filter(|s| !s.is_empty()) {
        let want_main = h.contains("fn main");
        let matching: Vec<&String> = blocks.iter().filter(|b| b.contains(h)).collect();
        if !matching.is_empty() {
            if !want_main {
                if let Some(nm) = matching.iter().find(|b| !b.trim_start().starts_with("fn main(")) {
                    return (*nm).clone();
                }
            }
            return matching[0].clone();
        }
    }
    blocks.into_iter().max_by_key(|b| b.len()).unwrap_or_default()
}

/// Extract the largest fenced code block body (or `vis.trim()` when no fence exists).
#[allow(dead_code)]
pub fn extract_code_block(vis: &str) -> String {
    extract_code_block_with_hint(vis, None)
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

static EXEC_SEQ: AtomicU64 = AtomicU64::new(1);

fn run_exec_verify(lang: &str, code: &str, harness: &str) -> Result<bool, String> {
    if harness.is_empty() {
        return Ok(false);
    }
    let seq = EXEC_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("ferrum_bintel_{}_{}", std::process::id(), seq));
    fs::create_dir_all(&dir).map_err(|e| format!("mkdir temp: {}", e))?;
    let _guard = TempDirGuard(dir.clone());
    match lang {
        "rust" => {
            let src = dir.join("sol.rs");
            let bin = dir.join(if cfg!(windows) { "sol.exe" } else { "sol" });
            let sanitized = if harness.contains("fn main") && code.contains("fn main") {
                code.replace("pub fn main(", "#[allow(dead_code)] fn _ferrum_demo_main(")
                    .replace("fn main(", "#[allow(dead_code)] fn _ferrum_demo_main(")
            } else {
                code.to_string()
            };
            let full = format!("{}\n\n{}", sanitized, harness);
            fs::write(&src, full).map_err(|e| e.to_string())?;
            let mut ccmd = headless_command("rustc");
            ccmd.args(["--edition", "2021", "-O"])
                .arg(&src)
                .arg("-o")
                .arg(&bin)
                .current_dir(&dir);
            let Ok((crc, _, cerr)) = run_process_with_timeout(ccmd, None, 15) else {
                return Err("rustc unavailable".into());
            };
            if crc != 0 {
                return Err(format!("rustc exit={}: {}", crc, cerr.lines().next().unwrap_or("")));
            }
            let mut rcmd = headless_command(&bin.to_string_lossy());
            rcmd.current_dir(&dir);
            let (rrc, _, rerr) = run_process_with_timeout(rcmd, None, 5)?;
            if rrc == 0 {
                Ok(true)
            } else {
                Err(format!("runtime exit={}: {}", rrc, rerr.lines().next().unwrap_or("")))
            }
        }
        "python" => {
            let src = dir.join("sol.py");
            let full = format!("{}\n\n{}", code, harness);
            fs::write(&src, full).map_err(|e| e.to_string())?;
            let py = if cfg!(windows) { "python" } else { "python3" };
            let mut rcmd = headless_command(py);
            rcmd.args(["-I"]).arg(&src).current_dir(&dir);
            let Ok((rc, _, rerr)) = run_process_with_timeout(rcmd, None, 6) else {
                return Err("python unavailable".into());
            };
            if rc == 0 {
                Ok(true)
            } else {
                Err(format!("python exit={}: {}", rc, rerr.lines().next().unwrap_or("")))
            }
        }
        _ => Ok(false),
    }
}

pub fn builtin_intel_tasks() -> Vec<IntelTask> {
    let tool_edit_schema = r#"[{"type":"function","function":{"name":"edit_file","description":"Edit text in a file","parameters":{"type":"object","properties":{"path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"}},"required":["path","old_string","new_string"]}}}]"#;
    let tool_grep_schema = r#"[{"type":"function","function":{"name":"grep","description":"Search regex pattern in files","parameters":{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"}},"required":["pattern"]}}}]"#;
    let tool_sh_schema = r#"[{"type":"function","function":{"name":"llm_shell","description":"Run a shell command","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]"#;
    let tool_ctm_schema = r#"[{"type":"function","function":{"name":"ctm_record","description":"Record a verified fact in Continuum","parameters":{"type":"object","properties":{"kind":{"type":"string"},"text":{"type":"string"}},"required":["kind","text"]}}}]"#;

    vec![
        // 1. math_logic (4)
        IntelTask {
            id: "math_ring_buf".into(),
            category: "math_logic".into(),
            prompt: "Compute step by step: A ring buffer of capacity 64 starts with 17 items. Producer A pushes 29, consumer pops 14, producer B pushes 23, consumer pops 31, then producer C pushes 9. How many items remain? End strictly with [ANS:<number>].".into(),
            tools_json: None,
            verify: VerifySpec::ExactAns { expected: "33".into(), forbidden: vec![] },
            max_tokens: 768,
        },
        IntelTask {
            id: "math_crt".into(),
            category: "math_logic".into(),
            prompt: "Find the smallest positive integer x such that x mod 3 = 2, x mod 5 = 3, and x mod 7 = 2. Show brief steps and end strictly with [ANS:<number>].".into(),
            tools_json: None,
            verify: VerifySpec::ExactAns { expected: "23".into(), forbidden: vec![] },
            max_tokens: 1024,
        },
        IntelTask {
            id: "math_bitmask".into(),
            category: "math_logic".into(),
            prompt: "Compute step by step: Start with x = 0b101101 (45). Compute y = ((x ^ 0b011010) & 0b111111). How many 1-bits (popcount) does y have? End strictly with [ANS:<number>].".into(),
            tools_json: None,
            verify: VerifySpec::ExactAns { expected: "5".into(), forbidden: vec![] },
            max_tokens: 768,
        },
        IntelTask {
            id: "math_work_rate".into(),
            category: "math_logic".into(),
            prompt: "Compute step by step: Worker A completes a job in 12 hours, Worker B in 15 hours, and Worker C in 20 hours. Working together simultaneously, how many hours does it take to finish one job? End strictly with [ANS:<number>].".into(),
            tools_json: None,
            verify: VerifySpec::ExactAns { expected: "5".into(), forbidden: vec![] },
            max_tokens: 768,
        },
        // 2. code_bugfix (4)
        IntelTask {
            id: "bug_rust_lifetime".into(),
            category: "code_bugfix".into(),
            prompt: "Fix this Rust function so it compiles cleanly without cloning:\n```rust\nfn first_token(s: String) -> &str { s.split_whitespace().next().unwrap_or(\"\") }\n```\nReturn the corrected function in a ```rust code block.".into(),
            tools_json: None,
            verify: VerifySpec::CodeFix {
                lang: "rust",
                must_contain_all: vec!["fn first_token", "&str"],
                must_contain_any: vec!["s: &str", "s: &'a str"],
                must_not_contain: vec!["s: String) -> &str"],
                exec_harness: "fn main() { assert_eq!(first_token(\"hello world\"), \"hello\"); assert_eq!(first_token(\"\"), \"\"); }",
            },
            max_tokens: 1024,
        },
        IntelTask {
            id: "bug_rust_bsearch".into(),
            category: "code_bugfix".into(),
            prompt: "Fix the off-by-one and underflow bugs in this Rust binary search:\n```rust\nfn bsearch(arr: &[i32], target: i32) -> Option<usize> {\n    let mut lo = 0usize;\n    let mut hi = arr.len();\n    while lo <= hi {\n        let mid = (lo + hi) / 2;\n        if arr[mid] == target { return Some(mid); }\n        if arr[mid] < target { lo = mid + 1; } else { hi = mid - 1; }\n    }\n    None\n}\n```\nReturn the fixed function in a ```rust block (must handle empty slice and target < arr[0]).".into(),
            tools_json: None,
            verify: VerifySpec::CodeFix {
                lang: "rust",
                must_contain_all: vec!["fn bsearch", "while lo < hi"],
                must_contain_any: vec!["hi = mid", "checked_sub"],
                must_not_contain: vec!["while lo <= hi"],
                exec_harness: "fn main() { assert_eq!(bsearch(&[], 5), None); assert_eq!(bsearch(&[1,3,5], 0), None); assert_eq!(bsearch(&[1,3,5], 3), Some(1)); assert_eq!(bsearch(&[1,3,5], 9), None); }",
            },
            max_tokens: 1536,
        },
        IntelTask {
            id: "bug_py_mut_default".into(),
            category: "code_bugfix".into(),
            prompt: "Fix both the mutable default argument and late-binding closure bug in Python:\n```python\ndef make_adders(n, acc=[]):\n    for i in range(n):\n        acc.append(lambda x: x + i)\n    return acc\n```\nReturn the fixed function in a ```python block.".into(),
            tools_json: None,
            verify: VerifySpec::CodeFix {
                lang: "python",
                must_contain_all: vec!["def make_adders", "None"],
                must_contain_any: vec!["i=i", "=i", "partial("],
                must_not_contain: vec!["acc=[]"],
                exec_harness: "f1 = make_adders(3); f2 = make_adders(2); assert len(f1)==3 and len(f2)==2; assert [f(10) for f in f1]==[10,11,12]",
            },
            max_tokens: 1024,
        },
        IntelTask {
            id: "bug_rust_underflow".into(),
            category: "code_bugfix".into(),
            prompt: "Fix potential usize integer underflow when computing remaining budget:\n```rust\nfn remaining(budget: usize, used: usize, reserve: usize) -> usize {\n    budget - used - reserve\n}\n```\nReturn the fixed Rust function in a ```rust block using saturating arithmetic.".into(),
            tools_json: None,
            verify: VerifySpec::CodeFix {
                lang: "rust",
                must_contain_all: vec!["fn remaining", "saturating_sub"],
                must_contain_any: vec!["saturating_sub(used)", "saturating_add(reserve)"],
                must_not_contain: vec!["budget - used - reserve"],
                exec_harness: "fn main() { assert_eq!(remaining(10, 12, 3), 0); assert_eq!(remaining(10, 4, 8), 0); assert_eq!(remaining(10, 3, 2), 5); }",
            },
            max_tokens: 1024,
        },
        // 3. algorithm_synthesis (4)
        IntelTask {
            id: "alg_merge_intervals".into(),
            category: "algorithm_synthesis".into(),
            prompt: "Implement `fn merge_intervals(mut iv: Vec<(i32, i32)>) -> Vec<(i32, i32)>` in Rust that merges overlapping or touching closed intervals and returns them sorted by start. Return only a ```rust code block.".into(),
            tools_json: None,
            verify: VerifySpec::CodeFix {
                lang: "rust",
                must_contain_all: vec!["fn merge_intervals", "sort"],
                must_contain_any: vec!["max(", "std::cmp::max", "last.1", ".1 ="],
                must_not_contain: vec![],
                exec_harness: "fn main() { assert_eq!(merge_intervals(vec![]), vec![]); assert_eq!(merge_intervals(vec![(5,7),(1,3),(2,5)]), vec![(1,7)]); assert_eq!(merge_intervals(vec![(1,2),(4,5)]), vec![(1,2),(4,5)]); }",
            },
            max_tokens: 1280,
        },
        IntelTask {
            id: "alg_topo_cycle".into(),
            category: "algorithm_synthesis".into(),
            prompt: "Implement `def has_cycle(n: int, edges: list[tuple[int, int]]) -> bool` in Python for a directed graph with vertices `0..n-1` using Kahn's algorithm or DFS 3-color cycle detection. Return a ```python code block.".into(),
            tools_json: None,
            verify: VerifySpec::CodeFix {
                lang: "python",
                must_contain_all: vec!["def has_cycle"],
                must_contain_any: vec!["indeg", "in_deg", "degree", "color", "state", "visited", "vis"],
                must_not_contain: vec![],
                exec_harness: "assert not has_cycle(3, [(0,1),(1,2)]); assert has_cycle(3, [(0,1),(1,2),(2,0)]); assert not has_cycle(0, [])",
            },
            max_tokens: 1024,
        },
        IntelTask {
            id: "alg_utf8_len".into(),
            category: "algorithm_synthesis".into(),
            prompt: "Implement `fn utf8_char_len(lead: u8) -> Option<usize>` in Rust returning `Some(1)` for ASCII (`0xxxxxxx`), `Some(2)` for `110xxxxx`, `Some(3)` for `1110xxxx`, `Some(4)` for `11110xxx`, and `None` for continuation (`10xxxxxx`) or invalid bytes. Return a ```rust code block.".into(),
            tools_json: None,
            verify: VerifySpec::CodeFix {
                lang: "rust",
                must_contain_all: vec!["fn utf8_char_len", "Some(1)", "Some(2)", "Some(3)", "Some(4)", "None"],
                must_contain_any: vec!["0x80", "0xC0", "0xE0", "0xF0", "128", "0b1000_0000", "leading_ones"],
                must_not_contain: vec![],
                exec_harness: "fn main() { assert_eq!(utf8_char_len(b'A'), Some(1)); assert_eq!(utf8_char_len(0xC2), Some(2)); assert_eq!(utf8_char_len(0xED), Some(3)); assert_eq!(utf8_char_len(0xF0), Some(4)); assert_eq!(utf8_char_len(0x80), None); assert_eq!(utf8_char_len(0xF8), None); }",
            },
            max_tokens: 960,
        },
        IntelTask {
            id: "alg_ring_push".into(),
            category: "algorithm_synthesis".into(),
            prompt: "Implement `def ring_push(buf: list, cap: int, item) -> list` in Python that appends `item` and keeps only the last `cap` items (or returns `[]` if `cap <= 0`). Return a ```python code block.".into(),
            tools_json: None,
            verify: VerifySpec::CodeFix {
                lang: "python",
                must_contain_all: vec!["def ring_push"],
                must_contain_any: vec!["[-cap:]", "cap <= 0", "pop(0)", "len("],
                must_not_contain: vec![],
                exec_harness: "assert ring_push([1,2,3], 3, 4)==[2,3,4]; assert ring_push([1], 0, 2)==[]; assert ring_push([], 2, 7)==[7]",
            },
            max_tokens: 1024,
        },
        // 4. tool_aci (4)
        IntelTask {
            id: "tool_edit_file".into(),
            category: "tool_aci".into(),
            prompt: "Use the edit_file tool to change `timeout = 5` to `timeout = 30` in `src/config.rs`.".into(),
            tools_json: Some(tool_edit_schema.into()),
            verify: VerifySpec::ToolCall {
                expected_name: "edit_file",
                required_keys: vec!["path", "old_string", "new_string"],
                allowed_keys: vec!["path", "old_string", "new_string"],
                must_contain_kv: vec![("path", "config.rs"), ("old_string", "5"), ("new_string", "30")],
            },
            max_tokens: 512,
        },
        IntelTask {
            id: "tool_grep".into(),
            category: "tool_aci".into(),
            prompt: "Use the grep tool to search for `fn acquire_slot` inside `src/`.".into(),
            tools_json: Some(tool_grep_schema.into()),
            verify: VerifySpec::ToolCall {
                expected_name: "grep",
                required_keys: vec!["pattern"],
                allowed_keys: vec!["pattern", "path"],
                must_contain_kv: vec![("pattern", "acquire_slot")],
            },
            max_tokens: 512,
        },
        IntelTask {
            id: "tool_llm_shell".into(),
            category: "tool_aci".into(),
            prompt: "Use the llm_shell tool to run `cargo test --lib`.".into(),
            tools_json: Some(tool_sh_schema.into()),
            verify: VerifySpec::ToolCall {
                expected_name: "llm_shell",
                required_keys: vec!["command"],
                allowed_keys: vec!["command"],
                must_contain_kv: vec![("command", "cargo test")],
            },
            max_tokens: 512,
        },
        IntelTask {
            id: "tool_ctm_record".into(),
            category: "tool_aci".into(),
            prompt: "Use the ctm_record tool to record a fact with kind `invariant` stating `KV cache uses q4_rot`.".into(),
            tools_json: Some(tool_ctm_schema.into()),
            verify: VerifySpec::ToolCall {
                expected_name: "ctm_record",
                required_keys: vec!["kind", "text"],
                allowed_keys: vec!["kind", "text"],
                must_contain_kv: vec![("kind", "invariant"), ("text", "q4_rot")],
            },
            max_tokens: 512,
        },
        // 5. long_needle_state (4)
        IntelTask {
            id: "needle_port_override".into(),
            category: "long_needle_state".into(),
            prompt: "Trace these chronological config updates carefully:\n1. server.port = 8000\n2. worker.threads = 8\n3. server.port = 8080\n4. cache.mode = f16\n5. server.port = 18080 (supersedes #3)\n6. rollback step #5 is CANCELLED; do not apply rollback.\n7. log.level = warn\n8. cache.mode = q4_rot (supersedes #4)\n9. note: legacy port 9090 was never enabled.\nWhat is the active `server.port`? End strictly with [ANS:<number>].".into(),
            tools_json: None,
            verify: VerifySpec::ExactAns { expected: "18080".into(), forbidden: vec!["8000".into(), "9090".into()] },
            max_tokens: 640,
        },
        IntelTask {
            id: "needle_ledger_supersede".into(),
            category: "long_needle_state".into(),
            prompt: "Read this decision ledger:\n- L1: status=active, kv_quant=f16\n- L2: status=active, max_slots=1\n- L3: status=active, supersedes=L1, kv_quant=q8_0\n- L4: status=active, draft_n_max=2\n- L5: status=active, supersedes=L3, kv_quant=q4_rot\n- L6: status=reverted, kv_quant=f32\n- L7: status=active, supersedes=L2, max_slots=3\nWhat is the final active `kv_quant` value? End strictly with [ANS:<value>].".into(),
            tools_json: None,
            verify: VerifySpec::ExactAns { expected: "q4_rot".into(), forbidden: vec![] },
            max_tokens: 640,
        },
        IntelTask {
            id: "needle_env_chain".into(),
            category: "long_needle_state".into(),
            prompt: "Compute the final `TIMEOUT` after executing in order:\nTIMEOUT=10\nRETRY=3\nTIMEOUT=25\nif RETRY > 2: TIMEOUT = TIMEOUT + 15\nBACKUP_TIMEOUT=99\nTIMEOUT = TIMEOUT - 5\nBACKUP_TIMEOUT=120\nEnd strictly with [ANS:<number>].".into(),
            tools_json: None,
            verify: VerifySpec::ExactAns { expected: "35".into(), forbidden: vec!["99".into(), "120".into()] },
            max_tokens: 640,
        },
        IntelTask {
            id: "needle_dep_gate".into(),
            category: "long_needle_state".into(),
            prompt: "Task dependencies:\n- T1 (done)\n- T2 depends_on [T1] (done)\n- T3 depends_on [T2] (in_progress)\n- T4 depends_on [T1, T3] (pending)\n- T5 depends_on [T2] (pending)\n- T6 depends_on [T4] (pending)\nWhich single pending task is ready to start immediately right now? End strictly with [ANS:<task_id>].".into(),
            tools_json: None,
            verify: VerifySpec::ExactAns { expected: "T5".into(), forbidden: vec![] },
            max_tokens: 640,
        },
        // 6. korean_reasoning (4)
        IntelTask {
            id: "ko_kv_prefix".into(),
            category: "korean_reasoning".into(),
            prompt: "LLM 추론 서버에서 매 턴 시스템 프롬프트 맨 앞의 타임스탬프를 갱신하면 프리픽스 KV 캐시 적중률이 급락합니다. 그 인과관계를 한국어로 간결하게 설명하고, 해결책 한 가지를 제시하세요. (한자 없이 작성)".into(),
            tools_json: None,
            verify: VerifySpec::KoreanLogic {
                must_contain_all: vec![],
                must_contain_any: vec!["위치", "토큰", "재계산", "무효화", "분리", "고정", "뒤쪽", "끝"],
            },
            max_tokens: 768,
        },
        IntelTask {
            id: "ko_moe_decode".into(),
            category: "korean_reasoning".into(),
            prompt: "동일한 16GB VRAM 환경에서 35B-A3B 희소 MoE 모델이 30B 밀집(Dense) 모델보다 토큰 생성(decode) 속도가 빠른 이유를 메모리 대역폭 관점에서 한국어 두 문장으로 설명하세요. (한자 없이 작성)".into(),
            tools_json: None,
            verify: VerifySpec::KoreanLogic {
                must_contain_all: vec![],
                must_contain_any: vec!["대역폭", "일부", "전문가", "활성", "메모리", "읽"],
            },
            max_tokens: 768,
        },
        IntelTask {
            id: "ko_spec_lossless".into(),
            category: "korean_reasoning".into(),
            prompt: "추측 디코딩(MTP speculative decoding)에서 작은 드래프트 모델이 가끔 오답 토큰을 제안해도 최종 출력 분포가 본체 모델과 수학적으로 동일하게 유지되는 이유를 한국어 두 문장으로 설명하세요. (한자 없이 작성)".into(),
            tools_json: None,
            verify: VerifySpec::KoreanLogic {
                must_contain_all: vec![],
                must_contain_any: vec!["검증", "거절", "확률", "재샘플", "분포", "본체"],
            },
            max_tokens: 768,
        },
        IntelTask {
            id: "ko_deadlock".into(),
            category: "korean_reasoning".into(),
            prompt: "스레드 1은 뮤텍스 A를 잡은 뒤 B를 기다리고, 스레드 2는 B를 잡은 뒤 A를 기다립니다. 이 문제의 이름과 가장 단순한 예방 원칙을 한국어 두 문장으로 답하세요. (한자 없이 작성)".into(),
            tools_json: None,
            verify: VerifySpec::KoreanLogic {
                must_contain_all: vec![],
                must_contain_any: vec!["교착", "데드락", "순서", "락"],
            },
            max_tokens: 768,
        },
    ]
}

pub fn grade_task(
    task: &IntelTask,
    raw_content: &str,
    tool_calls: &[json::Val],
    finish_reason: &str,
    exec_verify: bool,
) -> (bool, bool, usize, usize, String) {
    let vis = visible_answer(raw_content);
    let ufffd = vis.chars().filter(|&c| c == '\u{FFFD}').count();
    let cjk_leak = if matches!(task.verify, VerifySpec::KoreanLogic { .. }) {
        vis.chars().filter(|&c| is_cjk_han(c)).count()
    } else {
        0
    };
    if ufffd > 0 {
        return (false, false, ufffd, cjk_leak, format!("ufffd={}", ufffd));
    }

    match &task.verify {
        VerifySpec::ExactAns { expected, forbidden } => {
            let extracted = extract_ans_tag(vis).or_else(|| trailing_number(vis));
            let Some(ans) = extracted else {
                return (false, false, ufffd, cjk_leak, "missing [ANS:...]".into());
            };
            let ok_eq = ans.eq_ignore_ascii_case(expected)
                || ans.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-').eq_ignore_ascii_case(expected);
            if !ok_eq {
                return (false, false, ufffd, cjk_leak, format!("got '{}' expected '{}'", ans, expected));
            }
            for f in forbidden {
                if ans.eq_ignore_ascii_case(f) {
                    return (false, false, ufffd, cjk_leak, format!("forbidden '{}'", f));
                }
            }
            (true, false, ufffd, cjk_leak, "ok".into())
        }
        VerifySpec::CodeFix { lang, must_contain_all, must_contain_any, must_not_contain, exec_harness } => {
            let code = extract_code_block_with_hint(vis, must_contain_all.first().copied());
            if code.is_empty() {
                return (false, false, ufffd, cjk_leak, "empty code".into());
            }
            if !has_balanced_delimiters(&code) {
                return (false, false, ufffd, cjk_leak, "unbalanced delimiters".into());
            }
            let flat = code.replace("\r\n", "\n");
            if let Some(sig) = must_contain_all.first() {
                if !flat.contains(sig) {
                    return (false, false, ufffd, cjk_leak, format!("missing '{}'", sig));
                }
            }
            for bad in must_not_contain {
                if flat.contains(bad) {
                    return (false, false, ufffd, cjk_leak, format!("forbidden pattern '{}'", bad));
                }
            }
            if exec_verify && !exec_harness.is_empty() {
                match run_exec_verify(lang, &flat, exec_harness) {
                    Ok(ran) => return (true, ran, ufffd, cjk_leak, if ran { "ok(exec)".into() } else { "ok".into() }),
                    Err(e) => return (false, false, ufffd, cjk_leak, format!("exec failed: {}", e)),
                }
            }
            for req in must_contain_all {
                if !flat.contains(req) {
                    return (false, false, ufffd, cjk_leak, format!("missing '{}'", req));
                }
            }
            if !must_contain_any.is_empty() && !must_contain_any.iter().any(|k| flat.contains(k)) {
                return (false, false, ufffd, cjk_leak, format!("missing any of {:?}", must_contain_any));
            }
            (true, false, ufffd, cjk_leak, "ok".into())
        }
        VerifySpec::ToolCall { expected_name, required_keys, allowed_keys, must_contain_kv } => {
            if tool_calls.is_empty() {
                return (false, false, ufffd, cjk_leak, format!("no tool_calls (fr={})", finish_reason));
            }
            let tc = &tool_calls[0];
            let fn_obj = tc.get("function");
            let name = fn_obj.and_then(|f| f.get("name")).and_then(|x| x.as_str()).unwrap_or("");
            if name != *expected_name {
                return (false, false, ufffd, cjk_leak, format!("tool '{}' != '{}'", name, expected_name));
            }
            let args_val = match fn_obj.and_then(|f| f.get("arguments")) {
                Some(json::Val::Str(s)) => match json::parse(s) {
                    Ok(v) => v,
                    Err(_) => return (false, false, ufffd, cjk_leak, "invalid tool args JSON".into()),
                },
                Some(v @ json::Val::Obj(_)) => v.clone(),
                _ => return (false, false, ufffd, cjk_leak, "missing tool arguments".into()),
            };
            let json::Val::Obj(ref amap) = args_val else {
                return (false, false, ufffd, cjk_leak, "tool arguments not object".into());
            };
            for rk in required_keys {
                if !amap.contains_key(*rk) {
                    return (false, false, ufffd, cjk_leak, format!("missing arg '{}'", rk));
                }
            }
            if !allowed_keys.is_empty() {
                for k in amap.keys() {
                    if !allowed_keys.iter().any(|ak| *ak == k.as_str()) {
                        return (false, false, ufffd, cjk_leak, format!("unexpected arg '{}'", k));
                    }
                }
            }
            for (k, sub) in must_contain_kv {
                let got = amap.get(*k).map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_json())).unwrap_or_default();
                if !got.to_ascii_lowercase().contains(&sub.to_ascii_lowercase()) {
                    return (false, false, ufffd, cjk_leak, format!("arg '{}'='{}' missing '{}'", k, got, sub));
                }
            }
            (true, false, ufffd, cjk_leak, "ok".into())
        }
        VerifySpec::KoreanLogic { must_contain_any, must_contain_all } => {
            if cjk_leak > 0 {
                return (false, false, ufffd, cjk_leak, format!("cjk_leak={}", cjk_leak));
            }
            let ko_cnt = vis.chars().filter(|&c| is_hangul(c)).count();
            if ko_cnt < 10 {
                return (false, false, ufffd, cjk_leak, format!("insufficient korean chars ({})", ko_cnt));
            }
            for req in must_contain_all {
                if !vis.contains(req) {
                    return (false, false, ufffd, cjk_leak, format!("missing '{}'", req));
                }
            }
            if !must_contain_any.is_empty() && !must_contain_any.iter().any(|k| vis.contains(k)) {
                return (false, false, ufffd, cjk_leak, format!("missing any of {:?}", must_contain_any));
            }
            (true, false, ufffd, cjk_leak, "ok".into())
        }
    }
}

fn load_extra_suite(path: &Path) -> Result<Vec<IntelTask>, String> {
    let f = fs::File::open(path).map_err(|e| format!("open suite {}: {}", path.display(), e))?;
    let mut out = Vec::new();
    for (idx, line) in BufReader::new(f).lines().map_while(Result::ok).enumerate() {
        let lt = line.trim();
        if lt.is_empty() {
            continue;
        }
        let v = json::parse(lt).map_err(|e| format!("parse suite line {}: {}", idx + 1, e))?;
        let id = v.get("id").and_then(|x| x.as_str()).map(str::to_string).unwrap_or_else(|| format!("ext_{}", idx + 1));
        let category = v.get("category").and_then(|x| x.as_str()).unwrap_or("custom").to_string();
        let prompt = v.get("prompt").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let expected = v.get("expected").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let max_tokens = v.get("max_tokens").and_then(|x| x.as_usize()).unwrap_or(512).max(16);
        if !prompt.is_empty() && !expected.is_empty() {
            out.push(IntelTask {
                id,
                category,
                prompt,
                tools_json: None,
                verify: VerifySpec::ExactAns { expected, forbidden: vec![] },
                max_tokens,
            });
        }
    }
    Ok(out)
}

fn build_request_body(task: &IntelTask, best_of: &str, max_tokens: usize, effort: Option<&str>) -> json::Val {
    let mut msg = BTreeMap::new();
    msg.insert("role".into(), json::Val::Str("user".into()));
    msg.insert("content".into(), json::Val::Str(task.prompt.clone()));
    let mut req = BTreeMap::new();
    req.insert("messages".into(), json::Val::Arr(vec![json::Val::Obj(msg)]));
    req.insert("temperature".into(), json::Val::Num(0.0));
    req.insert("max_tokens".into(), json::Val::Num(task.max_tokens.min(max_tokens.max(64)) as f64));
    req.insert("stream".into(), json::Val::Bool(false));
    if let Some(ref tj) = task.tools_json {
        if let Ok(tv) = json::parse(tj) {
            req.insert("tools".into(), tv);
        }
    }
    if let Some(ef) = effort {
        req.insert("reasoning_effort".into(), json::Val::Str(ef.into()));
    }
    match best_of.trim().to_ascii_lowercase().as_str() {
        "auto" => {
            req.insert("best_of".into(), json::Val::Str("auto".into()));
        }
        "1" | "" | "off" | "none" => {}
        other => {
            if let Ok(n) = other.parse::<usize>() {
                if n >= 2 {
                    req.insert("best_of".into(), json::Val::Num(n.min(4) as f64));
                }
            }
        }
    }
    json::Val::Obj(req)
}

fn post_chat_http(url_base: &str, api_key: Option<&str>, body: &json::Val) -> Result<json::Val, String> {
    let base = url_base.trim_end_matches('/');
    let endpoint = if base.ends_with("/v1/chat/completions") {
        base.to_string()
    } else if base.ends_with("/v1") {
        format!("{}/chat/completions", base)
    } else {
        format!("{}/v1/chat/completions", base)
    };
    let mut hdrs: Vec<(String, String)> = vec![("Content-Type".into(), "application/json".into())];
    if let Some(k) = api_key.filter(|s| !s.is_empty()) {
        hdrs.push(("Authorization".into(), format!("Bearer {}", k)));
    }
    // Use plain TcpStream for loopback URLs to avoid keep-alive idle edge cases.
    if endpoint.starts_with("http://127.0.0.1") || endpoint.starts_with("http://localhost") {
        let rest = endpoint.trim_start_matches("http://");
        let (host_port, path) = rest.split_once('/').map(|(h, p)| (h, format!("/{}", p))).unwrap_or((rest, "/".into()));
        let addr = if host_port.contains(':') { host_port.to_string() } else { format!("{}:80", host_port) };
        let payload = body.to_json();
        let mut s = TcpStream::connect(&addr).map_err(|e| format!("connect {}: {}", addr, e))?;
        let _ = s.set_read_timeout(Some(Duration::from_secs(300)));
        let _ = s.set_write_timeout(Some(Duration::from_secs(30)));
        let mut req_s = format!(
            "POST {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            path, host_port, payload.len()
        );
        if let Some(k) = api_key.filter(|s| !s.is_empty()) {
            req_s.push_str(&format!("Authorization: Bearer {}\r\n", k));
        }
        req_s.push_str("\r\n");
        req_s.push_str(&payload);
        s.write_all(req_s.as_bytes()).map_err(|e| format!("write: {}", e))?;
        let mut resp = Vec::new();
        s.read_to_end(&mut resp).map_err(|e| format!("read: {}", e))?;
        let resp_s = String::from_utf8_lossy(&resp);
        let (hdr, rbody) = resp_s.split_once("\r\n\r\n").ok_or("malformed HTTP response")?;
        if !hdr.lines().next().unwrap_or("").contains(" 200 ") {
            return Err(format!("HTTP error: {} | {}", hdr.lines().next().unwrap_or(""), rbody));
        }
        return json::parse(rbody).map_err(|e| format!("parse response JSON: {}", e));
    }
    let payload = body.to_json();
    let res = http_request("POST", &endpoint, &hdrs, Some(payload.as_bytes()), 300)?;
    if !(200..300).contains(&res.status) {
        return Err(format!("HTTP {}: {}", res.status, String::from_utf8_lossy(&res.body)));
    }
    json::parse(&String::from_utf8_lossy(&res.body)).map_err(|e| format!("parse http response: {}", e))
}

fn summarize_report(best_of: &str, results: Vec<TaskResult>, elapsed_s: f64) -> BenchIntelReport {
    let mut order: Vec<String> = Vec::new();
    let mut by_cat: BTreeMap<String, Vec<&TaskResult>> = BTreeMap::new();
    for r in &results {
        if !by_cat.contains_key(&r.category) {
            order.push(r.category.clone());
        }
        by_cat.entry(r.category.clone()).or_default().push(r);
    }
    let mut categories = Vec::new();
    for cat in order {
        let items = &by_cat[&cat];
        let total = items.len();
        let passed = items.iter().filter(|r| r.passed).count();
        let pct = if total > 0 { passed as f64 * 100.0 / total as f64 } else { 0.0 };
        let tg_vals: Vec<f64> = items.iter().filter(|r| r.tg_tps > 0.0).map(|r| r.tg_tps).collect();
        let mean_tg = if tg_vals.is_empty() { 0.0 } else { tg_vals.iter().sum::<f64>() / tg_vals.len() as f64 };
        let mean_cache = if total == 0 { 0.0 } else { items.iter().map(|r| r.cache_tokens as f64).sum::<f64>() / total as f64 };
        categories.push(CategoryStat { category: cat, passed, total, pct, mean_tg, mean_cache_tok: mean_cache });
    }
    let total = results.len();
    let passed = results.iter().filter(|r| r.passed).count();
    let score_pct = if total > 0 { passed as f64 * 100.0 / total as f64 } else { 0.0 };
    let ufffd_total = results.iter().map(|r| r.ufffd).sum();
    let cjk_leak_total = results.iter().map(|r| r.cjk_leak).sum();
    let tgs: Vec<f64> = results.iter().filter(|r| r.tg_tps > 0.0).map(|r| r.tg_tps).collect();
    let pps: Vec<f64> = results.iter().filter(|r| r.pp_tps > 0.0).map(|r| r.pp_tps).collect();
    let mean_tg_tps = if tgs.is_empty() { 0.0 } else { tgs.iter().sum::<f64>() / tgs.len() as f64 };
    let mean_pp_tps = if pps.is_empty() { 0.0 } else { pps.iter().sum::<f64>() / pps.len() as f64 };
    let candidates_generated_total = results.iter().map(|r| r.candidates_evaluated.max(1)).sum();
    BenchIntelReport {
        best_of: best_of.to_string(),
        passed,
        total,
        score_pct,
        ufffd_total,
        cjk_leak_total,
        mean_tg_tps,
        mean_pp_tps,
        candidates_generated_total,
        elapsed_s,
        categories,
        results,
    }
}

fn format_compare(cur: &BenchIntelReport, base_val: &json::Val) -> String {
    let base_pct = base_val.get("score_pct").and_then(|x| x.as_f64()).unwrap_or(0.0);
    let base_tg = base_val.get("mean_tg_tps").and_then(|x| x.as_f64()).unwrap_or(0.0);
    let mut out = format!(
        "\n--- compare vs baseline (best_of={}) ---\nOVERALL: {:.1}% -> {:.1}% ({:+.1} pp) | mean_tg: {:.2} -> {:.2} tok/s\n",
        base_val.get("best_of").and_then(|x| x.as_str()).unwrap_or("?"),
        base_pct,
        cur.score_pct,
        cur.score_pct - base_pct,
        base_tg,
        cur.mean_tg_tps
    );
    if let Some(bcats) = base_val.get("categories").and_then(|x| x.as_arr()) {
        for c in &cur.categories {
            let bp = bcats
                .iter()
                .find(|bc| bc.get("category").and_then(|x| x.as_str()) == Some(c.category.as_str()))
                .and_then(|bc| bc.get("pct").and_then(|x| x.as_f64()))
                .unwrap_or(0.0);
            out.push_str(&format!(
                "  {:<20}: {:>5.1}% -> {:>5.1}% ({:+.1} pp)\n",
                c.category, bp, c.pct, c.pct - bp
            ));
        }
    }
    out
}

pub fn run_cli(args: &[String]) -> i32 {
    let mut url: Option<String> = None;
    let mut model_path: Option<PathBuf> = None;
    let mut api_key: Option<String> = None;
    let mut api_key_file: Option<PathBuf> = None;
    let mut best_of = "1".to_string();
    let mut max_tokens = 1536usize;
    let mut effort: Option<String> = None;
    let mut category_filter: Option<String> = None;
    let mut limit: Option<usize> = None;
    let mut suite_path: Option<PathBuf> = None;
    let mut exec_verify = false;
    let mut out_path: Option<PathBuf> = None;
    let mut compare_path: Option<PathBuf> = None;
    let mut backend_choice = BackendChoice::Auto;
    let mut device_spec = DeviceSpec::Auto;
    let mut multi_gpu_mode = MultiGpuMode::Auto;
    let mut tensor_split: Option<f32> = None;
    let mut tensor_split_weights: Option<Vec<f32>> = None;
    let mut n_threads = crate::os::cpu_threads();
    let mut opts = LoadOptions::default();
    opts.n_ctx = 4096;
    opts.n_slots = 1;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize| -> String {
            if *idx + 1 < args.len() {
                *idx += 1;
                args[*idx].clone()
            } else {
                String::new()
            }
        };
        match a {
            "--url" => url = Some(next(&mut i)),
            "-m" | "--model" => model_path = Some(PathBuf::from(next(&mut i))),
            "--api-key" => api_key = Some(next(&mut i)),
            "--api-key-file" => api_key_file = Some(PathBuf::from(next(&mut i))),
            "--best-of" => best_of = next(&mut i),
            "--max-tokens" => max_tokens = next(&mut i).parse().unwrap_or(max_tokens).max(64),
            "--reasoning-effort" => {
                let s = next(&mut i);
                if !s.is_empty() {
                    effort = Some(s);
                }
            }
            "--category" => category_filter = Some(next(&mut i)),
            "--limit" => limit = next(&mut i).parse().ok(),
            "--suite" => suite_path = Some(PathBuf::from(next(&mut i))),
            "--exec-verify" => exec_verify = true,
            "--out" | "-o" => out_path = Some(PathBuf::from(next(&mut i))),
            "--compare" => compare_path = Some(PathBuf::from(next(&mut i))),
            "--backend" => backend_choice = BackendChoice::parse(&next(&mut i)),
            "--device" | "--devices" => {
                if let Some(d) = DeviceSpec::parse(&next(&mut i)) {
                    device_spec = d;
                }
            }
            "--multi-gpu" => multi_gpu_mode = MultiGpuMode::parse(&next(&mut i)),
            "--tensor-split" => {
                let s = next(&mut i);
                tensor_split = parse_tensor_split(&s);
                tensor_split_weights = parse_tensor_split_weights(&s);
            }
            "-c" | "--ctx-size" => opts.n_ctx = next(&mut i).parse().unwrap_or(opts.n_ctx).max(256),
            "-ctk" | "--cache-type-k" => opts.ctk = KvQuant::parse(&next(&mut i)),
            "-ctv" | "--cache-type-v" => opts.ctv = KvQuant::parse(&next(&mut i)),
            "--output-lang" => opts.output_lang = next(&mut i),
            "--lora" => {
                let p = next(&mut i);
                if !p.is_empty() {
                    opts.lora_adapters.push(LoraSpec { path: PathBuf::from(p), scale_override: None });
                }
            }
            "--lora-scaled" => {
                let v = next(&mut i);
                let nxt = args.get(i + 1).map(|s| s.as_str());
                match parse_lora_scaled_args(&v, nxt) {
                    Ok((spec, consumed)) => {
                        if consumed {
                            i += 1;
                        }
                        opts.lora_adapters.push(spec);
                    }
                    Err(e) => {
                        eprintln!("ferrum bench-intel: {}", e);
                        return 2;
                    }
                }
            }
            "--mtp-patch" => {
                let p = next(&mut i);
                if !p.is_empty() {
                    opts.mtp_patch_path = Some(PathBuf::from(p));
                }
            }
            "--spec-type" => opts.spec_type = SpecType::parse(&next(&mut i)),
            "--spec-draft-n-max" => opts.spec_draft_n_max = next(&mut i).parse().unwrap_or(0),
            "-t" | "--threads" => n_threads = next(&mut i).parse().unwrap_or(n_threads).max(1),
            "-h" | "--help" => {
                println!(
                    "Usage: ferrum bench-intel (--url http://127.0.0.1:8080 | -m model.gguf) \
                     [--best-of 1|2|3|4|auto] [--max-tokens N] [--reasoning-effort low|medium|high|xhigh] \
                     [--category CAT] [--limit N] [--suite extra.jsonl] [--exec-verify] \
                     [--out report.json] [--compare baseline.json]"
                );
                return 0;
            }
            _ => {}
        }
        i += 1;
    }

    if api_key.is_none() {
        if let Some(ref kp) = api_key_file {
            if let Ok(txt) = fs::read_to_string(kp) {
                let t = txt.trim();
                if !t.is_empty() {
                    api_key = Some(t.to_string());
                }
            }
        }
    }

    let mut tasks = builtin_intel_tasks();
    if let Some(ref sp) = suite_path {
        match load_extra_suite(sp) {
            Ok(extra) => tasks.extend(extra),
            Err(e) => {
                eprintln!("ferrum bench-intel: {}", e);
                return 2;
            }
        }
    }
    if let Some(ref cat) = category_filter {
        let cf = cat.trim().to_ascii_lowercase();
        tasks.retain(|t| t.category.to_ascii_lowercase() == cf);
    }
    if let Some(lim) = limit {
        tasks.truncate(lim);
    }
    if tasks.is_empty() {
        eprintln!("ferrum bench-intel: no tasks matched");
        return 2;
    }

    let inproc_state: Option<Arc<ServerState>> = if url.is_none() {
        let Some(ref mp) = model_path else {
            eprintln!("ferrum bench-intel: pass --url <http://...> or -m <model.gguf>");
            return 2;
        };
        let mut eng = HybridEngine::init_multi(backend_choice, device_spec, multi_gpu_mode, tensor_split, n_threads.max(1), None);
        if let Some(ws) = tensor_split_weights {
            eng.stage_splits = ws;
            eng.explicit_tensor_split = true;
        }
        match Model::load(mp, eng, opts, None) {
            Ok(m) => Some(Arc::new(ServerState::new_with_options(Arc::new(m), None, true, None))),
            Err(e) => {
                eprintln!("ferrum bench-intel: model load failed: {}", e);
                return 1;
            }
        }
    } else {
        None
    };

    let t0 = Instant::now();
    let mut results = Vec::with_capacity(tasks.len());
    for task in &tasks {
        let body = build_request_body(task, &best_of, max_tokens, effort.as_deref());
        let resp_res = if let Some(ref u) = url {
            post_chat_http(u, api_key.as_deref(), &body)
        } else {
            complete_chat_value(inproc_state.as_ref().unwrap(), &body, true).map_err(|(c, m)| format!("inproc {}: {}", c, m))
        };
        let tr = match resp_res {
            Ok(resp) => {
                let ch0 = resp.get("choices").and_then(|x| x.as_arr()).and_then(|a| a.first());
                let msg = ch0.and_then(|c| c.get("message"));
                let content = msg.and_then(|m| m.get("content")).and_then(|x| x.as_str()).unwrap_or("");
                let tool_calls = msg.and_then(|m| m.get("tool_calls")).and_then(|x| x.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
                let fr = ch0.and_then(|c| c.get("finish_reason")).and_then(|x| x.as_str()).unwrap_or("stop");
                let tim = resp.get("timings");
                let tg_tps = tim.and_then(|t| t.get("predicted_per_second")).and_then(|x| x.as_f64()).unwrap_or(0.0);
                let pp_tps = tim.and_then(|t| t.get("prompt_per_second")).and_then(|x| x.as_f64()).unwrap_or(0.0);
                let cache_tokens = tim.and_then(|t| t.get("cache_n")).and_then(|x| x.as_usize()).unwrap_or(0);
                let eval_tokens = tim.and_then(|t| t.get("predicted_n")).and_then(|x| x.as_usize()).unwrap_or(0);
                let candidates_evaluated = resp
                    .get("ferrum_telemetry")
                    .and_then(|t| t.get("candidates_evaluated"))
                    .and_then(|x| x.as_usize())
                    .unwrap_or(1);
                let (passed, exec_verified, ufffd, cjk_leak, reason) =
                    grade_task(task, content, &tool_calls, fr, exec_verify);
                TaskResult {
                    id: task.id.clone(),
                    category: task.category.clone(),
                    passed,
                    exec_verified,
                    ufffd,
                    cjk_leak,
                    tg_tps,
                    pp_tps,
                    cache_tokens,
                    eval_tokens,
                    candidates_evaluated,
                    reason,
                }
            }
            Err(e) => TaskResult {
                id: task.id.clone(),
                category: task.category.clone(),
                passed: false,
                exec_verified: false,
                ufffd: 0,
                cjk_leak: 0,
                tg_tps: 0.0,
                pp_tps: 0.0,
                cache_tokens: 0,
                eval_tokens: 0,
                candidates_evaluated: 1,
                reason: format!("request error: {}", e),
            },
        };
        results.push(tr);
    }
    let rep = summarize_report(&best_of, results, t0.elapsed().as_secs_f64());
    print!("{}", rep.format_table());
    if let Some(ref cp) = compare_path {
        if let Ok(txt) = fs::read_to_string(cp) {
            if let Ok(bv) = json::parse(&txt) {
                print!("{}", format_compare(&rep, &bv));
            }
        }
    }
    if let Some(ref op) = out_path {
        if let Some(par) = op.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(par);
        }
        if let Err(e) = fs::write(op, rep.to_json()) {
            eprintln!("ferrum bench-intel: write {}: {}", op.display(), e);
            return 1;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v025_bench_intel_catalog_and_verifiers() {
        let tasks = builtin_intel_tasks();
        assert_eq!(tasks.len(), 24);
        let cats: std::collections::BTreeSet<&str> = tasks.iter().map(|t| t.category.as_str()).collect();
        assert_eq!(cats.len(), 6);

        // Math verifier ignores </think> content and extracts [ANS:...].
        let math_t = tasks.iter().find(|t| t.id == "math_ring_buf").unwrap();
        assert!(grade_task(math_t, "<think>wrong 99</think>\nFinal: [ANS:33]", &[], "stop", false).0);
        assert!(!grade_task(math_t, "<think>33</think>\nFinal: [ANS:32]", &[], "stop", false).0);

        // Bitmask popcount regression: (0b101101 ^ 0b011010) & 0b111111 = 0b110111 -> 5 set bits.
        let bit_t = tasks.iter().find(|t| t.id == "math_bitmask").unwrap();
        assert!(grade_task(bit_t, "[ANS:5]", &[], "stop", false).0);
        assert!(!grade_task(bit_t, "[ANS:4]", &[], "stop", false).0);

        // Multi-block extraction picks the block with `fn first_token` over a longer `fn main()` usage block.
        let lt_t = tasks.iter().find(|t| t.id == "bug_rust_lifetime").unwrap();
        let multi_resp = "```rust\nfn first_token(s: &str) -> &str { s.split_whitespace().next().unwrap_or(\"\") }\n```\nExample:\n```rust\nfn main() {\n    let text = String::from(\"hello world with lots of extra demo text here\");\n    println!(\"{}\", text);\n}\n```";
        assert!(grade_task(lt_t, multi_resp, &[], "stop", false).0);

        // Code bugfix verifier rejects unbalanced delimiters and forbidden buggy patterns.
        let bsearch_t = tasks.iter().find(|t| t.id == "bug_rust_bsearch").unwrap();
        let good_bs = "```rust\nfn bsearch(arr: &[i32], target: i32) -> Option<usize> {\n  let (mut lo, mut hi) = (0usize, arr.len());\n  while lo < hi {\n    let mid = lo + (hi - lo) / 2;\n    if arr[mid] == target { return Some(mid); }\n    if arr[mid] < target { lo = mid + 1; } else { hi = mid; }\n  }\n  None\n}\n```";
        assert!(grade_task(bsearch_t, good_bs, &[], "stop", false).0);
        let bad_bs = "```rust\nfn bsearch(arr: &[i32], target: i32) -> Option<usize> { while lo <= hi { }\n```";
        assert!(!grade_task(bsearch_t, bad_bs, &[], "stop", false).0);

        // Tool ACI verifier checks exact name, required keys, and rejects extra keys.
        let edit_t = tasks.iter().find(|t| t.id == "tool_edit_file").unwrap();
        let good_tc = json::parse(r#"{"function":{"name":"edit_file","arguments":"{\"path\":\"src/config.rs\",\"old_string\":\"timeout = 5\",\"new_string\":\"timeout = 30\"}"}}"#).unwrap();
        assert!(grade_task(edit_t, "", &[good_tc], "tool_calls", false).0);
        let extra_tc = json::parse(r#"{"function":{"name":"edit_file","arguments":"{\"path\":\"src/config.rs\",\"old_string\":\"5\",\"new_string\":\"30\",\"oops\":1}"}}"#).unwrap();
        assert!(!grade_task(edit_t, "", &[extra_tc], "tool_calls", false).0);

        // Korean verifier rejects CJK Han leaks in visible answer while allowing Han inside <think>.
        let ko_t = tasks.iter().find(|t| t.id == "ko_kv_prefix").unwrap();
        assert!(grade_task(ko_t, "<think>位置 토큰</think>\n타임스탬프가 바뀌면 뒤쪽 토큰의 캐시가 무효화됩니다. 타임스탬프는 프롬프트 끝에 분리하세요.", &[], "stop", false).0);
        assert!(!grade_task(ko_t, "位置가 바뀌면 캐시가 무효화됩니다. 끝에 두세요.", &[], "stop", false).0);
        assert!(!grade_task(ko_t, "깨짐\u{FFFD} 토큰 무효화", &[], "stop", false).0);

        let r = summarize_report("1", vec![TaskResult {
            id: "x".into(), category: "math_logic".into(), passed: true, exec_verified: false,
            ufffd: 0, cjk_leak: 0, tg_tps: 100.0, pp_tps: 400.0, cache_tokens: 12,
            eval_tokens: 50, candidates_evaluated: 1, reason: "ok".into(),
        }], 0.5);
        assert!(r.format_table().contains("OVERALL"));
        assert!(r.to_json().contains("\"score_pct\":100"));
    }
}
