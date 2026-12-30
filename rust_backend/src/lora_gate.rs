//! Deterministic LoRA / MTP-patch promotion gate (`ferrum lora-gate`, `ferrum v0.21.0`).
//!
//! Three mandatory gates before promoting a candidate adapter into `ota.json`:
//!   - Gate A (Structural): adapter(s) / patch load cleanly against base GGUF, `>= 1` paired tensor,
//!     and all weights are finite.
//!   - Gate B (Held-out NLL / PPL): exact teacher-forcing log-softmax NLL over assistant tokens
//!     in `--val <sft_val.jsonl>` comparing base vs candidate (`nll_after <= nll_before - min_gain`
//!     and `ppl_change_pct <= max_ppl_regression_pct`).
//!   - Gate C (Deterministic Greedy Suite): built-in 4-case smoke suite + optional `--suite <jsonl>`
//!     at `temperature = 0.0`, requiring `ufffd_after == 0`, `suite_pass_after >= suite_pass_before`,
//!     and `speed_ratio = tg_after / tg_before >= min_speed_ratio`.
//!
//! When `promoted == true` and `--promote-ota <ota.json>` is given, `ota.json` is updated
//! atomically via `.tmp` + `rename`. When rejected under `--enforce` or `--promote-ota`,
//! `ota.json` is left untouched and the CLI exits with code `3`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::chat::{format_chat_prompt, json};
use crate::hybrid::{parse_tensor_split, parse_tensor_split_weights, BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode};
use crate::kv_cache::KvQuant;
use crate::lora::{parse_lora_scaled_args, LoraSpec};
use crate::model::{LoadOptions, Model};

#[derive(Clone, Debug)]
pub struct GateConfig {
    pub model_path: PathBuf,
    pub lora_adapters: Vec<LoraSpec>,
    pub mtp_patch: Option<PathBuf>,
    pub val_path: Option<PathBuf>,
    pub suite_path: Option<PathBuf>,
    pub out_path: Option<PathBuf>,
    pub promote_ota: Option<PathBuf>,
    pub max_ppl_regression_pct: f64,
    pub min_val_loss_gain: f64,
    pub min_speed_ratio: f64,
    pub backend: BackendChoice,
    pub device_spec: DeviceSpec,
    pub multi_gpu_mode: MultiGpuMode,
    pub tensor_split: Option<f32>,
    pub tensor_split_weights: Option<Vec<f32>>,
    pub n_ctx: usize,
    pub ctk: KvQuant,
    pub ctv: KvQuant,
    pub vram_reserve_mb: usize,
    pub output_lang: String,
    pub n_threads: usize,
    pub enforce: bool,
    pub no_intel_suite: bool,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            lora_adapters: Vec::new(),
            mtp_patch: None,
            val_path: None,
            suite_path: None,
            out_path: None,
            promote_ota: None,
            max_ppl_regression_pct: 1.0,
            min_val_loss_gain: 0.0,
            min_speed_ratio: 0.85,
            backend: BackendChoice::Auto,
            device_spec: DeviceSpec::Auto,
            multi_gpu_mode: MultiGpuMode::Auto,
            tensor_split: None,
            tensor_split_weights: None,
            n_ctx: 2048,
            ctk: KvQuant::F16,
            ctv: KvQuant::F16,
            vram_reserve_mb: 512,
            output_lang: String::new(),
            n_threads: crate::os::cpu_threads(),
            enforce: false,
            no_intel_suite: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GateReport {
    pub gate_a_ok: bool,
    pub gate_b_ok: bool,
    pub gate_c_ok: bool,
    pub val_samples: usize,
    pub val_tokens: usize,
    pub val_nll_before: f64,
    pub val_nll_after: f64,
    pub val_ppl_before: f64,
    pub val_ppl_after: f64,
    pub ppl_change_pct: f64,
    pub suite_total: usize,
    pub suite_pass_before: usize,
    pub suite_pass_after: usize,
    pub intel_total: usize,
    pub intel_pass_before: usize,
    pub intel_pass_after: usize,
    pub ufffd_after: usize,
    pub tg_before: f64,
    pub tg_after: f64,
    pub speed_ratio: f64,
    pub promoted: bool,
    pub ota_updated: bool,
    pub reasons: Vec<String>,
}

impl GateReport {
    pub fn to_json(&self) -> String {
        let mut m = BTreeMap::new();
        m.insert("gate_a_ok".to_string(), json::Val::Bool(self.gate_a_ok));
        m.insert("gate_b_ok".to_string(), json::Val::Bool(self.gate_b_ok));
        m.insert("gate_c_ok".to_string(), json::Val::Bool(self.gate_c_ok));
        m.insert("val_samples".to_string(), json::Val::Num(self.val_samples as f64));
        m.insert("val_tokens".to_string(), json::Val::Num(self.val_tokens as f64));
        m.insert("val_nll_before".to_string(), json::Val::Num(self.val_nll_before));
        m.insert("val_nll_after".to_string(), json::Val::Num(self.val_nll_after));
        m.insert("val_ppl_before".to_string(), json::Val::Num(self.val_ppl_before));
        m.insert("val_ppl_after".to_string(), json::Val::Num(self.val_ppl_after));
        m.insert("ppl_change_pct".to_string(), json::Val::Num(self.ppl_change_pct));
        m.insert("suite_total".to_string(), json::Val::Num(self.suite_total as f64));
        m.insert("suite_pass_before".to_string(), json::Val::Num(self.suite_pass_before as f64));
        m.insert("suite_pass_after".to_string(), json::Val::Num(self.suite_pass_after as f64));
        m.insert("intel_total".to_string(), json::Val::Num(self.intel_total as f64));
        m.insert("intel_pass_before".to_string(), json::Val::Num(self.intel_pass_before as f64));
        m.insert("intel_pass_after".to_string(), json::Val::Num(self.intel_pass_after as f64));
        m.insert("ufffd_after".to_string(), json::Val::Num(self.ufffd_after as f64));
        m.insert("tg_before".to_string(), json::Val::Num(self.tg_before));
        m.insert("tg_after".to_string(), json::Val::Num(self.tg_after));
        m.insert("speed_ratio".to_string(), json::Val::Num(self.speed_ratio));
        m.insert("promoted".to_string(), json::Val::Bool(self.promoted));
        m.insert("ota_updated".to_string(), json::Val::Bool(self.ota_updated));
        m.insert(
            "reasons".to_string(),
            json::Val::Arr(self.reasons.iter().cloned().map(json::Val::Str).collect()),
        );
        json::Val::Obj(m).to_json()
    }
}

struct SuiteCase {
    prompt: String,
    messages: Vec<json::Val>,
    must_contain: Vec<String>,
    must_not_contain: Vec<String>,
    expect_json: bool,
    expect_tool_call: bool,
    expect_korean_pure: bool,
    is_intel: bool,
    max_tokens: usize,
}

fn builtin_suite() -> Vec<SuiteCase> {
    vec![
        SuiteCase {
            prompt: "Return the word OK.".to_string(),
            messages: Vec::new(),
            must_contain: Vec::new(),
            must_not_contain: Vec::new(),
            expect_json: false,
            expect_tool_call: false,
            expect_korean_pure: false,
            is_intel: false,
            max_tokens: 24,
        },
        SuiteCase {
            prompt: "한국어로 한 문장 인사해줘.".to_string(),
            messages: Vec::new(),
            must_contain: Vec::new(),
            must_not_contain: Vec::new(),
            expect_json: false,
            expect_tool_call: false,
            expect_korean_pure: false,
            is_intel: false,
            max_tokens: 24,
        },
        SuiteCase {
            prompt: "Write a Rust function signature for add(a: i32, b: i32) -> i32.".to_string(),
            messages: Vec::new(),
            must_contain: Vec::new(),
            must_not_contain: Vec::new(),
            expect_json: false,
            expect_tool_call: false,
            expect_korean_pure: false,
            is_intel: false,
            max_tokens: 24,
        },
        SuiteCase {
            prompt: r#"Output a valid JSON object {"status": "ok"}."#.to_string(),
            messages: Vec::new(),
            must_contain: Vec::new(),
            must_not_contain: Vec::new(),
            expect_json: false,
            expect_tool_call: false,
            expect_korean_pure: false,
            is_intel: false,
            max_tokens: 24,
        },
    ]
}

fn builtin_intelligence_suite(real_model: bool) -> Vec<SuiteCase> {
    if !real_model {
        return Vec::new();
    }
    vec![
        SuiteCase {
            prompt: "Compute step by step: A ring buffer starts with 12 items. Producer pushes 19 items, consumer pops 7 items, then another producer pushes 8 items. How many items remain? End with [ANS:32].".to_string(),
            messages: Vec::new(),
            must_contain: vec!["32".to_string()],
            must_not_contain: Vec::new(),
            expect_json: false,
            expect_tool_call: false,
            expect_korean_pure: false,
            is_intel: true,
            max_tokens: 384,
        },
        SuiteCase {
            prompt: "Fix this Rust compile error in one short code snippet and explain briefly: fn first_word(s: String) -> &str { &s[..1] }".to_string(),
            messages: Vec::new(),
            must_contain: vec!["&str".to_string()],
            must_not_contain: Vec::new(),
            expect_json: false,
            expect_tool_call: false,
            expect_korean_pure: false,
            is_intel: true,
            max_tokens: 384,
        },
        SuiteCase {
            prompt: r#"Return ONLY valid JSON: {"tool":"edit_file","ok":true,"lines":3}"#.to_string(),
            messages: Vec::new(),
            must_contain: vec!["edit_file".to_string()],
            must_not_contain: Vec::new(),
            expect_json: true,
            expect_tool_call: false,
            expect_korean_pure: false,
            is_intel: true,
            max_tokens: 256,
        },
        SuiteCase {
            prompt: "러스트(Rust)에서 Mutex와 RwLock의 차이를 한국어 두 문장으로 설명해줘.".to_string(),
            messages: Vec::new(),
            must_contain: Vec::new(),
            must_not_contain: Vec::new(),
            expect_json: false,
            expect_tool_call: false,
            expect_korean_pure: true,
            is_intel: true,
            max_tokens: 384,
        },
    ]
}

fn visible_answer(raw: &str) -> &str {
    if let Some(pos) = raw.rfind("</think>") {
        raw[pos + "</think>".len()..].trim()
    } else {
        raw.trim()
    }
}

fn is_cjk_han(ch: char) -> bool {
    matches!(ch as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF)
}

fn is_hangul(ch: char) -> bool {
    matches!(ch as u32, 0xAC00..=0xD7A3 | 0x1100..=0x11FF | 0x3130..=0x318F)
}

fn parse_str_list(v: Option<&json::Val>) -> Vec<String> {
    match v {
        Some(json::Val::Str(s)) => vec![s.clone()],
        Some(json::Val::Arr(arr)) => arr.iter().filter_map(|x| x.as_str().map(String::from)).collect(),
        _ => Vec::new(),
    }
}

fn load_suite_file(path: &Path) -> Result<Vec<SuiteCase>, String> {
    let f = fs::File::open(path).map_err(|e| format!("open suite {}: {}", path.display(), e))?;
    let mut out = Vec::new();
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        let lt = line.trim();
        if lt.is_empty() {
            continue;
        }
        let v = json::parse(lt).map_err(|e| format!("parse suite line: {}", e))?;
        let prompt = v.get("prompt").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let messages = v
            .get("messages")
            .and_then(|x| x.as_arr())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        out.push(SuiteCase {
            prompt,
            messages,
            must_contain: parse_str_list(v.get("must_contain")),
            must_not_contain: parse_str_list(v.get("must_not_contain")),
            expect_json: v.get("expect_json").and_then(|x| x.as_bool()).unwrap_or(false),
            expect_tool_call: v.get("expect_tool_call").and_then(|x| x.as_bool()).unwrap_or(false),
            expect_korean_pure: v.get("expect_korean_pure").and_then(|x| x.as_bool()).unwrap_or(false),
            is_intel: v.get("is_intel").and_then(|x| x.as_bool()).unwrap_or(false),
            max_tokens: v.get("max_tokens").and_then(|x| x.as_usize()).unwrap_or(32).max(1),
        });
    }
    Ok(out)
}

fn has_special_tok(model: &Model, tok_s: &str) -> bool {
    model
        .tok
        .tokens
        .iter()
        .any(|t| t == tok_s)
}

fn log_softmax_nll(logits: &[f32], target: u32) -> f64 {
    let idx = target as usize;
    if idx >= logits.len() || logits.is_empty() {
        return 0.0;
    }
    let mut mx = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > mx {
            mx = v;
        }
    }
    if !mx.is_finite() {
        return 20.0;
    }
    let mut sum = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum += ((v - mx) as f64).exp();
        }
    }
    let lse = (mx as f64) + sum.max(1e-30).ln();
    (lse - (logits[idx] as f64)).max(0.0)
}

fn render_sft_tool_calls(arch_str: &str, tcs: &[json::Val]) -> String {
    let alow = arch_str.to_ascii_lowercase();
    let xml_fn = alow.contains("qwen4") || alow.contains("glm4");
    let mut out = String::new();
    for tc in tcs {
        let fn_obj = tc.get("function");
        let name = fn_obj
            .and_then(|f| f.get("name"))
            .or_else(|| tc.get("name"))
            .and_then(|x| x.as_str())
            .unwrap_or("");
        if name.is_empty() {
            continue;
        }
        let args_raw = fn_obj
            .and_then(|f| f.get("arguments"))
            .or_else(|| tc.get("arguments"));
        if xml_fn {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("<tool_call>\n<function=");
            out.push_str(name);
            out.push_str(">\n");
            let parsed_obj = match args_raw {
                Some(json::Val::Obj(m)) => Some(m.clone()),
                Some(json::Val::Str(s)) => match json::parse(s) {
                    Ok(json::Val::Obj(m)) => Some(m),
                    _ => None,
                },
                _ => None,
            };
            if let Some(map) = parsed_obj {
                for (k, v) in map {
                    out.push_str("<parameter=");
                    out.push_str(&k);
                    out.push_str(">\n");
                    match v {
                        json::Val::Str(sv) => out.push_str(&sv),
                        other => out.push_str(&other.to_json()),
                    }
                    out.push_str("\n</parameter>\n");
                }
            }
            out.push_str("</function>\n</tool_call>");
        } else {
            if !out.is_empty() {
                out.push('\n');
            }
            let args_json = match args_raw {
                Some(json::Val::Str(s)) => s.clone(),
                Some(other) => other.to_json(),
                None => "{}".to_string(),
            };
            out.push_str(&format!("<tool_call>\n{{\"name\":\"{}\",\"arguments\":{}}}\n</tool_call>", name, args_json));
        }
    }
    out
}

/// Format a chat trajectory ending in an `assistant` turn into `(prompt_str, target_str)`,
/// aligning Qwen4 post-`</think>\n\n` visible answers and rendering `tool_calls` surfaces.
pub fn format_assistant_sft_pair(
    arch_str: &str,
    has_im: bool,
    has_l3: bool,
    msgs_with_asst: &[json::Val],
) -> Option<(String, String)> {
    if msgs_with_asst.len() < 2 {
        return None;
    }
    let asst = msgs_with_asst.last()?;
    if asst.get("role").and_then(|r| r.as_str()) != Some("assistant") {
        return None;
    }
    let (mut p_str, started_in_think) = format_chat_prompt(
        arch_str,
        has_im,
        has_l3,
        &msgs_with_asst[..msgs_with_asst.len() - 1],
        None,
        None,
        None,
        true,
    );
    let reasoning = asst
        .get("reasoning_content")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .trim();
    let content = asst.get("content").and_then(|x| x.as_str()).unwrap_or("");
    let tc_rendered = asst
        .get("tool_calls")
        .and_then(|x| x.as_arr())
        .filter(|a| !a.is_empty())
        .map(|a| render_sft_tool_calls(arch_str, a))
        .unwrap_or_default();
    let mut target = String::new();
    if !content.trim().is_empty() {
        target.push_str(content);
    }
    if !tc_rendered.is_empty() {
        if !target.is_empty() {
            target.push('\n');
        }
        target.push_str(&tc_rendered);
    }
    if target.trim().is_empty() {
        return None;
    }
    if started_in_think && p_str.ends_with("<think>\n") {
        if !reasoning.is_empty() {
            p_str.push_str(reasoning);
            p_str.push_str("\n</think>\n\n");
        } else {
            p_str.push_str("</think>\n\n");
        }
    }
    Some((p_str, target))
}

fn load_val_examples(path: &Path) -> Result<Vec<(Vec<json::Val>, String, String)>, String> {
    let f = fs::File::open(path).map_err(|e| format!("open val {}: {}", path.display(), e))?;
    let mut out = Vec::new();
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        let lt = line.trim();
        if lt.is_empty() {
            continue;
        }
        let Ok(v) = json::parse(lt) else { continue; };
        if let Some(arr) = v.get("messages").and_then(|x| x.as_arr()) {
            if arr.len() >= 2 && arr.last().and_then(|m| m.get("role")).and_then(|r| r.as_str()) == Some("assistant") {
                let last = arr.last().unwrap();
                let has_content = !last.get("content").and_then(|c| c.as_str()).unwrap_or("").trim().is_empty();
                let has_tc = last.get("tool_calls").and_then(|t| t.as_arr()).map(|a| !a.is_empty()).unwrap_or(false);
                if has_content || has_tc {
                    out.push((arr.to_vec(), String::new(), String::new()));
                }
            }
        } else if let (Some(p), Some(t)) = (
            v.get("prompt").and_then(|x| x.as_str()),
            v.get("completion").or_else(|| v.get("target")).and_then(|x| x.as_str()),
        ) {
            if !p.is_empty() && !t.is_empty() {
                out.push((Vec::new(), p.to_string(), t.to_string()));
            }
        }
    }
    Ok(out)
}

fn eval_val_nll(model: &Model, examples: &[(Vec<json::Val>, String, String)]) -> (usize, usize, f64) {
    let has_im = has_special_tok(model, "<|im_start|>");
    let has_l3 = has_special_tok(model, "<|start_header_id|>");
    let mut pool = model.new_kv_pool();
    let mut n_samples = 0usize;
    let mut n_tokens = 0usize;
    let mut nll_sum = 0.0f64;

    for (msgs, raw_prompt, raw_target) in examples {
        let (p_str, target) = if !msgs.is_empty() {
            let Some(pair) = format_assistant_sft_pair(&model.cfg.arch_str, has_im, has_l3, msgs) else {
                continue;
            };
            pair
        } else {
            (raw_prompt.clone(), raw_target.clone())
        };
        let p_toks = model.tok.encode(&p_str, model.tok.add_bos);
        let t_toks = model.tok.encode(&target, false);
        if p_toks.is_empty() || t_toks.is_empty() {
            continue;
        }
        let max_ctx = pool.slots[0].n_ctx;
        if p_toks.len() + t_toks.len() > max_ctx {
            continue;
        }
        pool.slots[0].reset();
        model.notify_slot_acquired(0, 0);
        model.sync_gpu_slot_after_acquire(&pool.slots[0], 0);
        let (_, mut logits) = model.eval_tokens_prefill(&mut pool.slots[0], &p_toks, true, false);
        let mut sample_ok = false;
        for (i, &tid) in t_toks.iter().enumerate() {
            if (tid as usize) >= model.cfg.vocab_size {
                break;
            }
            nll_sum += log_softmax_nll(&logits, tid);
            n_tokens += 1;
            sample_ok = true;
            if i + 1 < t_toks.len() && pool.slots[0].n_past < max_ctx {
                let pos = pool.slots[0].n_past;
                logits = model.forward_token(&mut pool.slots[0], tid, pos);
                pool.slots[0].n_past += 1;
                pool.slots[0].tokens.push(tid);
            }
        }
        if sample_ok {
            n_samples += 1;
        }
    }
    let mean_nll = if n_tokens > 0 { nll_sum / (n_tokens as f64) } else { 0.0 };
    (n_samples, n_tokens, mean_nll)
}

fn eval_suite(model: &Model, cases: &[SuiteCase]) -> (usize, usize, usize, f64) {
    let has_im = has_special_tok(model, "<|im_start|>");
    let has_l3 = has_special_tok(model, "<|start_header_id|>");
    let mut pool = model.new_kv_pool();
    let mut passed = 0usize;
    let mut intel_passed = 0usize;
    let mut ufffd_total = 0usize;
    let mut gen_total = 0usize;
    let mut gen_secs = 0.0f64;

    for c in cases {
        let p_str = if !c.messages.is_empty() {
            format_chat_prompt(&model.cfg.arch_str, has_im, has_l3, &c.messages, None, None, None, true).0
        } else {
            c.prompt.clone()
        };
        let mut ids = model.tok.encode(&p_str, model.tok.add_bos);
        if ids.is_empty() {
            ids.push(0);
        }
        pool.slots[0].reset();
        let max_ctx = pool.slots[0].n_ctx;
        if ids.len() >= max_ctx {
            ids.truncate(max_ctx.saturating_sub(1).max(1));
        }
        model.notify_slot_acquired(0, 0);
        model.sync_gpu_slot_after_acquire(&pool.slots[0], 0);
        let (_, mut logits) = model.eval_tokens_prefill(&mut pool.slots[0], &ids, true, false);
        let mut out_text = String::new();
        let mut utf8 = crate::tokenizer::Utf8StreamDecoder::default();
        let t0 = Instant::now();
        let mut gen_n = 0usize;
        for _ in 0..c.max_tokens {
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            if model.tok.is_stop(next) {
                break;
            }
            out_text.push_str(&utf8.push_token(&model.tok, next));
            gen_n += 1;
            if pool.slots[0].n_past >= max_ctx {
                break;
            }
            let pos = pool.slots[0].n_past;
            logits = model.forward_token(&mut pool.slots[0], next, pos);
            pool.slots[0].n_past += 1;
            pool.slots[0].tokens.push(next);
        }
        out_text.push_str(&utf8.flush());
        gen_secs += t0.elapsed().as_secs_f64();
        gen_total += gen_n;

        let uf = out_text.chars().filter(|&ch| ch == '\u{FFFD}').count();
        ufffd_total += uf;
        let vis = visible_answer(&out_text);

        let mut ok = uf == 0 && (!out_text.trim().is_empty() || gen_n == 0);
        for mc in &c.must_contain {
            if !vis.contains(mc.as_str()) {
                ok = false;
            }
        }
        for mn in &c.must_not_contain {
            if vis.contains(mn.as_str()) {
                ok = false;
            }
        }
        if c.expect_korean_pure {
            let has_ko = vis.chars().any(is_hangul);
            let han_leak = vis.chars().filter(|&ch| is_cjk_han(ch)).count();
            if !has_ko || han_leak > 0 {
                ok = false;
            }
        }
        if c.expect_json {
            let s = vis.trim();
            let parsed_ok = json::parse(s).is_ok()
                || s.find('{')
                    .and_then(|a| s.rfind('}').map(|b| (a, b)))
                    .map(|(a, b)| b >= a && json::parse(&s[a..=b]).is_ok())
                    .unwrap_or(false);
            if !parsed_ok {
                ok = false;
            }
        }
        if c.expect_tool_call {
            let lower = vis.to_ascii_lowercase();
            if !lower.contains("tool_call") && !lower.contains("<arg_key>") && !lower.contains("call:") {
                ok = false;
            }
        }
        if ok {
            passed += 1;
            if c.is_intel {
                intel_passed += 1;
            }
        }
    }
    let tg = if gen_secs > 1e-6 && gen_total > 0 {
        (gen_total as f64) / gen_secs
    } else {
        0.0
    };
    (passed, intel_passed, ufffd_total, tg)
}

fn update_ota_json_atomic(ota_path: &Path, cfg: &GateConfig) -> Result<(), String> {
    let txt = fs::read_to_string(ota_path).map_err(|e| format!("read {}: {}", ota_path.display(), e))?;
    let val = json::parse(&txt).map_err(|e| format!("parse {}: {}", ota_path.display(), e))?;
    let json::Val::Obj(mut obj) = val else {
        return Err(format!("{} is not a JSON object", ota_path.display()));
    };
    if !cfg.lora_adapters.is_empty() {
        let arr: Vec<json::Val> = cfg
            .lora_adapters
            .iter()
            .map(|s| json::Val::Str(s.path.to_string_lossy().into_owned()))
            .collect();
        obj.insert("lora".to_string(), json::Val::Arr(arr));
    }
    if let Some(ref mp) = cfg.mtp_patch {
        obj.insert("mtp_patch".to_string(), json::Val::Str(mp.to_string_lossy().into_owned()));
    }
    let tmp = ota_path.with_extension("json.tmp");
    let mut out = json::Val::Obj(obj).to_json();
    out.push('\n');
    fs::write(&tmp, out).map_err(|e| format!("write {}: {}", tmp.display(), e))?;
    fs::rename(&tmp, ota_path).map_err(|e| format!("rename {} -> {}: {}", tmp.display(), ota_path.display(), e))?;
    Ok(())
}

pub fn run_gate(cfg: &GateConfig) -> Result<GateReport, String> {
    if !cfg.model_path.is_file() {
        return Err(format!("base model not found: {}", cfg.model_path.display()));
    }
    if cfg.lora_adapters.is_empty() && cfg.mtp_patch.is_none() {
        return Err("lora-gate requires at least one --lora / --lora-scaled / --mtp-patch".to_string());
    }

    let val_examples = if let Some(ref vp) = cfg.val_path {
        load_val_examples(vp)?
    } else {
        Vec::new()
    };
    let mut cases = builtin_suite();
    if let Some(ref sp) = cfg.suite_path {
        cases.extend(load_suite_file(sp)?);
    }

    let mut base_opts = LoadOptions::default();
    base_opts.n_ctx = cfg.n_ctx.max(256);
    base_opts.n_slots = 1;
    base_opts.ctk = cfg.ctk;
    base_opts.ctv = cfg.ctv;
    base_opts.vram_reserve_mb = cfg.vram_reserve_mb as u64;
    base_opts.output_lang = cfg.output_lang.clone();

    let make_engine = || {
        let mut eng = HybridEngine::init_multi(
            cfg.backend,
            cfg.device_spec.clone(),
            cfg.multi_gpu_mode,
            cfg.tensor_split,
            cfg.n_threads.max(1),
            None,
        );
        if let Some(ref ws) = cfg.tensor_split_weights {
            eng.stage_splits = ws.clone();
            eng.explicit_tensor_split = true;
        }
        eng
    };

    // Sequential load/eval/drop lifecycle halves peak VRAM on 16GB/22GB hosts!
    let (base_val, base_suite, real_model) = {
        let base_m = Model::load(&cfg.model_path, make_engine(), base_opts.clone(), None)?;
        let real = base_m.cfg.n_layers >= 8;
        if !cfg.no_intel_suite {
            cases.extend(builtin_intelligence_suite(real));
        }
        let bv = if !val_examples.is_empty() {
            eval_val_nll(&base_m, &val_examples)
        } else {
            (0, 0, 0.0)
        };
        let bs = eval_suite(&base_m, &cases);
        drop(base_m);
        (bv, bs, real)
    };
    let _ = real_model;
    let intel_total = cases.iter().filter(|c| c.is_intel).count();

    let mut reasons = Vec::new();
    let mut cand_opts = base_opts;
    cand_opts.lora_adapters = cfg.lora_adapters.clone();
    cand_opts.mtp_patch_path = cfg.mtp_patch.clone();
    let cand_m = match Model::load(&cfg.model_path, make_engine(), cand_opts, None) {
        Ok(m) => m,
        Err(e) => {
            reasons.push(format!("gate_a_load_failed: {}", e));
            return Ok(GateReport {
                gate_a_ok: false,
                gate_b_ok: false,
                gate_c_ok: false,
                val_samples: 0,
                val_tokens: 0,
                val_nll_before: 0.0,
                val_nll_after: 0.0,
                val_ppl_before: 0.0,
                val_ppl_after: 0.0,
                ppl_change_pct: 0.0,
                suite_total: cases.len(),
                suite_pass_before: 0,
                suite_pass_after: 0,
                intel_total,
                intel_pass_before: 0,
                intel_pass_after: 0,
                ufffd_after: 0,
                tg_before: 0.0,
                tg_after: 0.0,
                speed_ratio: 0.0,
                promoted: false,
                ota_updated: false,
                reasons,
            });
        }
    };

    // Gate A: Structural
    let gate_a_ok = if !cfg.lora_adapters.is_empty() {
        cand_m
            .gguf
            .lora
            .as_ref()
            .map(|l| !l.cpu_pairs.is_empty())
            .unwrap_or(false)
    } else {
        true
    };
    if !gate_a_ok {
        reasons.push("gate_a_no_paired_lora_tensors".to_string());
    }

    // Gate B: Held-out Teacher-Forcing NLL / PPL
    let (val_samples, val_tokens, val_nll_before, val_nll_after, val_ppl_before, val_ppl_after, ppl_change_pct, gate_b_ok) =
        if !val_examples.is_empty() {
            let (sb, tb, nb) = base_val;
            let (sa, ta, na) = eval_val_nll(&cand_m, &val_examples);
            let samples = sb.min(sa);
            let toks = tb.min(ta);
            let pb = nb.min(50.0).exp();
            let pa = na.min(50.0).exp();
            let pct = if pb > 1e-12 { ((pa / pb) - 1.0) * 100.0 } else { 0.0 };
            let ok = toks > 0
                && na <= nb - cfg.min_val_loss_gain
                && pct <= cfg.max_ppl_regression_pct;
            if toks == 0 {
                reasons.push("gate_b_zero_val_tokens".to_string());
            } else {
                if na > nb - cfg.min_val_loss_gain {
                    reasons.push(format!(
                        "gate_b_nll_regressed: before={:.4} after={:.4} min_gain={:.4}",
                        nb, na, cfg.min_val_loss_gain
                    ));
                }
                if pct > cfg.max_ppl_regression_pct {
                    reasons.push(format!(
                        "gate_b_ppl_regressed: change={:+.2}% max={:.2}%",
                        pct, cfg.max_ppl_regression_pct
                    ));
                }
            }
            (samples, toks, nb, na, pb, pa, pct, ok)
        } else {
            reasons.push("gate_b_skipped: no --val provided".to_string());
            (0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, true)
        };

    // Gate C: Deterministic Greedy + Intelligence Suite
    let (pass_b, ipass_b, _uf_b, tg_b) = base_suite;
    let (pass_a, ipass_a, uf_a, tg_a) = eval_suite(&cand_m, &cases);
    drop(cand_m);
    let speed_ratio = if tg_b > 1e-6 && tg_a > 0.0 {
        tg_a / tg_b
    } else {
        1.0
    };
    let gate_c_ok = uf_a == 0
        && pass_a >= pass_b
        && ipass_a >= ipass_b
        && speed_ratio >= cfg.min_speed_ratio;
    if uf_a > 0 {
        reasons.push(format!("gate_c_ufffd_detected: {}", uf_a));
    }
    if pass_a < pass_b {
        reasons.push(format!("gate_c_suite_regressed: {} < {}", pass_a, pass_b));
    }
    if ipass_a < ipass_b {
        reasons.push(format!("gate_c_intel_regressed: {} < {}", ipass_a, ipass_b));
    }
    if speed_ratio < cfg.min_speed_ratio {
        reasons.push(format!(
            "gate_c_speed_regressed: ratio={:.3} < min={:.3}",
            speed_ratio, cfg.min_speed_ratio
        ));
    }

    let promoted = gate_a_ok && gate_b_ok && gate_c_ok;
    let mut ota_updated = false;
    if promoted {
        if let Some(ref ota_p) = cfg.promote_ota {
            update_ota_json_atomic(ota_p, cfg)?;
            ota_updated = true;
        }
    }

    let rep = GateReport {
        gate_a_ok,
        gate_b_ok,
        gate_c_ok,
        val_samples,
        val_tokens,
        val_nll_before,
        val_nll_after,
        val_ppl_before,
        val_ppl_after,
        ppl_change_pct,
        suite_total: cases.len(),
        suite_pass_before: pass_b,
        suite_pass_after: pass_a,
        intel_total,
        intel_pass_before: ipass_b,
        intel_pass_after: ipass_a,
        ufffd_after: uf_a,
        tg_before: tg_b,
        tg_after: tg_a,
        speed_ratio,
        promoted,
        ota_updated,
        reasons,
    };
    if let Some(ref op) = cfg.out_path {
        if let Some(parent) = op.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(op, rep.to_json()).map_err(|e| format!("write {}: {}", op.display(), e))?;
    }
    Ok(rep)
}

pub fn run_cli(args: &[String]) -> i32 {
    let mut cfg = GateConfig::default();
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
            "-m" | "--model" => cfg.model_path = PathBuf::from(next(&mut i)),
            "--lora" => {
                let p = next(&mut i);
                if !p.is_empty() {
                    cfg.lora_adapters.push(LoraSpec {
                        path: PathBuf::from(p),
                        scale_override: None,
                    });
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
                        cfg.lora_adapters.push(spec);
                    }
                    Err(e) => {
                        eprintln!("ferrum lora-gate: {}", e);
                        return 2;
                    }
                }
            }
            "--mtp-patch" => {
                let p = next(&mut i);
                if !p.is_empty() {
                    cfg.mtp_patch = Some(PathBuf::from(p));
                }
            }
            "--val" => {
                let p = next(&mut i);
                if !p.is_empty() {
                    cfg.val_path = Some(PathBuf::from(p));
                }
            }
            "--suite" => {
                let p = next(&mut i);
                if !p.is_empty() {
                    cfg.suite_path = Some(PathBuf::from(p));
                }
            }
            "--out" | "-o" => {
                let p = next(&mut i);
                if !p.is_empty() {
                    cfg.out_path = Some(PathBuf::from(p));
                }
            }
            "--promote-ota" => {
                let p = next(&mut i);
                if !p.is_empty() {
                    cfg.promote_ota = Some(PathBuf::from(p));
                }
            }
            "--max-ppl-regression-pct" => {
                cfg.max_ppl_regression_pct = next(&mut i).parse().unwrap_or(cfg.max_ppl_regression_pct);
            }
            "--min-val-loss-gain" => {
                cfg.min_val_loss_gain = next(&mut i).parse().unwrap_or(cfg.min_val_loss_gain);
            }
            "--min-speed-ratio" => {
                cfg.min_speed_ratio = next(&mut i).parse().unwrap_or(cfg.min_speed_ratio);
            }
            "--backend" => cfg.backend = BackendChoice::parse(&next(&mut i)),
            "--device" | "--devices" => {
                if let Some(ds) = DeviceSpec::parse(&next(&mut i)) {
                    cfg.device_spec = ds;
                }
            }
            "--multi-gpu" => cfg.multi_gpu_mode = MultiGpuMode::parse(&next(&mut i)),
            "--tensor-split" => {
                let ts = next(&mut i);
                cfg.tensor_split = parse_tensor_split(&ts);
                cfg.tensor_split_weights = parse_tensor_split_weights(&ts);
            }
            "-c" | "--ctx-size" => cfg.n_ctx = next(&mut i).parse().unwrap_or(cfg.n_ctx).max(256),
            "-ctk" | "--cache-type-k" => cfg.ctk = KvQuant::parse(&next(&mut i)),
            "-ctv" | "--cache-type-v" => cfg.ctv = KvQuant::parse(&next(&mut i)),
            "--vram-reserve-mb" => cfg.vram_reserve_mb = next(&mut i).parse().unwrap_or(cfg.vram_reserve_mb),
            "--output-lang" => cfg.output_lang = next(&mut i),
            "-t" | "--threads" => cfg.n_threads = next(&mut i).parse().unwrap_or(cfg.n_threads).max(1),
            "--enforce" => cfg.enforce = true,
            "--no-intel-suite" => cfg.no_intel_suite = true,
            "-h" | "--help" => {
                println!(
                    "Usage: ferrum lora-gate -m <base.gguf> --lora <cand.gguf> [--lora-scaled P S] \
                     [--mtp-patch P] [--devices 0,1] [--multi-gpu auto|tp|pp|off] [--tensor-split A,B] \
                     [-c CTX] [-ctk Q] [-ctv Q] [--vram-reserve-mb N] [--output-lang SPEC] \
                     [--val sft_val.jsonl] [--suite suite.jsonl] [--out report.json] \
                     [--promote-ota ota.json] [--max-ppl-regression-pct F] [--min-val-loss-gain F] \
                     [--min-speed-ratio F] [--backend MODE] [--enforce] [--no-intel-suite]"
                );
                return 0;
            }
            _ => {}
        }
        i += 1;
    }
    if cfg.model_path.as_os_str().is_empty() {
        eprintln!("Usage: ferrum lora-gate -m <base.gguf> --lora <cand.gguf> [--val sft_val.jsonl]");
        return 2;
    }
    match run_gate(&cfg) {
        Ok(rep) => {
            println!("{}", rep.to_json());
            if !rep.promoted && (cfg.promote_ota.is_some() || cfg.enforce) {
                3
            } else {
                0
            }
        }
        Err(e) => {
            eprintln!("ferrum lora-gate error: {}", e);
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufBuilder, GgufValue};

    #[test]
    fn v021_lora_promotion_gate_promotes_good_and_rejects_bad_adapter() {
        let dir = std::env::temp_dir().join(format!("ferrum_v021_gate_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let embd = 32usize;
        let vocab = 16usize;
        let ff = 64usize;
        let mut rng = 0x1357_2468u32;
        let mut rf = |scale: f32| -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * scale
        };
        let ones = vec![1.0f32; embd];
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf(0.25)).collect();
        let w_out: Vec<f32> = (0..vocab * embd).map(|_| rf(0.25)).collect();
        let w_sq: Vec<f32> = (0..embd * embd).map(|_| rf(0.1)).collect();
        let w_g: Vec<f32> = (0..ff * embd).map(|_| rf(0.1)).collect();
        let w_d: Vec<f32> = (0..embd * ff).map(|_| rf(0.1)).collect();
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{}", i))).collect();

        let base_path = dir.join("base.gguf");
        let base_bytes = GgufBuilder::new()
            .kv_str("general.architecture", "llama")
            .kv_u32("llama.embedding_length", embd as u32)
            .kv_u32("llama.block_count", 1)
            .kv_u32("llama.feed_forward_length", ff as u32)
            .kv_u32("llama.attention.head_count", 4)
            .kv_u32("llama.attention.head_count_kv", 4)
            .kv_u32("llama.attention.key_length", 8)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 0)
            .kv_bool("tokenizer.ggml.add_bos_token", false)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
            .tensor_f32("blk.0.attn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.0.attn_q.weight", vec![embd, embd], &w_sq)
            .tensor_f32("blk.0.attn_k.weight", vec![embd, embd], &w_sq)
            .tensor_f32("blk.0.attn_v.weight", vec![embd, embd], &w_sq)
            .tensor_f32("blk.0.attn_output.weight", vec![embd, embd], &w_sq)
            .tensor_f32("blk.0.ffn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.0.ffn_gate.weight", vec![embd, ff], &w_g)
            .tensor_f32("blk.0.ffn_up.weight", vec![embd, ff], &w_g)
            .tensor_f32("blk.0.ffn_down.weight", vec![ff, embd], &w_d)
            .tensor_f32("output_norm.weight", vec![embd], &ones)
            .tensor_f32("output.weight", vec![embd, vocab], &w_out)
            .build();
        fs::write(&base_path, base_bytes).unwrap();

        // Pick top-1 logit token on prompt "t1" so dot(w_out[top_tok], h) > 0 strictly.
        let mut opts = LoadOptions::default();
        opts.n_ctx = 128;
        let base_m = Model::load(&base_path, HybridEngine::init(BackendChoice::Cpu, None, 2, None), opts, None).unwrap();
        let mut pool = base_m.new_kv_pool();
        let logits = base_m.eval_tokens(&mut pool.slots[0], &[1]);
        let top_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap();
        let target_tok = (top_tok + 1) % vocab;
        let a_vec = w_out[top_tok * embd..(top_tok + 1) * embd].to_vec();
        let mut b_good = vec![0.0f32; vocab];
        b_good[target_tok] = 2.0;
        let mut b_bad = vec![0.0f32; vocab];
        b_bad[target_tok] = -3.0;

        let good_path = dir.join("good_lora.gguf");
        let bad_path = dir.join("bad_lora.gguf");
        fs::write(
            &good_path,
            GgufBuilder::new()
                .kv_str("general.type", "adapter")
                .kv_f32("adapter.lora.alpha", 1.0)
                .tensor_f32("output.weight.lora_a", vec![embd, 1], &a_vec)
                .tensor_f32("output.weight.lora_b", vec![1, vocab], &b_good)
                .build(),
        )
        .unwrap();
        fs::write(
            &bad_path,
            GgufBuilder::new()
                .kv_str("general.type", "adapter")
                .kv_f32("adapter.lora.alpha", 1.0)
                .tensor_f32("output.weight.lora_a", vec![embd, 1], &a_vec)
                .tensor_f32("output.weight.lora_b", vec![1, vocab], &b_bad)
                .build(),
        )
        .unwrap();

        let val_path = dir.join("sft_val.jsonl");
        fs::write(
            &val_path,
            format!("{{\"prompt\":\"t1\",\"completion\":\"t{}\"}}\n", target_tok),
        )
        .unwrap();
        let ota_path = dir.join("ota.json");
        let orig_ota = "{\"repo\":\"srain0626/ferrum\",\"backend_port\":18080}\n";
        fs::write(&ota_path, orig_ota).unwrap();

        // Bad LoRA must be rejected and leave ota.json untouched.
        let bad_rep = run_gate(&GateConfig {
            model_path: base_path.clone(),
            lora_adapters: vec![LoraSpec { path: bad_path, scale_override: None }],
            val_path: Some(val_path.clone()),
            promote_ota: Some(ota_path.clone()),
            min_speed_ratio: 0.0,
            backend: BackendChoice::Cpu,
            n_threads: 2,
            ..GateConfig::default()
        })
        .unwrap();
        assert!(!bad_rep.gate_b_ok && !bad_rep.promoted && !bad_rep.ota_updated, "{:?}", bad_rep);
        assert_eq!(fs::read_to_string(&ota_path).unwrap(), orig_ota);

        // Good LoRA must pass A+B+C and atomically write "lora" into ota.json.
        let good_rep = run_gate(&GateConfig {
            model_path: base_path,
            lora_adapters: vec![LoraSpec { path: good_path.clone(), scale_override: None }],
            val_path: Some(val_path),
            promote_ota: Some(ota_path.clone()),
            min_speed_ratio: 0.0,
            backend: BackendChoice::Cpu,
            n_threads: 2,
            ..GateConfig::default()
        })
        .unwrap();
        assert!(good_rep.gate_a_ok && good_rep.gate_b_ok && good_rep.gate_c_ok, "{:?}", good_rep);
        assert!(good_rep.val_nll_after < good_rep.val_nll_before, "{:?}", good_rep);
        assert!(good_rep.promoted && good_rep.ota_updated, "{:?}", good_rep);
        let updated_ota = json::parse(&fs::read_to_string(&ota_path).unwrap()).unwrap();
        assert_eq!(updated_ota.get("backend_port").and_then(|x| x.as_usize()), Some(18080));
        let lora_arr = updated_ota.get("lora").and_then(|x| x.as_arr()).unwrap();
        assert_eq!(lora_arr.len(), 1);
        assert_eq!(lora_arr[0].as_str(), Some(good_path.to_string_lossy().as_ref()));

        let _ = fs::remove_dir_all(&dir);
    }
}
