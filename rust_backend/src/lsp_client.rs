//! Zero-crate pure-Rust LSP client (`Content-Length` JSON-RPC 2.0 over stdio) with
//! deterministic zero-binary syntax/delimiter diagnostics & `fast_index` symbol fallback.
//!
//! Lazily connects to `rust-analyzer`, `pyright-langserver --stdio`,
//! `typescript-language-server --stdio`, `gopls`, or `clangd` when installed on `PATH`,
//! and falls back cleanly within strict latency bounds (`<= 800ms` post-edit auto-diag)
//! to `json::parse`, `py_compile`, `node --check`, or an exact line:col delimiter/string scanner.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Stdio};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::agent_tools::{headless_command, run_process_with_timeout, truncate_chars};
use crate::chat::json;
use crate::fast_index;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LspDiagnostic {
    pub line: usize,
    pub col: usize,
    pub severity: &'static str,
    pub message: String,
}

impl LspDiagnostic {
    pub fn format_one(&self, rel: &str) -> String {
        format!("{}:{}:{} [{}] {}", rel, self.line, self.col, self.severity, self.message)
    }
}

pub fn write_lsp_msg(w: &mut impl Write, payload: &json::Val) -> Result<(), String> {
    let body = payload.to_json();
    let hdr = format!("Content-Length: {}\r\n\r\n", body.len());
    w.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
    w.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

pub fn read_lsp_msg(r: &mut impl BufRead) -> Result<Option<json::Val>, String> {
    let mut content_len: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = r.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse::<usize>().ok();
            }
        }
    }
    let len = content_len.ok_or_else(|| "missing Content-Length header".to_string())?;
    if len > 16 * 1024 * 1024 {
        return Err(format!("LSP payload too large: {} bytes", len));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    let s = String::from_utf8_lossy(&buf);
    let val = json::parse(&s)?;
    Ok(Some(val))
}

fn jstr(s: impl Into<String>) -> json::Val {
    json::Val::Str(s.into())
}

fn jnum(n: f64) -> json::Val {
    json::Val::Num(n)
}

fn jobj(pairs: Vec<(&str, json::Val)>) -> json::Val {
    let mut m = BTreeMap::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    json::Val::Obj(m)
}

fn path_to_file_uri(path: &Path) -> String {
    let norm = path.to_string_lossy().replace('\\', "/");
    if norm.starts_with('/') {
        format!("file://{}", norm)
    } else {
        format!("file:///{}", norm)
    }
}

fn detect_lang(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "rs" => Some("rust"),
        "py" | "pyi" => Some("python"),
        "ts" | "tsx" => Some("typescript"),
        "js" | "jsx" | "mjs" | "cjs" => Some("javascript"),
        "go" => Some("go"),
        "c" | "h" => Some("c"),
        "cpp" | "cc" | "cxx" | "hpp" | "hh" => Some("cpp"),
        _ => None,
    }
}

fn server_cmd_for_lang(lang: &str) -> Option<(&'static str, &'static [&'static str])> {
    match lang {
        "rust" => Some(("rust-analyzer", &[])),
        "python" => Some(("pyright-langserver", &["--stdio"])),
        "typescript" | "javascript" => Some(("typescript-language-server", &["--stdio"])),
        "go" => Some(("gopls", &[])),
        "c" | "cpp" => Some(("clangd", &[])),
        _ => None,
    }
}

fn which_on_path(bin: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    let exts: &[&str] = if cfg!(windows) {
        &["", ".exe", ".cmd", ".bat"]
    } else {
        &[""]
    };
    for dir in std::env::split_paths(&path_var) {
        for ext in exts {
            let cand = dir.join(format!("{}{}", bin, ext));
            if cand.is_file() {
                return true;
            }
        }
    }
    false
}

#[derive(Default)]
struct LspState {
    responses: HashMap<u64, json::Val>,
    diagnostics: HashMap<String, (u64, Vec<LspDiagnostic>)>,
    diag_seq: u64,
    closed: bool,
}

struct LspConn {
    stdin: ChildStdin,
    #[allow(dead_code)]
    child: Child,
    shared: Arc<(Mutex<LspState>, Condvar)>,
    next_id: u64,
    opened_versions: HashMap<String, u64>,
}

impl LspConn {
    fn spawn(workspace: &Path, bin: &str, args: &[&str]) -> Result<Self, String> {
        let mut cmd = headless_command(bin);
        cmd.args(args)
            .current_dir(workspace)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = cmd.spawn().map_err(|e| format!("spawn {}: {}", bin, e))?;
        let stdin = child.stdin.take().ok_or_else(|| "missing stdin".to_string())?;
        let stdout: ChildStdout = child.stdout.take().ok_or_else(|| "missing stdout".to_string())?;
        let shared = Arc::new((Mutex::new(LspState::default()), Condvar::new()));
        let sh_reader = Arc::clone(&shared);
        std::thread::spawn(move || {
            let mut r = BufReader::new(stdout);
            while let Ok(Some(msg)) = read_lsp_msg(&mut r) {
                let (lock, cv) = &*sh_reader;
                let mut st = lock.lock().unwrap();
                if let Some(id) = msg.get("id").and_then(|v| v.as_f64()).map(|n| n as u64) {
                    st.responses.insert(id, msg);
                    cv.notify_all();
                } else if msg.get("method").and_then(|v| v.as_str())
                    == Some("textDocument/publishDiagnostics")
                {
                    if let Some(params) = msg.get("params") {
                        let uri = params
                            .get("uri")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let mut diags = Vec::new();
                        if let Some(arr) = params.get("diagnostics").and_then(|v| v.as_arr()) {
                            for d in arr.iter().take(24) {
                                let line = d
                                    .get("range")
                                    .and_then(|rg| rg.get("start"))
                                    .and_then(|p| p.get("line"))
                                    .and_then(|v| v.as_usize())
                                    .unwrap_or(0)
                                    + 1;
                                let col = d
                                    .get("range")
                                    .and_then(|rg| rg.get("start"))
                                    .and_then(|p| p.get("character"))
                                    .and_then(|v| v.as_usize())
                                    .unwrap_or(0)
                                    + 1;
                                let sev = match d.get("severity").and_then(|v| v.as_usize()).unwrap_or(1) {
                                    1 => "error",
                                    2 => "warning",
                                    3 => "info",
                                    _ => "hint",
                                };
                                let message = d
                                    .get("message")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("")
                                    .lines()
                                    .next()
                                    .unwrap_or("")
                                    .to_string();
                                if !message.is_empty() {
                                    diags.push(LspDiagnostic {
                                        line,
                                        col,
                                        severity: sev,
                                        message: truncate_chars(&message, 180),
                                    });
                                }
                            }
                        }
                        st.diag_seq += 1;
                        let seq = st.diag_seq;
                        st.diagnostics.insert(uri, (seq, diags));
                        cv.notify_all();
                    }
                }
            }
            let (lock, cv) = &*sh_reader;
            let mut st = lock.lock().unwrap();
            st.closed = true;
            cv.notify_all();
        });

        let mut conn = Self {
            stdin,
            child,
            shared,
            next_id: 1,
            opened_versions: HashMap::new(),
        };
        let init_id = conn.send_request(
            "initialize",
            jobj(vec![
                ("processId", jnum(std::process::id() as f64)),
                ("rootUri", jstr(path_to_file_uri(workspace))),
                ("capabilities", jobj(vec![])),
            ]),
        )?;
        let _ = conn.wait_response(init_id, Duration::from_millis(1200));
        let _ = conn.send_notify("initialized", jobj(vec![]));
        Ok(conn)
    }

    fn send_request(&mut self, method: &str, params: json::Val) -> Result<u64, String> {
        let id = self.next_id;
        self.next_id += 1;
        let msg = jobj(vec![
            ("jsonrpc", jstr("2.0")),
            ("id", jnum(id as f64)),
            ("method", jstr(method)),
            ("params", params),
        ]);
        write_lsp_msg(&mut self.stdin, &msg)?;
        Ok(id)
    }

    fn send_notify(&mut self, method: &str, params: json::Val) -> Result<(), String> {
        let msg = jobj(vec![
            ("jsonrpc", jstr("2.0")),
            ("method", jstr(method)),
            ("params", params),
        ]);
        write_lsp_msg(&mut self.stdin, &msg)
    }

    fn wait_response(&self, id: u64, timeout: Duration) -> Option<json::Val> {
        let (lock, cv) = &*self.shared;
        let deadline = Instant::now() + timeout;
        let mut st = lock.lock().unwrap();
        loop {
            if let Some(resp) = st.responses.remove(&id) {
                return Some(resp);
            }
            if st.closed {
                return None;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return None;
            }
            let (ns, _) = cv.wait_timeout(st, rem).unwrap();
            st = ns;
        }
    }

    fn sync_file(&mut self, full: &Path, lang: &str) -> Result<(String, u64), String> {
        let text = fs::read_to_string(full).map_err(|e| e.to_string())?;
        let uri = path_to_file_uri(full);
        let prev_seq = {
            let st = self.shared.0.lock().unwrap();
            st.diagnostics.get(&uri).map(|(s, _)| *s).unwrap_or(0)
        };
        if let Some(ver) = self.opened_versions.get_mut(&uri) {
            *ver += 1;
            let v = *ver;
            self.send_notify(
                "textDocument/didChange",
                jobj(vec![
                    (
                        "textDocument",
                        jobj(vec![("uri", jstr(&uri)), ("version", jnum(v as f64))]),
                    ),
                    ("contentChanges", json::Val::Arr(vec![jobj(vec![("text", jstr(text))])])),
                ]),
            )?;
        } else {
            self.opened_versions.insert(uri.clone(), 1);
            self.send_notify(
                "textDocument/didOpen",
                jobj(vec![(
                    "textDocument",
                    jobj(vec![
                        ("uri", jstr(&uri)),
                        ("languageId", jstr(lang)),
                        ("version", jnum(1.0)),
                        ("text", jstr(text)),
                    ]),
                )]),
            )?;
        }
        Ok((uri, prev_seq))
    }

    fn wait_diagnostics(&self, uri: &str, prev_seq: u64, timeout: Duration) -> Option<Vec<LspDiagnostic>> {
        let (lock, cv) = &*self.shared;
        let deadline = Instant::now() + timeout;
        let mut st = lock.lock().unwrap();
        loop {
            if let Some((seq, diags)) = st.diagnostics.get(uri) {
                if *seq > prev_seq {
                    return Some(diags.clone());
                }
            }
            if st.closed {
                return None;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return None;
            }
            let (ns, _) = cv.wait_timeout(st, rem).unwrap();
            st = ns;
        }
    }
}

pub struct LspManager {
    conns: HashMap<(PathBuf, &'static str), LspConn>,
    disabled: HashMap<(PathBuf, &'static str), Instant>,
}

impl LspManager {
    fn new() -> Self {
        Self {
            conns: HashMap::new(),
            disabled: HashMap::new(),
        }
    }

    fn get_or_spawn(&mut self, workspace: &Path, lang: &'static str) -> Option<&mut LspConn> {
        let key = (workspace.to_path_buf(), lang);
        if let Some(until) = self.disabled.get(&key) {
            if Instant::now() < *until {
                return None;
            }
        }
        if !self.conns.contains_key(&key) {
            let (bin, args) = server_cmd_for_lang(lang)?;
            if !which_on_path(bin) {
                self.disabled.insert(key, Instant::now() + Duration::from_secs(300));
                return None;
            }
            match LspConn::spawn(workspace, bin, args) {
                Ok(conn) => {
                    self.conns.insert(key.clone(), conn);
                }
                Err(_) => {
                    self.disabled.insert(key, Instant::now() + Duration::from_secs(120));
                    return None;
                }
            }
        }
        self.conns.get_mut(&key)
    }
}

static GLOBAL_LSP: OnceLock<Mutex<LspManager>> = OnceLock::new();

fn global_lsp() -> &'static Mutex<LspManager> {
    GLOBAL_LSP.get_or_init(|| Mutex::new(LspManager::new()))
}

// ---------------------------------------------------------------------------
// Deterministic Zero-Binary Syntax & Delimiter Fallback Scanner
// ---------------------------------------------------------------------------
fn scan_balanced_delimiters(text: &str, is_rust: bool) -> Vec<LspDiagnostic> {
    let mut diags = Vec::new();
    let mut stack: Vec<(char, usize, usize)> = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut in_block_comment = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            col = 1;
            i += 1;
            continue;
        }
        if in_block_comment > 0 {
            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                in_block_comment += 1;
                i += 2;
                col += 2;
                continue;
            }
            if b == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                in_block_comment -= 1;
                i += 2;
                col += 2;
                continue;
            }
            i += 1;
            col += 1;
            continue;
        }
        // Line comment
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment start
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            in_block_comment = 1;
            i += 2;
            col += 2;
            continue;
        }
        // Rust raw string r#"..."#
        if is_rust && b == b'r' && i + 1 < bytes.len() && (bytes[i + 1] == b'"' || bytes[i + 1] == b'#') {
            let mut j = i + 1;
            let mut hashes = 0usize;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                let s_line = line;
                let s_col = col;
                j += 1;
                col += j - i;
                let mut closed = false;
                while j < bytes.len() {
                    if bytes[j] == b'\n' {
                        line += 1;
                        col = 1;
                        j += 1;
                        continue;
                    }
                    if bytes[j] == b'"' {
                        let mut k = 0usize;
                        while k < hashes && j + 1 + k < bytes.len() && bytes[j + 1 + k] == b'#' {
                            k += 1;
                        }
                        if k == hashes {
                            j += 1 + hashes;
                            col += 1 + hashes;
                            closed = true;
                            break;
                        }
                    }
                    j += 1;
                    col += 1;
                }
                if !closed {
                    diags.push(LspDiagnostic {
                        line: s_line,
                        col: s_col,
                        severity: "error",
                        message: "unterminated raw string literal".to_string(),
                    });
                }
                i = j;
                continue;
            }
        }
        // Standard double-quoted string
        if b == b'"' {
            let s_line = line;
            let s_col = col;
            i += 1;
            col += 1;
            let mut closed = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'\\' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                        line += 1;
                        col = 1;
                        i += 2;
                    } else {
                        i += (2).min(bytes.len() - i);
                        col += 2;
                    }
                    continue;
                }
                if c == b'"' {
                    i += 1;
                    col += 1;
                    closed = true;
                    break;
                }
                if c == b'\n' {
                    if !is_rust {
                        break;
                    }
                    line += 1;
                    col = 1;
                    i += 1;
                    continue;
                }
                i += 1;
                col += 1;
            }
            if !closed {
                diags.push(LspDiagnostic {
                    line: s_line,
                    col: s_col,
                    severity: "error",
                    message: "unterminated string literal".to_string(),
                });
                break;
            }
            continue;
        }
        // Char literal (skip lifetimes in Rust like `'a` or `'static`)
        if b == b'\'' {
            if is_rust {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                    let mut j = i + 2;
                    while j < bytes.len() && bytes[j] != b'\'' && bytes[j] != b'\n' && j - i <= 12 {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b'\'' {
                        col += j + 1 - i;
                        i = j + 1;
                        continue;
                    }
                } else if i + 2 < bytes.len() && bytes[i + 2] == b'\'' {
                    col += 3;
                    i += 3;
                    continue;
                }
            } else {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j] != b'\n' {
                    if bytes[j] == b'\\' {
                        j += 2;
                        continue;
                    }
                    if bytes[j] == b'\'' {
                        break;
                    }
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'\'' {
                    col += j + 1 - i;
                    i = j + 1;
                    continue;
                }
            }
        }
        if matches!(b, b'{' | b'(' | b'[') {
            stack.push((b as char, line, col));
        } else if matches!(b, b'}' | b')' | b']') {
            let expected = match b {
                b'}' => '{',
                b')' => '(',
                _ => '[',
            };
            match stack.pop() {
                Some((open, _, _)) if open == expected => {}
                Some((open, ol, oc)) => {
                    diags.push(LspDiagnostic {
                        line,
                        col,
                        severity: "error",
                        message: format!(
                            "mismatched delimiter '{}': expected closing for '{}' opened at {}:{}",
                            b as char, open, ol, oc
                        ),
                    });
                    if diags.len() >= 8 {
                        return diags;
                    }
                }
                None => {
                    diags.push(LspDiagnostic {
                        line,
                        col,
                        severity: "error",
                        message: format!("unexpected closing delimiter '{}'", b as char),
                    });
                    if diags.len() >= 8 {
                        return diags;
                    }
                }
            }
        }
        i += 1;
        col += 1;
    }
    if in_block_comment > 0 {
        diags.push(LspDiagnostic {
            line,
            col,
            severity: "error",
            message: "unterminated block comment '/*'".to_string(),
        });
    }
    for (open, ol, oc) in stack.into_iter().rev().take(4) {
        diags.push(LspDiagnostic {
            line: ol,
            col: oc,
            severity: "error",
            message: format!("unclosed delimiter '{}'", open),
        });
    }
    diags
}

pub fn fast_syntax_diagnostics(full_path: &Path) -> Vec<LspDiagnostic> {
    let ext = full_path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let Ok(text) = fs::read_to_string(full_path) else {
        return Vec::new();
    };
    if text.len() > 2 * 1024 * 1024 {
        return Vec::new();
    }
    match ext.as_str() {
        "json" => {
            if let Err(e) = json::parse(&text) {
                return vec![LspDiagnostic {
                    line: 1,
                    col: 1,
                    severity: "error",
                    message: format!("invalid JSON: {}", e),
                }];
            }
            Vec::new()
        }
        "py" | "pyi" => {
            for py in ["python3", "python"] {
                if which_on_path(py) {
                    let mut cmd = headless_command(py);
                    cmd.args(["-m", "py_compile", &full_path.to_string_lossy()]);
                    if let Ok((code, out_s, err_s)) = run_process_with_timeout(cmd, None, 2) {
                        let out = if !err_s.trim().is_empty() { err_s } else { out_s };
                        if code != 0 {
                            let line_no = out
                                .split("line ")
                                .nth(1)
                                .and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next())
                                .and_then(|s| s.parse::<usize>().ok())
                                .unwrap_or(1);
                            let msg = out
                                .lines()
                                .rev()
                                .find(|l| !l.trim().is_empty())
                                .unwrap_or("SyntaxError")
                                .trim();
                            return vec![LspDiagnostic {
                                line: line_no,
                                col: 1,
                                severity: "error",
                                message: truncate_chars(msg, 180),
                            }];
                        }
                        return Vec::new();
                    }
                }
            }
            Vec::new()
        }
        "js" | "mjs" | "cjs" => {
            if which_on_path("node") {
                let mut cmd = headless_command("node");
                cmd.args(["--check", &full_path.to_string_lossy()]);
                if let Ok((code, out_s, err_s)) = run_process_with_timeout(cmd, None, 2) {
                        let out = if !err_s.trim().is_empty() { err_s } else { out_s };
                    if code != 0 {
                        let msg = out
                            .lines()
                            .find(|l| l.contains("SyntaxError") || l.contains("Error"))
                            .or_else(|| out.lines().next())
                            .unwrap_or("JavaScript syntax error")
                            .trim();
                        return vec![LspDiagnostic {
                            line: 1,
                            col: 1,
                            severity: "error",
                            message: truncate_chars(msg, 180),
                        }];
                    }
                    return Vec::new();
                }
            }
            scan_balanced_delimiters(&text, false)
        }
        "rs" => scan_balanced_delimiters(&text, true),
        "ts" | "tsx" | "jsx" | "go" | "c" | "h" | "cpp" | "cc" | "cxx" | "hpp" | "java" => {
            scan_balanced_delimiters(&text, false)
        }
        _ => Vec::new(),
    }
}

pub fn file_diagnostics(workspace: &Path, full_path: &Path, timeout_ms: u64) -> Vec<LspDiagnostic> {
    if let Some(lang) = detect_lang(full_path) {
        if let Ok(mut mgr) = global_lsp().try_lock() {
            if let Some(conn) = mgr.get_or_spawn(workspace, lang) {
                if let Ok((uri, prev_seq)) = conn.sync_file(full_path, lang) {
                    if let Some(diags) =
                        conn.wait_diagnostics(&uri, prev_seq, Duration::from_millis(timeout_ms.min(2500)))
                    {
                        return diags;
                    }
                }
            }
        }
    }
    fast_syntax_diagnostics(full_path)
}

/// Post-edit automatic diagnostics injected immediately into tool responses after
/// `write_file`, `edit_file`, or `multi_edit`. Returns empty string if all clean.
pub fn post_edit_auto_diagnostics(
    workspace: &Path,
    modified_paths: &[PathBuf],
    timeout_ms: u64,
) -> String {
    let mut lines = Vec::new();
    for p in modified_paths.iter().take(4) {
        if !p.is_file() {
            continue;
        }
        let rel = p
            .strip_prefix(workspace)
            .ok()
            .map(|r| r.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|| p.to_string_lossy().replace('\\', "/"));
        for d in file_diagnostics(workspace, p, timeout_ms).into_iter().take(6) {
            if d.severity == "error" || d.severity == "warning" {
                lines.push(d.format_one(&rel));
            }
        }
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!("\n[Auto-Diagnostics]\n{}", lines.join("\n"))
    }
}

pub fn exec_lsp_tool(workspace: &Path, args: &BTreeMap<String, json::Val>) -> String {
    let action = args
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("diagnostics")
        .trim()
        .to_ascii_lowercase();
    let raw_path = args.get("path").and_then(|v| v.as_str()).unwrap_or("").trim();
    let symbol = args.get("symbol").and_then(|v| v.as_str()).unwrap_or("").trim();
    let line = args.get("line").and_then(|v| v.as_usize()).unwrap_or(1).max(1);
    let col = args.get("col").and_then(|v| v.as_usize()).unwrap_or(1).max(1);

    match action.as_str() {
        "diagnostics" => {
            if raw_path.is_empty() {
                return "error: lsp_query diagnostics requires 'path'".to_string();
            }
            let full = if Path::new(raw_path).is_absolute() {
                PathBuf::from(raw_path)
            } else {
                workspace.join(raw_path)
            };
            if !full.is_file() {
                return format!("error: file not found: {}", raw_path);
            }
            let diags = file_diagnostics(workspace, &full, 2000);
            if diags.is_empty() {
                format!("ok: {} — 0 diagnostics", raw_path)
            } else {
                diags
                    .iter()
                    .take(20)
                    .map(|d| d.format_one(raw_path))
                    .collect::<Vec<_>>()
                    .join("\n")
            }
        }
        "definition" | "hover" => {
            if !raw_path.is_empty() {
                let full = if Path::new(raw_path).is_absolute() {
                    PathBuf::from(raw_path)
                } else {
                    workspace.join(raw_path)
                };
                if let Some(lang) = detect_lang(&full) {
                    if let Ok(mut mgr) = global_lsp().try_lock() {
                        if let Some(conn) = mgr.get_or_spawn(workspace, lang) {
                            if let Ok((uri, _)) = conn.sync_file(&full, lang) {
                                let method = if action == "definition" {
                                    "textDocument/definition"
                                } else {
                                    "textDocument/hover"
                                };
                                if let Ok(id) = conn.send_request(
                                    method,
                                    jobj(vec![
                                        ("textDocument", jobj(vec![("uri", jstr(uri))])),
                                        (
                                            "position",
                                            jobj(vec![
                                                ("line", jnum((line - 1) as f64)),
                                                ("character", jnum((col - 1) as f64)),
                                            ]),
                                        ),
                                    ]),
                                ) {
                                    if let Some(resp) = conn.wait_response(id, Duration::from_millis(2000)) {
                                        if let Some(res) = resp.get("result") {
                                            if !matches!(res, json::Val::Null) {
                                                return truncate_chars(&res.to_json(), 1600);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !symbol.is_empty() {
                let sd = workspace.join(".ferrum-harness");
                return fast_index::query_symbol_impact(workspace, &sd, &[symbol.to_string()], "", "")
                    .unwrap_or_else(|e| format!("error: {}", e));
            }
            format!("no LSP {} result (provide 'symbol' for fast_index fallback)", action)
        }
        "references" => {
            if !symbol.is_empty() {
                let sd = workspace.join(".ferrum-harness");
                return fast_index::query_symbol_impact(workspace, &sd, &[symbol.to_string()], "", "")
                    .unwrap_or_else(|e| format!("error: {}", e));
            }
            "error: lsp_query references requires 'symbol'".to_string()
        }
        "symbols" => {
            let max_f = args.get("max_files").and_then(|v| v.as_usize()).unwrap_or(24);
            let sd = workspace.join(".ferrum-harness");
            fast_index::query_repo_map(workspace, &sd, symbol, max_f)
                .unwrap_or_else(|e| format!("error: {}", e))
        }
        _ => format!("error: unknown lsp_query action '{}' (use diagnostics|definition|references|symbols|hover)", action),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lsp_framing_and_fallback_diagnostics_catch_errors() {
        let msg = jobj(vec![
            ("jsonrpc", jstr("2.0")),
            ("id", jnum(7.0)),
            ("method", jstr("initialize")),
        ]);
        let mut wire = Vec::new();
        write_lsp_msg(&mut wire, &msg).unwrap();
        let mut br = BufReader::new(wire.as_slice());
        let decoded = read_lsp_msg(&mut br).unwrap().unwrap();
        assert_eq!(decoded.get("id").and_then(|v| v.as_f64()).map(|n| n as u64), Some(7));
        assert_eq!(decoded.get("method").and_then(|v| v.as_str()), Some("initialize"));

        let dir = std::env::temp_dir().join(format!("ferrum_lsp_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let bad_rs = dir.join("broken.rs");
        fs::write(&bad_rs, "fn main() {\n    let s = r#\"ok\"#;\n    if true { println!(\"hi\");\n}\n").unwrap();
        let diags = fast_syntax_diagnostics(&bad_rs);
        assert!(!diags.is_empty(), "expected unclosed brace error");
        assert!(diags[0].message.contains("unclosed delimiter"), "{:?}", diags);

        let good_rs = dir.join("good.rs");
        fs::write(&good_rs, "fn f<'a>(s: &'a str) -> char { let c = '\\''; let _ = (s, c); 'a' }\n").unwrap();
        assert!(fast_syntax_diagnostics(&good_rs).is_empty(), "false positive on Rust lifetime/char");

        let bad_json = dir.join("bad.json");
        fs::write(&bad_json, "{\"a\": [1, 2}").unwrap();
        let jdiags = fast_syntax_diagnostics(&bad_json);
        assert_eq!(jdiags.len(), 1);
        assert!(jdiags[0].message.contains("invalid JSON"));

        let note = post_edit_auto_diagnostics(&dir, &[bad_rs], 50);
        assert!(note.contains("[Auto-Diagnostics]") && note.contains("broken.rs:"));

        let _ = fs::remove_dir_all(&dir);
    }
}
