//! Zero-crate One-Click IDE Bridge (`ferrum code --install-ide <target>`) &
//! lightweight JSON-RPC 2.0 ACP stdio server (`ferrum code --acp-stdio`).
//!
//! Generates/merges MCP + OpenAI-compatible local configs (with `.bak` backup, zero
//! hardcoded private IPs) for `.mcp.json`, `.vscode/mcp.json`, `.cursor/mcp.json`,
//! and `.zed/settings.json`.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use crate::agent::AgentSession;
use crate::chat::json;
use crate::coding_agent::{
    handle_slash_command, new_session_id, run_coding_turn, CodingMode, CodingSessionData,
    PermissionMode, TurnHooks,
};
use crate::FERRUM_VERSION;

fn jstr(s: impl Into<String>) -> json::Val {
    json::Val::Str(s.into())
}
fn jnum(n: f64) -> json::Val {
    json::Val::Num(n)
}
fn jbool(b: bool) -> json::Val {
    json::Val::Bool(b)
}
fn jobj(pairs: Vec<(&str, json::Val)>) -> json::Val {
    let mut m = BTreeMap::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    json::Val::Obj(m)
}

fn write_json_merged(
    path: &Path,
    patch: impl FnOnce(&mut BTreeMap<String, json::Val>),
    print_only: bool,
) -> Result<String, String> {
    let mut root: BTreeMap<String, json::Val> = if path.is_file() {
        fs::read_to_string(path)
            .ok()
            .and_then(|t| json::parse(&t).ok())
            .and_then(|v| match v {
                json::Val::Obj(m) => Some(m),
                _ => None,
            })
            .unwrap_or_default()
    } else {
        BTreeMap::new()
    };
    patch(&mut root);
    let out = json::Val::Obj(root).to_json();
    if print_only {
        return Ok(format!("--- {} ---\n{}", path.display(), out));
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
    }
    if path.is_file() {
        let bak = path.with_extension("json.bak");
        let _ = fs::copy(path, &bak);
    }
    fs::write(path, format!("{}\n", out)).map_err(|e| format!("write {}: {}", path.display(), e))?;
    Ok(format!("wrote {}", path.display()))
}

pub fn install_ide_configs(
    target: &str,
    workspace: &Path,
    api_base: &str,
    print_only: bool,
) -> Result<String, String> {
    let exe = std::env::current_exe()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| "ferrum".to_string());
    let ws = workspace.to_string_lossy().replace('\\', "/");
    let base = if api_base.trim().is_empty() {
        "http://127.0.0.1:8080/v1"
    } else {
        api_base.trim()
    };
    let t = target.trim().to_ascii_lowercase();
    let targets: Vec<&str> = match t.as_str() {
        "all" => vec!["mcp", "vscode", "cursor", "zed"],
        "mcp" | "vscode" | "cursor" | "zed" => vec![t.as_str()],
        _ => return Err(format!("unknown IDE target '{}' (use vscode|cursor|zed|mcp|all)", target)),
    };

    let mcp_entry = jobj(vec![
        ("command", jstr(&exe)),
        (
            "args",
            json::Val::Arr(vec![
                jstr("ctm"),
                jstr("mcp-serve"),
                jstr("--workspace"),
                jstr(&ws),
            ]),
        ),
    ]);

    let mut logs = Vec::new();
    for item in targets {
        match item {
            "mcp" => {
                let p = workspace.join(".mcp.json");
                let me = mcp_entry.clone();
                logs.push(write_json_merged(
                    &p,
                    |root| {
                        let m = root
                            .entry("mcpServers".to_string())
                            .or_insert_with(|| jobj(vec![]));
                        if let json::Val::Obj(ref mut map) = m {
                            map.insert("ferrum-continuum".to_string(), me);
                        }
                    },
                    print_only,
                )?);
            }
            "vscode" => {
                let p = workspace.join(".vscode").join("mcp.json");
                let mut ve = match mcp_entry.clone() {
                    json::Val::Obj(m) => m,
                    _ => BTreeMap::new(),
                };
                ve.insert("type".to_string(), jstr("stdio"));
                logs.push(write_json_merged(
                    &p,
                    |root| {
                        let m = root
                            .entry("servers".to_string())
                            .or_insert_with(|| jobj(vec![]));
                        if let json::Val::Obj(ref mut map) = m {
                            map.insert("ferrum-continuum".to_string(), json::Val::Obj(ve));
                        }
                    },
                    print_only,
                )?);
            }
            "cursor" => {
                let p = workspace.join(".cursor").join("mcp.json");
                let me = mcp_entry.clone();
                logs.push(write_json_merged(
                    &p,
                    |root| {
                        let m = root
                            .entry("mcpServers".to_string())
                            .or_insert_with(|| jobj(vec![]));
                        if let json::Val::Obj(ref mut map) = m {
                            map.insert("ferrum-continuum".to_string(), me);
                        }
                    },
                    print_only,
                )?);
            }
            "zed" => {
                let p = workspace.join(".zed").join("settings.json");
                let zed_mcp = jobj(vec![
                    ("command", jstr(&exe)),
                    (
                        "args",
                        json::Val::Arr(vec![
                            jstr("ctm"),
                            jstr("mcp-serve"),
                            jstr("--workspace"),
                            jstr(&ws),
                        ]),
                    ),
                    ("settings", jobj(vec![])),
                ]);
                let lm_entry = jobj(vec![
                    ("api_url", jstr(base)),
                    ("available_models", json::Val::Arr(vec![jobj(vec![
                        ("name", jstr("auto")),
                        ("display_name", jstr("Ferrum Local")),
                        ("max_tokens", jnum(49152.0)),
                    ])])),
                ]);
                logs.push(write_json_merged(
                    &p,
                    |root| {
                        let cs = root
                            .entry("context_servers".to_string())
                            .or_insert_with(|| jobj(vec![]));
                        if let json::Val::Obj(ref mut map) = cs {
                            map.insert("ferrum-continuum".to_string(), zed_mcp);
                        }
                        let lms = root
                            .entry("language_models".to_string())
                            .or_insert_with(|| jobj(vec![]));
                        if let json::Val::Obj(ref mut map) = lms {
                            map.insert("openai".to_string(), lm_entry);
                        }
                    },
                    print_only,
                )?);
            }
            _ => {}
        }
    }
    Ok(logs.join("\n"))
}

fn read_rpc_frame(r: &mut impl BufRead) -> Result<Option<(bool, json::Val)>, String> {
    let mut first = String::new();
    loop {
        first.clear();
        let n = r.read_line(&mut first).map_err(|e| e.to_string())?;
        if n == 0 {
            return Ok(None);
        }
        let t = first.trim();
        if !t.is_empty() {
            break;
        }
    }
    let t = first.trim();
    if t.starts_with('{') {
        let v = json::parse(t)?;
        return Ok(Some((false, v)));
    }
    let mut content_len: Option<usize> = None;
    if let Some((k, v)) = t.split_once(':') {
        if k.trim().eq_ignore_ascii_case("content-length") {
            content_len = v.trim().parse::<usize>().ok();
        }
    }
    loop {
        let mut h = String::new();
        if r.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse::<usize>().ok();
            }
        }
    }
    let len = content_len.ok_or("missing Content-Length")?;
    let mut buf = vec![0u8; len.min(16 * 1024 * 1024)];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    let v = json::parse(&String::from_utf8_lossy(&buf))?;
    Ok(Some((true, v)))
}

fn write_rpc_frame(w: &mut impl Write, framed: bool, val: &json::Val) -> Result<(), String> {
    let body = val.to_json();
    if framed {
        let hdr = format!("Content-Length: {}\r\n\r\n", body.len());
        w.write_all(hdr.as_bytes()).map_err(|e| e.to_string())?;
        w.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
    } else {
        w.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
        w.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

/// Process a single ACP JSON-RPC 2.0 request (used by stdio loop and unit tests).
pub fn handle_acp_request(
    sess: &mut AgentSession,
    data: &mut CodingSessionData,
    req: &json::Val,
) -> (bool, json::Val) {
    let id = req.get("id").cloned().unwrap_or(json::Val::Null);
    let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| jobj(vec![]));
    let ok = |result: json::Val| {
        jobj(vec![("jsonrpc", jstr("2.0")), ("id", id.clone()), ("result", result)])
    };
    let err = |code: f64, msg: String| {
        jobj(vec![
            ("jsonrpc", jstr("2.0")),
            ("id", id.clone()),
            ("error", jobj(vec![("code", jnum(code)), ("message", jstr(msg))])),
        ])
    };
    match method {
        "initialize" => (
            false,
            ok(jobj(vec![
                ("protocolVersion", jstr("2025-01")),
                ("agentInfo", jobj(vec![("name", jstr("ferrum-code")), ("version", jstr(FERRUM_VERSION))])),
                (
                    "capabilities",
                    jobj(vec![
                        ("streaming", jbool(false)),
                        ("continuum4Tier", jbool(true)),
                        ("lspDiagnostics", jbool(true)),
                        ("worktreeSpawn", jbool(true)),
                        ("visionTelemetry", jbool(true)),
                    ]),
                ),
            ])),
        ),
        "session/new" => {
            let title = params
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("acp session")
                .to_string();
            *data = CodingSessionData::new(
                new_session_id("acp"),
                title,
                &sess.write_root,
                CodingMode::Build,
                PermissionMode::Auto,
                "auto",
                data.output_lang.as_str(),
            );
            data.ensure_system_message(sess);
            let _ = data.save(&sess.state_dir);
            (false, ok(jobj(vec![("sessionId", jstr(&data.id))])))
        }
        "session/command" => {
            let cmd = params.get("command").and_then(|v| v.as_str()).unwrap_or("");
            match handle_slash_command(sess, data, cmd) {
                Ok(out) => (false, ok(jobj(vec![("output", jstr(out))]))),
                Err(e) => (false, err(-32000.0, e)),
            }
        }
        "session/undo" => match data.undo_last_turn(&sess.write_root) {
            Ok(out) => {
                let _ = data.save(&sess.state_dir);
                (false, ok(jobj(vec![("output", jstr(out))])))
            }
            Err(e) => (false, err(-32000.0, e)),
        },
        "session/prompt" => {
            let prompt = params.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
            let mut hooks = TurnHooks::standalone(false);
            match run_coding_turn(sess, data, prompt, 16, &mut hooks) {
                Ok(ans) => (false, ok(jobj(vec![("answer", jstr(ans)), ("sessionId", jstr(&data.id))]))),
                Err(e) => (false, err(-32001.0, e)),
            }
        }
        "session/cancel" => (false, ok(jobj(vec![("cancelled", jbool(true))]))),
        "shutdown" => (true, ok(jobj(vec![("shutdown", jbool(true))]))),
        _ => (false, err(-32601.0, format!("unknown ACP method: {}", method))),
    }
}

pub fn run_acp_stdio(cfg: json::Val, cfg_dir: PathBuf) -> i32 {
    let mut sess = AgentSession::new(cfg.clone(), cfg_dir);
    let mut data = CodingSessionData::new(
        new_session_id("acp"),
        "acp session".to_string(),
        &sess.write_root,
        CodingMode::Build,
        PermissionMode::Auto,
        cfg.get("think").and_then(|v| v.as_str()).unwrap_or("auto"),
        cfg.get("output_lang").and_then(|v| v.as_str()).unwrap_or(""),
    );
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    while let Ok(Some((framed, req))) = read_rpc_frame(&mut reader) {
        let (stop, resp) = handle_acp_request(&mut sess, &mut data, &req);
        if write_rpc_frame(&mut writer, framed, &resp).is_err() {
            return 1;
        }
        if stop {
            break;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ide_bridge_installs_all_configs_and_handles_acp_roundtrip() {
        let dir = std::env::temp_dir().join(format!("ferrum_ide_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let log = install_ide_configs("all", &dir, "http://127.0.0.1:18080/v1", false).unwrap();
        assert!(log.contains(".mcp.json"));
        for rel in [".mcp.json", ".vscode/mcp.json", ".cursor/mcp.json", ".zed/settings.json"] {
            let p: PathBuf = dir.join(rel);
            assert!(p.is_file(), "missing {}", rel);
            let txt = fs::read_to_string(&p).unwrap();
            let v = json::parse(&txt).unwrap();
            assert!(v.to_json().contains("ferrum-continuum"), "missing server in {}", rel);
        }

        let cfg = json::parse(&format!(r#"{{"write_root":"{}"}}"#, dir.to_string_lossy().replace('\\', "/"))).unwrap();
        let mut sess = AgentSession::new(cfg, dir.clone());
        let mut data = CodingSessionData::new("s0".into(), "t".into(), &sess.write_root, CodingMode::Build, PermissionMode::Auto, "auto", "");
        let (_, init_r) = handle_acp_request(&mut sess, &mut data, &json::parse(r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#).unwrap());
        assert_eq!(init_r.get("result").and_then(|r| r.get("capabilities")).and_then(|c| c.get("continuum4Tier")).and_then(|b| b.as_bool()), Some(true));
        let (_, new_r) = handle_acp_request(&mut sess, &mut data, &json::parse(r#"{"jsonrpc":"2.0","id":2,"method":"session/new","params":{"title":"demo"}}"#).unwrap());
        assert!(new_r.get("result").and_then(|r| r.get("sessionId")).and_then(|s| s.as_str()).unwrap().ends_with("-acp"));

        let _ = fs::remove_dir_all(&dir);
    }
}
