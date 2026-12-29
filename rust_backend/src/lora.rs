//! Zero-dependency multi-adapter GGUF LoRA loader, stacker & CPU runtime (`ferrum v0.21.0`).
//!
//! Conventions (matches llama.cpp / GGML GGUF LoRA):
//!   - `lora_a`: dims `[in_cols, rank]`, row-major `[rank, in_cols]`
//!   - `lora_b`: dims `[rank, out_rows]`, row-major `[out_rows, rank]`
//!   - Effective delta: `y += (B * eff_scale) * (A * x)`
//!     where `eff_scale = (alpha / rank or ferrum.lora.scale or 1.0) * scale_override`.
//!
//! Multiple `--lora` / `--lora-scaled` adapters targeting the same tensor are stacked
//! along the rank dimension (`A_cat`, row-interleaved `B_cat`) so arbitrary stacks run
//! in a single rank-`r_total` pass on CPU and GPU (Single-GPU, `PP=2`, `PP=N`, and `TP=2`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

use crate::chat::json;
use crate::flywheel::fnv1a_hex;
use crate::gguf::GgufModelFile;
use crate::model::ModelConfig;
use crate::quant::dequantize_row;

#[derive(Clone, Debug)]
pub struct LoraSpec {
    pub path: PathBuf,
    pub scale_override: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct LoraAdapterInfo {
    pub path: String,
    pub scale_override: Option<f32>,
    pub alpha: Option<f32>,
    pub tensors_paired: usize,
}

#[derive(Clone, Debug)]
pub struct LoraPair {
    pub cols: usize,
    pub rank: usize,
    pub rows: usize,
    /// Row-major `[rank, cols]`.
    pub a: Vec<f32>,
    /// Row-major `[rows, rank]`, pre-multiplied by `eff_scale`.
    pub b: Vec<f32>,
}

impl LoraPair {
    pub fn stack_with(&mut self, other: LoraPair) -> Result<(), String> {
        if self.cols != other.cols || self.rows != other.rows {
            return Err(format!(
                "LoRA stack shape mismatch: ({}x{}) vs ({}x{})",
                self.cols, self.rows, other.cols, other.rows
            ));
        }
        let r1 = self.rank;
        let r2 = other.rank;
        let r_tot = r1 + r2;
        self.a.extend_from_slice(&other.a);
        let mut b_new = Vec::with_capacity(self.rows * r_tot);
        for row in 0..self.rows {
            b_new.extend_from_slice(&self.b[row * r1..(row + 1) * r1]);
            b_new.extend_from_slice(&other.b[row * r2..(row + 1) * r2]);
        }
        self.b = b_new;
        self.rank = r_tot;
        Ok(())
    }

    pub fn pad_to_slice(&self, full_rows: usize, row_offset: usize) -> LoraPair {
        let mut b_pad = vec![0.0f32; full_rows * self.rank];
        for r in 0..self.rows {
            let dst = (row_offset + r) * self.rank;
            let src = r * self.rank;
            b_pad[dst..dst + self.rank].copy_from_slice(&self.b[src..src + self.rank]);
        }
        LoraPair {
            cols: self.cols,
            rank: self.rank,
            rows: full_rows,
            a: self.a.clone(),
            b: b_pad,
        }
    }

    /// Extract rows `[row_off .. row_off + sub_rows]` from `B`, pruning ranks whose
    /// slice weights are identically zero. Returns `None` if no active ranks remain.
    pub fn slice_rows_compact(&self, row_off: usize, sub_rows: usize) -> Option<LoraPair> {
        if row_off + sub_rows > self.rows || sub_rows == 0 {
            return None;
        }
        let mut active: Vec<usize> = Vec::new();
        for k in 0..self.rank {
            let mut nz = false;
            for r in 0..sub_rows {
                if self.b[(row_off + r) * self.rank + k] != 0.0 {
                    nz = true;
                    break;
                }
            }
            if nz {
                active.push(k);
            }
        }
        if active.is_empty() {
            return None;
        }
        let nr = active.len();
        let mut a_new = Vec::with_capacity(nr * self.cols);
        for &k in &active {
            a_new.extend_from_slice(&self.a[k * self.cols..(k + 1) * self.cols]);
        }
        let mut b_new = Vec::with_capacity(sub_rows * nr);
        for r in 0..sub_rows {
            let src_row = &self.b[(row_off + r) * self.rank..(row_off + r + 1) * self.rank];
            for &k in &active {
                b_new.push(src_row[k]);
            }
        }
        Some(LoraPair {
            cols: self.cols,
            rank: nr,
            rows: sub_rows,
            a: a_new,
            b: b_new,
        })
    }

    #[inline]
    pub fn apply_cpu(&self, x: &[f32], out: &mut [f32]) {
        let cols = self.cols.min(x.len());
        let rows = self.rows.min(out.len());
        if cols == 0 || rows == 0 || self.rank == 0 {
            return;
        }
        let mut h = vec![0.0f32; self.rank];
        for (k, hk) in h.iter_mut().enumerate() {
            let a_row = &self.a[k * self.cols..k * self.cols + cols];
            let mut acc = 0.0f32;
            for i in 0..cols {
                acc += a_row[i] * x[i];
            }
            *hk = acc;
        }
        for (r, yr) in out.iter_mut().take(rows).enumerate() {
            let b_row = &self.b[r * self.rank..(r + 1) * self.rank];
            let mut acc = 0.0f32;
            for k in 0..self.rank {
                acc += b_row[k] * h[k];
            }
            *yr += acc;
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoraSet {
    pub adapters: Vec<LoraAdapterInfo>,
    pub cpu_pairs: HashMap<String, LoraPair>,
    pub fingerprint: String,
}

/// Normalize GGUF LoRA tensor names to `(base_weight_name, is_b)`.
/// Supports `.lora_a`, `.lora_b`, `.lora_a.weight`, `.lora_b.weight`,
/// `.lora_A.weight`, `.lora_B.weight`.
pub fn normalize_lora_tensor_name(name: &str) -> Option<(String, bool)> {
    let suffixes: &[(&str, bool)] = &[
        (".weight.lora_a.weight", false),
        (".weight.lora_b.weight", true),
        (".weight.lora_A.weight", false),
        (".weight.lora_B.weight", true),
        (".weight.lora_a", false),
        (".weight.lora_b", true),
        (".weight.lora_A", false),
        (".weight.lora_B", true),
        (".lora_a.weight", false),
        (".lora_b.weight", true),
        (".lora_A.weight", false),
        (".lora_B.weight", true),
        (".lora_a", false),
        (".lora_b", true),
        (".lora_A", false),
        (".lora_B", true),
    ];
    for &(suf, is_b) in suffixes {
        if let Some(stem) = name.strip_suffix(suf) {
            if stem.is_empty() {
                return None;
            }
            let base = if stem.ends_with(".weight") {
                stem.to_string()
            } else {
                format!("{}.weight", stem)
            };
            return Some((base, is_b));
        }
    }
    None
}

/// Parse `--lora-scaled PATH SCALE` (2 args) OR `--lora-scaled PATH:SCALE` / `PATH,SCALE` (1 arg).
/// Safely ignores Windows drive letters (`C:\...`).
/// Returns `(spec, consumed_next)`.
pub fn parse_lora_scaled_args(val: &str, next: Option<&str>) -> Result<(LoraSpec, bool), String> {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Err("--lora-scaled requires a path and scale".to_string());
    }
    if let Some(nxt) = next {
        let nt = nxt.trim();
        if !nt.is_empty() && !nt.starts_with('-') {
            if let Ok(sc) = nt.parse::<f32>() {
                if !sc.is_finite() {
                    return Err(format!("invalid non-finite LoRA scale '{}'", nt));
                }
                return Ok((
                    LoraSpec {
                        path: PathBuf::from(trimmed),
                        scale_override: Some(sc),
                    },
                    true,
                ));
            }
        }
    }
    if let Some(pos) = trimmed.rfind(':') {
        if pos > 2 {
            let s_str = trimmed[pos + 1..].trim();
            if let Ok(sc) = s_str.parse::<f32>() {
                if !sc.is_finite() {
                    return Err(format!("invalid non-finite LoRA scale '{}'", s_str));
                }
                return Ok((
                    LoraSpec {
                        path: PathBuf::from(trimmed[..pos].trim()),
                        scale_override: Some(sc),
                    },
                    false,
                ));
            }
        }
    }
    if let Some(pos) = trimmed.rfind(',') {
        let s_str = trimmed[pos + 1..].trim();
        if let Ok(sc) = s_str.parse::<f32>() {
            if !sc.is_finite() {
                return Err(format!("invalid non-finite LoRA scale '{}'", s_str));
            }
            return Ok((
                LoraSpec {
                    path: PathBuf::from(trimmed[..pos].trim()),
                    scale_override: Some(sc),
                },
                false,
            ));
        }
    }
    Err(format!(
        "--lora-scaled could not parse scale for '{}' (expected 'PATH SCALE' or 'PATH:SCALE')",
        trimmed
    ))
}

/// Parse `FERRUM_LORA` env var (`path1;path2:0.5` or comma-separated without scale ambiguity).
pub fn parse_lora_env(env_val: &str) -> Result<Vec<LoraSpec>, String> {
    let mut specs = Vec::new();
    for raw in env_val.split(';') {
        let part = raw.trim();
        if part.is_empty() {
            continue;
        }
        if let Some(pos) = part.rfind(':') {
            if pos > 2 {
                if let Ok(sc) = part[pos + 1..].trim().parse::<f32>() {
                    if !sc.is_finite() {
                        return Err(format!("invalid non-finite FERRUM_LORA scale '{}'", part));
                    }
                    specs.push(LoraSpec {
                        path: PathBuf::from(part[..pos].trim()),
                        scale_override: Some(sc),
                    });
                    continue;
                }
            }
        }
        specs.push(LoraSpec {
            path: PathBuf::from(part),
            scale_override: None,
        });
    }
    Ok(specs)
}

fn load_gguf_tensor_f32(g: &GgufModelFile, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
    let ti = g
        .tensors
        .get(name)
        .ok_or_else(|| format!("missing tensor '{}'", name))?;
    if ti.dims.len() != 2 {
        return Err(format!(
            "LoRA tensor '{}' expected 2D dims, got {:?}",
            name, ti.dims
        ));
    }
    let cols = ti.cols();
    let rows = ti.rows();
    let mut out = vec![0.0f32; cols * rows];
    let raw = g.tensor_bytes(ti);
    let rb = ti.qtype.row_bytes(cols);
    for r in 0..rows {
        dequantize_row(
            ti.qtype,
            &raw[r * rb..(r + 1) * rb],
            &mut out[r * cols..(r + 1) * cols],
        );
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(format!("LoRA tensor '{}' contains NaN or Inf values", name));
    }
    Ok((ti.dims.clone(), out))
}

fn parse_blk_prefix(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (idx_s, suf) = rest.split_once('.')?;
    let idx = idx_s.parse::<usize>().ok()?;
    Some((idx, suf))
}

fn base_tensor_dims(
    base_gguf: &GgufModelFile,
    name: &str,
) -> Option<(usize, usize)> {
    if let Some(ti) = base_gguf.tensors.get(name) {
        return Some((ti.cols(), ti.rows()));
    }
    if name == "output.weight" {
        if let Some(ti) = base_gguf.tensors.get("token_embd.weight") {
            return Some((ti.cols(), ti.rows()));
        }
    }
    None
}

fn insert_or_stack(map: &mut HashMap<String, LoraPair>, key: String, pair: LoraPair) -> Result<(), String> {
    if let Some(existing) = map.get_mut(&key) {
        existing
            .stack_with(pair)
            .map_err(|e| format!("{}: {}", key, e))
    } else {
        map.insert(key, pair);
        Ok(())
    }
}

impl LoraSet {
    pub fn load(
        specs: &[LoraSpec],
        base_gguf: &GgufModelFile,
        cfg: &ModelConfig,
    ) -> Result<Self, String> {
        if specs.is_empty() {
            return Err("LoraSet::load called with empty specs".to_string());
        }
        let mut adapters = Vec::with_capacity(specs.len());
        let mut cpu_pairs: HashMap<String, LoraPair> = HashMap::new();
        let mut fp_parts: Vec<String> = Vec::new();

        for spec in specs {
            if !spec.path.is_file() {
                return Err(format!("LoRA adapter not found: {}", spec.path.display()));
            }
            if let Some(sc) = spec.scale_override {
                if !sc.is_finite() {
                    return Err(format!(
                        "LoRA adapter {} has non-finite scale override",
                        spec.path.display()
                    ));
                }
            }
            let ag = GgufModelFile::open(&spec.path)?;
            let alpha_opt = ag
                .get_f32("adapter.lora.alpha")
                .or_else(|| ag.get_f32("general.lora.alpha"));
            let explicit_scale_opt = ag
                .get_f32("ferrum.lora.scale")
                .or_else(|| ag.get_f32("adapter.lora.scale"));

            let mut paired_map: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
            for tname in ag.tensors.keys() {
                let Some((base_name, is_b)) = normalize_lora_tensor_name(tname) else {
                    continue;
                };
                let entry = paired_map.entry(base_name).or_insert((None, None));
                if is_b {
                    entry.1 = Some(tname.clone());
                } else {
                    entry.0 = Some(tname.clone());
                }
            }

            let mut tensors_paired = 0usize;
            for (base_name, (a_opt, b_opt)) in paired_map {
                let (Some(a_name), Some(b_name)) = (a_opt, b_opt) else {
                    return Err(format!(
                        "LoRA adapter {} has unpaired tensor for '{}'",
                        spec.path.display(),
                        base_name
                    ));
                };
                let (a_dims, a_data) = load_gguf_tensor_f32(&ag, &a_name)?;
                let (b_dims, mut b_data) = load_gguf_tensor_f32(&ag, &b_name)?;
                let cols = a_dims[0];
                let rank_a = a_dims[1];
                let rank_b = b_dims[0];
                let rows = b_dims[1];
                if rank_a == 0 || rank_a != rank_b {
                    return Err(format!(
                        "LoRA rank mismatch for '{}' in {}: A {:?}, B {:?}",
                        base_name,
                        spec.path.display(),
                        a_dims,
                        b_dims
                    ));
                }
                let base_scale = alpha_opt
                    .map(|a| a / (rank_a as f32))
                    .or(explicit_scale_opt)
                    .unwrap_or(1.0);
                let eff_scale = base_scale * spec.scale_override.unwrap_or(1.0);
                if !eff_scale.is_finite() {
                    return Err(format!(
                        "LoRA effective scale is non-finite for '{}'",
                        base_name
                    ));
                }
                if (eff_scale - 1.0).abs() > 1e-7 {
                    for v in &mut b_data {
                        *v *= eff_scale;
                    }
                }
                let pair = LoraPair {
                    cols,
                    rank: rank_a,
                    rows,
                    a: a_data,
                    b: b_data,
                };

                // Reconcile against base GGUF tensor layout (including fused `attn_qkv` and GLM-4 dense `ffn_up`).
                let mut reconciled = false;
                if let Some((lidx, suf)) = parse_blk_prefix(&base_name) {
                    if lidx < cfg.n_layers {
                        let fused_up_name = format!("blk.{}.ffn_up.weight", lidx);
                        let gate_name = format!("blk.{}.ffn_gate.weight", lidx);
                        if matches!(suf, "ffn_gate.weight" | "ffn_up.weight")
                            && cfg.n_ff > 0
                            && !base_gguf.tensors.contains_key(&gate_name)
                        {
                            if let Some((f_cols, f_rows)) = base_tensor_dims(base_gguf, &fused_up_name) {
                                if f_rows == 2 * cfg.n_ff && rows == cfg.n_ff && cols == f_cols {
                                    let row_off = if suf == "ffn_gate.weight" { 0 } else { cfg.n_ff };
                                    let padded = pair.pad_to_slice(f_rows, row_off);
                                    insert_or_stack(&mut cpu_pairs, fused_up_name, padded)?;
                                    reconciled = true;
                                }
                            }
                        }
                        if !reconciled && matches!(suf, "attn_q.weight" | "attn_k.weight" | "attn_v.weight") {
                            let fused_qkv = format!("blk.{}.attn_qkv.weight", lidx);
                            if !base_gguf.tensors.contains_key(&base_name) {
                                if let Some((f_cols, f_rows)) = base_tensor_dims(base_gguf, &fused_qkv) {
                                    let hd_l = cfg.layer_head_dim(lidx);
                                    let q_d = cfg.n_heads * hd_l;
                                    let kv_d = cfg.layer_kv_dim(lidx);
                                    if f_rows == q_d + 2 * kv_d && cols == f_cols {
                                        let (expect_rows, row_off) = match suf {
                                            "attn_q.weight" => (q_d, 0),
                                            "attn_k.weight" => (kv_d, q_d),
                                            _ => (kv_d, q_d + kv_d),
                                        };
                                        if rows != expect_rows {
                                            return Err(format!(
                                                "LoRA '{}' rows={} != fused slice rows={}",
                                                base_name, rows, expect_rows
                                            ));
                                        }
                                        let padded = pair.pad_to_slice(f_rows, row_off);
                                        insert_or_stack(&mut cpu_pairs, fused_qkv, padded)?;
                                        reconciled = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if !reconciled {
                    let Some((b_cols, b_rows)) = base_tensor_dims(base_gguf, &base_name) else {
                        return Err(format!(
                            "LoRA adapter {} targets missing base tensor '{}'",
                            spec.path.display(),
                            base_name
                        ));
                    };
                    if cols != b_cols || rows != b_rows {
                        return Err(format!(
                            "LoRA '{}' shape mismatch: adapter ({}x{}) != base ({}x{})",
                            base_name, cols, rows, b_cols, b_rows
                        ));
                    }
                    insert_or_stack(&mut cpu_pairs, base_name, pair)?;
                }
                tensors_paired += 1;
            }
            if tensors_paired == 0 {
                return Err(format!(
                    "LoRA adapter {} contains no valid lora_a/lora_b tensor pairs",
                    spec.path.display()
                ));
            }
            let path_s = spec.path.to_string_lossy().into_owned();
            fp_parts.push(format!(
                "{}|s={:?}|a={:?}|n={}",
                path_s, spec.scale_override, alpha_opt, tensors_paired
            ));
            adapters.push(LoraAdapterInfo {
                path: path_s,
                scale_override: spec.scale_override,
                alpha: alpha_opt,
                tensors_paired,
            });
            drop(ag);
        }

        let mut sorted_keys: Vec<(&String, usize)> =
            cpu_pairs.iter().map(|(k, v)| (k, v.rank)).collect();
        sorted_keys.sort();
        for (k, r) in sorted_keys {
            fp_parts.push(format!("{}:r{}", k, r));
        }
        let fingerprint = fnv1a_hex(&fp_parts.join(";"));

        Ok(Self {
            adapters,
            cpu_pairs,
            fingerprint,
        })
    }

    /// Expand fused CPU LoRA pairs into the virtual tensor names used by `GpuStreamPlan`
    /// (`attn_qkv.weight` -> `attn_q/k/v.weight`, GLM-4 dense `ffn_up.weight` -> `ffn_gate_up.weight`).
    pub fn gpu_pairs_expanded(
        &self,
        base_gguf: &GgufModelFile,
        cfg: &ModelConfig,
    ) -> HashMap<String, LoraPair> {
        let mut out: HashMap<String, LoraPair> = HashMap::new();
        let mut handled: HashSet<String> = HashSet::new();

        for (name, pair) in &self.cpu_pairs {
            if let Some((lidx, suf)) = parse_blk_prefix(name) {
                if lidx < cfg.n_layers && suf == "attn_qkv.weight" {
                    let hd_l = cfg.layer_head_dim(lidx);
                    let q_d = cfg.n_heads * hd_l;
                    let kv_d = cfg.layer_kv_dim(lidx);
                    if pair.rows == q_d + 2 * kv_d {
                        if let Some(qp) = pair.slice_rows_compact(0, q_d) {
                            let _ = insert_or_stack(&mut out, format!("blk.{}.attn_q.weight", lidx), qp);
                        }
                        if cfg.layer_has_own_kv(lidx) {
                            if let Some(kp) = pair.slice_rows_compact(q_d, kv_d) {
                                let _ = insert_or_stack(&mut out, format!("blk.{}.attn_k.weight", lidx), kp);
                            }
                            if let Some(vp) = pair.slice_rows_compact(q_d + kv_d, kv_d) {
                                let _ = insert_or_stack(&mut out, format!("blk.{}.attn_v.weight", lidx), vp);
                            }
                        }
                        handled.insert(name.clone());
                        continue;
                    }
                }
                if lidx < cfg.n_layers
                    && suf == "ffn_up.weight"
                    && cfg.n_ff > 0
                    && pair.rows == 2 * cfg.n_ff
                    && !base_gguf.tensors.contains_key(&format!("blk.{}.ffn_gate.weight", lidx))
                {
                    let _ = insert_or_stack(&mut out, format!("blk.{}.ffn_gate_up.weight", lidx), pair.clone());
                    handled.insert(name.clone());
                    continue;
                }
            }
            if !handled.contains(name) {
                let _ = insert_or_stack(&mut out, name.clone(), pair.clone());
            }
        }
        out
    }

    #[inline]
    pub fn apply_cpu(&self, name: &str, x: &[f32], out: &mut [f32]) {
        if let Some(pair) = self.cpu_pairs.get(name) {
            pair.apply_cpu(x, out);
        }
    }

    pub fn to_json_val(&self) -> json::Val {
        let items: Vec<json::Val> = self
            .adapters
            .iter()
            .map(|a| {
                let mut m = BTreeMap::new();
                m.insert("path".to_string(), json::Val::Str(a.path.clone()));
                if let Some(sc) = a.scale_override {
                    m.insert("scale_override".to_string(), json::Val::Num(sc as f64));
                } else {
                    m.insert("scale_override".to_string(), json::Val::Null);
                }
                if let Some(al) = a.alpha {
                    m.insert("alpha".to_string(), json::Val::Num(al as f64));
                } else {
                    m.insert("alpha".to_string(), json::Val::Null);
                }
                m.insert("tensors_paired".to_string(), json::Val::Num(a.tensors_paired as f64));
                json::Val::Obj(m)
            })
            .collect();
        json::Val::Arr(items)
    }
}
