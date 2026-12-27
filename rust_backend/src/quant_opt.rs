//! Quantization-quality optimization primitives grounded in recent literature.
//!
//! Implemented here (runtime-only, no retraining / no requantization of weights):
//!
//! * **Hadamard rotation** (QuaRot, Ashkboos et al. 2024; SpinQuant, Liu et al.
//!   2024; QuIP#, Tseng et al. 2024): an orthonormal randomized Hadamard
//!   transform spreads activation/KV outliers across channels so a low-bit
//!   quantizer sees a near-Gaussian, outlier-free distribution. The transform
//!   is its own inverse, so it can be folded into adjacent projections or
//!   applied on the fly to K/V rows before cache quantization and undone on
//!   read (for V) / absorbed into Q (for K).
//! * **KIVI-style KV quantization** (Liu et al. 2024): keys are quantized
//!   *per-channel* (channel outliers are persistent across tokens), values
//!   *per-token*. Asymmetric group quantization at 2/4 bits with packed codes.
//! * **SmoothQuant scales** (Xiao et al. 2023): per-channel migration of
//!   quantization difficulty from activations to weights.
//! * **Importance-weighted error + mixed-precision allocation** (imatrix idea
//!   from llama.cpp; sensitivity-driven allocation cf. HAWQ, OWQ, SpQR):
//!   given per-tensor candidate encodings with byte costs and imatrix-weighted
//!   errors, greedily upgrade the tensors whose error reduction per extra byte
//!   is largest until the byte budget is exhausted. This is the decision core
//!   for "protect sensitive layers, squeeze the rest" UD-style mixes.

// ---------------------------------------------------------------------------
// Randomized Hadamard transform
// ---------------------------------------------------------------------------

/// In-place normalized Walsh-Hadamard transform. `x.len()` must be a power of
/// two. The normalized transform is orthonormal and self-inverse.
pub fn fwht_inplace(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        for i in (0..n).step_by(h * 2) {
            for j in i..i + h {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let s = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= s;
    }
}

/// Deterministic ±1 sign pattern (splitmix64) so rotation needs no stored
/// matrix: the same seed reproduces the same diagonal sign flips everywhere.
pub fn sign_flip(seed: u64, i: usize) -> f32 {
    let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if z & 1 == 0 { 1.0 } else { -1.0 }
}

/// Randomized Hadamard rotation `y = H · diag(s) · x` (QuaRot/SpinQuant core).
/// Orthonormal: preserves dot products and L2 norm, spreads outliers.
pub fn hadamard_rotate(x: &mut [f32], seed: u64) {
    for (i, v) in x.iter_mut().enumerate() {
        *v *= sign_flip(seed, i);
    }
    fwht_inplace(x);
}

/// Inverse of [`hadamard_rotate`]: `x = diag(s) · H · y` (H is self-inverse).
pub fn hadamard_unrotate(y: &mut [f32], seed: u64) {
    fwht_inplace(y);
    for (i, v) in y.iter_mut().enumerate() {
        *v *= sign_flip(seed, i);
    }
}

/// Outlier severity: max|x| / RMS(x). Near 1 = flat; large = outlier-heavy,
/// i.e. rotation / per-channel treatment will pay off.
pub fn outlier_ratio(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    let mut amax = 0.0f32;
    let mut ss = 0.0f64;
    for &v in x {
        amax = amax.max(v.abs());
        ss += (v as f64) * (v as f64);
    }
    let rms = (ss / x.len() as f64).sqrt() as f32;
    if rms == 0.0 { 0.0 } else { amax / rms }
}

// ---------------------------------------------------------------------------
// SmoothQuant
// ---------------------------------------------------------------------------

/// SmoothQuant per-channel scales `s_j = max|X_j|^α / max|W_j|^(1-α)`.
/// Activations are divided by `s`, weight columns multiplied by `s`; the
/// product is unchanged but both sides become easier to quantize.
/// `alpha` in [0,1]; 0.5 is the paper's default starting point.
pub fn smoothquant_scales(act_absmax: &[f32], weight_absmax: &[f32], alpha: f32) -> Vec<f32> {
    act_absmax
        .iter()
        .zip(weight_absmax.iter())
        .map(|(&a, &w)| {
            let a = a.max(1e-8);
            let w = w.max(1e-8);
            (a.powf(alpha) / w.powf(1.0 - alpha)).clamp(1e-4, 1e4)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// KIVI-style asymmetric group quantization for KV cache
// ---------------------------------------------------------------------------

/// Which axis the quantization groups run along.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantAxis {
    /// One scale/zero per (channel, token-group): KIVI key cache.
    PerChannel,
    /// One scale/zero per (token, channel-group): KIVI value cache.
    PerToken,
}

/// Packed asymmetric group-quantized matrix (row-major tokens × channels).
#[derive(Clone, Debug)]
pub struct GroupQuantized {
    pub rows: usize,
    pub cols: usize,
    pub bits: u32,
    pub group: usize,
    pub axis: QuantAxis,
    /// scale/zero per group, layout matches `group_index`.
    pub scales: Vec<f32>,
    pub zeros: Vec<f32>,
    /// Packed codes, `bits` per element, LSB-first.
    pub packed: Vec<u8>,
}

impl GroupQuantized {
    pub fn byte_len(&self) -> usize {
        self.packed.len() + (self.scales.len() + self.zeros.len()) * 4
    }

    fn group_count(&self) -> usize {
        match self.axis {
            QuantAxis::PerChannel => self.cols * self.rows.div_ceil(self.group),
            QuantAxis::PerToken => self.rows * self.cols.div_ceil(self.group),
        }
    }

    fn group_index(&self, r: usize, c: usize) -> usize {
        match self.axis {
            QuantAxis::PerChannel => c * self.rows.div_ceil(self.group) + r / self.group,
            QuantAxis::PerToken => r * self.cols.div_ceil(self.group) + c / self.group,
        }
    }
}

fn pack_codes(codes: &[u32], bits: u32) -> Vec<u8> {
    let mut out = vec![0u8; (codes.len() * bits as usize).div_ceil(8)];
    for (i, &code) in codes.iter().enumerate() {
        let bit = i * bits as usize;
        let byte = bit / 8;
        let shift = bit % 8;
        let v = (code as u32) << shift;
        out[byte] |= (v & 0xff) as u8;
        if shift + bits as usize > 8 && byte + 1 < out.len() {
            out[byte + 1] |= (v >> 8) as u8;
        }
    }
    out
}

fn unpack_code(packed: &[u8], i: usize, bits: u32) -> u32 {
    let bit = i * bits as usize;
    let byte = bit / 8;
    let shift = bit % 8;
    let mut v = packed[byte] as u32 >> shift;
    if shift + bits as usize > 8 && byte + 1 < packed.len() {
        v |= (packed[byte + 1] as u32) << (8 - shift);
    }
    v & ((1u32 << bits) - 1)
}

/// Asymmetric group quantization of a tokens×channels matrix.
/// KIVI recipe: keys → `PerChannel`, values → `PerToken`, bits 2 or 4,
/// group 32–128. Optional Hadamard rotation should be applied by the caller
/// per row before encoding (and undone after decoding values).
pub fn group_quantize(
    data: &[f32],
    rows: usize,
    cols: usize,
    bits: u32,
    group: usize,
    axis: QuantAxis,
) -> GroupQuantized {
    assert_eq!(data.len(), rows * cols);
    assert!((2..=8).contains(&bits) && group > 0);
    let levels = ((1u32 << bits) - 1) as f32;
    let mut q = GroupQuantized {
        rows,
        cols,
        bits,
        group,
        axis,
        scales: Vec::new(),
        zeros: Vec::new(),
        packed: Vec::new(),
    };
    let ngroups = q.group_count();
    let mut mins = vec![f32::INFINITY; ngroups];
    let mut maxs = vec![f32::NEG_INFINITY; ngroups];
    for r in 0..rows {
        for c in 0..cols {
            let g = q.group_index(r, c);
            let v = data[r * cols + c];
            mins[g] = mins[g].min(v);
            maxs[g] = maxs[g].max(v);
        }
    }
    q.scales = (0..ngroups)
        .map(|g| {
            let span = maxs[g] - mins[g];
            if span > 0.0 && span.is_finite() { span / levels } else { 1.0 }
        })
        .collect();
    q.zeros = mins;
    let mut codes = vec![0u32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let g = q.group_index(r, c);
            let code = ((data[r * cols + c] - q.zeros[g]) / q.scales[g])
                .round()
                .clamp(0.0, levels);
            codes[r * cols + c] = code as u32;
        }
    }
    q.packed = pack_codes(&codes, bits);
    q
}

pub fn group_dequantize(q: &GroupQuantized, out: &mut [f32]) {
    assert_eq!(out.len(), q.rows * q.cols);
    for r in 0..q.rows {
        for c in 0..q.cols {
            let i = r * q.cols + c;
            let g = q.group_index(r, c);
            out[i] = q.zeros[g] + unpack_code(&q.packed, i, q.bits) as f32 * q.scales[g];
        }
    }
}

/// Mean squared error between two equal-length slices.
pub fn mse(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return 0.0;
    }
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((x - y) as f64).powi(2))
        .sum::<f64>()
        / a.len() as f64
}

// ---------------------------------------------------------------------------
// Importance-weighted error and mixed-precision allocation
// ---------------------------------------------------------------------------

/// imatrix-weighted squared error of one weight row: `Σ_j d_j (w_j − ŵ_j)²`
/// where `d` is the diagonal of E[x xᵀ] over calibration activations. This is
/// the quantity GPTQ/imatrix quantization actually minimizes, and the right
/// sensitivity signal for deciding which tensors deserve more bits.
pub fn imatrix_weighted_error(w: &[f32], wq: &[f32], diag: &[f32]) -> f64 {
    assert_eq!(w.len(), wq.len());
    assert_eq!(w.len(), diag.len());
    w.iter()
        .zip(wq.iter())
        .zip(diag.iter())
        .map(|((&x, &y), &d)| (d as f64) * ((x - y) as f64).powi(2))
        .sum()
}

/// One candidate encoding of a tensor (e.g. IQ3_S / IQ4_XS / Q6_K / Q8_0).
#[derive(Clone, Copy, Debug)]
pub struct EncodingCandidate {
    pub bytes: usize,
    /// imatrix-weighted error of this encoding (lower is better).
    pub error: f64,
}

/// Choose one candidate per tensor minimizing total error under a byte budget.
///
/// Starts from the cheapest candidate everywhere, then repeatedly applies the
/// upgrade with the best error-reduction-per-extra-byte ratio that still fits
/// the budget (greedy knapsack; near-optimal for the monotone, diminishing-
/// returns candidate ladders quantization types form). Candidates per tensor
/// must be sorted by ascending bytes. Returns chosen candidate index per
/// tensor. If even the cheapest assignment exceeds the budget, it is returned
/// as-is (caller must shrink the model or raise the budget).
pub fn allocate_mixed_precision(
    tensors: &[Vec<EncodingCandidate>],
    budget_bytes: usize,
) -> Vec<usize> {
    let mut choice: Vec<usize> = vec![0; tensors.len()];
    let mut used: usize = tensors.iter().map(|c| c.first().map_or(0, |x| x.bytes)).sum();
    loop {
        let mut best: Option<(usize, f64)> = None; // (tensor, ratio)
        for (t, cands) in tensors.iter().enumerate() {
            let cur = choice[t];
            if cur + 1 >= cands.len() {
                continue;
            }
            let extra = cands[cur + 1].bytes.saturating_sub(cands[cur].bytes);
            if used + extra > budget_bytes {
                continue;
            }
            let gain = cands[cur].error - cands[cur + 1].error;
            if gain <= 0.0 {
                continue;
            }
            let ratio = if extra == 0 { f64::INFINITY } else { gain / extra as f64 };
            if best.map_or(true, |(_, br)| ratio > br) {
                best = Some((t, ratio));
            }
        }
        match best {
            None => break,
            Some((t, _)) => {
                used += tensors[t][choice[t] + 1].bytes - tensors[t][choice[t]].bytes;
                choice[t] += 1;
            }
        }
    }
    choice
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_random(n: usize, seed: u64) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z ^= z >> 31;
                ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn hadamard_roundtrip_and_norm() {
        let x = pseudo_random(128, 42);
        let mut y = x.clone();
        hadamard_rotate(&mut y, 7);
        let nx: f64 = x.iter().map(|v| (*v as f64).powi(2)).sum();
        let ny: f64 = y.iter().map(|v| (*v as f64).powi(2)).sum();
        assert!((nx - ny).abs() < 1e-3, "norm not preserved: {nx} vs {ny}");
        hadamard_unrotate(&mut y, 7);
        for (a, b) in x.iter().zip(y.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn hadamard_spreads_outlier() {
        // One huge channel (typical KV/activation outlier) among small values.
        let mut x = pseudo_random(128, 1);
        x[3] = 40.0;
        let before = outlier_ratio(&x);
        let mut y = x.clone();
        hadamard_rotate(&mut y, 9);
        let after = outlier_ratio(&y);
        assert!(before > 10.0, "before={before}");
        assert!(after < 4.0, "after={after}");
    }

    #[test]
    fn kivi_per_channel_keys_beat_per_token() {
        // Keys with persistent per-channel scales: a few channels are 30x the
        // rest for every token (the KIVI observation).
        let (rows, cols) = (256usize, 128usize);
        let base = pseudo_random(rows * cols, 5);
        let mut keys = base.clone();
        for r in 0..rows {
            for c in 0..cols {
                if c % 17 == 0 {
                    keys[r * cols + c] *= 30.0;
                }
            }
        }
        let mut out = vec![0.0f32; rows * cols];
        let q_chan = group_quantize(&keys, rows, cols, 4, 64, QuantAxis::PerChannel);
        group_dequantize(&q_chan, &mut out);
        let err_chan = mse(&keys, &out);
        let q_tok = group_quantize(&keys, rows, cols, 4, 64, QuantAxis::PerToken);
        group_dequantize(&q_tok, &mut out);
        let err_tok = mse(&keys, &out);
        assert!(
            err_chan < err_tok * 0.2,
            "per-channel {err_chan} should be << per-token {err_tok}"
        );
        // 4-bit packed size sanity: ~0.5 byte/elem + scales.
        assert!(q_chan.byte_len() < rows * cols * 3 / 4);
    }

    #[test]
    fn kivi_2bit_values_roundtrip_bounded() {
        let (rows, cols) = (128usize, 128usize);
        let vals = pseudo_random(rows * cols, 11);
        let q = group_quantize(&vals, rows, cols, 2, 32, QuantAxis::PerToken);
        let mut out = vec![0.0f32; rows * cols];
        group_dequantize(&q, &mut out);
        // Uniform[-1,1] at 2 bits/group-32: MSE well under 0.05.
        assert!(mse(&vals, &out) < 0.05, "mse={}", mse(&vals, &out));
        assert!(q.byte_len() <= rows * cols / 2);
    }

    #[test]
    fn rotation_improves_low_bit_quantization() {
        // Outlier-heavy rows: rotate -> 4-bit quantize -> unrotate should beat
        // plain 4-bit quantization of the same rows.
        let (rows, cols) = (64usize, 128usize);
        let mut data = pseudo_random(rows * cols, 3);
        for r in 0..rows {
            data[r * cols + 5] *= 25.0;
            data[r * cols + 70] *= 18.0;
        }
        let mut out = vec![0.0f32; rows * cols];
        let q = group_quantize(&data, rows, cols, 4, 128, QuantAxis::PerToken);
        group_dequantize(&q, &mut out);
        let plain = mse(&data, &out);

        let mut rot = data.clone();
        for r in 0..rows {
            hadamard_rotate(&mut rot[r * cols..(r + 1) * cols], 1234);
        }
        let qr = group_quantize(&rot, rows, cols, 4, 128, QuantAxis::PerToken);
        let mut outr = vec![0.0f32; rows * cols];
        group_dequantize(&qr, &mut outr);
        for r in 0..rows {
            hadamard_unrotate(&mut outr[r * cols..(r + 1) * cols], 1234);
        }
        let rotated = mse(&data, &outr);
        assert!(rotated < plain, "rotated {rotated} !< plain {plain}");
    }

    #[test]
    fn smoothquant_formula() {
        let s = smoothquant_scales(&[100.0, 1.0], &[1.0, 100.0], 0.5);
        assert!((s[0] - 10.0).abs() < 1e-4);
        assert!((s[1] - 0.1).abs() < 1e-4);
    }

    #[test]
    fn imatrix_error_weights_important_channels() {
        let w = vec![1.0, 1.0];
        let wq = vec![0.9, 0.9];
        let diag = vec![100.0, 1.0];
        let e = imatrix_weighted_error(&w, &wq, &diag);
        assert!((e - 1.01).abs() < 1e-6, "e={e}");
    }

    #[test]
    fn allocator_protects_sensitive_tensor_within_budget() {
        // Tensor 0 is 100x more sensitive than tensor 1; budget allows one
        // upgrade. The allocator must spend it on tensor 0.
        let tensors = vec![
            vec![
                EncodingCandidate { bytes: 100, error: 100.0 },
                EncodingCandidate { bytes: 200, error: 1.0 },
            ],
            vec![
                EncodingCandidate { bytes: 100, error: 1.0 },
                EncodingCandidate { bytes: 200, error: 0.5 },
            ],
        ];
        let choice = allocate_mixed_precision(&tensors, 300);
        assert_eq!(choice, vec![1, 0]);
        // Generous budget upgrades everything.
        let choice = allocate_mixed_precision(&tensors, 10_000);
        assert_eq!(choice, vec![1, 1]);
        // Tight budget upgrades nothing.
        let choice = allocate_mixed_precision(&tensors, 200);
        assert_eq!(choice, vec![0, 0]);
    }
}
