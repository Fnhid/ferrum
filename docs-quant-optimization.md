# Quantization optimization plan (2026-12-27)

Scope: ferrum W4A16 GGUF inference (PC Qwen4-35B-A3B UD-IQ4_XS on RX 9070 XT
16GB; lab Glimmer 1.5 30B Q4_K on dual RTX 2080 Ti). Goal: prevent
quantization intelligence loss and raise token generation speed.

Key premise: ferrum loads already-quantized GGUF weights. Runtime tricks
cannot recover weight quantization error; they can only (a) make KV/activation
quantization nearly lossless, and (b) cut memory traffic. Weight-side quality
is decided at requantization time from BF16 originals.

## Implemented in this branch (`rust_backend/src/quant_opt.rs`)

- Randomized Hadamard rotation (QuaRot arXiv:2404.00456; SpinQuant
  arXiv:2405.16406; QuIP# arXiv:2402.04396): orthonormal FWHT with seeded sign
  flips, self-inverse, spreads outliers before low-bit quantization.
- KIVI-style KV codec (KIVI, Liu et al. 2024): keys per-channel, values
  per-token, asymmetric 2/4-bit group quantization with packed codes.
- SmoothQuant scales (arXiv:2211.10438).
- imatrix-weighted error + greedy mixed-precision allocator (sensitivity
  allocation cf. HAWQ arXiv:2011.10680, OWQ, SpQR arXiv:2306.03078; imatrix
  from llama.cpp PR #4930).

Unit tests cover orthonormality/roundtrip, outlier spreading, per-channel vs
per-token key error on channel-outlier data, rotation improving 4-bit MSE,
allocator budget compliance and sensitive-tensor protection.

## Priority order (effect / cost)

1. **KV-cache Hadamard rotation in attention kernels (runtime only).**
   llama.cpp PR #21038 (2026-03) reports Q5_0 KV perplexity increase dropping
   +17.28 -> +0.55 and Q5_1 +61.70 -> +0.44 with rotation; Q8_0 unchanged.
   Effect for ferrum: q5/q4 KV becomes practical, freeing VRAM for context /
   slots / MoE experts on 16GB. Needs FWHT fused into Q/K/V path, head-dim
   multiple-of-64 guard, SWA/hybrid path coverage. Next step after this
   branch: wire `hadamard_rotate` into gpu_stream attention (CUDA+ROCm) and
   add `-ctk q5_0/q4_0` style KV types on top of the KIVI codec.
2. **Domain imatrix + tensor-wise KL bit allocation (requantize, runtime
   unchanged).** Calibration on actual distribution (Korean, code, tool
   calls, long context) instead of wikitext; protect router gate, attn_v,
   ffn_down, output, shared experts. Use `allocate_mixed_precision` with
   per-tensor candidate errors measured as imatrix-weighted error / KL.
3. **AWQ scale folding + imatrix A/B (requantize).** AWQ arXiv:2306.00978:
   LLaMA-7B INT4 g128 WikiText-2 PPL 5.78 vs GPTQ 6.22 (AWQ paper table).
   Scales fold into preceding norm; GGUF types unchanged. MoE: expert
   activation stats are sparse, needs enough calibration tokens.
4. **GPTQ-style full-Hessian error compensation on K/IQ grids
   (requantize).** GPTQ arXiv:2210.17323; imatrix is its diagonal
   approximation. Quantizer-side work, independent of ferrum runtime.
5. **Speculative decoding tuning (runtime).** Already DFlash+ngram; lab sweep
   found n-max 3 optimal (prose +15%, code +12% vs n-max 15). Apply the same
   sweep on PC Qwen4 (n-max 7 -> 3/4/5) once the v0.12.0 ROCm regression is
   resolved. EAGLE-family drafters need training; DFlash draft quantization
   and acceptance-aware tree budgets are cheaper wins.
6. **MoE expert residency (runtime).** PC: 17/41 MoE layers PCIe-mapped.
   Lower `--vram-reserve-mb`, KV rotation (item 1) and smaller KV types all
   convert directly into more resident experts = decode speed.
7. **Low-rank error compensation (LQER arXiv:2402.02446) / sparse outliers
   (SpQR, SqueezeLLM arXiv:2306.07629) / lattice codebooks (QuIP#).** Only
   worth it below 3 bits; at 4 bits UD+imatrix already closes most of the
   gap and each needs new kernels + custom GGUF metadata.
8. **W4A4 activation quantization (QuaRot/SpinQuant/FlatQuant
   arXiv:2410.09426).** Needs INT4 GEMM; batch-1 decode is bandwidth-bound so
   gains concentrate in prefill. Revisit if prefill becomes the bottleneck.

## Requantization pipeline design (items 2-4)

- Input: BF16 original (Qwen4-35B-A3B / Glimmer 1.5 30B), never requantize
  from an already-quantized file.
- Calibration: 300K-1.5M tokens matching real traffic (Korean chat, code,
  tool-call traces, long-context), disjoint holdout for evaluation.
- Collect per-channel activation second moments (imatrix diagonal) and
  per-tensor sensitivity: quantize each tensor to each candidate type,
  measure imatrix-weighted error and end-to-end KL on holdout.
- Allocate bits with `allocate_mixed_precision` under the VRAM byte budget
  (weights + KV + draft + reserve <= 16GB on PC).
- Optional AWQ folding before quantization; A/B by holdout KL, not PPL.
- Validation: holdout KL, downstream coding/math spot checks, decode/prefill
  tok/s on target GPU, greedy-output diff vs BF16 on fixed prompts.
- Output: standard GGUF types only, so ferrum needs no format change.

## Caveats

- Published numbers are mostly LLaMA-family WikiText-2 PPL; transfer to
  Qwen4 MoE/hybrid and Glimmer is not guaranteed. MoE calibration needs more
  data due to expert sparsity.
- Average-bit accounting must include scales/zeros/sparse side data.
- imatrix overfits calibration distribution; always evaluate on holdout.
