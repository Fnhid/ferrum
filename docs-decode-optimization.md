# Decode optimization: mapped-MoE bottleneck, expert residency, adaptive spec budget

Target: PC Qwen4-35B-A3B UD-IQ4_XS on RX 9070 XT 16GB (ROCm), 100 tok/s.
Baseline (2026-12-28, spec n-max 3): prose 57.6 tok/s (draft acceptance
0.410), code 83.0 tok/s (acceptance 0.702), 17 of 41 MoE layers in
PCIe-mapped host memory.

## Bottleneck quantification

Assumed dims (code/README): hidden 2048, expert ff 512, 256 experts
top-8, 40 trunk layers + 1 MTP layer. One expert slot (gate+up IQ4_XS
136 B/256 + down Q5_K 176 B/256; IQ4_XS down in parentheses):

- expert slot = 1.835 MB (1.671 MB), gate+up 1.114 MB, down 0.721 MB
- grouped verify already deduplicates experts across the batch
  (`moe_build_unique_k` + `moe_*_grp_*`), so a step reads the *union*
  of routed experts per layer once: ~8 / 13 / 17 / 21 for b = 1..4
  (consecutive-token routing correlation assumed; measure via hist)
- mapped bytes per step at b=4: 17 layers x 21 x 1.835 MB = **655 MB**
- acceptance 0.410 at n=3 => E[committed] = 1 + 3*0.410 = 2.23
  tokens/step, step time = 2.23 / 57.6 = **38.7 ms**; code:
  E = 3.11, step = 37.4 ms. Both regimes pay the same ~38 ms step.
- 655 MB mapped in ~33 ms of that step implies ~20 GB/s effective
  mapped-read bandwidth (small 136 B blocks, latency-bound; far below
  PCIe 5.0 x16 DMA peak). Mapped expert reads are ~85% of step time.
- Kernel launches: ~30-40 per trunk layer (PLE ~7 on PLE layers,
  hc_mix 5x2, hc_combine 2, attn/deltanet ~8-14, MoE 10) =>
  ~1,400-1,800 launches per verify step + draft + lm_head. At
  4-10 us HIP launch each that is 6-18 ms of CPU enqueue, mostly
  hidden behind GPU execution except at draft/verify/inject sync
  boundaries. Secondary to mapped bytes; graph capture is *not* the
  first lever.
- DFlash/MTP verify cost grows ~linearly in draft depth through the
  expert union (cost ratio ~1 / 1.47 / 1.86 / 2.21 for n = 0..3),
  while E[committed] saturates at low conditional acceptance
  (prose a ~= 0.62, code a ~= 0.83 inferred from acceptance rates).
  Fixed n-max 3 is optimal for code and ~neutral-to-negative for
  prose vs plain decode (b=1 step ~17.5 ms => ~57 tok/s).

## Changes

### 1. Adaptive draft budget (`src/spec_adapt.rs`, default on)

Per-depth conditional acceptance EMA per slot; before each DFlash/MTP
step pick n <= n-max maximizing E[committed] / (1 + alpha*n), with
alpha derived from the mapped-MoE read fraction
(`0.06 + 0.90*frac`, PC ~= 0.44, all-VRAM lab ~= 0.06 so lab DFlash
depth is untouched). Exploration bonus + full-depth probe every 48
steps so the budget grows back after a workload shift.
`FERRUM_SPEC_ADAPT=0` disables, `FERRUM_SPEC_COST_ALPHA` overrides.

Expected: prose n=3 -> 1 (E 1.62, step ~26 ms => ~62 tok/s, +8%),
code stays n=3. No output change: speculation is verified exactly;
only the number of proposed drafts changes.

### 2. Expert-level VRAM residency (`FERRUM_EXPERT_RESIDENCY=1`)

Classic placement fills VRAM with whole MoE layers (23/40) and maps
17 layers, so every step reads top-8 of every mapped layer over PCIe.
Residency spends the *same* VRAM budget on the hottest experts of
*all* layers and maps only the cold remainder:

- MoE kernels (grouped + direct, all quants) take `exp_map[eid]` ->
  packed index in the VRAM arena (negative = `~idx` in mapped arena)
  plus alt base pointers; null map = classic path, zero behavior
  change when disabled.
- Load-time placement: greedy by router count from
  `FERRUM_EXPERT_HIST` histogram (benefit/VRAM-byte ~ count), even
  spread across layers without a histogram (expected mapped bytes
  unchanged). Unsupported shape/quant falls back to classic placement.
- Histogram collection: `moe_topk_softmax` optionally atomically
  counts routed experts per layer; dumped every 256 decode steps
  (write-then-rename) to `FERRUM_EXPERT_HIST` path.
- Single-GPU full shard only; TP/PP keep classic placement.
  token_embd stays mapped so it cannot eat the expert budget.

Expected gain depends on routing skew, which the histogram measures
*before* enabling residency. VRAM budget ~= 23 layers of slots =
5,888 slots = 147/layer (57% of experts):

| routing coverage of top-57% experts | mapped read share | mapped MB/step (b=4) | est. step | prose | code |
|---|---|---|---|---|---|
| 57% (uniform, = classic) | 42.5% | 655 | 38 ms | 58 | 83 |
| 70% | 30% | 462 | ~28 ms | ~79 | ~110 |
| 85% (Zipf s=0.8) | 15% | 231 | ~17 ms | ~130 | ~180 |
| 91% (Zipf s=1.0) | 9% | 139 | ~13 ms | ~170 | ~235 |

Step estimates subtract only the mapped-read time saved
(655 MB at 20 GB/s = 33 ms baseline) and keep ~5 ms fixed cost;
dense/VRAM/launch costs will cap the high end. Load-balanced MoE
training flattens routing, so plan on the 70% row until the histogram
says otherwise: code crosses 100 tok/s, prose needs residency +
adaptive budget combined (alpha drops with coverage, optimal n
rises back to 2).

### 3. Missing MoE kernels: IQ4_XS / Q6_K down (+ Q6_K gate/up)

`moe_down_grp_iq4_xs`, `moe_down_iq4_xs`, `moe_gu_q6_k`,
`moe_gu_grp_q6_k`, `moe_down_q6_k`, `moe_down_grp_q6_k` did not
exist: a model with IQ4_XS or Q6_K expert down (or Q6_K gate/up)
silently fell into the F32 kernel and, worse, disabled the grouped
dedup path for the whole layer (`use_grouped` required down in
{Q4_K, Q5_K, generic}). Grouped dispatch now accepts
{IQ4_XS, Q4_K, Q5_K, Q6_K, generic} on both sides.

## Verification done (no PC access)

- `cargo test` 120 passed locally; 119 passed + 1 ignored on lab
  (dual RTX 2080 Ti, CUDA) including exact-greedy-parity mini
  Qwen4/DFlash/MTP tests with adaptive budget active.
- New GPU test: `moe_down_iq4_xs` direct == grouped ==
  residency-split grouped == residency-split direct (permuted packed
  arenas), CPU dequant reference match; Q6_K gate/up + down grouped
  == direct.
- New GPU test: `upload_expert_residency` on synthetic 2-layer GGUF
  with a 5-slot budget: mapped bytes exact, exp_map is a valid packed
  permutation, even spread 3+2.
- Unit tests: spec budget choice (prose shrinks, code keeps,
  terrible acceptance disables, probe, EMA convergence), residency
  placement (greedy, even spread, skewed coverage >80%, budget cap),
  histogram parse roundtrip.

Not yet verified: ROCm kernel compile/run (same HIP source, but
gfx1201 compile of the new macro instantiations must be checked),
real-model residency load + generation parity, actual routing
coverage and tok/s on PC.

## PC verification procedure (in order, generation probe each step)

1. Baseline + histogram (no behavior change):
   `FERRUM_EXPERT_HIST=<path> FERRUM_SPEC_ADAPT=0` with current
   serving flags; run prose + code prompts, >= 256 decode steps
   each. Confirm tg ~= 57.6 / 83.0 and hist file written.
   Compute top-5,888-slot coverage from the hist file offline;
   that predicts the residency row in the table above.
2. Adaptive budget only: drop `FERRUM_SPEC_ADAPT=0`. Expect prose
   draft depth to settle at 1 and tg ~62, code unchanged ~83.
   Greedy output must match step 1 token-for-token (temp=0).
3. Residency: restart with
   `FERRUM_EXPERT_RESIDENCY=1 FERRUM_EXPERT_HIST=<path>`.
   Check log line `expert residency ... covered X% of routed reads`,
   mapped_pcie MiB similar to before, then greedy parity vs step 1
   and tg on prose/code. Watch VRAM headroom for the draft model
   (residency spends the same budget classic placement did, but
   token_embd + exp_map accounting differs by <10 MB).
4. Rollback is env-only: unset the two flags, restart. No file or
   format changes persist (hist file is advisory input only).

## Follow-ups not implemented

- HIP graph capture of the verify trunk (launch gaps at sync
  boundaries; est. 1-3 ms/step after residency makes fixed costs
  dominant). Needs pos-as-device-memory or per-b graph cache.
- Mapped-expert requantization at load (IQ4_XS/Q5_K -> IQ3_S cuts
  mapped bytes ~26% but is lossy; needs perplexity gate).
- Prefetch of predicted experts into VRAM staging during dense
  compute (overlaps PCIe with compute; residency subsumes most of
  the win if coverage is high).
- Runtime re-placement (swap hot/cold experts without restart)
  once load-time residency is proven on PC.
