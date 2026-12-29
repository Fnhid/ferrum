# ferrum v0.15.1

## 주요 변경 사항

1. **DFlash-2 `dflash.target_layers` 1-based → 0-based 오프셋 수정 일반화 (`rust_backend/src/gpu_stream.rs`)**
   - `llama.cpp` 호환 GGUF 변환기는 `dflash.target_layers`에 1-based 레이어 입력 인덱스(예: `[2, 14, 26, 38, 50]`)를 기록하는 반면, `ferrum`은 0-based 레이어 출력 시점에서 hidden state tap을 수집합니다.
   - 기존 `qwen4` 전용 `id - 1` 보정을 `!raw_layers.contains(&0)`인 모든 표준 DFlash-2 드래프터에 일반화하여 `Muse-Glimmer-1.5-30B` 등에서도 정확한 `[1, 13, 25, 37, 49]` tap이 전달되도록 수정했습니다.
   - 단위 테스트 `dflash2_target_layers_one_based_and_zero_based` 추가.

2. **zero-crate `ferrum dflash-extract` 서브커맨드 추가 (`rust_backend/src/dflash_extract.rs`, `model.rs`, `main.rs`)**
   - 온폴리시 DFlash-2 Soft-KL 증류를 위해 타깃 모델에서 `FRMH` 헤드 번들(`--export-head`, `token_embd`/`lm_head`)과 `FRMD` v1 궤적 샤드(`FP16 fc_out` + GPU 타깃 `Top-32 (token_id, logit)`)를 직접 추출합니다.
   - 외부 크레이트 0개(`[dependencies]` 비어 있음) 유지. 단위 테스트 `shard_header_and_record_roundtrip` 추가.

3. **DFlash-2 `.lora_a` / `.lora_b` 저랭크 사이드 브랜치 네이티브 지원 (`rust_backend/src/gpu_stream.rs`)**
   - 선택적 `.lora_a` / `.lora_b` 텐서가 GGUF에 포함된 경우 원본 `Q4_K`/`Q8_0` 베이스 가중치를 손실 없이 유지한 채 사이드 브랜치를 단일 GPU 및 TP=2 샤딩 경로에서 적용합니다. (미포함 GGUF는 추가 VRAM 할당 0 바이트)
   - 단위 테스트 `mini_muse_dflash2_lora_side_branch_parity` 추가.

## 실측 벤치마크 (`Muse-Glimmer-1.5-30B-Uncensored-IQ3_S`, RX 9070 XT 16GB)

동일 조건(`-ctk q4_rot -ctv q4_rot --vram-reserve-mb 1280`, `p_min=0.0`, `reps=2`, `temp=0.0`, 전 항목 `ufffd=0`, `WS=201.4~244.1 MB`, VRAM 스필 0)에서 측정한 결과입니다.

| 프롬프트 | `v0.15.0` `KO-v3` (기존 tap, `n=7`) | `v0.15.1` `KO-v3` (수정 tap, `n=7`) | `v0.15.1` `KO-v3` (`n=15`) | `v0.15.1` `OnPolicy-v1` (4비트 병합, `n=7`) | `v0.15.1` `OnPolicy-v1` (`Q8_0 LoRA64`, `n=7`) |
|---|---:|---:|---:|---:|---:|
| `prose_en` | 51.6 | **78.92** (`0.402`) | 78.70 (`0.325`) | 75.18 (`0.376`) | 69.76 (`0.371`) |
| `code_rust` | 81.0 | 73.28 (`0.363`) | 66.11 (`0.260`) | **73.92** (`0.369`) | 73.22 (**`0.394`**) |
| `prose_ko` | 43.4 | 56.42 (`0.246`) | **68.60** (`0.277`) | 54.69 (`0.234`) | 52.29 (`0.241`) |
| `non_refusal` | 59.0 | 73.63 (`0.368`) | **74.32** (`0.297`) | 73.54 (`0.365`) | 67.69 (`0.356`) |
| `prose_en_sys` | — | 70.47 (`0.343`) | 64.76 (`0.259`) | **71.74** (`0.355`) | 65.38 (`0.342`) |
| `prose_ko_essay` | — | 56.18 (`0.245`) | **61.82** (`0.245`) | 56.72 (`0.248`) | 54.49 (**`0.257`**) |
| `agent_tool_ko` | — | 82.79 (`0.434`) | 76.92 (`0.323`) | **84.34** (`0.444`) | 80.35 (**`0.455`**) |
| `temp=0.0` 평균 / `est_tps` | — | **70.24** / 69.6 | 70.18 / **70.4** | 70.02 / 69.2 | 66.17 / 65.5 |
| `draft / verify / avg_keep` | — | `6.18 / 41.34 ms / 3.34` | `6.49 / 43.86 ms / 3.58` | `6.14 / 41.39 ms / 3.33` | `9.68 / 40.86 ms / 3.37` |

- `dflash.target_layers` 수정만으로 `prose_en` **+53.0%**, `prose_ko` **+30.0%** (`n=15`: **+58.1%**), `non_refusal` **+24.8%** 향상되었습니다.
- 360개 온폴리시 궤적 Soft-KL 3에포크 증류(`OnPolicy-v1`, 검증 `u_kl 3.4192→2.9731`, `bb16 0.7075→0.7484`, `sim_tau 2.8750→3.0250`)는 `Q8_0 LoRA64` 사이드 브랜치로 `code_rust` **`acc +3.1 pp`**, `agent_tool_ko` **`acc +2.1 pp`**, `prose_ko_essay` **`acc +1.2 pp`** 및 `avg_keep 3.34→3.37`을 달성했으나, 미융합 사이드 브랜치 런치 오버헤드(`draft +3.50 ms`)로 실효 `tok/s`는 `KO-v3` 기본(`n=7`)이 앞섰습니다. 따라서 기본 권장 프로파일은 수정 tap 적용 `KO-v3` (`--spec-draft-n-max 7`, 한국어 산문 위주 시 `15`)입니다.
- 향후 속도 개선 레버는 대규모(수천 개) 온폴리시 코퍼스 기반 QAT / `Q5_K~Q6_K` 풀가중치 병합 증류입니다.

## 검증 결과

- CUDA 전체 테스트(`--release -- --test-threads=1`, `-D warnings`): **127 passed; 0 failed; 1 ignored**
- Windows `dflash` 테스트(`--release dflash`, `-D warnings`): **6 passed; 0 failed**
- Python `unittest discover -s tests`: **Ran 60 tests — OK (skipped=1)**

## 릴리즈 자산

- `ferrum-0.15.1-x86_64-pc-windows-msvc.exe`
- `ferrum-0.15.1-x86_64-unknown-linux-gnu`
- `SHA256SUMS`
