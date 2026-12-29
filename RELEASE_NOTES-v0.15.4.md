# ferrum v0.15.4

Qwen4 속도 향상 Phase B 릴리즈입니다. `Q5_K` coalesced MMQ/LDS 커널, `hc` 결합+RMSNorm+Q8_1 퓨전, zero-heap 레이어 테이블 캐싱 및 WDDM 링 동기화 생략을 기본 활성화하고, 실측에서 회귀가 확인된 `Q8_0`/`F32` LDS 및 PCIe-spilled 환경의 32행 LDS `moe_down`은 opt-in 플래그로 분리했습니다.

## 주요 변경 사항

- **Track B1 — `Q5_K` Coalesced MMQ/LDS (`FERRUM_PHASE_B_GEMM`, 기본 on)**:
  - `q5k_k8_opt_impl` (`mmq_b4`, `b4_m16`, `b8_mmq`, `b16_mmq`), `q4_gemm_q5_k_b1_lds`, `q4_gemm_q5_k_row1` 추가.
  - `Q8_0`/`F32` LDS(`q4_gemm_q8_0_b4_lds`/`_m8`, `q4_gemm_f32_b4_lds`)는 RTX 3060(`0.66×`) 및 RX 9070 XT(`ssm +3.1~3.5%`, `attn +1.7%`) 실측 회귀가 확인되어 `FERRUM_PHASE_B_Q8F32_LDS=1`(기본 off)로 분리했습니다.
- **Track B2 — `hc` Combine+RMSNorm+Q8_1 퓨전 (`FERRUM_PHASE_B_HC`, 기본 on)**:
  - `hc_combine_rms_norm_q8_1_k` 추가(중간 레이어, 비-PLE 크로스 레이어, MTP post-FFN→head 경로 연결).
  - `hc_post_down_q8_1_k`, `hc_apply_gate_q8_1_k` 블록 크기를 256스레드로 확대.
- **Track B3 — MoE Launch Fusion 및 32행 LDS `moe_down` (`FERRUM_PHASE_B_MOE`, 기본 off / opt-in)**:
  - `moe_topk_softmax_unique_k` 및 `moe_down_grp_lds_{q4_k,q5_k,iq4_xs,q6_k}` 추가.
  - 전량 VRAM 상주 환경(RTX 3060 마이크로벤치)에서는 `1.21×` 빠르지만, PCIe 스필이 있는 RX 9070 XT 16GB에서는 동시 비행 CTA 감소로 산문 tg가 `-4.6~-5.2%` 회귀해 기본 off(`FERRUM_PHASE_B_MOE=1` opt-in)로 유지합니다.
- **Track B4 — Zero-Heap 사전 해석 레이어 테이블 & WDDM 링 동기화 생략**:
  - `ResolvedLayer` 테이블(`resolved_layers`) 및 전역 가중치 포인터 캐싱으로 호출당 힙 할당/맵 조회 제거.
  - `in_ring_synced: AtomicUsize` 추적으로 불필요한 `stage_chunk_inputs` 동기화 생략.

## RTX 3060 Laptop GPU (CUDA) 커널 마이크로벤치

10회 워밍업 후 100회 CUDA event 평균 (`phase_b_kernels_parity_and_rtx3060_microbench`, 패리티 `relRMS < 1e-6`, `maxAbs < 1e-3`):

| 커널 | 기존 (ms) | 신규 (ms) | 배속 | 기본값 |
|---|---:|---:|---:|---|
| `q5k_2048x12288_b3` (`mmq_b4`) | `0.0906` | `0.0657` | **`1.38×`** | on |
| `q8_0_4096x2048_b3` (`b4_lds`) | `0.0527` | `0.0799` | `0.66×` | off (opt-in) |
| `f32_2048x256_b3` (`b4_lds`) | `0.0112` | `0.0110` | `1.02×` | off (opt-in) |
| `moe_down_q4k_512x2048_16u` (`lds`) | `0.1275` | `0.1058` | `1.21×` | off (opt-in) |
| `hc_combine_plus_norm` (`fused`) | `0.0545` | `0.0381` | **`1.43×`** | on |

## RX 9070 XT 16GB (ROCm) 실측 결과 (`Qwen4-35B-A3B UD-IQ4_XS`, `ctx=49152`, `q4_rot`, `temp=0.0`, `MTP n-max=2`)

동일 frozen `expert-hist` (`6,669/10,496` 상주, `95.0%` 커버, `shortlist=65536`, `reserve=2240 MiB`) 기준:

### 1. `FERRUM_PROFILE=1` 호출당 스테이지 분석 (`code_rust`, `gen=384`)

| 스테이지 | `PB0` off (ms/call) | `PB1` `gemm+hc+moe` (ms/call) | `PB2` `+q8f32` (ms/call) |
|---|---:|---:|---:|
| `hc` | `3.505` | **`3.445` (`-1.7%`)** | `3.475` |
| `ssm` | `3.231` | **`3.133` (`-3.0%`)** | `3.243` (`+3.5%` 회귀) |
| `attn` | `2.177` | **`2.119` (`-2.7%`)** | `2.154` (`+1.7%` 회귀) |
| `moe_pcie` | `7.843` | `7.771` (`-0.9%`) | `7.854` |
| `mtp` | `1.547` | **`1.502` (`-2.9%`)** | `1.508` |
| prefill `ssm` (91 / 59 tok) | `39.51 / 26.45` | **`27.20 / 18.28` (`-31%`)** | `27.10 / 18.26` |

### 2. `prof=0` 4단계 격리 Ablation (`q8f32=0`, 384 tok × 2 + `long_6k=6152`)

`C1`/`C2`/`C3` 간 짧은 프롬프트 5종 SHA-256 100% 비트 일치, 전 스테이지 `ufffd=0`.

| 스테이지 | `short_mean` | `prose_en` | `prose_ko` | `code_py` | `code_rust` | `agent_tool_ko` | `long_6k pp` | `long_6k tg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0` (`0,0,0`) | `117.12` | `105.47` | `88.15` | `128.85` | `140.07` | `123.07` | `501.9` | `91.28` |
| `C1` (`gemm`) | `118.86` (`+1.49%`) | `105.15` | `88.02` | `135.38` | `147.83` | `117.91` | `543.9` (`+8.4%`) | `97.39` |
| **`C2` (`gemm+hc`, 기본값)** | **`119.66` (`+2.17%`)** | `105.07` | **`88.77`** | **`136.15`** | **`148.81`** | `119.53` | **`544.7` (`+8.5%`)** | `86.80`* |
| `C3` (`gemm+hc+moe`) | `117.38` (`+0.22%`) | `100.24` (`-4.6%`) | `84.17` (`-5.2%`) | `134.16` | `148.29` | `120.08` | `545.1` | `90.58` |

\* `long_6k tg`는 드래프트 수락률 변동(`C0` `0.573` / `C1` `0.639` / `C2` `0.531`)에 따른 차이이며, 수락률 보정 verify 호출 속도는 동일 수준(`42.54` / `42.75` / `42.10` calls/s)입니다.

## 배포 자산

- `ferrum-0.15.4-x86_64-pc-windows-msvc.exe`
- `ferrum-0.15.4-x86_64-unknown-linux-gnu`
- `SHA256SUMS`

릴리즈 페이지: https://github.com/srain0626/ferrum/releases/tag/v0.15.4
