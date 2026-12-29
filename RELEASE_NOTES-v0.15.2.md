# ferrum v0.15.2

Muse-Glimmer-1.5-30B-Uncensored DFlash-2의 **수락률·처리량 향상**, **Hybrid `Q6_K`-Attention / `Q4_K`-FFN QAT 증류(`OnPolicy-v2`)**, 그리고 **`quant::f32_to_f16` 홀수 지수 반올림 올림 버그 수정**을 포함한 릴리즈입니다.

## 주요 변경사항

1. **`quant::f32_to_f16` 홀수 지수 반올림 올림 버그 수정** (`rust_backend/src/quant.rs`)
   - `m + 0x1000`에서 비트 10 캐리가 발생할 때 비트 OR(`|`) 연산이 홀수 지수에서 올림을 유실해 값이 정확히 절반(0.5×)으로 축소되던 문제를 덧셈(`+`) 및 `0x7c00` 클램프로 수정했습니다.
   - `f32_to_f16_odd_exponent_rounding_carry` 단위 테스트를 추가했습니다.
   - Q4_K / Q8_0 언팩·재패킹 오차가 `max_rmse 0.04618 → 0.000687`(67배 개선, FP16 정밀도 하한)로 줄어들었습니다.
2. **DFlash-2 `B8` 깊이 7 전면 개방 및 `sel_temp = 1.0` 기본값 확정** (`rust_backend/src/gpu_stream.rs`)
   - 비-MoE 타깃의 `default_d_cap`을 `6 → 7`로 올려 `n_max=7`에서도 `B8` 최대 깊이를 모두 활용합니다.
   - 비-MoE 탐욕적 드래프트 트리의 `sel_temp` 기본값을 `1.25 → 1.0`으로 조정해 7종 평가 전 항목에서 `OnPolicy-v2 Hybrid` 평균 속도가 `+1.46 tok/s` 향상되었습니다.
   - `B8 ↔ B16` 게이트에 미완화(`temp=1.0`) 기대 수락 토큰 비율(`b16_gain=1.20`), 꼬리 확률 하한(`0.032`), 고신뢰 트리 조기 차단(`e7_t1 >= 4.15 && root_p1 >= 0.72`) 조건과 `dflash2_calibrated_b16_gate_prunes_peaked_and_expands_branching` 테스트를 추가했습니다.
3. **Hybrid `Q6_K`-Attention / `Q4_K`-FFN On-Policy QAT 증류 (`OnPolicy-v2`) 검증**
   - 1,080개 비중복 멀티도메인 프롬프트(`eval_7`과 5-gram 중복 0건, 198,563 생성 토큰)와 듀얼 RTX 2080 Ti(250W) DDP Hybrid-QAT로 `step 387`에서 검증 `sim_tau`가 **`3.2740 → 3.4740` (+0.200 tok/block)**까지 상승했습니다(`u_kl 2.9056 → 2.6229`, `s_kl 1.2940 → 1.1309`, `bb16 0.7686 → 0.7885`, `sel1 0.5263 → 0.5554`).
   - FFN은 융합 `ffn_gu_swiglu_q4_k_b8` 커널을 유지하면서 Attention 20개 행렬만 `Q6_K`로 승격해 전체 `Q6_K` 대비 드래프트 비용을 `+1.65 ms → +0.27 ms`, 추가 VRAM을 `+574 MiB → +83.8 MiB`로 줄였습니다.

## 실측 벤치마크 (RX 9070 XT 16GB, `-ctk q4_rot -ctv q4_rot`, `n_max=7`, `p_min=0.0`, 2회 평균)

| 프롬프트 | `v0.15.1` `KO-v3` | `v0.15.2` `KO-v3` | **`v0.15.2` `OnPolicy-v2 Hybrid`** | 대비(`v0.15.1`) |
|---|---:|---:|---:|---:|
| `prose_en` | 78.92 | 76.81 (`0.386`) | **77.35** (`0.396`) | -1.57 |
| `code_rust` | 73.28 | 75.55 (`0.377`) | **76.86** (`0.394`) | **+3.58** |
| `prose_ko` | 56.42 | 58.51 (`0.257`) | 56.00 (`0.245`) | -0.42 |
| `non_refusal` | 73.63 | 75.41 (`0.377`) | 74.57 (`0.380`) | +0.94 |
| `prose_en_sys` | 70.47 | 72.62 (`0.360`) | **73.13** (`0.369`) | **+2.66** |
| `prose_ko_essay` | 56.18 | 54.53 (`0.232`) | **57.68** (`0.258`) | **+1.50** |
| `agent_tool_ko` | 82.79 | 83.75 (`0.438`) | **85.86** (`0.459`) | **+3.07** |
| **7종 평균 (`temp=0.0`)** | 70.24 | 71.03 | **71.64** | **+1.40 tok/s** |
| `avg_keep / est_tps` | 3.34 / 69.6 | 3.37 / 70.4 | **3.45 / 71.2** | **+0.11 / +1.6** |
| `draft / verify / inject` | 6.18 / 41.34 ms / — | 6.44 / 40.94 / 0.54 ms | 6.71 / 41.14 / 0.61 ms | `mapped=0.0 MiB` |
| `vram / WS_MB` | 1600.8 MiB / ~246 MB | 1600.8 MiB / 240.4 MB | 1684.6 MiB / 244.7 MB | **0 스필** |

### 확률적 샘플링 (`temp=0.7`, `n_max=7`)

| 프롬프트 | `KO-v3` | **`OnPolicy-v2 Hybrid`** | 향상폭 |
|---|---:|---:|---:|
| `prose_en_t07` | 61.26 (`0.281`) | **68.69** (`0.336`) | **+7.43 tok/s** |
| `prose_ko_t07` | 51.09 (`0.214`) | **64.90** (`0.314`) | **+13.81 tok/s** |

## 검증 결과

- Windows (`RUSTFLAGS="-D warnings"`): `quant` **16 passed; 0 failed**, `dflash` **7 passed; 0 failed**, `ferrum 0.15.2` 릴리즈 빌드 통과
- Linux CUDA (`RUSTFLAGS="-D warnings"`, `--test-threads=1`): **129 passed; 0 failed; 1 ignored**, `ferrum 0.15.2` 릴리즈 빌드 통과
- Python `unittest discover -s tests`: **60 tests — OK (skipped=2)**
- 외부 Rust 의존성(`Cargo.toml [dependencies]`): **0개 (zero-crate 유지)**

## 릴리즈 자산

- `ferrum-0.15.2-x86_64-pc-windows-msvc.exe`
- `ferrum-0.15.2-x86_64-unknown-linux-gnu`
- `SHA256SUMS`
