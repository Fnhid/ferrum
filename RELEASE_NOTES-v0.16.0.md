# ferrum v0.16.0

OTA 업데이트 직후 하드웨어·모델·백엔드 조합에 맞는 최적 설정을 자동으로 실측 탐색·적용하는 **Post-OTA 실측 자동 튜너**, `backend_env` 설정 전달, 다중 인터페이스 `--listen` + 다중 소켓 무중단 handoff, 그리고 `--api-key`/`--api-key-file` 인증 프로브 지원을 추가했습니다.

## 배경: 왜 고정 기본값 대신 자동 실측 튜닝인가?

동일한 `ferrum v0.15.4` 바이너리에서도 하드웨어 환경에 따라 최적 옵션이 반대로 갈립니다.

| 환경 | `FERRUM_PHASE_B_MOE=0` | `FERRUM_PHASE_B_MOE=1` | 차이 |
|---|---:|---:|---:|
| 단일 16GB ROCm (PCIe 스필 있음, 5종 평균) | **`119.66 tok/s`** | `117.38 tok/s` | `-1.9%` (`prose_en -4.6%`, `prose_ko -5.2%`) |
| 듀얼 11GB CUDA `TP=2` (40/0 전량 VRAM, 3종 평균) | `99.19 tok/s` | **`103.30 tok/s`** | **`+4.14%`** (SHA-256 3/3 비트 일치) |

또한 `v0.15.4`는 `v0.15.2` 대비 듀얼 11GB CUDA `TP=2`에서 평균 프리필을 **`348.4 → 381.8 tok/s (+9.6%)`** 끌어올렸고, `code_rust` 디코드도 **`107.46 → 119.49 tok/s (+11.2%)`** 향상했습니다. 이제 각 노드가 OTA 업데이트 후 직접 실측해 최적 조합을 찾고 `ota-autotune.json`에 영속화합니다.

## 주요 변경 사항

- **Post-OTA 실측 자동 튜너 (`rust_backend/src/ota.rs`)**:
  - `auto_tune`(기본 `true`), `auto_tune_on_start`(기본 `true`), `auto_tune_tokens`(기본 `192`), `auto_tune_min_gain_pct`(기본 `1.0`), `auto_tune_file`(기본 `ota-autotune.json`), 선택적 `auto_tune_axes` 지원.
  - `(backend_version, backend_args, backend_env)` 지문(fingerprint)별로 1회 탐색 후 결과를 저장하고, OTA 업데이트가 완료되면 새 버전에서 자동으로 재탐색합니다.
  - 기본 탐색 축: `FERRUM_MTP_SHORTLIST`(`65536` vs `0`), `FERRUM_PHASE_B_MOE`(`0` vs `1`), 멀티-GPU/Linux 여유 VRAM 환경의 `mtp_draft_n_max`(`2` vs `3` + `FERRUM_MTP_ALLOW_D3`), DFlash 환경의 `dflash_draft_n_max`(`7` vs `5`).
  - `prose_en`/`prose_ko`/`code_rust` 3종 결정적 벤치마크(`temp=0`)로 `mean_tg` + 소폭 `mean_pp` 가중 점수를 계산하며, `U+FFFD` 포함·토큰 미달 후보는 즉시 폐기합니다.
  - 튜닝 도중 유입 요청이 보류(`held`)되면 후보 간에 잠시 `Run` 모드로 전환해 처리 후 재개하며, 수동 실행을 위한 `POST /ota/autotune`(loopback 전용) 및 `ferrum ota autotune` CLI를 제공합니다.
- **`backend_env` 지원**:
  - `ota.json`의 `"backend_env"` 객체에 지정한 환경변수를 백엔드 기동/재기동/handoff 시 항상 주입합니다.
- **다중 인터페이스 `--listen` & 다중 소켓 무중단 handoff**:
  - `--listen "host1:8080,127.0.0.1:8080"` 같은 콤마 구분 다중 바인딩을 지원하며, 데몬 self-handoff 시 모든 리스닝 소켓을 그대로 승계합니다.
- **인증 백엔드 프로브 지원 & GitHub API 재시도**:
  - `backend_args`의 `--api-key` 또는 `--api-key-file`을 읽어 `/slots`, `/v1/agent/status`, 생성 프로브, 자동 튜너 요청에 Bearer 헤더를 자동 부착합니다(비밀 값은 로그에 남기지 않음).
  - `api_get`/`fetch_release`가 일시적 네트워크 오류, HTTP 5xx, 절단된 JSON 응답에 대해 최대 3회 자동 재시도합니다.

## 배포 자산

- `ferrum-0.16.0-x86_64-pc-windows-msvc.exe`
- `ferrum-0.16.0-x86_64-unknown-linux-gnu`
- `SHA256SUMS`

릴리즈 페이지: https://github.com/srain0626/ferrum/releases/tag/v0.16.0
