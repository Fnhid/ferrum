# ferrum v0.15.0 — Dense 3-bit 커널, DFlash-2 EAGLE-2 트리 및 호스트 RAM 경량화

v0.14.1 이후 Dense 3-bit(`IQ3_S`/`Q3_K`/`IQ2_XXS`/`Q6_K`) 추론 가속과
DFlash-2 트리 투기적 디코딩 최적화 릴리즈. RX 9070 XT 16GB(ROCm `gfx1201`,
0-spill, `ctx 32768`, `KV q4_rot`, `temp 0`)에서
`Muse-Glimmer-1.5-30B-Uncensored-IQ3_S` + `DFlash2 KO-v3-Q4_K_M-convQ8` 조합으로
코드 **80.9~81.1 tok/s**를 달성했다.

## 변경

1. Dense 3-bit ROCm `gfx1201` / CUDA 커널 최적화 (`src/gpu_stream.rs`, `src/quant_decode.cuh`):
   - `IQ3_S`/`Q3_K`/`Q6_K` `iu8` WMMA 프리필 경로 및 `KP=2` SoA `dp4a`
     융합 `ffn_gu_q8`(`b=1`, `b=2..=8`, `b=9..=16`) 추가.
   - `s_iq3s[512]` LDS LUT를 모든 `b=2..=8`/`b=9..=16` SoA 커널에 유지해
     대용량 비반복 3-bit 가중치 스트리밍 시 L0 캐시 축출 회귀를 제거했다.
   - 장축 K(`ffn_down` 등)용 split-K `gemm_zm_b8_sk_lds` 기본 활성화
     (`FERRUM_ZM_B8_SK=0`으로 끔), `multi4` QKV+gate 융합 커널, `hd=128`용
     `kv_unrotate_reg4` + 직접 GQA `fuse_oq_direct` 추가.
   - `IQ4_XS`/`Q4_K` mid-batch(`< 32`) WMMA는 `FERRUM_WMMA_N16_ALL=1` 뒤에
     격리해 기존 Qwen4 타일 경로를 유지했다.
2. DFlash-2 EAGLE-2 best-first 트리 검증 및 보정 (`src/gpu_stream.rs`, `src/model.rs`):
   - selector 온도 보정(`1.25`), 적응형 `7 vs 15` 트리 예산(`b16_gain=1.20`),
     `n_max<=7` 자동 `DRAFT_D=6` 제한, `spine` 기본 off(`FERRUM_DFLASH_SPINE=1` opt-in).
   - `--spec-draft-p-min 0.0` 무가지치기 트리 확장과 기존 트리 노드를 밀어내지 않는
     `n_match >= 4` / 빈 슬롯 N-gram 이식 지원.
3. 호스트 RAM Working Set 축소 및 selector 테이블 고정 (`src/os.rs`, `src/gguf.rs`, `src/model.rs`, `src/gpu_stream.rs`):
   - GPU 업로드 완료 후 cold mmap 구간 해제(`MmapFile::release_cold_ranges`),
     Windows `trim_process_working_set()`, DFlash-2 selector 힙 고정 및 워밍
     (`warm_and_try_lock_slice`) 적용 후 드래프터 `MmapFile` 즉시 해제.
   - 실측 호스트 RAM Working Set: ~11.6 GB → **85~118 MB(`LowVRAM-L3`) / 201~233 MB(`KO-v3`)**
     (`98%+` 절감, 페이지 폴트 스파이크 없음).

## 검증

- `Muse-Glimmer-1.5-30B-Uncensored-IQ3_S` 실측 (RX 9070 XT 16GB, `0`-spill,
  `vram=11714.5 MiB`, `reserve=1280 MiB`, `ctx 32768`, `KV q4_rot`, `temp 0`,
  `prose_en`/`code_rust` 384토큰, `prose_ko` 256토큰, `non_refusal` 192토큰, 각 2회):

| 드래프터 (`n_max`, `p_min=0.0`) | 드래프터 VRAM | `code_rust` | `prose_en` | `prose_ko` | `non_refusal` | 호스트 RAM WS |
|---|---:|---:|---:|---:|---:|---:|
| **`KO-v3-Q4_K_M-convQ8` (`n_max=7`)** | 1,600.8 MiB | **80.92~81.00** (acc 0.411) | 51.57~51.61 | **43.32~43.41** | **59.03~59.07** | 201.5~232.5 MB |
| `KO-v3-Q4_K_M-convQ8` (`n_max=7`, `WMMA=0`) | 1,600.8 MiB | 81.11 (acc 0.411) | 51.74 | - | - | 201.4~223.1 MB |
| `KO-v3-Q4_K_M-convQ8` (`n_max=15`) | 1,600.8 MiB | 74.73~74.79 (acc 0.306) | **53.91~53.95** | 40.20~40.47 | - | 201.4~231.3 MB |
| `LowVRAM-L3` (`n_max=7`) | 881.1 MiB | 74.44~74.61 (acc 0.366) | 50.72~50.84 | 40.41~40.64 | 54.95~55.19 | **85.2~117.8 MB** |

- `KO-v3-Q4_K_M-convQ8` (`n_max=7`) 프로파일: `draft=6.10ms`, `verify=41.12ms`,
  `inject=0.53ms`, `tot=47.75ms`, `avg_b=8.00`, `avg_keep=2.73`, `ufffd=0`.
- `WMMA=1`과 `WMMA=0`의 수락 수·수락률 완전 일치 확인 (`prose_en` 229/1085, `code_rust` 285/693).
- `non_refusal` 응답 정상, `mapped_pcie=46.3 MiB`(호스트 상태 버퍼 전용, 가중치 스필 0).
- 외부 Rust 의존성 0개 유지 (`[dependencies]` 비어 있음).
- 테스트: 로컬 Windows + `lab` CUDA 전체 `cargo test --release` 및 Python `unittest` 통과 (`-Dwarnings`).

## 알려진 제한

- `KO-v3-Q4_K_M-convQ8`은 16GB VRAM에서 `ctx 32768`, `q4_rot`, `reserve 1280 MiB` 기준
  단일 슬롯(`-np 1`)으로 상주한다. 여유 VRAM이 더 필요한 환경에서는 `LowVRAM-L3`를 권장한다.
- 추가 산문/에이전트 수락률 향상은 타깃 모델 출력 기반 on-policy DFlash-2 Soft-KL 증류 드래프터가 필요하다.
