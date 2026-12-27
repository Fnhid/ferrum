# ferrum v0.13.0 — 양자화 확장 + 회전 KV + 자동 추천 + DFlash ROCm 수정

## 변경

1. 신규 양자화 12종: IQ1_S/IQ1_M, IQ2_XXS/IQ2_XS/IQ2_S, IQ3_XXS/IQ3_S,
   Q2_K/Q3_K/Q8_K, Q5_0/Q5_1.
   - 공통 제네릭 블록 디코더(CPU unpack32 + CUDA/HIP 공용
     `quant_decode.cuh`)가 dequant·vec_dot·스트림 GEMM b4/b8/b16·MoE
     grouped/direct·임베딩·단순 GEMV를 구동한다.
   - grid 테이블은 ggml에서 복사. CPU dequant는 ggml 골든값 대조,
     GPU GEMM/embed/GEMV는 CUDA에서 CPU 대조 검증.
   - 제한: 신규 양자화의 프리필 GEMM은 b32 타일 없음 (b16까지).
2. quant_opt: Hadamard 회전, KIVI 방식 KV 코덱, SmoothQuant 스케일,
   imatrix 기반 혼합정밀도 할당기. 일부는 라이브러리 단계로 아직
   서빙 경로에 배선되지 않았다.
3. 회전 KV `q5_rot`/`q4_rot` (`-ctk`/`-ctv`): Q/K/V를 Hadamard 회전한 뒤
   32개 단위 블록(f16 스케일 + packed codes, 22B/18B)으로 저장.
   CPU KvVec와 GPU 커널이 같은 레이아웃 공유. prep 커널(IMRoPE+표준)에서
   회전, 디코드에서 회전 블록을 읽고 출력은 gate 전에 역회전
   (split-K=1·reduce 경로 모두).
   - ctk/ctv 혼합 또는 head_dim이 2의 거듭제곱이 아니면 경고 후 f16 폴백.
   - DFlash rank는 q8/f16 KV만 사용 (회전 KV 미적용).
   - KV 메모리: f16 대비 q5_rot 약 0.69배, q4_rot 약 0.56배.
4. `--auto` 하드웨어 자동 추천: GPU/RAM을 감지해 양자화 후보·ctx·슬롯·
   KV 타입·draft n-max·VRAM reserve·프리필 경로·RAM 캐시를 추천·적용.
   명시 플래그가 우선. `--auto-dry-run`은 추천만 출력하고 종료.
   `--auto-candidate`로 후보 모델 추가 가능.
5. 프리필 경로: `FERRUM_PREFILL_PATH=int8-w4a8`은 dp4a W4A8 경로를
   선택한다. b32 타일은 백엔드 게이트를 따른다 (CUDA 기본 켬,
   ROCm 기본 끔, `FERRUM_PREFILL_B32=1/0`으로 강제).
   - **FP8 WMMA 커널 없음**: `fp8-wmma` 요청은 경고 후 int8-w4a8로
     resolve된다 (sm_75는 FP8 텐서코어 없음, ROCm gfx12 WMMA는 신규
     커널+repack 필요). `--auto`가 gfx1201에서 fp8-wmma를 추천해도
     실제 실행은 int8 경로다.
6. DFlash ROCm 수정 3건:
   - ROCm에서 b32 프리필 타일 기본 비활성 (v0.12.0 hipStreamSynchronize
     719 회귀). `FERRUM_PREFILL_B32=1`로 강제 가능.
   - prefix fork 시 draft ring 미러링 + fork 복사 오류 전파.
   - conv_proj 입력이 null Q8_1 포인터로 넘어가던 문제 수정
     (입력을 양자화해 전달, null 입력 시 커널 실행 거부).
   - OTA: 백엔드 health 확인 후 생성 프로브 게이트 추가.

## 실GPU 검증 (2026-12-27)

전체 테스트 95건 통과 (lab CUDA에서 generic GEMM·회전 KV GPU 대조
테스트 포함).

### lab CUDA (듀얼 RTX 2080 Ti, 서빙 v0.12.0 상주 중)
- 서빙이 GPU당 10.5GB를 점유해 여유 약 330MB. MAX_BATCH=32 검증
  전용 빌드로 Muse-Glimmer-1.5-30B INT4-Q4_K를 단일 GPU + mapped
  PCIe 오버플로(vram 104MiB / mapped 14.2GiB), ctx 512, temp 0 실행:
  - f16 / q8_0 / q5_rot / q4_rot 모두 114토큰 프롬프트에서
    16토큰 출력 완전 일치, `kv=` 모드 표시 정확히 적용.
  - 프리필 A/B: b32 켬 pp 9.36 t/s, `FERRUM_PREFILL_B32=0` pp
    4.61 t/s, int8-w4a8 9.36 t/s, fp8-wmma 경고+int8 resolve
    9.39 t/s. 출력 전부 일치. (mapped PCIe 병목 조건의 상대 비교)
  - ctk=q5_rot/ctv=f16 혼합 시 경고 후 f16 폴백 확인.
- 로짓 오차는 logprobs 노출이 없어 temp 0 출력 일치로 대체.

### PC ROCm (RX 9070 XT gfx1201)
- 통합 소스 release 빌드 성공. `ferrum bench --backend rocm`
  2048x2048 GEMV 신규 12종 포함 14종 전부 실행 성공
  (IQ3_S 44.7GB/s, Q8_K 130.9GB/s 등, 캐시 영향 있는 소형 행렬).
- Glimmer uncensored IQ4_XS (15.22GB) VRAM 상주
  (vram 14.09GiB / mapped 46MiB), ctx 2048, temp 0, 114토큰 프롬프트:
  - f16: pp 183.0 t/s, tg 35.0 t/s
  - q5_rot: pp 183.8 t/s, tg 34.6 t/s, 출력 f16과 일치
  - q4_rot: pp 184.4 t/s, tg 34.6 t/s, 출력 f16과 일치
  - `FERRUM_PREFILL_B32=1`: pp 184.2 t/s, tg 34.9 t/s, 출력 일치,
    크래시 없음 (단 DFlash inject 경로의 b32 검증은 별도).
- `--auto --auto-dry-run`: ctx 262144, 슬롯 2, kv q5_rot,
  prefill fp8-wmma(→int8) 추천 확인. Windows RAM 감지 0/0 문제 있음.
- IQ3_S 실모델 파일은 PC에 없음 (약 13~15GB 추정, 디스크 여유
  15.9GB). IQ3_S 커널은 벤치로만 검증됐다.

## 알려진 제한
- FP8 WMMA 커널 없음 (fp8 요청은 경고 후 int8-w4a8).
- 신규 양자화 프리필 GEMM b32 타일 없음.
- 회전 KV는 ctk=ctv 동일 + head_dim 2의 거듭제곱 조건에서만 적용,
  아니면 f16 폴백. DFlash rank는 회전 KV 미사용.
- quant_opt 일부(SmoothQuant·혼합정밀도 할당기 등)는 서빙 경로 미배선.
- `--auto` Windows RAM 감지 0/0 문제. 추천이 VRAM 추정치 상한에
  붙는 경우가 있어 실로드 검증 전 기본값으로 켜지 말 것.
- lab VRAM 상주 조건의 KV 속도 A/B, IQ3_S 실모델 검증은 미완.
