# ferrum v0.14.0 — gfx120x iu8 WMMA 프리필

v0.13.1 이후 기능 릴리즈. RDNA4(gfx1200/gfx1201, 예: RX 9070 XT)
프리필 GEMM에 iu8 WMMA 경로를 추가한다. CUDA·gfx11 등 다른
아키텍처는 스텁으로 기존 경로를 그대로 쓴다.

## 변경

1. iu8 WMMA GEMM (IQ4_XS / Q4_K):
   - `StreamGpuDevice::arch_tag()`(ROCm `gcnArchName` / CUDA `sm_XX`)로
     디스패치가 gfx1200/gfx1201에서만 WMMA를 고른다.
   - 커널: M64xN32 CTA, K32 스케일 블록, 기존 IQ4_XS/Q4_K 언팩에서
     LDS 스테이징. iu8은 정확한 정수 연산이라 dp4a 대비 relRMS
     ~1e-7(부동소수 합산 순서 차이만)이다.
   - FP8 e4m3 변형은 q를 재양자화해 relRMS ~3.6–4.3%라 기본값이
     아니며, 명시적 `FERRUM_PREFILL_PATH=fp8-wmma`에서만 돈다.
   - 작은 M / 긴 K 점유율을 위한 split-K(부분합 + 결정적 리듀스) 포함.
2. 디스패치 기본값:
   - gfx120x에서는 기본 자동 선택이 iu8이다.
     `FERRUM_WMMA=0` 또는 `FERRUM_PREFILL_PATH=dp4a`로 dp4a로 끌 수 있다.
   - 형상 게이트: IQ4_XS는 rows>=1024, Q4_K는 rows>=8192에서만
     WMMA를 쓴다(그 아래는 b16 MMQ가 이긴다는 PC 실측 기준).
   - `PrefillPath`에 `iu8-wmma`/`off` 추가, `--auto`는 gfx120x에서
     fp8 대신 iu8을 추천한다.

## 검증

- PC(RX 9070 XT) 실GPU 정합: iu8 relRMS ~1e-7.
- 커널 A/B: IQ4_XS 최대 3.10x (rows>=1024 구간 1.04–3.10x vs b8).
- 전체 테스트 통과 (디스패치 임계값/옵트아웃, WMMA vs dp4a 정확성
  split 1/2/4, FP8 오차 상한, 커널 스위트 심볼 포함).
