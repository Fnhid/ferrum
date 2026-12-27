# ferrum v0.12.0 — 프리필 캐시

## 배경 실측 (lab glimmer, 듀얼 RTX 2080 Ti TP2, -np 2 -kvu q8_0 ctx 262144)
- 6,638토큰 첫 프리필 32.1초 (207 tok/s)
- 동일 프롬프트 재호출: cache 6,637토큰 재사용, 0.21초
- 앞 절반 동일 + 뒷 절반 변경: 다른 슬롯 배정으로 재사용 4토큰, 15.8초 (슬롯 간 공유 부재)

## 변경
1. 크로스 슬롯 prefix fork: 타 슬롯의 paged KV 페이지를 refcount 공유하고 SWA ring을 복사해
   슬롯이 달라도 공통 prefix를 재사용한다. donor 페이지 부족 시 reuse를 실제 공유분으로 축소,
   recurrent 아키텍처는 정확한 fork 지점이 아니면 cold prefill로 폴백.
2. RAM 체크포인트 오프로드 (--kv-ram-cache-mb N, 기본 0=끔): 밀려나는 슬롯 KV를 RAM에
   스냅샷하고 같은 prefix 재요청 시 복원한다. LRU 상한, OOM 가드(유효 상한 =
   min(요청, 16GiB 하드캡, MemAvailable-12GiB 워터마크); GGUF mmap 페이지 캐시
   스래싱 방지, insert마다 워터마크 재검사), 설정 fingerprint 무효화, 최소 prefix 256토큰.
   6,638토큰 prefix ≈ 134MB, 복원 수십 ms 추정 (재계산 32초 대비).
   fork와 RAM 복원이 겹치면 긴 쪽만 적용한다 (공유 페이지 H2D 오염 방지).
   프리필 중 2048토큰마다 마일스톤 스냅샷을 찍어 중간에서 갈라지는 프롬프트도
   복원할 수 있다 (SWA ring 되감기 한계 보완, FERRUM_RAM_SNAPSHOT_STRIDE로 조정,
   0이면 끔). lab 배포 설정은 --kv-ram-cache-mb 16384 (하드캡 16GiB).
3. 프리필 GEMM N_TILE=32 (b32/b32_m16/qkvg_b32): b_cnt>16 청크에서 가중치 재읽기를
   절반으로. b16과 출력 동일 (prefill_q4k_b32_matches_b16 테스트). opt-out: FERRUM_PREFILL_B32=0.

4. Gemini 설계 검수 반영: recurrent 체크포인트 stride 2048→512 (16개 stratified
   cap 유지), prefix sticky 라우팅 (busy 슬롯의 긴 공유 prefix를 기다리는 비용과
   cold 재계산 비용을 비교해 절약분의 절반, 최대 30초까지 대기;
   FERRUM_PREFILL_TPS_EST로 프리필 속도 추정 조정).
   Muse-Glimmer는 global+SWA attention 전용이라 recurrent 상태가 없고
   (has_recurrent는 Qwen4Exp 전용, 비-Qwen4 레이어 스펙의 ssm/conv/ple 길이는 0)
   KV-only 스냅샷/fork가 정확하다. 라이브 recurrent 상태가 있는 슬롯은 RAM
   캡처를 차단하고 recurrent 페이로드가 있는 엔트리는 복원을 거부한다.

5. --host 쉼표 구분 다중 바인딩 (llama.cpp 호환, 예: "100.x.x.x,127.0.0.1").

## 실GPU 검증 (lab glimmer, v0.12.0, RAM 캐시 16384)
- 8,894토큰 콜드 프리필 205.9~210.7 tok/s (glimmer 실작업 동시 부하 포함)
- 동일 프롬프트 재호출 cache_n 8,893 재사용
- 앞 절반 동일+뒷 절반 변경 (9,234토큰) cache_n 4,446 재사용 (v0.11은 4토큰)
- 슬롯 eviction 후 재요청 cache_n 8,893 복원, temp 0 출력 동일

## 알려진 제한
- RAM 스냅샷/복원이 plan mutex를 잡아 타 슬롯 디코드를 ~10-30ms 막을 수 있다.
- DFlash draft KV는 RAM 캡처 대상이 아니다. 복원 직후 draft 수락률이 일시 하락할 수 있다.
- CPU 경로에서는 RAM 스냅샷을 건너뛴다. recurrent(qwen4)는 RAM 캐시 비활성.
- 후속 (이번 릴리즈 범위 밖): Gated DeltaNet 순차 루프, gqa decode 재사용,
  TP all-reduce 병목. FERRUM_TP_AR=q8은 실측 전 기본값으로 바꾸지 않는다.
