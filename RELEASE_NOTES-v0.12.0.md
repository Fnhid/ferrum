# ferrum v0.12.0 — 프리필 캐시 (초안)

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
   min(요청, MemAvailable/2)), 설정 fingerprint 무효화, 최소 prefix 256토큰.
   6,638토큰 prefix ≈ 134MB, 복원 수십 ms 추정 (재계산 32초 대비).
   fork와 RAM 복원이 겹치면 긴 쪽만 적용한다 (공유 페이지 H2D 오염 방지).
3. 프리필 GEMM N_TILE=32 (b32/b32_m16/qkvg_b32): b_cnt>16 청크에서 가중치 재읽기를
   절반으로. b16과 출력 동일 (prefill_q4k_b32_matches_b16 테스트). opt-out: FERRUM_PREFILL_B32=0.

## 알려진 제한
- 실GPU 서빙 검증 미완: fork 후 생성 정합성, RAM 스냅샷→eviction→복원 왕복,
  b32 프리필 tok/s A/B (FERRUM_PREFILL_B32=0 대조) 확인 필요.
- RAM 스냅샷/복원이 plan mutex를 잡아 타 슬롯 디코드를 ~10-30ms 막을 수 있다.
- DFlash draft KV는 RAM 캡처 대상이 아니다. 복원 직후 draft 수락률이 일시 하락할 수 있다.
- CPU 경로에서는 RAM 스냅샷을 건너뛴다. recurrent(qwen4)는 RAM 캐시 비활성.
