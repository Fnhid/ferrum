# ferrum v0.14.1 — 전문가 단위 VRAM 상주, 적응형 spec budget

v0.14.0 이후 디코딩 최적화 릴리즈. PC Qwen4-35B-A3B UD-IQ4_XS
(RX 9070 XT 16GB, ROCm)에서 산문 71.6→94~100, 코드 71.8→97~100
tok/s (temp 0, 384토큰, dflash n-max 3, KV q4_rot).

## 변경

1. 전문가 단위 VRAM 상주 (`FERRUM_EXPERT_RESIDENCY=1`, 기본 off):
   - 기존 배치는 MoE 레이어를 통째로 VRAM에 올리고 나머지를 PCIe
     매핑해, 매 스텝 매핑 레이어 전부의 top-k를 버스로 읽었다
     (약 655MB/step, 스텝 시간의 약 85%).
   - 같은 VRAM 예산을 전 레이어의 hot 전문가에 분산하고 cold
     나머지만 매핑한다. 라우터 히스토그램
     (`FERRUM_EXPERT_HIST`) 기반 count greedy 배치, 히스토그램이
     없으면 균등 분산하며 수집한다.
   - PC 실측: 6,293/10,496 슬롯 상주, 라우팅 읽기 98.5% 커버,
     greedy 출력 기존 배치와 토큰 단위 일치.
2. 적응형 spec budget (`src/spec_adapt.rs`, 기본 on,
   `FERRUM_SPEC_ADAPT=0`으로 끔):
   - 깊이별 조건부 수락률 EMA로 E[committed]/(1+alpha*n)을
     최대화하는 draft 깊이를 스텝마다 선택한다.
   - 주의: residency와 함께 쓸 때는 alpha가 매핑 비율 기준이라
     과소평가될 수 있다. PC 구성에서는 끄는 쪽이 빨랐다.
3. 누락 MoE 커널 추가: `moe_down{,_grp}_iq4_xs`,
   `moe_{gu,down}{,_grp}_q6_k`. 기존에는 IQ4_XS/Q6_K expert down
   모델이 F32 커널로 떨어지고 grouped dedup까지 꺼졌다.

## 검증

- cargo test 120 passed (로컬·lab CUDA), direct==grouped==
  residency-split 커널 패리티 포함.
- PC ROCm 실측 (temp 0, 384토큰):
  - 히스토그램 수집(adapt off, classic): 산문 51.9/코드 58.9
    (수집 오버헤드 포함 1회차), coverage top-5,888 97.9%.
  - adapt만: 산문 67.7~68.6/코드 66.7~69.2.
  - residency+adapt: 산문 90.1~94.4/코드 90.6~92.8.
  - residency+adapt off (최종 적용): 산문 94.3~100.0,
    코드 97.5~100.2, 긴 프롬프트(6,152토큰) pp 505.8/tg 74.2.
    greedy 패리티 기존 배치와 일치.
  - n-max 4/5, reserve 축소, p-min 0.7, ngram 병행은 전부
    역효과 또는 불안정이라 n-max 3/reserve 2816 유지.
- OTA 데몬 경유 서빙 적용 후 생성 프로브·벤치 재확인 완료.
  환경변수는 WMI 기동 시 상속되지 않아 시작 스크립트 cmd 라인에
  `set`으로 박아야 한다.

## 알려진 제한

- residency는 단일 GPU full shard 전용. TP/PP는 classic 배치.
- 히스토그램은 워크로드 분포에 민감하다. 분포가 바뀌면 재수집이
  필요하고, 수집은 advisory 입력이라 파일이 없어도 동작한다.
