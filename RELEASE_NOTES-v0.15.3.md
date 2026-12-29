# ferrum v0.15.3

단일 GPU 환경(특히 16GB VRAM + PCIe MoE 오프로드 구성)의 MTP 드래프트 속도와 한국어·에이전트 도구 호출 생성 효율을 끌어올리는 릴리즈입니다. 외부 Rust 크레이트 의존성은 `0`개를 유지합니다.

## 주요 변경 사항

- **Zero-VRAM 64K 인덱싱 쇼트리스트 MTP 드래프트 헤드** (`FERRUM_MTP_SHORTLIST`, 기본 `65536`, `0`이면 비활성):
  - `q4_lm_head_q6_k_shortlist_lds` 및 `argmax_stage2_remap_k` 커널을 추가해 `blk.40` (`nextn`) 드래프트 시 `output.weight` (`Q6_K`, 248,320행) 중 **65,536행(26.4%)**만 읽도록 최적화했습니다.
  - 가중치 복제 VRAM은 **`0 MiB`**(인덱스 테이블 `0.25 MiB`만 사용)이며, 특수 토큰·부분 바이트 토큰·한글 토큰을 **100%** 포함하고 나머지 슬롯을 상위 ASCII 및 다국어 토큰으로 채워 정렬·중복 제거합니다.
- **MTP(`nextn`) 전문가 VRAM 상주 빈도 부스트** (`FERRUM_MTP_EXP_BOOST`, 기본 `2`, 범위 `1..=16`):
  - `plan_expert_residency`에서 `lid >= n_trunk_layers` 전문가의 라우팅 빈도 가중치를 부스트하여 `blk.40` 드래프트 스텝의 PCIe 스필 지연을 줄입니다.
- **전 구간 VRAM 상주 환경용 온-GPU 체인형 `Draft-3` 및 스마트 VRAM 회수** (`FERRUM_MTP_D3_MARGIN`, 기본 `0.30`, `FERRUM_MTP_ALLOW_D3=1` 강제 활성):
  - 세 번째 리커런트 스냅샷 버퍼(`snap_bufs[2]`)와 32B `draft_out`(d1/d2/d3 + margin)를 추가해 단일 GPU에서 추가 동기화 없이 `Draft-3` 체이닝을 지원합니다.
  - MoE 전문가가 PCIe로 스필되는 16GB급 GPU에서는 `Draft-3`가 `Draft-2` 대비 불리함을 실측으로 확인했으므로, 스필이 감지되면 자동으로 `Draft-2` 상한을 유지하고 `~66 MiB` 스냅샷 VRAM을 hot 전문가 상주 예산으로 회수합니다. (모든 MoE 전문가가 VRAM에 상주하거나 `FERRUM_MTP_ALLOW_D3=1` 지정 시 자동 활성화)
- **`FERRUM_PROFILE=1` 구간별 프로파일러 리셋 및 프리필 분리 출력**:
  - `StageProfiler` 출력 직후 카운터를 리셋하고, 프리필 완료 직후 `[prefill ...]` 라인을 별도로 출력해 프리필·디코드 병목을 독립적으로 측정할 수 있습니다.

## 실측 벤치마크 요약

환경: RX 9070 XT 16GB (ROCm `gfx1201`), `Qwen4-35B-A3B` `UD-IQ4_XS` (`ctx=49152`, `q4_rot`, `temp=0.0`, 단문 384토큰×2회 평균, 장문 6,152 프롬프트 토큰×1회):

| 구성 | 단문 평균 | 영어 산문 | 한국어 산문 | Python | Rust | 에이전트(한) | 6K 디코드 | 6K 프리필 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 기준선 (`n=2`, `reserve=2816`, `sl=0`, `boost=1`) | 122.99 | 145.12 | 90.29 | 139.19 | 139.03 | 101.32 | 103.80 | 495.8 |
| `reserve=2240`, `boost=2`, `sl=0` | 126.78 | 140.78 | 107.14 | 137.29 | 131.48 | 117.24 | 110.07 | 604.9 |
| **기본값 (`reserve=2240`, `boost=2`, `sl=65536`, `n=2`)** | **133.37** | **145.33** | **116.64** | **137.59** | **142.39** | **124.90** | **121.99** | **604.8** |
| 대비 향상 | **+8.4%** | +0.1% | **+29.2%** | -1.1% | +2.4% | **+23.3%** | **+17.5%** | **+22.0%** |

- `shortlist=65536` 적용으로 동일 전문가 상주 구성(`res=2240`, `boost=2`, `mtp_slots=142/256`) 대비 단문 **+5.2%**, 6K 디코드 **+10.8%** 순수 추가 가속을 확인했습니다.
- `Draft-3` (`n=3`, `sl=0`, `res=2240`, `boost=2`) 스윕(`d3_margin` `0.55/0.30/0.00`)은 `120.25 / 125.17 / 124.73 tok/s`(6K 디코드 `87.9~102.6 tok/s`)로 16GB PCIe 스필 환경에서는 `Draft-2`가 더 빠름을 확인했습니다.
- 참고: 단문 `prose_en`/`prose_ko`/`agent_tool_ko` 3종은 드래프트 수락 수 변화에도 기준선과 SHA-256이 완전 일치했고, `code_py`/`code_rust` 2종은 배치 크기 변화에 따른 미세한 부동소수점 순서 차이로 해시가 달라졌습니다(`\ufffd` 오류 `0`건).

## 검증

- Windows `RUSTFLAGS="-D warnings" cargo test --release`: 통과 (Draft-3 `saw_dp3 == true` 1토큰 디코드 greedy 패리티 포함)
- Linux CUDA `RUSTFLAGS="-D warnings" cargo test --release -- --test-threads=1`: 통과
- Python 단위 테스트 (`python3 -m unittest discover -s tests`): 통과

## 배포 자산

- `ferrum-0.15.3-x86_64-pc-windows-msvc.exe`
- `ferrum-0.15.3-x86_64-unknown-linux-gnu`
- `SHA256SUMS`
