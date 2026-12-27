# ferrum v0.13.1 — Windows RAM 감지 + OTA stale 상태 수정

v0.13.0 이후 패치 릴리즈. 기능 추가 없이 Windows에서 드러난 두 가지
문제를 수정한다.

## 변경

1. Windows RAM 감지 (`os::system_ram_bytes()` 공용 프로브):
   - unix는 `/proc/meminfo`, Windows는 kernel32
     `GlobalMemoryStatusEx`(`ullTotalPhys`/`ullAvailPhys`)를 쓴다.
     zero-crate 유지.
   - 기존에는 Windows에서 `--auto`가 RAM 0/0 GiB로 보고해 RAM 캐시
     추천이 0으로 죽었고, `ram_cache`의 `mem_available_bytes()`도
     `None`이라 12 GiB 워터마크 상한이 적용되지 않았다(16 GiB 하드캡만
     동작). 둘 다 공용 프로브를 쓰도록 교체.
   - PC 실측: `--auto --auto-dry-run`에서 RAM 4/31 GiB(가용/전체)로
     정상 보고 확인.
2. OTA stale 상태 정리:
   - 릴리즈 체크 성공 시 `last_error`를 지우고, 이미 설치된 릴리즈를
     가리키는 `pending_tag`를 버린다.
   - 데몬 핸드오프 후 후계자가 전임자의 상태 파일을 이어받으므로,
     성공한 업데이트 이전의 오류와 pending_tag가 다음 업데이트
     사이클까지 stale로 남던 문제 수정. 다른 릴리즈를 가리키는
     pending_tag는 유지한다.

## 검증

- 전체 테스트 통과 (lab, 신규 회귀 테스트 포함: meminfo 파싱,
  호스트 RAM 보고, OTA stale 정리 2건).
- PC(Windows ROCm) dry-run에서 RAM 감지 실측 확인.
