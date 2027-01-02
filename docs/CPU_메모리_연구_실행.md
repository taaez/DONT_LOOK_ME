# CPU·메모리 병목 연구 실행 가이드

기준: GitHub main `b9e58d9fed3f2224871f0df54dd09063f8f38d28` (2026-12-29 조회).
연구 모드에서만 추가 계측을 활성화한다. Pi 실측은 아직 진행하지 않았다.
[팀 보고서](CPU_RESEARCH.md)에 기준선 준비, 동일 영상 비교, 발열 시험 및 노출률 평가 명령을 정리했다.

## 브랜치 준비
개인 브랜치 `seok-main`에 팀 공용 최신 main을 반영하고 연구 브랜치에서 작업한다.
기존 변경 사항이 없는 작업 사본에서만 아래를 진행한다. 충돌 또는 오류 시 중단하며 강제 초기화하지 않는다.

```bash
cd ~/DONT_LOOK_ME
git status --short
git fetch origin
git switch seok-main
git merge --ff-only origin/seok-main
git merge --ff-only origin/main
test "$(git rev-parse HEAD)" = b9e58d9fed3f2224871f0df54dd09063f8f38d28 || exit 1
git worktree add --detach ../dlm-baseline HEAD
git switch -c seok-cpu-memory
```

위 명령은 깨끗한 전체 저장소에서 한 줄씩 실행하고 오류가 나면 중단한다. 패치 적용 전이라면 `git apply --check /path/to/cpu-memory.patch`가 성공한 뒤 `git apply --index /path/to/cpu-memory.patch`를 실행한다. 테스트와 변경 검토 후 개인 브랜치에 커밋한다. 팀 공용 main에는 직접 커밋하지 않는다.

## 1. 준비 및 30 FPS 파일럿
Raspberry Pi에서 승인된 통제 장면(합성 또는 동의 대상)만 사용한다. 원본 저장, 스트리밍, vault, 화면 출력 모두 OFF.
유선 연결 상태, 냉각, 전원, 모델, 입력 장면을 통제한다.
현재 main의 기본은 15 FPS이며 30 FPS는 별도 목표 조건이다.

```bash
cd ~/DONT_LOOK_ME
source .venv/bin/activate
bash tools/check_wireless.sh
python src/person_mask.py --help
python tools/benchmark_cpu_memory.py --controlled-scene \
  --weights weights/yolov8n-seg.pt --sizes 320 --cores 4 --fps 30 \
  --warmup 10 --seconds 30 --repeats 1 --out runs/research_pilot
```

기본 profile과 최적화 후보 reuse는 frames.clock에 기록한 앱 시작 시각과 프레임 완료 시각 done_s를 사용한다. 위 파일럿은 10초 이상 40초 미만 구간을 집계한다. 원본 기준선은 `--variant baseline --baseline-root ../dlm-baseline`을 추가하고 별도 출력 폴더를 지정한다. 이때만 CSV 수신 시각 t_s로 시계 원점을 근사하며 perf와 반복 재생은 사용할 수 없다.
카메라 장면에 따라 측정 시간이 달라질 수 있다. 아무 행도 확인하지 못하면 startup timeout으로 중단한다.
`partial` 결과를 정식 비교에 포함하지 않는다. stderr를 보관하지 않으므로 실행 실패 시 동일 옵션으로 직접 터미널에서 확인한다.

## 2. FPS/해상도/코어 비교
```bash
python tools/benchmark_cpu_memory.py --controlled-scene \
  --weights weights/yolov8n-seg.pt --sizes 320 416 640 --cores 1 2 4 \
  --fps 15 30 --warmup 30 --seconds 120 --repeats 3 --out runs/research_matrix
```

18조건 × 3회, 150초 이상/회이므로 냉각·안정 시간 제외 최소 약 2시간 15분.
`--cores`는 taskset으로 허용 CPU를 지정한다. 코어 비교 중에는 `--threads 1`을 유지한다. 이 설정은 OMP·OpenBLAS·MKL 요청값이며 PyTorch와 NCNN의 실제 내부 스레드 수는 별도로 확인한다.
동의받은 짧은 원본 영상에는 `--source "$VIDEO" --loop-video`를 추가한다. VIDEO는 저장소 밖 로컬 경로다. 파일은 재생 타임스탬프와 무관하게 순서대로 디코딩한다. 반복 횟수와 원본 프레임 번호는 video_pass와 source_frame에 기록한다.
NCNN은 해당 입력 크기에 맞춰 미리 변환한 모델 디렉터리로 별도 동일 크기 실험을 수행한다. 기본 스크립트는 정사각 입력 기준이며 직사각 NCNN shape는 후속 확장 대상.

## 3. perf
```bash
perf list
python tools/benchmark_cpu_memory.py --controlled-scene \
  --weights weights/yolov8n-seg.pt --sizes 320 --cores 4 --fps 30 \
  --perf compute cache --warmup 30 --seconds 120 --repeats 3 --out runs/research_pmu
```

PMU는 두 그룹을 별도 실행한다. perf stat을 앱 PID에 연결하고 측정 시작과 종료 시점에 제어 명령을 보낸다. 두 응답이 각각 목표 시각 이후 50ms 이내인지 perf_synced로 확인한다.
동기화 실패, 권한 부족, 이벤트 미지원 시 해당 지표는 conditions.csv에 NA, summary.json에 null로 남긴다. 실행률 90% 미만 이벤트는 비율 산출에서 제외한다. 실제 Pi 커널에서 제어 명령과 출력 형식 검증이 필요하다.
IPC=명령/사이클, cache miss%=미스/참조, MPKI=1000×미스/명령. 캐시 이벤트 정의를 검증하기 전 DRAM 병목으로 단정 금지.
시스템 perf 권한 설정을 낮추거나 sudo를 자동 실행하지 않는다.

## 4. 메모리 복사 비교
```bash
python tools/memory_copy_probe.py --out runs/memory_copy.csv
```
합성 bytearray 복사에 대한 payload GB/s이다. 실제 마스킹 배열의 copy 비용이나 DRAM 최대 대역폭은 아니다.
실제 프레임의 camera_array_ms는 카메라 배열 생성 시간이다. mask_copy_ms와 view_copy_ms는 각각 마스킹과 정비 화면용 복사 시간이다. 각 항목의 _bytes 열에서 크기를 확인한다. 유선 정비 상태에서 profile과 reuse의 동일 영상 결과를 tools/compare_cpu_runs.py로 비교한다.

## 5. CSV/JSON 및 그래프
실행별 frames.csv, resources.csv(약 1초 간격), conditions.csv(조건·커밋·지표), summary.json(측정 상태 포함), perf.csv(사용 가능한 경우)를 생성한다.
센서 메타데이터로 추정한 sensor_fps_from_duration과 정상 처리 프레임 수를 측정 초로 나눈 ai_ok_fps를 구분한다. 그래프는 ai_ok_fps를 사용한다. 화면과 저장은 꺼져 있어 display_fps와 saved_fps는 NA다.
sample_fps는 첫/마지막 샘플 간 프레임 간격 기반 추정, ok_fps_est는 정상 처리 상태의 추정 FPS이다. 정상 처리 여부는 가림 정확도를 뜻하지 않는다.
`rss_kib`: 프로세스 RSS, `cpu_time_s`: 누적 CPU시간, `process_cpu_pct_mean`: 차분(코어 1개=100%), `available_kib`: 시스템 가용 RAM.
`temp_c`: sysfs thermal zone0; Pi 실제 센서 확인 필요. 기존 로그의 cpu_temp, cpu_mhz, throttled도 요약한다.
`coverage_complete`: 시간 구간 로그 커버리지 휴리스틱. 정확한 frame drop/카메라 누락 검증은 별도.
```bash
python tools/plot_cpu_memory.py runs/research_matrix
# matplotlib 설치된 분석 PC/Pi에서 그래프까지
python tools/plot_cpu_memory.py runs/research_pmu --plot
```
aggregate.csv가 존재하면 덮어쓰지 않는다. 다른 디렉터리에 복사하거나 이전 파일을 보존한 뒤 재실행한다.

## 6. 개인정보 및 품질 검증
- 실제 가림 품질은 GT 라벨과 동의받은 장면으로 별도 평가. 검출 0명은 품질 통과가 아니다.
- 출력·저장·스트리밍·vault·모드 전환·추적에 대한 회귀검증은 Pi에서 별도 수행.
- 파일에는 숫자 로그만 저장한다. 원본 영상, 키, IP 주소는 GitHub에 올리지 않는다.
- 순서: 파일럿 → 조건 매트릭스 → perf → 합성 복사 → 발열 장시간 반복 → 가림 품질 검증 → 병목 원인 판정.
- 추적 실행기와 라이브러리 내부 복사, 실제 PMU 동기화 오차, 발열 및 노출률은 추가 검증 대상이다.

## 7. 테스트
```bash
python -m unittest discover -s tools -p 'test_*research*.py' -v
```
Windows에서 14개 중 12개 통과. Linux procfs와 POSIX 제어 파이프 시험 2개는 건너뛰었다. 모의 입력 시험으로 실제 사람 검출 성능이나 노출률을 판정할 수 없다.
