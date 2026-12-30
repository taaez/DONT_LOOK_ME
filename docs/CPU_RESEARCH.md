# DON'T LOOK ME | CPU·메모리 연구 중간 보고서

2026-12-29 · 기준 [main b9e58d9](https://github.com/taaez/DONT_LOOK_ME/commit/b9e58d9fed3f2224871f0df54dd09063f8f38d28)

## 지금 확인한 사실

- GitHub 조회 당시 seok-main은 main보다 29커밋 뒤에 있었다. seok, seok-1은 목록에 없었다. 로컬 작업 폴더에는 원래 연구 파일만 있었고 이번에 주요 소스를 가져왔다. 전체 저장소와 커밋 이력은 포함하지 않는다.
- person_mask.py, person_mask_tracking.py, record_raw.py의 기본값은 모두 15 FPS다. Pi 실행 명령과 카메라 설정은 미확인이다.
- 제공된 H.264 파일의 메타데이터는 640×360, 995프레임, 66.25초다. MP4 시간표에서 595개는 83.33ms, 400개는 41.67ms다. 평균 15.02 FPS는 파일 재생 기준이다. 영상과 원래 파일 경로는 저장소에 포함하지 않는다.
- Windows 합성 복사 실험과 모의 회귀 테스트만 수행했다. Pi의 병목, 속도 향상, 검출 정확도와 개인정보 노출률은 미판정이다.

## Windows 합성 복사 시험

![배열 크기별 유효 복사 처리량](windows-copy.svg)

Python bytearray 슬라이스에 동일 크기 데이터를 0.5초씩 5회 복사했다. 막대는 중앙값, 선은 최솟값과 최댓값이다. 전송량은 복사한 데이터 크기를 경과 시간으로 나눴다. 읽기와 쓰기를 두 번 합산하지 않았다. 캐시, 런타임, 시스템 부하가 포함되며 Pi의 DRAM 대역폭을 나타내지 않는다.

|크기(KiB)|32|256|1,024|4,096|16,384|65,536|
|---|---:|---:|---:|---:|---:|---:|
|중앙값(GB/s)|50.98|59.41|28.63|37.80|16.93|10.71|

## 변경한 부분과 비교 기준

연구 대상은 person_mask.py다. 일반 실행과 추적 실행기의 정책은 유지한다. 연구 모드는 유선 모드와 단일 화면 설정을 요구하며 화면 표시, 녹화, 스트리밍, vault, 모델 내보내기를 허용하지 않는다. 원본을 수정하지 않는다.

|조건|마스킹 배열|유선 정비 표시|측정 상태|
|---|---|---|---|
|baseline|기존 복사|기존 복사|깨끗한 기준 커밋 필요|
|profile|복사 계측|복사 계측|모의 검증|
|reuse|복사 계측|독립된 출력 배열 재사용|모의 검증|

6×8×3 합성 프레임에서 두 연구 모드의 마스킹 결과가 같았고, 정비 표시용 복사는 144바이트에서 0바이트로 줄었다. 시험은 모델과 OpenCV를 모의 처리했다. 640×360 BGR 8비트 배열이라면 해당 복사 1회는 계산상 691,200바이트다. 유선 정비 모드에서만 해당한다. 카메라 make_array 시간에는 배열 생성 비용이 포함된다. YOLO 및 OpenCV 내부의 모든 복사량을 측정하지는 않는다.

## Pi 재현 절차

정상 Git 작업 사본에서만 진행한다. 변경이 있거나 fast-forward가 불가능하면 중단한다. 패치 경로와 승인된 로컬 영상 경로를 각각 PATCH, VIDEO 환경변수로 지정한다. 실험 영상은 저장소 밖에 둔다. 아래는 Bash 기준이다.

```bash
set -e
test -z "$(git status --porcelain)"
git fetch origin
git switch seok-main
git merge --ff-only origin/seok-main
git merge --ff-only origin/main
test "$(git rev-parse HEAD)" = b9e58d9fed3f2224871f0df54dd09063f8f38d28
git worktree add --detach ../dlm-baseline HEAD
git switch -c seok-cpu-memory
git apply --check "$PATCH"
git apply --index "$PATCH"
python -m unittest discover -s tools -p 'test_*research*.py' -v
git diff --cached --stat
git commit -m "Measure frame copies and compare headless CPU research runs"
bash tools/check_wireless.sh
```

무선 상태와 운영 서비스 충돌을 먼저 확인한다. 동의받은 원본 파일만 사용한다. 반복 재생은 입력 프레임을 순서대로 디코딩한다. 파일의 가변 재생 간격을 재현하지 않으며 되감기 비용은 측정에 포함한다. 카메라 실험은 별도 통제 장면에서 --source picamera를 사용하고 --loop-video를 뺀다.

```bash
test -f "$VIDEO"
bench=(python tools/benchmark_cpu_memory.py --controlled-scene --source "$VIDEO" --weights weights/yolov8n-seg.pt --threads 1)
pilot=(--sizes 320 --cores 4 --fps 15 --warmup 5 --seconds 20 --repeats 1)
"${bench[@]}" "${pilot[@]}" --variant baseline --baseline-root ../dlm-baseline --out runs/base-pilot
"${bench[@]}" "${pilot[@]}" --loop-video --out runs/profile-pilot
```

파일럿에서 정상 종료, 사람 검출, 유선 정비 상태, 온도와 오류를 확인한다. 짧은 파일 때문에 원본 기준선은 짧은 파일럿으로 제한한다. 정식 기준선은 통제 카메라 또는 충분히 긴 파일을 사용한다. 다음 실험은 동일 기기와 전원, 냉각 조건에서 수행한다. 반복 사이 초기 온도를 맞추고 순서 효과를 확인한다.

```bash
"${bench[@]}" --loop-video --sizes 320 416 640 --cores 1 2 4 --fps 15 30 --out runs/matrix
python tools/plot_cpu_memory.py runs/matrix --plot
fixed=(--loop-video --sizes 320 --cores 4 --fps 0)
"${bench[@]}" "${fixed[@]}" --perf compute cache --out runs/pmu
for v in profile reuse; do
  "${bench[@]}" "${fixed[@]}" --variant "$v" --out "runs/$v"
done
for i in 1 2 3; do
  d="s320_c4_f0_r${i}_none"
  python tools/compare_cpu_runs.py "runs/profile/$d" "runs/reuse/$d" "runs/pair-$i.csv"
done
"${bench[@]}" "${fixed[@]}" --seconds 1800 --out runs/thermal
python tools/memory_copy_probe.py --out runs/copy.csv
python tools/plot_copy_svg.py runs/copy.csv runs/copy.svg Pi
```

기본 워밍업 30초, 측정 120초, 반복 3회다. 0은 상한 해제다. --cores는 CPU affinity이고 --threads는 OMP·OpenBLAS·MKL 요청값이다. 내부 모델 스레드 수는 별도 확인한다. NCNN은 같은 모델에서 입력 크기별로 변환한 로컬 폴더를 --weights로 지정한다. Hailo는 지원 실행기와 모델을 확인하기 전까지 제외한다.

## 결과 읽는 법

- frames.csv에서 센서 FrameDuration 기반 FPS와 처리 완료 기준 ai_ok_fps를 구분한다. baseline은 수신 시각 기준 근사치다. 화면과 저장이 꺼져 있으므로 출력 FPS는 NA다. 파일 입력에는 센서 지연이 없어 work_ms를 사용한다.
- conditions.csv와 summary.json에 조건과 지연 P50·P95·P99를 기록한다. predict_ms 안에 전처리·추론·후처리가 포함된다. 단계별 시간을 중복 합산하지 않는다. resources.csv에는 RSS, 가용 RAM, 온도, psutil 설치 시 코어별 사용률이 들어간다. 프레임 로그에서 클럭 및 throttled 하위 4비트와 시간대별 FPS 변화를 대조한다.
- perf stat은 앱 시계에 맞춰 enable/disable 응답을 기록한다. 양 끝 응답 지연이 50ms를 넘거나 이벤트 실행률이 90% 미만이면 해당 파생값을 쓰지 않는다. 미지원은 CSV의 NA, JSON의 null로 처리한다. IPC는 instructions/cycles, MPKI는 1000×misses/instructions이다. 캐시 미스만으로 DRAM 병목을 확정하지 않는다.
- 같은 영상의 공통 프레임에서 검출 수와 마스크 면적, 복사량, 처리 시간을 비교한다. 검출 수와 면적이 같아도 위치가 다를 수 있다. 실제 노출률은 별도로 평가한다. 세 반복의 편차보다 개선 폭이 작은 경우 판단을 보류한다.
- 아래 평가는 기준 모델이 찾은 사람 픽셀 중 미가림 비율이 5%를 초과한 프레임 비율을 추정한다. 작은 대상의 누락을 피하려고 최소 면적을 1로 둔다. 수동 정답과 대조하고, 사람 없는 구간의 오검출과 완전 미검출도 별도로 검토한다. 이미 가려진 영상으로 원본 검출 성능을 판정하지 않는다.

```bash
test -f "$REFERENCE"
python tools/offline_eval.py "$VIDEO" --weights weights/yolov8n-seg.pt --reference "$REFERENCE" --imgsz 320,416,640 --dilate 12 --min-px 1 --leak 0.05 --dump 0 --out runs/quality
```

실제 카메라·vault·localhost 스트리밍·무선 상태·PMU는 Pi 검증 전이다. 실험과 회귀 검증 후 개인 브랜치만 push하고 seok-main에 fast-forward로 반영한다. 팀 main은 변경하지 않는다.
