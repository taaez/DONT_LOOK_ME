# 2차 실험 집계값과 재현 도구

[보고서](../../docs/research/phase2_report.md)

사람이 찍힌 영상과 사진, 정답 윤곽, 변환된 모델은 저장소에 넣지 않았다.

| 파일 | 내용 |
|---|---|
| `runs.csv` | 전체 영상 16회의 실행별 결과. `fps`는 모델 준비 시간을 뺀 값, `fps_process`는 1차 실험과 같은 정의 |
| `counters.csv` | 프레임당 CPU 카운터 (엔진별 3회) |
| `accuracy_frames.csv` | 정답 60장의 사람 크기와 조건별 미가림 비율(%). `single`은 트래킹 끔, `track`은 켬. 256, 320, 416은 각각 160×256, 192×320, 256×416 |
| `tools/` | 실험에 쓴 프로그램 |

## tools

Pi의 `~/dlm_phase2`에 아래 구조로 두고 실행한다.

```
dlm_phase2/
  (tools 안의 파일)
  commits.txt           사용한 커밋 해시
  seok/src, seok/weights/yolov8n-seg.pt    seok-main의 코드와 모델
  main/src              main의 코드
  models/v8n_160x256_ncnn_model 등         export.py로 변환한 NCNN 모델
```

| 파일 | 용도 |
|---|---|
| `start.sh`, `run.py`, `probe.py` | A~D 자동 측정. 끝난 측정은 건너뛴다 |
| `start_cam.sh`, `cam.py`, `cam_run.py` | E 실제 카메라 시험 (아직 실행하지 않음) |
| `gt.sh`, `gt_record.py`, `gt_predict.py` | 90초 녹화, 60장 추출, 모델 마스크 계산 |
| `label_template.html` | 정답을 그리는 화면 |
| `evaluate.py` | 정답과 모델 마스크 비교 |
| `export.py` | 입력 크기별 NCNN 변환 |
