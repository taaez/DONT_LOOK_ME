# DON'T LOOK ME — 성능 연구 자료

- **[2차 실험 보고서: NCNN 속도와 가림 정확도 (2026-12-31)](phase2_report.md)** · [집계 CSV·재현 도구](../../research/phase2/README.md)
- **[2026-12-30 1차 연구 작업기록](2026-12-30_worklog.md)**
- [CPU·메모리 병목 연구 1차 분석 보고서 (Markdown)](phase1_report.md)
- [분석 보고서 (PDF, 한글 폰트 포함)](phase1_report.pdf)
- [집계 CSV·그래프·Python/MATLAB 재현 방법](../../research/phase1/README.md)

1차 기준선: PyTorch 45회 실측 완료. NCNN 추론 엔진 비교, perf/메모리 내부 병목, 보호 정확도 및 실시간 안정성은 후속 실험 대상이다.

2차 결과: NCNN 속도, 2코어 비교, CPU 카운터, 정답 마스크 60장 평가 완료. 실제 카메라 20~30분 시험은 남아 있다.
