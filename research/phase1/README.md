# 1차 CPU·메모리 병목 실험 재현 자료

- [분석 보고서](../../docs/research/phase1_report.md) · [PDF](../../docs/research/phase1_report.pdf) · [작업기록](../../docs/research/2026-12-30_worklog.md)
- PyTorch 기준 9조건 × 5회, 45회 실측. 원본 영상·개인을 식별할 수 있는 이미지·인증정보는 저장소에 포함하지 않는다.
- `runs.csv` 45회 실행별 집계, `summary.csv` 9조건 집계, `limits.csv` 입력 한계 추정, `fit.json` 면적-시간 모형.
- `tracking_states.csv` 추적 상태 집계, `resource_trace.csv` 1회차 대표 온도/RSS 추세.
- `core_efficiency.csv` 코어 자원 효율, `combination_candidates.csv` 실제/추정 조합(명시적 status 컬럼). 대안 추정은 신뢰구간이 아님.
- `graphs/` MATLAB 팔레트·눈금 스타일 SVG 10종. Python matplotlib으로 생성한 정적 그래프.
- 비어 있는 지표는 미수집/해당 없음이며 0으로 해석하지 않는다.

## 집계·그래프 재현
Python 3 환경에서 pandas, NumPy, Matplotlib 설치 후 이 폴더에서 실행:
```bash
python -m pip install pandas numpy matplotlib
python plots.py
python optimization.py
```
두 스크립트는 집계 CSV를 읽어 SVG와 PNG 그래프를 생성한다. 원본 숫자 로그 ZIP을 별도로 보유한 승인된 연구자는 `python analyze.py /path/to/DONT_LOOK_ME_45runs.zip`을 먼저 실행하여 집계를 다시 계산할 수 있다. 원본 ZIP은 공개하지 않는다.

MATLAB R2020a+ 권장: `plot_results.m` 실행 시 주요 그래프 7종을 FIG/PNG로 다시 생성한다. MATLAB 자체는 아직 실행 검증하지 않았다. 추가 그래프 3종은 optimization.py에서 생성한다.

## 제한
FPS = 처리된 2,507장 / 프로세스 시작~종료 시간. 영상 재생/카메라 FPS와 다름. P95는 각 실행의 95백분위 평균. 실제 입력 tensor shape 미기록; 추정 패딩 면적 모델. GT 미수집으로 보호 정확도 미확정. perf 미수집으로 IPC와 캐시 미스 미확정. NCNN 및 조합 예측은 실측이 아니다.
