"""모드 안내 화면을 5인치 디스플레이에 띄운다. dlm-notice@.service가 실행한다.

- operation: 마스킹 창이 위에 뜰 때까지 최대 30초 동안 바탕화면을 가린다.
- maintenance: 정비모드(랜선 연결) 동안 계속 "정비모드" 화면을 유지한다.
               랜선을 뽑아 dlm-mode.sh가 서비스를 중지(SIGTERM)하면 즉시 닫힌다.
"""
import signal
import sys
import time
from pathlib import Path

import cv2

# 모드: (표시 시간(초) — None이면 SIGTERM까지 계속 유지, 진행 막대 색 BGR)
MODES = {
    "operation": (30.0, (192, 224, 79)),
    "maintenance": (None, (56, 185, 255)),
}
WINDOW = "DONT LOOK ME notice"
BAR_X, BAR_Y, BAR_W, BAR_H = 110, 612, 1060, 14


def bar_span(mode, elapsed, duration):
    """진행 막대의 시작과 끝(0~1). duration이 있으면 줄어들고, 없으면 부드럽게 왕복한다."""
    if mode == "maintenance" and duration is not None:
        return 0.0, max(0.0, 1.0 - elapsed / duration)
    period = 2.4 if mode == "maintenance" else 1.6
    phase = elapsed / period % 2.0
    start = (phase if phase <= 1.0 else 2.0 - phase) * 0.75
    return start, start + 0.25


def main():
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode not in MODES:
        raise SystemExit("사용법: dlm_notice.py operation|maintenance")
    duration, color = MODES[mode]
    base = cv2.imread(str(Path(__file__).resolve().parent / "notice" / f"{mode}.png"))
    if base is None:
        raise SystemExit(f"안내 그림을 읽을 수 없음: {mode}.png")
    track = tuple(int(v) for v in base[BAR_Y, BAR_X] // 2 + 40)
    cv2.rectangle(base, (BAR_X, BAR_Y), (BAR_X + BAR_W, BAR_Y + BAR_H), track, -1)

    stop = False

    def _on_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_stop)
    signal.signal(signal.SIGINT, _on_stop)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    began = time.monotonic()
    try:
        while not stop:
            elapsed = time.monotonic() - began
            if duration is not None and elapsed >= duration:
                break
            start, end = bar_span(mode, elapsed, duration)
            view = base.copy()
            if end > start:
                cv2.rectangle(view, (BAR_X + int(start * BAR_W), BAR_Y),
                              (BAR_X + int(end * BAR_W), BAR_Y + BAR_H), color, -1)
            cv2.imshow(WINDOW, view)
            cv2.waitKey(80)  # 약 12 FPS. CPU 부담을 최소화한다.
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
