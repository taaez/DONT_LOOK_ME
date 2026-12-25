"""모드가 바뀔 때 디스플레이에 안내 화면을 잠깐 띄운다. dlm-notice@.service가 실행한다."""
import sys
import time
from pathlib import Path

import cv2

# 모드: (표시 시간(초), 진행 막대 색 BGR)
# 운영모드 안내는 마스킹 창이 위에 뜰 때까지 바탕화면을 가린다. 준비에 걸리는 시간(약 10~17초)보다 길게 둔다.
MODES = {"operation": (30.0, (192, 224, 79)), "maintenance": (5.0, (56, 185, 255))}
WINDOW = "DONT LOOK ME notice"
BAR_X, BAR_Y, BAR_W, BAR_H = 110, 612, 1060, 14


def bar_span(mode, elapsed, duration):
    """진행 막대의 시작과 끝(0~1). 운영은 왕복하고, 정비는 남은 시간만큼 줄어든다."""
    if mode == "maintenance":
        return 0.0, max(0.0, 1.0 - elapsed / duration)
    phase = elapsed / 1.6 % 2.0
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

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    began = time.monotonic()
    while (elapsed := time.monotonic() - began) < duration:
        start, end = bar_span(mode, elapsed, duration)
        view = base.copy()
        if end > start:
            cv2.rectangle(view, (BAR_X + int(start * BAR_W), BAR_Y),
                          (BAR_X + int(end * BAR_W), BAR_Y + BAR_H), color, -1)
        cv2.imshow(WINDOW, view)
        cv2.waitKey(80)  # 약 12 FPS. 모델을 불러오는 CPU를 빼앗지 않게 낮게 둔다.
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
