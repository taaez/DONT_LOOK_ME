"""겹친 사람 가림 보강 (실험용, 기본은 꺼짐).

A. 짧은 시간 합치기 (--hold-mask 초)
   최근 몇 분의 1초 동안의 가림 영역을 합쳐서 칠한다. 겹친 경계에서 얼굴이나 손 조각이
   한 프레임 빠져도 직전 조각이 남아 있어 깜빡이지 않는다. 미래 프레임을 기다리지 않으므로
   지연은 늘지 않고, 대신 움직일 때 가림이 이 시간만큼 꼬리를 끈다.
   (사람별 합집합을 모두 합친 것과 화면 전체 합집합을 시간으로 합친 것은 같은 결과라서
   ID 없이 화면 단위로 계산한다.)

B. 겹친 사람 묶어 채우기 (--group-fill)
   가림 영역 중 서로 다른 사람 마스크가 2개 이상 들어 있는 덩어리는 볼록 껍질로 채운다.
   사람 사이 틈이나 팔과 몸 사이로 보이는 경계 조각이 새지 않게 하기 위한 것이다.
   한 사람만 있는 덩어리는 건드리지 않는다 (팔을 벌린 사람의 빈 공간까지 칠하지 않도록).

둘 다 item.masks에 마스크를 더하기만 한다. 가림을 줄이는 일은 하지 않는다.
"""
from collections import deque

import cv2
import numpy as np

from gap_tracking import HOLD


class MaskSmoother:
    def __init__(self, hold_seconds=0.0, group_fill=False, group_gap=8):
        self.hold_seconds = hold_seconds
        self.group_fill = group_fill
        self.group_gap = group_gap      # 이 픽셀 안으로 붙어 있으면 같은 덩어리로 본다
        self.history = deque()          # (시각, 가림 영역 uint8)
        self.shape = None

    @property
    def enabled(self):
        return self.hold_seconds > 0 or self.group_fill

    def apply(self, item):
        """render() 직전에 부른다. item.masks에 보강 마스크를 더한다."""
        if not self.enabled or item.state == HOLD or item.image is None:
            return
        shape = item.image.shape[:2]
        if shape != self.shape:         # 화면 크기가 바뀌면 지난 기록은 쓸 수 없다
            self.history.clear()
            self.shape = shape

        if self.group_fill and len(item.masks) >= 2:
            hull = group_hull(item.masks, shape, self.group_gap)
            if hull is not None:
                item.masks.append(hull)

        if self.hold_seconds > 0:
            now = union_of(item.masks, shape)
            # 보간 때문에 출력 순서와 촬영 시각이 조금 어긋날 수 있어 시각 기준으로 거른다.
            while self.history and self.history[0][0] < item.time - self.hold_seconds:
                self.history.popleft()
            past = [m for t, m in self.history if t <= item.time]
            self.history.append((item.time, now))
            if past:
                held = np.zeros(shape, np.uint8)
                for m in past:
                    cv2.bitwise_or(held, m, dst=held)
                item.masks.append(held > 0)


def union_of(masks, shape):
    union = np.zeros(shape, np.uint8)
    for mask in masks:
        cv2.bitwise_or(union, mask.view(np.uint8) if mask.dtype == bool else (mask > 0).astype(np.uint8),
                       dst=union)
    return union


def group_hull(masks, shape, gap=8):
    """마스크가 2개 이상 들어 있는 덩어리마다 볼록 껍질을 채운 마스크. 없으면 None."""
    # 덩어리 나누기와 사람 수 세기는 1/4 크기에서 한다 (라즈베리파이 부담을 줄이려는 것).
    # 실제로 칠하는 볼록 껍질은 원래 크기의 윤곽선으로 만든다.
    step = 4 if min(shape) >= 120 else 1
    small = [np.asarray(m, bool)[::step, ::step] for m in masks]
    joined = np.zeros(small[0].shape, np.uint8)
    for m in small:
        joined[m] = 1
    g = max(gap // step, 1) if gap else 0
    if g:
        k = 2 * g + 1       # 살짝 떨어진 두 사람도 한 덩어리로 묶는다
        joined = cv2.dilate(joined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    count, labels = cv2.connectedComponents(joined)
    # 덩어리마다 몇 개의 마스크가 들어 있는지 센다. 놓친 사람은 마지막 위치와 예측 위치
    # 두 장으로 들어오므로 그 둘 사이(지나간 길)도 채워진다. 가림 쪽으로 안전한 결과다.
    owners = [set() for _ in range(count)]
    for index, m in enumerate(small):
        for label in np.unique(labels[m]):
            if label:
                owners[label].add(index)
    out = np.zeros(shape, np.uint8)
    for label in range(1, count):
        members = sorted(owners[label])
        if len(members) < 2:
            continue
        group = union_of([masks[i] for i in members], shape)
        contours, _ = cv2.findContours(group, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.fillConvexPoly(out, cv2.convexHull(np.vstack(contours)), 1)
    return out > 0 if out.any() else None
