"""놓친 프레임 보간: 사람을 잠깐 놓쳐도 가림이 풀리지 않게 한다. (규칙: docs/놓친프레임보간.md)

- 사람마다 따로 처리하고, 애매하면 가린다.
- max_gap 프레임 안에 돌아오면 앞뒤 마스크로 보간한다.
- 안 돌아오면 [마지막 위치 + 예측 위치]를 최대 max_cover초까지 가린다.
  다시 잡히거나 예측 위치가 화면 밖으로 나가면 바로 지운다.
- 놓친 자리를 다른 사람이 덮고 있으면 가려진 것으로 보고, 칠하지 않고 기억만 한다.
  cover_changes를 켜면 마지막으로 잡힌 프레임과 달라진 곳도 가린다 (기본은 꺼짐).
- 가릴 사람이 없으면 원본을 그대로 낸다. 0명이라는 이유로 검은 화면을 내지 않는다.

YOLO와 카메라를 모르는 순수 로직이라 tools/test_gap_tracking.py로 따로 시험할 수 있다.
"""
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

FILL = (40, 40, 40)
DETECTED, TRACKED, COVERED, HOLD = "DETECTED", "TRACKED", "COVERED", "HOLD"
_RANK = {DETECTED: 0, TRACKED: 1, COVERED: 2, HOLD: 3}


@dataclass(eq=False)
class Person:
    """한 프레임에서 검출된 사람 하나."""
    mask: np.ndarray            # 원본 크기 bool 마스크 (비어 있으면 안 됨)
    box: np.ndarray = None      # x1, y1, x2, y2
    score: float = 1.0
    track_id: int = None        # ByteTrack 번호. 없어도 동작한다.

    def __post_init__(self):
        if self.box is None:
            y, x = np.nonzero(self.mask)
            self.box = (x.min(), y.min(), x.max() + 1, y.max() + 1)
        self.box = np.asarray(self.box, float)
        # 짝짓기는 줄인 마스크로 계산한다. 매 프레임 하는 계산이라 라즈베리파이 부담을 줄이려는 것.
        self.step = 4 if min(self.mask.shape) >= 240 else 1
        self.small = self.mask[::self.step, ::self.step]
        y, x = np.nonzero(self.small)
        self.center = (np.array([x.mean(), y.mean()]) * self.step if len(x)
                       else (self.box[:2] + self.box[2:]) / 2)


@dataclass(eq=False)
class Known:
    """지금 화면에 있다고 보는 사람. 놓쳐도 _gone이나 _release가 지울 때까지 남는다."""
    last: Person                # 마지막으로 실제 검출된 모습
    number: int                 # 그때의 프레임 번호와 시각
    time: float
    since: float = 0.0          # 가림 시간을 재는 시작점. 고장으로 화면을 못 본 시간만큼 뒤로 민다.
    missed: int = 0             # 연속으로 놓친 프레임 수
    predicted: np.ndarray = None  # 칼만 예측 박스. 번호가 지워지면 마지막 값을 유지한다.
    reference: np.ndarray = None  # 마지막으로 검출된 프레임 (1/4 크기). 놓친 동안 바꾸지 않는다.
    moved: np.ndarray = None    # 그 프레임과 달라진 곳 (1/4 크기 bool)
    empty_count: int = 0        # 가린 자리가 빈 방과 같았던 연속 프레임 수
    hidden: bool = False        # 다른 사람 뒤에 가려져 안 보이는 것으로 판정됨. 칠하지 않고 기억만 한다.
    behind: set = field(default_factory=set)      # 놓친 동안 이 사람 자리와 맞닿아 있던, 화면에 보이는 사람들
    seen: deque = field(default_factory=deque)    # 최근 검출 박스 [(시각, 박스)]. 가장자리로 나가는 중인지 볼 때 쓴다


@dataclass(eq=False)
class Frame:
    number: int
    time: float
    image: np.ndarray           # None이면 카메라가 화면을 못 준 것
    people: list = field(default_factory=list)
    predictions: dict = field(default_factory=dict)  # 놓친 번호 -> 칼만 예측 박스
    error: bool = False         # 추론 오류
    captured_at: float = 0.0
    # 아래는 GapTracker가 채운다.
    small: np.ndarray = None    # 비교용 1/4 크기 화면
    moved: dict = field(default_factory=dict)    # 비교 결과를 같은 프레임 안에서 다시 쓰기 위한 것
    masks: list = field(default_factory=list)
    state: str = DETECTED
    anchors: str = ""
    waiting: dict = field(default_factory=dict)  # 아직 결론이 안 난 사람 -> 그 프레임의 예측 박스

    def add(self, masks, state):
        self.masks.extend(masks)
        if _RANK[state] > _RANK[self.state]:
            self.state = state


def shift(mask, delta):
    """마스크를 옮긴다. 화면 밖으로 나간 부분은 버린다. 겹치는 네모만 복사해서 warpAffine보다 빠르다."""
    h, w = mask.shape
    dx, dy = (int(np.floor(d + 0.5)) for d in delta)
    out = np.zeros_like(mask)
    if abs(dx) < w and abs(dy) < h:
        out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
            mask[max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]
    return out


def box_center(box):
    return (box[:2] + box[2:]) / 2


def outside(box, shape):
    """박스가 화면 밖으로 완전히 나갔는지. 가장자리에 걸친 것은 나간 것으로 보지 않는다."""
    x1, y1, x2, y2 = box
    return x2 <= 0 or y2 <= 0 or x1 >= shape[1] or y1 >= shape[0]


def leaving(seen, shape, margin, elapsed=0.0, window=0.4, shrink=0.2, move=0.01, grow=0.1,
            min_boxes=3, min_span=0.2, finish=True):
    """가장자리(위, 아래, 왼쪽, 오른쪽)로 빠져나가는 모습이 실제로 보였던 사람인지.

    seen: 마지막으로 잡히기까지의 박스 기록 [(시각, 박스), ...] (오래된 것부터). elapsed: 놓친 뒤 지난 시간(초).
    얇게 보였다거나 예측 위치가 바깥을 향한다는 것만으로는 나간 것으로 보지 않는다.
    마지막 window초 동안 그 가장자리 쪽 크기가 shrink 비율 이상 줄었고(중간에 grow 비율 넘게 커진 적 없이),
    안쪽 끝이 화면의 move 비율 이상 가장자리 쪽으로 옮겨 갔을 때만 나가는 중으로 본다.
    finish를 켜면 하나 더 본다: 마지막 순간까지 그 속도로 나가고 있었고,
    그 속도로 계속 갔다면 남은 폭이 놓친 동안(elapsed) 다 빠져나갔을 때만 나간 것으로 본다.
    기록이 min_boxes개보다 적거나 min_span초보다 짧으면(막 나타난 사람 등) 판단하지 않는다. 애매하면 가린다.
    """
    if not seen:
        return False
    t_last, last = seen[-1]
    recent = [(t, np.asarray(b, float)) for t, b in seen if t >= t_last - window - 1e-6]
    if len(recent) < min_boxes or recent[-1][0] - recent[0][0] < min_span - 1e-6:
        return False
    height, width = shape[:2]
    x1, y1, x2, y2 = recent[-1][1]
    # (가장자리에 닿았는지, 그쪽 크기, 안쪽 끝이 가장자리로 다가간 거리를 재는 함수, 화면 크기)
    sides = ((x1 <= width * margin, lambda b: b[2] - b[0], lambda b: -b[2], width),          # 왼쪽: 오른쪽 끝이 왼쪽으로
             (x2 >= width * (1 - margin), lambda b: b[2] - b[0], lambda b: b[0], width),     # 오른쪽: 왼쪽 끝이 오른쪽으로
             (y1 <= height * margin, lambda b: b[3] - b[1], lambda b: -b[3], height),        # 위
             (y2 >= height * (1 - margin), lambda b: b[3] - b[1], lambda b: b[1], height))   # 아래
    for touching, size, inner, full in sides:
        if not touching:
            continue
        sizes = [size(b) for _, b in recent]
        steps = zip(sizes, sizes[1:])
        if sizes[-1] > (1 - shrink) * sizes[0] or any(b > a * (1 + grow) for a, b in steps):
            continue
        if inner(recent[-1][1]) - inner(recent[0][1]) < move * full:
            continue
        if finish:
            # 마지막 절반 구간의 속도. 가장자리에서 멈춰 선 사람은 여기서 0에 가깝다.
            half = [(t, b) for t, b in recent if t >= t_last - window / 2 - 1e-6]
            if len(half) < 2:
                half = recent[-2:]
            span = half[-1][0] - half[0][0]
            speed = (inner(half[-1][1]) - inner(half[0][1])) / span if span > 0 else 0.0
            if speed <= 0 or speed * elapsed < sizes[-1]:
                continue
        return True
    return False


def cover_masks(known, predicted):
    """놓친 사람을 가릴 자리: 마지막 위치와 예측 위치."""
    masks = [known.last.mask]
    if predicted is not None:
        masks.append(shift(known.last.mask, box_center(predicted) - box_center(known.last.box)))
    return masks


def shrink(image):
    """비교용 1/4 크기 화면. 4x4 픽셀을 평균 내므로 센서 노이즈도 줄어든다."""
    size = (max(image.shape[1] // 4, 1), max(image.shape[0] // 4, 1))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.int16)


def differs(now, before, threshold, use=None):
    """달라진 픽셀. 자동 노출로 화면 전체가 밝아지거나 어두워진 만큼(중앙값)은 뺀다."""
    diff = now - before
    sample = diff[::3, ::3]     # 중앙값은 일부 픽셀로도 충분하다 (라즈베리파이 부담을 줄임)
    offset = np.median(sample.reshape(-1, 3) if use is None else sample[use[::3, ::3]], axis=0)
    return cv2.inRange(diff, tuple(offset - threshold), tuple(offset + threshold)) == 0


def despeckle(mask):
    """2x2보다 작은 점 노이즈를 지운다. 짝수 크기라 anchor를 맞춰야 결과가 한 칸 밀리지 않는다."""
    kernel = np.ones((2, 2), np.uint8)
    return cv2.dilate(cv2.erode(mask.astype(np.uint8), kernel, anchor=(0, 0), borderValue=0),
                      kernel, anchor=(1, 1))


def overlap(a, b):
    """겹친 넓이 / 둘 중 큰 넓이. 작은 조각이 큰 가림을 풀지 못하게 큰 쪽으로 나눈다."""
    biggest = max(np.count_nonzero(a), np.count_nonzero(b))
    return np.count_nonzero(a & b) / biggest if biggest else 0.0


def shape_iou(a, b):
    """두 사람의 중심을 맞춘 뒤의 Mask IoU (모양이 얼마나 비슷한지)."""
    moved = shift(a.small, (b.center - a.center) / a.step)
    union = np.count_nonzero(moved | b.small)
    return np.count_nonzero(moved & b.small) / union if union else 0.0


def touching(a, b, gap=8):
    """두 사람의 마스크가 겹치거나 gap 픽셀 안으로 붙어 있는지."""
    k = 2 * max(gap // a.step, 1) + 1
    near = cv2.dilate(a.small.astype(np.uint8), np.ones((k, k), np.uint8))
    return bool((near[b.small] > 0).any())


class GapTracker:
    def __init__(self, max_gap=3, min_iou=0.15, max_distance=0.25, same_overlap=0.5,
                 high_conf=0.25, max_cover=1.5, background=None,
                 cover_changes=False, edge_cover=None, edge_margin=0.02, edge_move=0.01, edge_window=0.4,
                 edge_shrink=0.2, edge_finish=True, hidden_ratio=0.8, change_diff=25, background_diff=25, background_changed=0.03, background_frames=5):
        self.max_gap = max_gap
        self.min_iou = min_iou
        self.max_distance = max_distance        # 화면 대각선 대비 최대 이동 거리
        self.same_overlap = same_overlap        # 이만큼 겹치면 같은 사람
        self.high_conf = high_conf              # 이 이상이면 무조건 가림
        self.max_cover = max_cover              # 놓친 사람을 가리는 최대 시간(초). 0이면 제한 없음
        self.cover_changes = cover_changes      # 마지막으로 잡힌 프레임과 달라진 곳도 가릴지
        self.edge_cover = edge_cover            # 가장자리에서 사라진 사람을 가리는 시간(초). None이면 max_cover와 같음
        self.edge_margin = edge_margin          # 화면 너비/높이 대비 이 안쪽이면 가장자리에 닿은 것
        self.edge_move = edge_move              # 안쪽 끝이 화면의 이 비율 이상 가장자리로 옮겨 갔을 때만 나가는 중 (흔들림 무시)
        self.edge_window = edge_window          # 나가는 모습을 볼 최근 구간(초). 프레임 수가 아니라 시간이라 fps가 바뀌어도 같다
        self.edge_shrink = edge_shrink          # 그 구간에서 가장자리 쪽 크기가 이 비율 이상 줄어야 나가는 중
        self.edge_finish = edge_finish          # 마지막까지 나가고 있었고 그 속도면 이미 다 나갔을 때만 인정
        self.hidden_ratio = hidden_ratio        # 놓친 자리가 이만큼 다른 사람에게 덮이면 가려진 것. 0이면 끔
        self.change_diff = change_diff          # 마지막으로 잡힌 프레임과 이보다 다르면 "달라진 곳"
        self.background = background            # 사람이 없는 방 사진 (BGR). 없으면 배경 비교를 안 함
        self.background_diff = background_diff  # 이보다 밝기/색이 다르면 "달라진 픽셀"
        self.background_changed = background_changed  # 달라진 픽셀이 이 비율 이하면 빈 방
        self.background_frames = background_frames    # 연속 몇 프레임 같아야 빈 방인지
        self.known = []
        self.pending = deque()
        self.failures = 0                       # 연속으로 분석하지 못한 프레임 수
        self.analyzed_at = 0.0                  # 마지막으로 분석에 성공한 시각
        self.shape = None
        self._small_background = None

    # ---- 바깥에서 부르는 함수 ----
    def push(self, item):
        """프레임 하나를 넣고, 이제 내보내도 되는 프레임들을 순서대로 돌려준다."""
        result = []
        if item.image is not None and item.image.shape[:2] != self.shape:
            if self.shape is not None:
                result = self.flush()
                self._resize_known(item.image.shape[:2])
            self.shape = item.image.shape[:2]
        if item.image is not None and self.cover_changes:
            item.small = shrink(item.image)

        analyzed = item.image is not None and not item.error
        if analyzed:
            if self.failures:   # 고장으로 못 본 동안에는 나갔는지 알 수 없으므로 가림 시간에서 뺀다
                for known in self.known:
                    known.since += item.time - self.analyzed_at
            self.analyzed_at = item.time
        self.failures = 0 if analyzed else self.failures + 1
        # 분석하지 못한 화면은 가릴 자리를 알 때만, 그것도 max_gap번까지만 내보낸다.
        hold = item.image is None or (item.error and (self.failures > self.max_gap or not self.known))
        if hold:
            item.state = HOLD

        self.pending.append(item)
        links, newcomers = self._link(item.people) if analyzed else ({}, [])
        for known, person in links.items():
            self._found(known, person, item)
        newcomers = self._reappeared(newcomers, links, item)
        for known in list(self.known):
            if known in links:
                continue
            person = self._same_id(known, item)
            if person is not None:
                self._found(known, person, item)    # 기다리던 프레임은 보간하고
                self.known.remove(known)            # 옛 가림은 이번 프레임부터 지운다
            else:
                self._missed(known, item, hold, analyzed)
        for person in newcomers:
            self._add(person, item)
        if analyzed:
            self._release(item)
        while self.pending and not self.pending[0].waiting:
            result.append(self.pending.popleft())
        return result

    def flush(self):
        """기다리던 프레임을 모두 가려서 내보낸다 (영상 끝, 크기 변경)."""
        result = list(self.pending)
        self.pending.clear()
        for item in result:
            for known, predicted in item.waiting.items():
                item.add(self._cover(known, predicted, item), COVERED)
            item.waiting = {}
        return result

    # ---- 짝짓기 ----
    def _link(self, people):
        """기존 사람과 이번 검출을 일대일로 잇는다. (이어진 쌍, 새로 온 사람)을 돌려준다.

        번호는 두 사람이 스칠 때 바뀔 수 있어서 참고만 하고, 위치와 모양을 먼저 본다.
        """
        n, m = len(self.known), len(people)
        cost = np.full((n + m, n + m), 1e6)
        cost[:n, m:] = cost[n:, :m] = 1     # 짝을 짓지 않는 비용
        cost[n:, m:] = 0
        for i, known in enumerate(self.known):
            for j, person in enumerate(people):
                value = self._cost(known, person)
                if value is not None:
                    cost[i, j] = value
        pairs = [(i, j) for i, j in zip(*linear_sum_assignment(cost))
                 if i < n and j < m and cost[i, j] < 1e6]
        links = {self.known[i]: people[j] for i, j in pairs}
        used = {j for _, j in pairs}
        # 신뢰도가 낮은 검출은 기존 사람과 이어질 때만 쓴다.
        newcomers = [p for j, p in enumerate(people) if j not in used and p.score >= self.high_conf]
        return links, newcomers

    def _cost(self, known, person):
        """이을 수 없으면 None, 이을 수 있으면 0에 가까울수록 같은 사람."""
        last = known.last
        distance = np.linalg.norm(person.center - last.center)
        if known.missed and known.predicted is not None:
            distance = min(distance, np.linalg.norm(box_center(person.box) - box_center(known.predicted)))
        distance /= self.max_distance * np.hypot(*person.mask.shape)
        same_id = person.track_id is not None and person.track_id == last.track_id
        # 오래 가리던 자리나 약한 검출은 잘못 이으면 가림이 풀리므로 더 엄격하게 본다.
        if known.missed > self.max_gap or person.score < self.high_conf:
            spots = [last.small]
            if known.missed and known.predicted is not None:
                spots.append(shift(last.small,
                                   (box_center(known.predicted) - box_center(last.box)) / last.step))
            if not same_id and max(overlap(s, person.small) for s in spots) < self.same_overlap:
                return None
            iou = shape_iou(last, person)
        else:
            if not same_id and distance > 1:    # 모양을 비교할 필요도 없이 멀다
                return None
            iou = shape_iou(last, person)
            if not same_id and iou < self.min_iou:
                return None
        return min((1 - iou) + min(distance, 1), 1.9) - (0.1 if same_id else 0)

    def _reappeared(self, newcomers, links, item):
        """다른 사람 뒤에 숨었다가 나온 사람을 놓친 기억과 잇는다. 남은 새 사람 목록을 돌려준다.

        뒤로 지나간 사람은 반대편에서 새 번호로 나오므로 자리와 번호로는 이어지지 않고,
        옛 자리에 가림이 남아 사람이 하나 더 있는 것처럼 보인다.
        놓친 동안 맞닿아 있던 바로 그 사람 옆에서 새 사람이 나타났을 때만 같은 사람으로 본다.
        """
        lost = [k for k in self.known if k not in links]
        for known in lost:
            known.behind.update(k for k in links if touching(known.last, k.last))
        rest = []
        for person in newcomers:
            # 숨었다고 볼 근거가 있는 사람만 잇는다: 앞사람에게 덮였다고 판정됐거나, max_gap 프레임 넘게 안 보였거나.
            # 방금 한 프레임 놓친 옆사람까지 이으면, 그 자리에 그대로 서 있는데도 가림이 새 사람에게 넘어가 드러난다.
            found = [k for k in lost if (k.hidden or k.missed >= self.max_gap)
                     and any(b in links and touching(b.last, person) for b in k.behind)]
            if not found or self._duplicate(person):
                rest.append(person)
                continue
            known = min(found, key=lambda k: np.linalg.norm(k.last.center - person.center))
            lost.remove(known)
            links[known] = person
            self._found(known, person, item)
        return rest

    # ---- 사람별 상태 ----
    def _found(self, known, person, item):
        item.add([person.mask], DETECTED)
        for waiting in self.pending:
            if known not in waiting.waiting:
                continue
            predicted = waiting.waiting.pop(known)
            span = item.time - known.time
            alpha = (waiting.time - known.time) / span if span > 0 else -1
            if 0 < alpha < 1:
                delta = person.center - known.last.center
                waiting.add([shift(known.last.mask, alpha * delta),
                             shift(person.mask, -(1 - alpha) * delta)], TRACKED)
                anchor = f"{known.number}-{item.number}"
                if anchor not in waiting.anchors.split(";"):
                    waiting.anchors = ";".join(filter(None, [waiting.anchors, anchor]))
            else:   # 시각이 이상하면 보간하지 않고 넓게 가린다
                waiting.add(self._cover(known, predicted, waiting) + [person.mask], COVERED)
        known.last, known.number, known.time, known.since = person, item.number, item.time, item.time
        self._remember(known, person, item)
        known.missed, known.predicted, known.empty_count = 0, None, 0
        known.reference, known.moved = item.small, None
        known.behind.clear()
        known.hidden = False

    @staticmethod
    def _same_id(known, item):
        """놓친 사람의 번호가 다른 기억과 이어진 검출에 붙어 있으면 그 검출.

        같은 사람을 두 번 기억한 경우다. 두 사람의 번호가 뒤바뀐 경우와 구분하려고 자리가 겹칠 때만 인정한다.
        """
        for person in item.people:
            if (person.track_id is not None and person.track_id == known.last.track_id
                    and (person.small & known.last.small).any()):
                return person
        return None

    def _missed(self, known, item, hold, analyzed):
        known.missed += 1
        predicted = item.predictions.get(known.last.track_id)
        if predicted is not None and np.isfinite(predicted).all():
            known.predicted = np.asarray(predicted, float)
        if analyzed and known.missed <= self.max_gap + 1 and self._occluded(known, item):
            known.hidden = True
        if known.missed <= self.max_gap:
            if not hold:    # 유지 화면에는 마스크가 필요 없다
                item.waiting[known] = known.predicted
            return
        # 돌아오지 않았다: 기다리던 프레임은 그때의 예측 위치로 가린다.
        for waiting in self.pending:
            if known in waiting.waiting:
                waiting.add(self._cover(known, waiting.waiting.pop(known), waiting), COVERED)
        if known.hidden and not (analyzed and self._gone(known, item)):
            return      # 가려진 사람은 앞사람의 가림이 이미 덮고 있다. 옛 자리를 칠하면 앞사람이 비킨 뒤 가짜 사람이 남는다.
        if analyzed and self._gone(known, item):
            self.known.remove(known)    # 이번 프레임부터 바로 가림을 지운다
        elif not hold:
            item.add(self._cover(known, known.predicted, item), COVERED)

    def _occluded(self, known, item, reach=0.019):
        """놓친 자리의 대부분을 지금 보이는 사람이 덮고 있는지. 그러면 YOLO가 놓친 게 아니라 가려진 것으로 본다.

        옆에 서 있거나 절반쯤 가려진 사람을 놓친 경우에는 자리가 덮이지 않으므로 지금처럼 계속 가린다.
        사라진 직후(max_gap + 1 프레임)에만 본다. 한참 뒤에 다른 사람이 그 앞을 지나가는 것과 구분하려는 것이다.
        """
        if self.hidden_ratio <= 0:
            return False
        seen = np.zeros_like(known.last.small, np.uint8)
        for person in item.people:
            if person.score >= self.high_conf:
                seen |= person.small.astype(np.uint8)
        k = 2 * int(reach * self.shape[1] / known.last.step) + 1
        seen = cv2.dilate(seen, np.ones((k, k), np.uint8)) > 0
        spots = [known.last.small]
        if known.predicted is not None:
            spots.append(shift(known.last.small,
                               (box_center(known.predicted) - box_center(known.last.box)) / known.last.step))
        return all(np.count_nonzero(s & seen) >= self.hidden_ratio * np.count_nonzero(s) for s in spots) and bool(seen.any())

    def _gone(self, known, item):
        """예측 위치가 화면 밖이면 나간 것으로 본다. 그 밖에는 max_cover초까지만 가린다.

        ByteTrack이 번호를 지우면 예측이 멈춘다. 천천히 나간 사람은 예측이 가장자리에 걸친 채
        남을 수 있어서 시간 제한이 꼭 필요하다.
        """
        if known.predicted is not None and outside(known.predicted, self.shape):
            return True
        # 가장자리로 점점 얇아지며 빠져나가는 모습이 보였다가 사라졌으면 밖으로 나갔을 가능성이 높다
        if (self.edge_cover is not None and item.time - known.since >= self.edge_cover
                and leaving(known.seen, self.shape, self.edge_margin, item.time - known.since, self.edge_window,
                            self.edge_shrink, self.edge_move, finish=self.edge_finish)):
            return True
        # 번호도 못 받은 약한 조각(팔 등)이 마지막 모습이면 같은 사람이 다시 잡혀도 알아볼 수 없다.
        # 오래 두면 조각 모양 가림이 떠 있게 되므로 보간 구간(max_gap)까지만 기억한다.
        if known.last.track_id is None and known.last.score < self.high_conf:
            return True
        return self.max_cover > 0 and item.time - known.since >= self.max_cover

    def _cover(self, known, predicted, item):
        """돌아오지 않은 사람을 가릴 자리: 마지막 위치 + 예측 위치 (+ 달라진 곳)."""
        masks = cover_masks(known, predicted)
        if not self.cover_changes:
            return masks
        # 같은 프레임에서 함께 놓친 사람들은 기준이 같으므로 한 번만 계산한다.
        key = id(known.reference)
        if key not in item.moved:
            item.moved[key] = self._moved(item.small, known.reference)
        known.moved = item.moved[key]
        if known.moved.any():
            masks.append(cv2.resize(known.moved.astype(np.uint8), self.shape[::-1],
                                    interpolation=cv2.INTER_NEAREST) > 0)
        return masks

    def _moved(self, now, reference):
        """사람을 마지막으로 잡은 프레임과 달라진 곳.

        기준을 매번 바로 앞 프레임으로 바꾸면, 움직이다 멈춘 사람은 차이가 사라져 노출된다.
        """
        changed = despeckle(differs(now, reference, self.change_diff))
        # 옷 일부가 배경과 비슷해 생긴 구멍을 메운다.
        return cv2.morphologyEx(changed, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0

    def _add(self, person, item):
        """새로 온 사람. 대기 중인 프레임에도 있었는데 놓쳤을 수 있으니 같이 가린다."""
        for waiting in self.pending:
            waiting.add([person.mask], DETECTED if waiting is item else TRACKED)
        # 한 사람이 두 번 검출된 경우: 가리기는 하되 따로 기억하지는 않는다. 기억하면 곧 놓친 사람이 되어 잔상이 남는다.
        if self._duplicate(person):
            return
        known = Known(person, item.number, item.time, since=item.time, reference=item.small)
        self._remember(known, person, item)
        self.known.append(known)

    def _remember(self, known, person, item):
        """최근 edge_window초의 박스만 남긴다."""
        known.seen.append((item.time, person.box.copy()))
        while known.seen and known.seen[0][0] < item.time - self.edge_window - 1e-6:
            known.seen.popleft()

    def _duplicate(self, person):
        """지금 보이는 사람들과 거의 겹치는 검출인지 (한 사람이 두 번 검출된 경우)."""
        # 두 사람을 한 덩어리로 잡은 검출도 있으므로, 지금 보이는 사람들을 모두 합친 자리와도 비교한다.
        area = np.count_nonzero(person.small)
        together = np.zeros_like(person.small)
        for known in self.known:
            if known.missed:
                continue
            both = np.count_nonzero(person.small & known.last.small)
            if both >= 0.8 * max(min(area, np.count_nonzero(known.last.small)), 1):
                return True
            together |= known.last.small
        return np.count_nonzero(person.small & together) >= 0.8 * max(area, 1)

    # ---- 가림 해제 ----
    def _release(self, item):
        """빈 방 사진이 있으면 시간 제한 전에도 빈 자리의 가림을 푼다."""
        lost = [k for k in self.known if k.missed > self.max_gap]
        if not lost:
            return
        changed = self._changed(item)
        if changed is not None and self.cover_changes:
            seen = np.zeros(self.shape, np.uint8)
            for person in item.people:
                seen[person.mask] = 1
            seen = cv2.dilate(self._fit(seen, changed), np.ones((5, 5), np.uint8)) > 0
            leftover = despeckle(changed & ~seen) > 0
        for known in lost:
            if changed is None:     # 배경 사진이 없으면 비었는지 알 수 없으므로 계속 가린다
                continue
            spots = [self._fit(m, changed) > 0 for m in cover_masks(known, known.predicted)]
            empty = not any(s.any() and changed[s].mean() > self.background_changed for s in spots)
            # 옛 자리가 비었어도 다른 곳에 빈 방과 다른 것이 있으면, 놓친 사람이 거기 있을 수 있다.
            empty = empty and not (known.moved is not None and (known.moved & leftover).any())
            known.empty_count = known.empty_count + 1 if empty else 0
            if known.empty_count >= self.background_frames:
                self.known.remove(known)

    def _changed(self, item):
        """빈 방 사진과 달라진 자리 (1/4 크기 bool). 배경 사진이 없으면 None."""
        if self.background is None:
            return None
        if item.small is None:
            item.small = shrink(item.image)
        if self._small_background is None or self._small_background.shape != item.small.shape:
            self._small_background = cv2.resize(self.background, item.small.shape[1::-1],
                                                interpolation=cv2.INTER_AREA).astype(np.int16)
        covered = np.zeros(self.shape, np.uint8)
        for mask in item.masks:
            covered[mask] = 1
        rest = self._fit(covered, item.small) == 0
        return differs(item.small, self._small_background, self.background_diff,
                       rest if rest.mean() > 0.2 else None)

    @staticmethod
    def _fit(mask, small):
        """원본 크기 마스크를 비교용 크기로 줄인다."""
        return cv2.resize(mask.astype(np.uint8), small.shape[1::-1], interpolation=cv2.INTER_NEAREST)

    def _resize_known(self, shape):
        ratio = np.array([shape[1] / self.shape[1], shape[0] / self.shape[0]] * 2)
        for known in self.known:
            mask = cv2.resize(known.last.mask.astype(np.uint8), (shape[1], shape[0]),
                              interpolation=cv2.INTER_NEAREST) > 0
            known.last = Person(mask, known.last.box * ratio, known.last.score, known.last.track_id)
            if known.predicted is not None:
                known.predicted = known.predicted * ratio
            if known.reference is not None:
                known.reference = cv2.resize(known.reference, (max(shape[1] // 4, 1), max(shape[0] // 4, 1)))
            known.moved = None
            known.seen = deque((t, b * ratio) for t, b in known.seen)


def render(item, dilate=8, last_view=None, blank_shape=(480, 640, 3), style=None):
    """내보낼 화면을 만든다. HOLD면 last_view(마지막으로 가린 화면), 그것도 없으면 검은 화면.

    style(image, mask)를 주면 넓힌 가림 영역(mask, uint8)을 그 함수로 칠한다 (모자이크 등).
    없으면 FILL 색으로 칠한다."""
    if item.state == HOLD:
        if last_view is not None:
            return last_view.copy()
        return np.zeros(blank_shape if item.image is None else item.image.shape, np.uint8)
    union = np.zeros(item.image.shape[:2], np.uint8)
    for mask in item.masks:
        cv2.bitwise_or(union, mask.view(np.uint8), dst=union)
    out = item.image.copy()
    x, y, w, h = cv2.boundingRect(union)
    if w and h:     # 가릴 곳이 들어 있는 네모 안에서만 넓히고 칠한다
        area = np.s_[max(y - dilate, 0):y + h + dilate, max(x - dilate, 0):x + w + dilate]
        spot = union[area]
        if dilate:
            k = 2 * dilate + 1
            spot = cv2.dilate(spot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        if style is not None:
            full = np.zeros_like(union)
            full[area] = spot
            return style(item.image, full)
        out[area] = cv2.copyTo(np.full_like(out[area], FILL), spot, out[area].copy())
    return out
