"""Run: python -m unittest discover -s tools -p test_mask_smoothing.py"""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gap_tracking import HOLD, Frame, render
from mask_smoothing import MaskSmoother, group_hull


def box(x1, y1, x2, y2, shape=(60, 100)):
    m = np.zeros(shape, bool)
    m[y1:y2, x1:x2] = True
    return m


def frame(t, masks):
    item = Frame(1, t, np.full((60, 100, 3), 200, np.uint8))
    item.masks = list(masks)
    return item


class HoldTests(unittest.TestCase):
    def test_off_by_default(self):
        item = frame(0.0, [box(10, 10, 20, 40), box(18, 10, 30, 40)])
        MaskSmoother().apply(item)
        self.assertEqual(len(item.masks), 2)

    def test_recent_mask_is_kept_for_hold_seconds(self):
        s = MaskSmoother(hold_seconds=0.15)
        s.apply(frame(0.0, [box(10, 10, 20, 40)]))
        nxt = frame(0.066, [box(30, 10, 40, 40)])           # 손이 빠진 것처럼 자리가 바뀜
        s.apply(nxt)
        out = render(nxt, dilate=0)
        self.assertTrue((out[10:40, 10:20] == 40).all())     # 직전 자리도 여전히 가림
        late = frame(0.4, [box(30, 10, 40, 40)])
        s.apply(late)
        out = render(late, dilate=0)
        self.assertTrue((out[10:40, 10:20] == 200).all())    # 0.15초가 지나면 풀림

    def test_hold_frames_are_not_touched(self):
        s = MaskSmoother(hold_seconds=0.15, group_fill=True)
        item = frame(0.0, [box(10, 10, 20, 40), box(18, 10, 30, 40)])
        item.state = HOLD
        s.apply(item)
        self.assertEqual(len(item.masks), 2)
        self.assertEqual(len(s.history), 0)

    def test_shape_change_clears_history(self):
        s = MaskSmoother(hold_seconds=1.0)
        s.apply(frame(0.0, [box(10, 10, 20, 40)]))
        small = Frame(2, 0.05, np.full((30, 50, 3), 200, np.uint8))
        small.masks = [box(1, 1, 5, 5, (30, 50))]
        s.apply(small)                                       # 크기가 다른 옛 기록을 섞으면 오류
        self.assertEqual(len(small.masks), 1)


class GroupFillTests(unittest.TestCase):
    def test_gap_between_two_people_is_filled(self):
        a, b = box(10, 10, 30, 50), box(34, 20, 60, 50)       # 4픽셀 틈, 높이도 다름
        hull = group_hull([a, b], a.shape, gap=8)
        self.assertIsNotNone(hull)
        self.assertTrue(hull[25:50, 30:34].all())            # 두 사람 사이 틈이 채워짐
        self.assertTrue(hull[a].all() and hull[b].all())

    def test_single_person_concave_shape_is_not_filled(self):
        u = box(10, 10, 15, 50) | box(10, 45, 40, 50) | box(35, 10, 40, 50)  # U자 한 사람
        self.assertIsNone(group_hull([u], u.shape, gap=8))

    def test_far_apart_people_are_not_joined(self):
        a, b = box(5, 10, 15, 50), box(70, 10, 80, 50)
        self.assertIsNone(group_hull([a, b], a.shape, gap=8))

    def test_never_reduces_cover(self):
        s = MaskSmoother(hold_seconds=0.15, group_fill=True)
        masks = [box(10, 10, 30, 50), box(34, 20, 60, 50)]
        item = frame(0.0, masks)
        s.apply(item)
        before = render(frame(0.0, masks), dilate=0) == 40
        after = render(item, dilate=0) == 40
        self.assertTrue(after[before].all())


if __name__ == "__main__":
    unittest.main()
