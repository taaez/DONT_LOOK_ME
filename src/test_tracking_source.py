"""실행: python -m unittest discover -s tools -p test_tracking_source.py

카메라가 고장 나도 끝나지 않고 다시 살아나는지 가짜 카메라로 확인한다. (실제 케이블은 켠 채로 뽑지 말 것)
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import person_mask_tracking as runner


class FakeCamera:
    def __init__(self, reads, opened=True):
        self.reads, self.opened, self.released = list(reads), opened, False

    def isOpened(self):
        return self.opened

    def read(self):
        ok = self.reads.pop(0) if self.reads else False
        return ok, np.zeros((4, 4, 3), np.uint8) if ok else None

    def release(self):
        self.released = True


class CameraTests(unittest.TestCase):
    def run_source(self, cameras, reads, source="0"):
        """cameras를 차례로 열어 주면서 reads번 읽는다. 예외도 '열기 실패'로 쓸 수 있다."""
        args = argparse.Namespace(source=source, width=4, height=4, fps=15, max_gap=3, reopen_delay=0)
        with mock.patch.object(runner, "open_source", side_effect=cameras) as opener, \
                mock.patch.object(runner.time, "sleep"), mock.patch("builtins.print"):
            s = runner.Source(args)
            s.open()
            return [s.read() is not None for _ in range(reads)], opener.call_count

    def test_short_failure_does_not_reopen(self):
        self.assertEqual(self.run_source([FakeCamera([True, False, False, False, True])], 5),
                         ([True, False, False, False, True], 1))

    def test_reopens_until_camera_returns(self):
        broken = FakeCamera([True])
        got, opened = self.run_source(
            [broken, RuntimeError("busy"), FakeCamera([], opened=False), FakeCamera([True] * 3)], 9)
        self.assertEqual(got, [True] + [False] * 6 + [True, True])
        self.assertEqual(opened, 4)
        self.assertTrue(broken.released)

    def test_starts_even_if_camera_is_missing_at_boot(self):
        got, _ = self.run_source([RuntimeError("no camera"), FakeCamera([True])], 5)
        self.assertEqual(got, [False] * 4 + [True])

    def test_file_end_is_not_retried(self):
        self.assertEqual(self.run_source([FakeCamera([True])], 3, "video.mp4"), ([True, False, False], 1))


class DetectionTests(unittest.TestCase):
    boxes = SimpleNamespace(xyxy=np.array([[1.2, 2, 5, 7.5]], np.float32), conf=np.array([0.6]))

    def test_empty_mask_is_covered_by_box(self):
        for masks in (None, np.zeros((1, 10, 10), np.uint8)):
            person, = runner.detect_people(self.boxes, masks, (10, 10, 3), {0: 4})
            self.assertTrue(person.mask[2:8, 1:5].all())
            self.assertEqual((person.mask.sum(), person.track_id), (24, 4))

    def test_wrong_mask_size_is_an_error(self):
        with self.assertRaises(ValueError):
            runner.detect_people(self.boxes, np.zeros((1, 5, 5)), (10, 10, 3), {})


if __name__ == "__main__":
    unittest.main()
