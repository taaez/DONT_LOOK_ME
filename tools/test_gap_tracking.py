"""실행: python -m unittest discover -s tools -p test_gap_tracking.py"""
import sys
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import gap_tracking
from gap_tracking import COVERED, DETECTED, HOLD, TRACKED, Frame, GapTracker, Person, render, shift

H, W, WALL, BODY = 60, 100, 200, 90


def person(x, score=1.0, track_id=None, y=20, w=10, h=20):
    mask = np.zeros((H, W), bool)
    mask[max(y, 0):y + h, max(x, 0):x + w] = True
    return Person(mask, None, score, track_id)


def room(*xs):
    """빈 방 사진. xs 자리에는 사람이 실제로 서 있다 (검출 여부와 무관)."""
    image = np.full((H, W, 3), WALL, np.uint8)
    for x in xs:
        image[20:40, max(x, 0):x + 10] = BODY
    return image


def frame(number, *people, at=(), predictions=None, error=False, camera=True):
    return Frame(number, number / 10, room(*at) if camera else None, list(people),
                 predictions or {}, error)


def push_all(tracker, items):
    return [out for item in items for out in tracker.push(item)]


def hidden(item, x):
    """x에 선 사람이 가려졌는지 (팽창 없이)."""
    return (render(item, 0)[20:40, x:x + 10] == 40).all()


class Interpolation(unittest.TestCase):
    def test_one_three_five_reconstruct_two_four(self):
        out = push_all(GapTracker(), [frame(1, person(10)), frame(2), frame(3, person(20)),
                                      frame(4), frame(5, person(30))])
        self.assertEqual([f.number for f in out], [1, 2, 3, 4, 5])
        self.assertEqual([f.state for f in out], [DETECTED, TRACKED, DETECTED, TRACKED, DETECTED])
        self.assertEqual(out[1].anchors, "1-3")
        self.assertTrue(hidden(out[1], 15))

    def test_uses_real_time_not_frame_count(self):
        tracker = GapTracker()
        tracker.push(frame(1, person(10)))
        middle = frame(2)
        middle.time = 0.15
        tracker.push(middle)
        self.assertTrue(hidden(tracker.push(frame(3, person(30)))[0], 15))

    def test_only_missing_person_is_interpolated(self):
        """예전에는 한 명만 놓치면 보완이 아예 안 됐다."""
        out = push_all(GapTracker(), [frame(1, person(10), person(60)), frame(2, person(62)),
                                      frame(3, person(20), person(64))])
        self.assertEqual(out[1].state, TRACKED)
        self.assertTrue(hidden(out[1], 15) and hidden(out[1], 62))

    def test_same_shaped_neighbour_does_not_steal_the_match(self):
        """모양이 똑같은 두 사람 중 한 명을 놓쳐도 엉뚱한 사람의 가림을 풀지 않는다."""
        for missing, seen in ((10, 34), (34, 10)):
            out = push_all(GapTracker(), [frame(1, person(10), person(34)), frame(2, person(seen)),
                                          frame(3, person(10), person(34))])
            self.assertTrue(hidden(out[1], missing) and hidden(out[1], seen))

    def test_swapped_ids_do_not_release_missing_person(self):
        """B의 검출에 놓친 A의 번호가 붙어도 A는 계속 가린다."""
        out = push_all(GapTracker(max_gap=1),
                       [frame(1, person(10, track_id=1), person(40, track_id=2))]
                       + [frame(n, person(40, track_id=1)) for n in range(2, 6)])
        self.assertTrue(all(hidden(f, 10) and hidden(f, 40) for f in out))

    def test_newcomer_after_gap_also_covers_waiting_frames(self):
        out = push_all(GapTracker(), [frame(1, person(10)), frame(2),
                                      frame(3, person(12), person(70))])
        self.assertTrue(hidden(out[1], 70) and hidden(out[1], 11))

    def test_overlapping_gaps_keep_order_and_bounded_delay(self):
        tracker, out = GapTracker(max_gap=3), []
        people = {1: (10, 60), 2: (60,), 3: (60,), 4: (10,), 5: (10,), 6: (10,), 7: (10,), 8: (10,)}
        for n, xs in people.items():
            out += tracker.push(frame(n, *[person(x) for x in xs]))
            self.assertLessEqual(len(tracker.pending), 3)
        self.assertEqual([f.number for f in out], sorted(f.number for f in out))
        self.assertTrue(all(hidden(f, 10) and hidden(f, 60) for f in out))

    def test_shift_does_not_wrap(self):
        self.assertFalse(shift(person(90).mask, (20, 0)).any())


class LongMiss(unittest.TestCase):
    def test_last_and_predicted_places_stay_covered(self):
        items = [frame(1, person(10, track_id=7))]
        items += [frame(n, predictions={7: np.array([10. + 5 * n, 20, 20 + 5 * n, 40])})
                  for n in range(2, 7)]
        out = push_all(GapTracker(), items)
        self.assertEqual([f.number for f in out], [1, 2, 3, 4, 5, 6])
        self.assertEqual([f.state for f in out[1:]], [COVERED] * 5)
        for f in out[1:]:
            self.assertTrue(hidden(f, 10) and hidden(f, 10 + 5 * f.number))

    def test_released_at_once_when_prediction_leaves_screen(self):
        gone = {7: np.array([-30., 20, -20, 40])}
        out = push_all(GapTracker(), [frame(1, person(0, track_id=7))]
                       + [frame(n, predictions=gone) for n in range(2, 10)])
        # 2~4번은 보간하려고 기다린 프레임이라 가리고, 5번부터 바로 푼다
        self.assertEqual([f.number for f in out if f.state == DETECTED], [1, 5, 6, 7, 8, 9])

    def test_unclear_case_is_released_after_time_limit(self):
        """예측이 가장자리에 걸친 채 멈춰도(천천히 나간 사람) 가림이 끝없이 남지 않는다."""
        for box in ([-5., 20, 5, 40], [10., 20, 20, 40]):
            out = push_all(GapTracker(max_cover=1.5), [frame(1, person(0, track_id=7))]
                           + [frame(n, predictions={7: np.array(box)} if n < 10 else {}) for n in range(2, 25)])
            # 프레임 간격 0.1초
            self.assertEqual([f.number for f in out if f.state == DETECTED], [1] + list(range(16, 25)))

    def test_same_id_removes_old_cover_in_the_same_frame(self):
        tracker = GapTracker()
        push_all(tracker, [frame(1, person(10, track_id=7))] + [frame(n) for n in range(2, 8)])
        out = tracker.push(frame(8, person(60, track_id=7)))[-1]
        self.assertTrue(hidden(out, 60))
        self.assertFalse(hidden(out, 10))

    def test_same_id_on_another_memory_removes_duplicate(self):
        """겹쳤다 떨어지며 같은 사람을 두 번 기억한 경우: 번호가 돌아온 프레임에서 옛 가림을 지운다."""
        tracker = GapTracker()
        items = [frame(1, person(10, track_id=2))] + [frame(n) for n in range(2, 6)]
        items += [frame(6, person(18, track_id=10)), frame(7, person(19, track_id=2))]
        out = push_all(tracker, items)[-1]
        self.assertEqual(len(tracker.known), 1)
        self.assertTrue(hidden(out, 19))
        self.assertEqual(out.state, DETECTED)

    def test_double_detection_is_not_remembered_as_another_person(self):
        """한 사람의 일부, 한 사람을 더 크게 잡은 것, 두 사람을 한 덩어리로 잡은 것."""
        for extra in (person(10, h=12), person(9, w=12), person(10, w=20)):
            tracker = GapTracker()
            both = [person(10), person(20)]
            out = push_all(tracker, [frame(1, *both), frame(2, *both, extra)])
            self.assertEqual(len(tracker.known), 2)
            self.assertTrue((render(out[-1], 0)[extra.mask] == 40).all())   # 그래도 가리기는 한다
            self.assertEqual(tracker.push(frame(3, *both))[-1].state, DETECTED)

    def test_zero_means_no_time_limit(self):
        out = push_all(GapTracker(max_cover=0), [frame(1, person(10, track_id=7))]
                       + [frame(n) for n in range(2, 100)])
        self.assertTrue(hidden(out[-1], 10))

    def test_time_without_camera_does_not_count(self):
        out = push_all(GapTracker(), [frame(1, person(10))] + [frame(n, camera=False) for n in range(2, 60)]
                       + [frame(n) for n in range(60, 90)])
        self.assertTrue(hidden([f for f in out if f.number == 60][0], 10))
        self.assertFalse(hidden(out[-1], 10))

    def test_background_keeps_person_and_releases_empty_room(self):
        tracker = GapTracker(background=room(), max_cover=0)
        out = push_all(tracker, [frame(1, person(10), at=[10])] + [frame(n, at=[10]) for n in range(2, 40)])
        self.assertTrue(hidden(out[-1], 10))        # 놓쳤지만 아직 서 있다
        out = push_all(tracker, [frame(n) for n in range(40, 50)])
        self.assertEqual(out[-1].state, DETECTED)   # 나갔다
        self.assertFalse(hidden(out[-1], 10))

    def test_background_ignores_brightness_change_of_whole_room(self):
        tracker = GapTracker(background=room())
        items = [frame(n, *([person(10)] if n == 1 else [])) for n in range(1, 15)]
        for item in items:
            item.image = item.image - 40
        self.assertEqual(push_all(tracker, items)[-1].state, DETECTED)


class MovedWhileMissing(unittest.TestCase):
    """cover_changes 옵션: 마지막으로 잡힌 프레임과 달라진 곳을 가린다. (사람 자리는 at으로만 표시)"""

    def test_sudden_move_is_covered_without_prediction_or_photo(self):
        out = push_all(GapTracker(cover_changes=True, max_cover=0), [frame(1, person(12), at=[12])]
                       + [frame(n, at=[12 + 12 * (n - 1)]) for n in range(2, 7)])
        for f in out[1:]:
            self.assertEqual(f.state, COVERED)
            self.assertTrue(hidden(f, 12 + 12 * (f.number - 1)))

    def test_person_who_moves_then_stops_stays_covered(self):
        """기준을 바로 앞 프레임으로 바꾸면 실패하는 경우."""
        out = push_all(GapTracker(cover_changes=True, max_cover=0), [frame(1, person(12), at=[12])] + [frame(n, at=[60]) for n in range(2, 60)])
        self.assertTrue(hidden(out[-1], 60))

    def test_photo_does_not_release_while_person_is_elsewhere(self):
        """옛 자리가 비었다고 바로 풀면 안 된다."""
        tracker = GapTracker(background=room(), cover_changes=True, max_cover=0)
        out = push_all(tracker, [frame(1, person(12), at=[12])] + [frame(n, at=[60]) for n in range(2, 60)])
        self.assertTrue(hidden(out[-1], 60))
        out = push_all(tracker, [frame(n) for n in range(60, 70)])
        self.assertEqual(out[-1].state, DETECTED)

    def test_photo_release_ignores_place_of_detected_person(self):
        tracker = GapTracker(background=room(), cover_changes=True, max_cover=0)
        items = [frame(1, person(12), person(80), at=[12, 80])]
        items += [frame(n, person(60), at=[60]) for n in range(2, 30)]
        self.assertFalse(hidden(push_all(tracker, items)[-1], 12))

    def test_whole_screen_brightness_change_is_not_movement(self):
        items = [frame(1, person(12), at=[12])] + [frame(n, at=[12]) for n in range(2, 8)]
        for item in items[1:]:
            item.image = item.image - 40
        out = push_all(GapTracker(cover_changes=True, max_cover=0), items)[-1]
        self.assertTrue(hidden(out, 12))
        self.assertFalse(hidden(out, 60))

    def test_changed_area_is_removed_after_time_limit(self):
        items = [frame(1, person(12), at=[12])] + [frame(n, at=[60]) for n in range(2, 25)]
        self.assertFalse(hidden(push_all(GapTracker(cover_changes=True), items)[-1], 60))

    def test_off_by_default_and_costs_nothing(self):
        items = [frame(1, person(12), at=[12])] + [frame(n, at=[60]) for n in range(2, 8)]
        with mock.patch.object(gap_tracking, "shrink", side_effect=AssertionError("비교하면 안 됨")):
            out = push_all(GapTracker(), items)[-1]
        self.assertTrue(hidden(out, 12))
        self.assertFalse(hidden(out, 60))


class SamePerson(unittest.TestCase):
    def lost(self):
        tracker = GapTracker()
        push_all(tracker, [frame(1, person(10, track_id=1))] + [frame(n) for n in range(2, 8)])
        return tracker

    def test_half_overlap_replaces_old_cover(self):
        out = self.lost().push(frame(8, person(14, track_id=2)))[-1]
        self.assertEqual(out.state, DETECTED)
        self.assertTrue(hidden(out, 14))
        self.assertFalse(hidden(out, 10))

    def test_small_overlap_keeps_both(self):
        out = self.lost().push(frame(8, person(17, track_id=2)))[-1]
        self.assertTrue(hidden(out, 10) and hidden(out, 17))

    def test_small_piece_does_not_release_big_cover(self):
        out = self.lost().push(frame(8, person(10, track_id=2, h=5)))[-1]
        self.assertTrue(hidden(out, 10))

    def test_low_confidence_needs_existing_person(self):
        tracker = GapTracker()
        self.assertFalse(hidden(tracker.push(frame(1, person(60, score=0.15)))[0], 60))
        tracker.push(frame(2, person(10)))
        out = tracker.push(frame(3, person(12, score=0.15)))[0]
        self.assertEqual(out.state, DETECTED)
        self.assertTrue(hidden(out, 12))


class NobodyAndFailures(unittest.TestCase):
    def test_empty_room_is_shown_immediately(self):
        tracker = GapTracker()
        for n in range(1, 10):
            out = tracker.push(frame(n))
            self.assertEqual(len(out), 1)
            self.assertTrue((render(out[0]) == room()).all())

    def test_inference_errors_become_miss_then_hold(self):
        out = push_all(GapTracker(), [frame(1, person(10))] + [frame(n, error=True) for n in range(2, 7)])
        self.assertEqual([f.state for f in out], [DETECTED] + [COVERED] * 3 + [HOLD] * 2)
        self.assertTrue(all(hidden(f, 10) for f in out[1:4]))

    def test_error_without_known_person_never_shows_unchecked_image(self):
        out = GapTracker().push(frame(1, error=True, at=[10]))
        self.assertEqual(out[0].state, HOLD)

    def test_camera_failure_holds_from_first_frame_and_recovers(self):
        tracker = GapTracker()
        out = push_all(tracker, [frame(1, person(10)), frame(2, camera=False), frame(3, person(20))])
        self.assertEqual([f.state for f in out], [DETECTED, HOLD, DETECTED])
        out = push_all(tracker, [frame(n, camera=False) for n in range(4, 30)] + [frame(30, at=[20])])
        self.assertEqual(out[-1].state, COVERED)    # 돌아왔을 때도 그 사람은 계속 가린다
        self.assertTrue(hidden(out[-1], 20))

    def test_hold_uses_last_view_and_black_only_without_it(self):
        item = GapTracker().push(frame(1, camera=False))[0]
        last = np.full((H, W, 3), 77, np.uint8)
        self.assertTrue((render(item, last_view=last) == 77).all())
        self.assertFalse(render(item, blank_shape=(H, W, 3)).any())

    def test_flush_covers_waiting_frames(self):
        tracker = GapTracker()
        push_all(tracker, [frame(1, person(10)), frame(2)])
        out = tracker.flush()
        self.assertEqual(out[0].state, COVERED)
        self.assertTrue(hidden(out[0], 10))

    def test_size_change_keeps_cover(self):
        tracker = GapTracker(max_gap=1)
        push_all(tracker, [frame(1, person(10)), frame(2), frame(3)])
        big = Frame(4, 0.4, np.full((H * 2, W * 2, 3), WALL, np.uint8))
        out = tracker.push(big)[-1]
        self.assertTrue((render(out, 0)[40:80, 20:40] == 40).all())


    def test_weak_fragment_without_id_is_forgotten_after_max_gap(self):
        """번호 없는 약한 조각이 기존 기억을 덮어써도 max_cover까지 남지 않는다."""
        tracker = GapTracker()
        out = push_all(tracker, [frame(1, person(40, track_id=1)), frame(2, person(41, score=0.11))]
                       + [frame(n) for n in range(3, 8)])
        self.assertTrue(hidden(out[4], 41))
        self.assertEqual(tracker.known, [])
        self.assertFalse(hidden(out[-1], 41))

    def test_person_who_passed_behind_someone_leaves_no_ghost(self):
        """앞사람 왼쪽에서 사라져 오른쪽에서 새 번호로 나오면 왼쪽 가림을 바로 지운다."""
        front = lambda: person(40, track_id=1, w=20)
        tracker = GapTracker()
        out = push_all(tracker, [frame(1, front(), person(30, track_id=2))]
                       + [frame(n, front()) for n in range(2, 8)]
                       + [frame(8, front(), person(60, track_id=3))])
        self.assertTrue(hidden(out[-2], 30))
        self.assertFalse(hidden(out[-1], 30))
        self.assertTrue(hidden(out[-1], 60))
        self.assertEqual(len(tracker.known), 2)

    def test_person_covered_by_someone_is_not_painted_after_they_move(self):
        """앞사람에게 덮여 사라졌으면 앞사람이 비킨 뒤 옛 자리를 칠하지 않는다. 기억은 남겨 다시 잇는다."""
        tracker = GapTracker()
        out = push_all(tracker, [frame(1, person(48, track_id=1, w=20), person(38, track_id=2))]
                       + [frame(n, person(36, track_id=1, w=20)) for n in range(2, 6)]
                       + [frame(n, person(10, track_id=1, w=20)) for n in range(6, 9)])
        self.assertFalse(render(out[-1], 0)[20:40, 36:60].min() == 40)
        self.assertEqual(len(tracker.known), 2)

    def test_half_covered_person_missed_by_yolo_stays_painted(self):
        out = push_all(GapTracker(), [frame(1, person(45, track_id=1, w=20), person(35, track_id=2))]
                       + [frame(n, person(40, track_id=1, w=20)) for n in range(2, 8)])
        self.assertTrue(hidden(out[-1], 35))

    def test_newcomer_elsewhere_does_not_release_the_hidden_person(self):
        """앞사람과 떨어진 곳에 나타난 사람은 숨은 사람이 아니므로 가림을 유지한다."""
        front = lambda: person(40, track_id=1, w=20)
        out = push_all(GapTracker(), [frame(1, front(), person(30, track_id=2))]
                       + [frame(n, front()) for n in range(2, 8)]
                       + [frame(8, front(), person(85, track_id=3))])
        self.assertTrue(hidden(out[-1], 30) and hidden(out[-1], 85))

    def test_duplicate_of_front_person_does_not_release_the_hidden_person(self):
        front = lambda: person(40, track_id=1, w=20)
        out = push_all(GapTracker(), [frame(1, front(), person(30, track_id=2))]
                       + [frame(n, front()) for n in range(2, 8)]
                       + [frame(8, front(), person(41, track_id=3, w=12))])
        self.assertTrue(hidden(out[-1], 30))

    def test_just_missed_neighbour_is_not_handed_to_a_newcomer(self):
        """옆에 붙어 선 사람을 한 프레임 놓친 순간 반대편에 새 사람이 나타나도, 놓친 사람의 가림을 넘기지 않는다."""
        a = lambda: person(20, track_id=1, w=20)
        out = push_all(GapTracker(), [frame(n, a(), person(41, track_id=2), at=(20, 30, 41)) for n in (1, 2)]
                       + [frame(n, a(), person(5, track_id=3), at=(5, 20, 30, 41)) for n in range(3, 12)])
        self.assertTrue(all(hidden(f, 41) for f in out))
        self.assertTrue(hidden(out[-1], 5))

    def test_leaving_edges(self):
        from gap_tracking import leaving
        shape = (360, 640)
        track = lambda boxes: [(i / 15, b) for i, b in enumerate(boxes)]   # 15fps로 잡힌 박스 기록
        # 네 가장자리 모두: 점점 얇아지며 그쪽으로 빠져나가면 나간 것 (놓친 지 1초)
        out = {"left": [(0, 100, 120 - 10 * i, 300) for i in range(7)],
               "right": [(520 + 10 * i, 100, 640, 300) for i in range(7)],
               "top": [(200, 0, 400, 120 - 10 * i) for i in range(7)],
               "bottom": [(200, 240 + 10 * i, 400, 360) for i in range(7)]}
        for side, boxes in out.items():
            self.assertTrue(leaving(track(boxes), shape, 0.02, elapsed=1.0), side)
        # 같은 움직임이라도 그 속도로 다 나가기에는 놓친 시간이 짧으면 아직 가린다 (남은 폭 60px, 150px/s → 0.4초)
        self.assertFalse(leaving(track(out["left"]), shape, 0.02, elapsed=0.2))
        # 가장자리에 서 있기만 한 사람: 얇아도 나간 것이 아니다 (예전에는 얇은 조각이면 바로 나간 것으로 봤다)
        self.assertFalse(leaving(track([(0, 100, 40, 400)] * 7), shape, 0.02, elapsed=1.0))
        self.assertFalse(leaving(track([(0, 100, 120, 300)] * 7), shape, 0.02, elapsed=1.0))
        # 안쪽으로 들어오는 사람
        self.assertFalse(leaving(track(out["left"][::-1]), shape, 0.02, elapsed=1.0))
        # 얇아지다가 가장자리에서 멈춰 선 사람 (마지막 절반 구간에서 안 움직임)
        stopped = [(0, 100, 120 - 20 * i, 300) for i in range(4)] + [(0, 100, 60, 300)] * 3
        self.assertFalse(leaving(track(stopped), shape, 0.02, elapsed=1.0))
        # 중간에 크게 커졌다면 나가는 중이 아니다
        bumpy = [(0, 100, 120, 300), (0, 100, 110, 300), (0, 100, 150, 300), (0, 100, 90, 300), (0, 100, 80, 300)]
        self.assertFalse(leaving(track(bumpy), shape, 0.02, elapsed=1.0))
        # 기록이 부족하면(막 나타남) 판단하지 않는다
        self.assertFalse(leaving(track(out["left"][:2]), shape, 0.02, elapsed=1.0))
        # 가장자리에 안 닿은 사람은 해당 없음
        self.assertFalse(leaving(track([(200 - 10 * i, 100, 230 - 20 * i, 300) for i in range(7)]), shape, 0.02,
                                 elapsed=1.0))
        # fps가 달라도 같은 판단: 5fps로 같은 움직임
        slow = [(i / 5, (0, 100, 120 - 30 * i, 300)) for i in range(3)]
        self.assertTrue(leaving(slow, shape, 0.02, elapsed=1.0))

    def test_thin_person_standing_at_edge_stays_covered(self):
        """(가) 화면 끝에서 폭이 그대로인 채(얇게) 서 있다가 놓친 사람은 edge_cover에 풀리지 않고 max_cover까지 가린다."""
        tracker = GapTracker(edge_cover=0.4, max_cover=1.5)
        stand = lambda: person(96, track_id=1, w=4)       # 폭 4 / 높이 20: 예전 규칙의 '얇은 조각'
        push_all(tracker, [frame(n, stand(), at=(96,)) for n in range(1, 9)])
        push_all(tracker, [frame(n, at=(96,)) for n in range(9, 20)])   # 놓친 지 1.1초
        self.assertEqual(len(tracker.known), 1)
        push_all(tracker, [frame(n, at=(96,)) for n in range(20, 25)])  # 1.5초가 지나면 풀린다
        self.assertEqual(len(tracker.known), 0)

    def test_person_thinning_out_of_edge_is_released_early(self):
        """(나) 점점 얇아지며 오른쪽 끝으로 빠져나간 사람은 edge_cover(0.4초) 뒤에 풀린다."""
        tracker = GapTracker(edge_cover=0.4, max_cover=1.5)
        xs = (86, 88, 90, 92, 94, 96)                     # 보이는 폭 10, 10, 10, 8, 6, 4
        push_all(tracker, [frame(n, person(x, track_id=1)) for n, x in enumerate(xs, 1)])
        push_all(tracker, [frame(n) for n in range(7, 10)])   # 놓친 지 0.3초: 아직 가림
        self.assertEqual(len(tracker.known), 1)
        push_all(tracker, [frame(n) for n in range(10, 12)])  # 0.5초
        self.assertEqual(len(tracker.known), 0)

if __name__ == "__main__":
    unittest.main()
