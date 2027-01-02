"""src/display_warp.py 및 tools/calibrate_tapo_warp.py 단위 테스트."""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from calibrate_tapo_warp import detect_dots, fit_warp_map, match_grid_bfs  # noqa: E402
from display_warp import (  # noqa: E402
    DisplayWarper,
    PATTERN_COLS,
    PATTERN_ROWS,
    build_radial_map,
    load_warp_map,
    make_dot_pattern,
    save_warp_map,
)


def _simulate_tapo_barrel(img: np.ndarray, k: float = 0.28) -> np.ndarray:
    """Tapo 광각 렌즈의 볼록(배럴) 왜곡을 시뮬레이션한다."""
    h, w = img.shape[:2]
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    r_max = float(np.hypot(cx, cy))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - cx, yy - cy
    r2 = (dx * dx + dy * dy) / (r_max * r_max)
    # 배럴 왜곡: 출력(Tapo)의 바깥쪽 픽셀이 입력(디스플레이)의 더 바깥쪽에서 샘플링됨
    scale = (1.0 + k * r2) * 0.85
    mx = (cx + dx * scale).astype(np.float32)
    my = (cy + dy * scale).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(10, 10, 10))


class DisplayWarpTest(unittest.TestCase):
    def test_radial_map_creates_pincushion_shape(self):
        w, h = 320, 180
        white = np.full((h, w, 3), 255, dtype=np.uint8)
        mx, my = build_radial_map(w, h, strength=0.45)
        warped = cv2.remap(white, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        # 중앙은 흰색, 상단 중앙 가장자리는 안쪽으로 오목하게 들어가 검은색이어야 한다
        self.assertEqual(int(warped[h // 2, w // 2, 0]), 255)
        self.assertEqual(int(warped[2, w // 2, 0]), 0)
        # 네 모서리 근처는 핀쿠션으로 바깥까지 남아 있어야 한다
        self.assertEqual(int(warped[4, 4, 0]), 255)

    def test_save_load_and_warper_rescale(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "warp_map.npz"
            mx, my = build_radial_map(640, 360, strength=0.35)
            save_warp_map(p, mx, my, meta={"test": 1})
            lx, ly = load_warp_map(p)
            self.assertEqual(lx.shape, (360, 640))
            self.assertEqual(ly.shape, (360, 640))

            warper = DisplayWarper(enabled=True, map_path=p)
            self.assertTrue(warper.active)
            # 다른 해상도(420x236) 프레임이 들어와도 자동 리스케일되어 정상 동작
            sample = np.full((236, 420, 3), 200, dtype=np.uint8)
            out = warper.apply(sample)
            self.assertEqual(out.shape, sample.shape)
            self.assertEqual(int(out[118, 210, 0]), 200)
            self.assertEqual(int(out[1, 210, 0]), 0)

    def test_end_to_end_dot_calibration_cancels_barrel_distortion(self):
        # 1) 1280x720 점 격자를 Tapo 배럴 렌즈로 촬영했다고 시뮬레이션
        pat, _ = make_dot_pattern(1280, 720)
        tapo_snap = _simulate_tapo_barrel(pat, k=0.28)

        # 2) 점 검출 + BFS 격자 매칭 + 역왜곡 맵 피팅
        dots = detect_dots(tapo_snap)
        matched = match_grid_bfs(dots)
        self.assertGreaterEqual(len(matched), int(PATTERN_COLS * PATTERN_ROWS * 0.75))

        mx, my = fit_warp_map(matched, tapo_snap.shape[:2], out_width=640, out_height=360, smoothing=1.0)
        # 3) 역왜곡을 건 패턴을 다시 동일한 Tapo 배럴 렌즈로 촬영
        pat_small, _ = make_dot_pattern(640, 360)
        prewarped = cv2.remap(pat_small, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        prewarped_hd = cv2.resize(prewarped, (1280, 720), interpolation=cv2.INTER_LINEAR)
        tapo_after = _simulate_tapo_barrel(prewarped_hd, k=0.28)

        # 4) 보정 후 Tapo 영상에서 중앙 행의 점들이 일직선에 가까운지 확인
        dots_after = detect_dots(tapo_after)
        matched_after = match_grid_bfs(dots_after)
        self.assertGreaterEqual(len(matched_after), 40)

        mid_row = PATTERN_ROWS // 2
        row_ys_before = [matched[(c, mid_row)][1] for c in range(PATTERN_COLS) if (c, mid_row) in matched]
        row_ys_after = [matched_after[(c, mid_row)][1] for c in range(PATTERN_COLS) if (c, mid_row) in matched_after]
        # 상단/하단 행의 직선도 개선 확인 (중앙보다 2칸 위 행)
        top_row = mid_row - 2
        top_ys_before = [matched[(c, top_row)][1] for c in range(PATTERN_COLS) if (c, top_row) in matched]
        top_ys_after = [matched_after[(c, top_row)][1] for c in range(PATTERN_COLS) if (c, top_row) in matched_after]
        self.assertGreater(len(top_ys_after), 5)
        # 보정 전보다 y 편차(휘어짐)가 확실히 줄어들어야 한다
        self.assertLess(np.std(top_ys_after), np.std(top_ys_before) * 0.35)
        self.assertLess(np.std(row_ys_after), 3.0)


if __name__ == "__main__":
    unittest.main()
