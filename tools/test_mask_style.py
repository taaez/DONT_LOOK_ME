"""src/mask_style.py 설정 입출력 및 마스킹 표현 모드(solid / mosaic) 단위 테스트."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mask_style import (  # noqa: E402
    DEFAULT_CONFIG,
    OUTLINE_BGR,
    apply_mask,
    load_mask_config,
    normalize_config,
    save_mask_config,
)


class MaskStyleTest(unittest.TestCase):
    def test_config_roundtrip_and_clamping(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "mask_config.json"
            # 파일 없을 때는 기본값 반환
            self.assertEqual(load_mask_config(cfg_path), DEFAULT_CONFIG)

            saved = save_mask_config(
                {
                    "mode": "mosaic",
                    "color": [10, 20, 300],
                    "outline": True,
                    "mosaic_block": 100,
                    "dilate": -5,
                },
                cfg_path,
            )
            self.assertEqual(saved, cfg_path)
            loaded = load_mask_config(cfg_path)
            self.assertEqual(loaded["mode"], "mosaic")
            self.assertEqual(loaded["color"], [10, 20, 255])
            self.assertTrue(loaded["outline"])
            self.assertEqual(loaded["mosaic_block"], 48)
            self.assertEqual(normalize_config({"mosaic_block": 8})["mosaic_block"], 16)
            self.assertEqual(DEFAULT_CONFIG["dilate"], 15)
            self.assertNotIn("conf", loaded)
            self.assertEqual(loaded["dilate"], 0)

    def test_corrupt_config_falls_back_to_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "broken.json"
            cfg_path.write_text("{not valid json", encoding="utf-8")
            self.assertEqual(load_mask_config(cfg_path), DEFAULT_CONFIG)
            self.assertEqual(normalize_config({"mode": "invalid"})["mode"], "mosaic")

    def test_solid_mask_preserves_background_and_draws_outline(self):
        frame = np.full((100, 100, 3), 200, dtype=np.uint8)
        union = np.zeros((100, 100), dtype=np.uint8)
        union[20:60, 30:70] = 255

        out = apply_mask(frame, union, mode="solid", color=(10, 20, 30), outline=False)
        self.assertTrue(np.all(out[25:55, 35:65] == (10, 20, 30)))
        self.assertTrue(np.all(out[0:15, 0:15] == 200))

        out_outline = apply_mask(frame, union, mode="solid", color=(10, 20, 30), outline=True)
        # 내부는 단색, 경계에는 OUTLINE_BGR이 찍혀야 한다
        self.assertTrue(np.all(out_outline[35:45, 45:55] == (10, 20, 30)))
        border_pixels = out_outline[20, 30:70]
        self.assertTrue(np.any(np.all(border_pixels == OUTLINE_BGR, axis=1)))

    def test_mosaic_mask_pixelates_only_masked_region(self):
        # 픽셀마다 다른 값의 패턴 이미지 생성
        yy, xx = np.mgrid[0:120, 0:120]
        frame = np.stack([(xx * 2) % 256, (yy * 2) % 256, ((xx + yy) * 3) % 256], axis=-1).astype(np.uint8)
        union = np.zeros((120, 120), dtype=np.uint8)
        union[20:100, 20:100] = 255

        out = apply_mask(frame, union, mode="mosaic", mosaic_block=20)
        # 배경은 원본과 완전히 동일
        self.assertTrue(np.array_equal(out[:15, :15], frame[:15, :15]))
        # 마스크 내부는 원본과 달라지고, 블록 단위 픽셀화로 고유 색상 수가 크게 줄어든다
        self.assertFalse(np.array_equal(out[30:90, 30:90], frame[30:90, 30:90]))
        orig_unique = len(np.unique(frame[20:100, 20:100].reshape(-1, 3), axis=0))
        mosaic_unique = len(np.unique(out[20:100, 20:100].reshape(-1, 3), axis=0))
        self.assertLess(mosaic_unique, orig_unique // 10)

    def test_none_or_empty_mask_returns_unchanged_copy(self):
        frame = np.full((40, 40, 3), 123, dtype=np.uint8)
        out_none = apply_mask(frame, None, mode="mosaic")
        self.assertTrue(np.array_equal(out_none, frame))
        self.assertIsNot(out_none, frame)

        empty = np.zeros((40, 40), dtype=np.uint8)
        out_empty = apply_mask(frame, empty, mode="solid")
        self.assertTrue(np.array_equal(out_empty, frame))


    def test_tracker_render_uses_style_on_dilated_mask(self):
        from gap_tracking import DETECTED, Frame, render
        image = np.full((60, 80, 3), 200, np.uint8)
        mask = np.zeros((60, 80), bool)
        mask[20:40, 30:50] = True
        item = Frame(1, 0.0, image)
        item.masks, item.state = [mask], DETECTED
        gray = render(item, dilate=4)
        styled = render(item, dilate=4, style=lambda img, m: apply_mask(img, m, mode="solid", color=(40, 40, 40)))
        self.assertTrue(np.array_equal(gray, styled))     # 단색 기본은 예전과 같은 결과
        mosaic = render(item, dilate=4, style=lambda img, m: apply_mask(img, m, mode="mosaic", mosaic_block=16))
        self.assertTrue(np.array_equal(mosaic[:10], image[:10]))   # 가림 밖은 그대로


if __name__ == "__main__":
    unittest.main()
