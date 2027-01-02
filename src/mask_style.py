"""마스킹 표현 모드(불투명 채우기 / 모자이크) 렌더링과 설정 파일 입출력을 담당한다.

정비모드 제어패널(deploy/dlm_panel.py)이 JSON 설정을 저장하고,
운영모드(src/person_mask_tracking.py, src/person_mask.py)가 시작할 때 같은 설정을 읽어 적용한다.
검출 기준(conf)은 사람이 바꾸지 않도록 설정 파일에 두지 않는다. 각 프로그램의 기본값을 쓴다.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

try:
    import cv2
    import numpy as np
except ImportError:  # 설정 로드/저장만 쓸 때는 OpenCV/NumPy 없이도 동작한다.
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

VALID_MODES = ("solid", "mosaic")
# 모자이크 블록이 작으면 얼굴을 알아볼 수 있어 최소 16px로 둔다 (640px 너비 기준)
MOSAIC_MIN, MOSAIC_MAX = 16, 48

# 색상 프리셋 (이름, BGR 튜플, HEX)
COLOR_PRESETS = [
    ("다크 그레이", (40, 40, 40), "#282828"),
    ("슬레이트 네이비", (59, 41, 30), "#1e293b"),
    ("딥 틸", (74, 78, 19), "#134e4a"),
    ("블랙", (12, 12, 12), "#0c0c0c"),
]

# 외곽선 강조 색 (BGR: #4fe0c0)
OUTLINE_BGR = (192, 224, 79)

DEFAULT_CONFIG: dict[str, Any] = {
    "mode": "mosaic",        # 2027-01-02 단색 채우기 -> 모자이크 (단색은 화면이 답답해 보임)
    "color": [40, 40, 40],   # BGR
    "outline": False,
    "mosaic_block": 18,      # 픽셀 블록 크기 (MOSAIC_MIN~MOSAIC_MAX), 2027-01-02 22 -> 18
    "dilate": 15,            # 2026-12-29 12 -> 18, 2027-01-02 18 -> 15 (최종 운영 설정)
    "warp_enabled": True,    # Tapo 화면 역왜곡 보정 ON/OFF. 2027-01-02 하우징 장착 상태 기준으로 켬
    "warp_strength": 0.35,   # 캘리브레이션 맵 없을 때 방사형 핀쿠션 강도 (0.0~0.85)
}


def default_config_path() -> Path:
    """설정 파일 기본 경로를 반환한다. DLM_MASK_CONFIG 환경변수가 있으면 우선한다."""
    env_path = os.environ.get("DLM_MASK_CONFIG", "").strip()
    if env_path:
        return Path(env_path)
    system_path = Path("/var/lib/dontlookme/mask_config.json")
    if system_path.exists() or system_path.parent.exists():
        return system_path
    return Path.home() / ".config" / "dontlookme" / "mask_config.json"


def normalize_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    """누락되거나 범위를 벗어난 설정값을 안전한 기본값으로 보정한다."""
    cfg = dict(DEFAULT_CONFIG)
    if not isinstance(raw, dict):
        return cfg

    mode = str(raw.get("mode", cfg["mode"])).strip().lower()
    if mode in VALID_MODES:
        cfg["mode"] = mode

    color = raw.get("color")
    if isinstance(color, (list, tuple)) and len(color) == 3:
        try:
            cfg["color"] = [max(0, min(255, int(c))) for c in color]
        except (TypeError, ValueError):
            pass

    if "outline" in raw:
        cfg["outline"] = bool(raw["outline"])

    try:
        block = int(raw.get("mosaic_block", cfg["mosaic_block"]))
        cfg["mosaic_block"] = max(MOSAIC_MIN, min(MOSAIC_MAX, block))
    except (TypeError, ValueError):
        pass

    try:
        dilate = int(raw.get("dilate", cfg["dilate"]))
        cfg["dilate"] = max(0, min(24, dilate))
    except (TypeError, ValueError):
        pass

    if "warp_enabled" in raw:
        cfg["warp_enabled"] = bool(raw["warp_enabled"])

    try:
        ws = float(raw.get("warp_strength", cfg["warp_strength"]))
        cfg["warp_strength"] = round(max(0.0, min(0.85, ws)), 2)
    except (TypeError, ValueError):
        pass

    return cfg


def load_mask_config(path: str | Path | None = None) -> dict[str, Any]:
    """JSON 설정 파일을 읽어 정규화된 dict로 반환한다. 파일이 없거나 손상되면 기본값을 반환한다."""
    target = Path(path) if path else default_config_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return normalize_config(data)
    except (OSError, json.JSONDecodeError, ValueError):
        return dict(DEFAULT_CONFIG)


def save_mask_config(config: dict[str, Any], path: str | Path | None = None) -> Path:
    """정규화된 설정을 임시 파일에 쓴 뒤 원자적으로 교체 저장한다."""
    target = Path(path) if path else default_config_path()
    normalized = normalize_config(config)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(normalized, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def apply_mask(
    frame: np.ndarray,
    union: np.ndarray | None,
    *,
    mode: str = "solid",
    color: tuple[int, int, int] = (40, 40, 40),
    outline: bool = False,
    mosaic_block: int = 22,
    copy_stats=None,
) -> np.ndarray:
    """frame에서 union(>0) 영역에 선택한 마스킹 표현 모드를 적용한 새 프레임을 반환한다."""
    if copy_stats is None:
        out = frame.copy()
    else:
        import time
        start = time.perf_counter_ns()
        out = frame.copy()
        copy_stats["mask_copy_ms"] = (time.perf_counter_ns() - start) / 1e6
        copy_stats["mask_copy_bytes"] = out.nbytes
    if union is None:
        return out

    mask_bool = union > 0
    if not np.any(mask_bool):
        return out

    if mode == "mosaic":
        block = max(4, int(mosaic_block))
        # 사람 영역의 최소 경계 상자(ROI)만 축소/확대해 CPU 부담을 최소화한다.
        ys, xs = np.where(mask_bool)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        roi = frame[y0:y1, x0:x1]
        rh, rw = roi.shape[:2]
        small_w = max(1, (rw + block - 1) // block)
        small_h = max(1, (rh + block - 1) // block)
        small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_AREA)
        pixelated = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
        roi_mask = mask_bool[y0:y1, x0:x1]
        out_roi = out[y0:y1, x0:x1]
        out_roi[roi_mask] = pixelated[roi_mask]
        return out

    # 기본: 불투명 단색 채우기 (solid)
    out[mask_bool] = color
    if outline:
        contours, _ = cv2.findContours(union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, OUTLINE_BGR, 2, cv2.LINE_AA)
    return out
