"""Tapo 광각 렌즈의 배럴 왜곡을 상쇄하기 위한 디스플레이 사전 역왜곡(Pre-warping) 모듈.

원리:
- 카메라 촬영 → YOLO 추론 → 트래킹·마스킹은 모두 원본(왜곡 전) 좌표에서 수행한다.
- 5인치 디스플레이에 출력하기 직전에만 cv2.remap()으로 핀쿠션(역왜곡)을 걸어,
  Tapo 홈캠으로 디스플레이를 찍었을 때 직선이 반듯하게 보이도록 만든다.

지원 방식:
1. 캘리브레이션 맵(.npz): tools/calibrate_tapo_warp.py가 Tapo 스냅샷의 점 격자에서
   계산한 고정밀 역매핑(map_x, map_y). 하우징 고정 후 사용.
2. 방사형 핀쿠션 파라미터(strength: 0.0~0.85): 캘리브레이션 전에도 제어패널에서
   강도를 조절하며 즉시 테스트·보정 가능.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:  # 경로 조회 등 설정 전용 호출 시 OpenCV/NumPy 없이도 임포트 가능
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

# 캘리브레이션 점 격자 기본 사양 (15x9, 중앙+오른쪽+아래 비대칭 큰 점 3개)
PATTERN_COLS = 15
PATTERN_ROWS = 9
PATTERN_MARGIN_X = 0.07
PATTERN_MARGIN_Y = 0.09


def default_warp_path() -> Path:
    """보정 맵(.npz) 기본 경로를 반환한다. DLM_WARP_MAP 환경변수가 있으면 우선한다."""
    env_path = os.environ.get("DLM_WARP_MAP", "").strip()
    if env_path:
        return Path(env_path)
    system_path = Path("/var/lib/dontlookme/warp_map.npz")
    if system_path.exists() or system_path.parent.exists():
        return system_path
    return Path.home() / ".config" / "dontlookme" / "warp_map.npz"


def make_dot_pattern(
    width: int = 1280,
    height: int = 720,
    cols: int = PATTERN_COLS,
    rows: int = PATTERN_ROWS,
) -> tuple[np.ndarray, np.ndarray]:
    """Tapo 왜곡 측정용 점 격자 이미지(BGR)와 각 점의 픽셀 좌표(rows, cols, 2)를 반환한다.

    중앙(cx, cy)과 오른쪽(cx+1, cy), 아래(cx, cy+1) 점은 크게 그려
    자동 검출 시 격자 중심과 방향을 유일하게 판별할 수 있게 한다.
    """
    img = np.full((height, width, 3), 242, dtype=np.uint8)
    mx = int(round(width * PATTERN_MARGIN_X))
    my = int(round(height * PATTERN_MARGIN_Y))
    xs = np.linspace(mx, width - 1 - mx, cols)
    ys = np.linspace(my, height - 1 - my, rows)

    step = min((xs[-1] - xs[0]) / max(1, cols - 1), (ys[-1] - ys[0]) / max(1, rows - 1))
    r_small = max(4, int(round(step * 0.19)))
    r_center = max(7, int(round(step * 0.34)))
    r_axis = max(6, int(round(step * 0.28)))

    cx, cy = cols // 2, rows // 2
    points = np.zeros((rows, cols, 2), dtype=np.float32)

    for row_i, y in enumerate(ys):
        for col_i, x in enumerate(xs):
            points[row_i, col_i] = (x, y)
            if col_i == cx and row_i == cy:
                radius = r_center
            elif (col_i == cx + 1 and row_i == cy) or (col_i == cx and row_i == cy + 1):
                radius = r_axis
            else:
                radius = r_small
            cv2.circle(img, (int(round(x)), int(round(y))), radius, (16, 16, 16), -1, cv2.LINE_AA)

    return img, points


def build_radial_map(
    width: int,
    height: int,
    strength: float,
    *,
    zoom: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """디스플레이 출력용 방사형 핀쿠션 역왜곡 맵(map_x, map_y, float32)을 만든다.

    strength > 0 일수록 상하좌우 가장자리 중앙이 안쪽으로 오목하게 들어가며(핀쿠션),
    Tapo 광각 렌즈의 볼록(배럴) 왜곡을 상쇄한다.
    g(r) = r / (1 + strength * r^2) 를 사용하므로 0 <= strength <= 0.85 범위에서
    항상 단조 증가(접힘 없음)이며, 기본 zoom = 1 / (1 + strength)로 네 모서리가
    디스플레이 모서리에 정확히 맞는다.
    """
    s = max(0.0, min(0.85, float(strength)))
    half_w = (width - 1) * 0.5
    half_h = (height - 1) * 0.5
    r_max = float(np.hypot(half_w, half_h)) or 1.0

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = xx - half_w
    dy = yy - half_h
    r_norm_sq = (dx * dx + dy * dy) / (r_max * r_max)

    eff_zoom = (1.0 / (1.0 + s)) if zoom is None else max(0.2, float(zoom))
    scale = 1.0 / ((1.0 + s * r_norm_sq) * eff_zoom)

    map_x = (half_w + dx * scale).astype(np.float32)
    map_y = (half_h + dy * scale).astype(np.float32)
    return map_x, map_y


def save_warp_map(
    path: str | Path,
    map_x: np.ndarray,
    map_y: np.ndarray,
    *,
    meta: dict | None = None,
) -> Path:
    """역왜곡 맵(float32)을 정규화 좌표(0~1)가 아닌 픽셀 좌표와 원본 크기와 함께 .npz로 저장한다."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    h, w = map_x.shape[:2]
    payload = {
        "map_x": map_x.astype(np.float32),
        "map_y": map_y.astype(np.float32),
        "width": np.int32(w),
        "height": np.int32(h),
    }
    if meta:
        for k, v in meta.items():
            payload[f"meta_{k}"] = np.array(v)
    tmp = target.with_name(target.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(target)
    return target


def load_warp_map(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """저장된 .npz 역왜곡 맵을 읽어 (map_x, map_y) float32로 반환한다."""
    with np.load(Path(path), allow_pickle=False) as data:
        return data["map_x"].astype(np.float32), data["map_y"].astype(np.float32)


def _rescale_map(map_x: np.ndarray, map_y: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """저장된 맵의 해상도가 출력 프레임과 다르면 비율에 맞게 안전하게 리사이즈한다."""
    mh, mw = map_x.shape[:2]
    if mw == width and mh == height:
        return map_x, map_y
    sx = (width - 1) / max(1, mw - 1)
    sy = (height - 1) / max(1, mh - 1)
    rx = cv2.resize(map_x, (width, height), interpolation=cv2.INTER_LINEAR) * sx
    ry = cv2.resize(map_y, (width, height), interpolation=cv2.INTER_LINEAR) * sy
    return rx.astype(np.float32), ry.astype(np.float32)


class DisplayWarper:
    """출력 직전 프레임에 역왜곡(cv2.remap)을 빠르게 적용하는 헬퍼.

    map_path에 캘리브레이션 파일(.npz)이 있으면 우선 사용하고,
    없으면 strength(>0) 기반 방사형 핀쿠션 맵을 자동 생성한다.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        map_path: str | Path | None = None,
        strength: float = 0.0,
    ) -> None:
        self.enabled = bool(enabled)
        self.map_path = Path(map_path) if map_path else default_warp_path()
        self.strength = max(0.0, min(0.85, float(strength)))
        self._raw_maps: tuple[np.ndarray, np.ndarray] | None = None
        self._source_kind = "off"
        self._cached_shape: tuple[int, int] | None = None
        self._fast_map1: np.ndarray | None = None
        self._fast_map2: np.ndarray | None = None

        if not self.enabled:
            return
        if self.map_path.is_file():
            try:
                self._raw_maps = load_warp_map(self.map_path)
                self._source_kind = f"file:{self.map_path}"
            except Exception as exc:
                print(f"[경고] 왜곡 보정 맵 로드 실패({self.map_path}): {exc}", flush=True)
        if self._raw_maps is None and self.strength > 0.0:
            self._source_kind = f"radial:{self.strength:.2f}"

    @property
    def active(self) -> bool:
        return self.enabled and self._source_kind != "off"

    @property
    def description(self) -> str:
        return self._source_kind

    def _prepare(self, width: int, height: int) -> None:
        if self._cached_shape == (width, height):
            return
        if self._raw_maps is not None:
            mx, my = _rescale_map(self._raw_maps[0], self._raw_maps[1], width, height)
        else:
            mx, my = build_radial_map(width, height, self.strength)
        # 고정소수점 맵(CV_16SC2)으로 한 번만 변환해 두면 Pi 5에서 remap이 더 빠르다.
        self._fast_map1, self._fast_map2 = cv2.convertMaps(mx, my, cv2.CV_16SC2)
        self._cached_shape = (width, height)

    def apply(self, frame: np.ndarray) -> np.ndarray:
        if not self.active:
            return frame
        h, w = frame.shape[:2]
        self._prepare(w, h)
        return cv2.remap(
            frame,
            self._fast_map1,
            self._fast_map2,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
