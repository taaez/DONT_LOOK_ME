"""Tapo 홈캠으로 찍은 점 격자 스냅샷 1장에서 디스플레이 사전 역왜곡 맵(.npz)을 자동 생성한다.

사용 절차 (하우징에 Tapo와 5인치 디스플레이를 고정한 뒤 1회 수행):
  1) 정비모드 제어패널에서 [보정 패턴]을 누르거나 아래 명령으로 패턴을 만든다:
       python tools/calibrate_tapo_warp.py --make-pattern runs/dot_pattern.png
  2) Tapo 앱에서 5인치 디스플레이가 찍힌 스냅샷 1장을 저장한다.
  3) 아래 명령으로 역왜곡 맵을 생성한다:
       python tools/calibrate_tapo_warp.py --snapshot tapo.jpg \
         --out /var/lib/dontlookme/warp_map.npz \
         --debug runs/calib_debug.png \
         --preview-pattern runs/prewarped_pattern.png
  4) 제어패널에서 [왜곡 보정]을 켜고 Tapo 화면의 직선을 확인한다.
"""
from __future__ import annotations

import argparse
from collections import deque
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from display_warp import (  # noqa: E402
    PATTERN_COLS,
    PATTERN_ROWS,
    default_warp_path,
    make_dot_pattern,
    save_warp_map,
)


def detect_dots(image_bgr: np.ndarray) -> list[tuple[float, float, float]]:
    """Tapo 스냅샷에서 검은 점들의 (x, y, radius) 목록을 검출한다."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    img_area = float(h * w)

    # 조명 편차를 줄이기 위해 국소 대비를 정규화한다.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm = clahe.apply(gray)

    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 20
    params.maxThreshold = 210
    params.thresholdStep = 12
    params.filterByColor = True
    params.blobColor = 0
    params.filterByArea = True
    params.minArea = max(12.0, img_area * 0.00004)
    params.maxArea = img_area * 0.015
    params.filterByCircularity = True
    params.minCircularity = 0.55
    params.filterByConvexity = True
    params.minConvexity = 0.75
    params.filterByInertia = True
    params.minInertiaRatio = 0.40

    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(norm)
    return [(float(kp.pt[0]), float(kp.pt[1]), float(kp.size * 0.5)) for kp in keypoints]


def _pick_anchor_triplet(dots: list[tuple[float, float, float]]) -> tuple[int, int, int]:
    """가장 큰 기준점 3개에서 (중앙, 오른쪽 +x, 아래 +y) 인덱스를 판별한다."""
    if len(dots) < 12:
        raise ValueError(f"검출된 점이 너무 적습니다({len(dots)}개). 조명 반사를 줄이고 다시 촬영해 주세요.")

    # 크기가 큰 상위 6개 후보 중 서로 가장 가깝게 ㄱ자(직각)를 이루는 3개를 고른다.
    order = sorted(range(len(dots)), key=lambda i: dots[i][2], reverse=True)
    top = order[: min(8, len(order))]
    pts = np.array([[d[0], d[1]] for d in dots], dtype=np.float64)

    # 전체 점들의 최근접 이웃 거리 중앙값 = 대략적인 격자 간격
    dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    med_step = float(np.median(dists.min(axis=1)))

    best = None
    best_score = np.inf
    for c in top[:4]:
        # 중앙점 c에서 0.6~1.6배 격자 거리 안에 있는 큰 점 2개 찾기
        near = [i for i in top if i != c and 0.55 * med_step <= dists[c, i] <= 1.75 * med_step]
        for i in range(len(near)):
            for j in range(i + 1, len(near)):
                a, b = near[i], near[j]
                va = pts[a] - pts[c]
                vb = pts[b] - pts[c]
                na, nb = np.linalg.norm(va), np.linalg.norm(vb)
                if na < 1e-3 or nb < 1e-3:
                    continue
                cos_ang = abs(float(np.dot(va, vb) / (na * nb)))
                # 중앙점이 가장 크고, 두 벡터가 직각(cos≈0)에 가까울수록 점수가 낮음
                size_pen = -(dots[c][2] * 1.5 + dots[a][2] + dots[b][2]) / med_step
                score = cos_ang * 2.0 + size_pen * 0.25
                if score < best_score:
                    best_score = score
                    best = (c, a, b)

    if best is None:
        raise ValueError("중앙 기준점 3개(큰 점)를 찾지 못했습니다. 제어패널의 [보정 패턴]을 사용했는지 확인하세요.")

    c, a, b = best
    va = pts[a] - pts[c]
    vb = pts[b] - pts[c]
    # +x 방향에 더 가까운 쪽을 right, +y 방향에 더 가까운 쪽을 down으로 지정
    if abs(va[0]) >= abs(va[1]) and abs(vb[1]) >= abs(vb[0]):
        right, down = a, b
    elif abs(vb[0]) >= abs(vb[1]) and abs(va[1]) >= abs(va[0]):
        right, down = b, a
    else:
        # 회전이 큰 경우: 외적(va x vb > 0)이 화면 좌표(+x 오른쪽, +y 아래)에서 오른손 법칙
        cross = va[0] * vb[1] - va[1] * vb[0]
        right, down = (a, b) if cross > 0 else (b, a)
    return c, right, down


def match_grid_bfs(
    dots: list[tuple[float, float, float]],
    cols: int = PATTERN_COLS,
    rows: int = PATTERN_ROWS,
) -> dict[tuple[int, int], np.ndarray]:
    """중앙 3개 기준점에서 BFS로 이웃 점을 추적해 (col, row) -> (x_t, y_t) 매핑을 만든다."""
    c_idx, r_idx, d_idx = _pick_anchor_triplet(dots)
    pts = np.array([[d[0], d[1]] for d in dots], dtype=np.float64)

    cx, cy = cols // 2, rows // 2
    grid: dict[tuple[int, int], np.ndarray] = {
        (cx, cy): pts[c_idx],
        (cx + 1, cy): pts[r_idx],
        (cx, cy + 1): pts[d_idx],
    }
    used = {c_idx, r_idx, d_idx}
    vx0 = pts[r_idx] - pts[c_idx]
    vy0 = pts[d_idx] - pts[c_idx]

    q: deque[tuple[int, int]] = deque([(cx, cy), (cx + 1, cy), (cx, cy + 1)])

    def local_step(col: int, row: int, dc: int, dr: int) -> np.ndarray:
        # 직전 반대편 이웃이 있으면 국소 곡률을 반영한 벡터를 쓴다.
        prev = (col - dc, row - dr)
        if prev in grid:
            return grid[(col, row)] - grid[prev]
        if dc != 0:
            for alt_r in (row - 1, row + 1):
                if (col, alt_r) in grid and (col + dc, alt_r) in grid:
                    return grid[(col + dc, alt_r)] - grid[(col, alt_r)]
            return vx0 * dc
        for alt_c in (col - 1, col + 1):
            if (alt_c, row) in grid and (alt_c, row + dr) in grid:
                return grid[(alt_c, row + dr)] - grid[(alt_c, row)]
        return vy0 * dr

    while q:
        col, row = q.popleft()
        cur = grid[(col, row)]
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nc, nr = col + dc, row + dr
            if not (0 <= nc < cols and 0 <= nr < rows) or (nc, nr) in grid:
                continue
            step = local_step(col, row, dc, dr)
            pred = cur + step
            tol = max(8.0, float(np.linalg.norm(step)) * 0.42)
            # 가장 가까운 미사용 점 매칭
            dists = np.linalg.norm(pts - pred, axis=1)
            for idx in used:
                dists[idx] = np.inf
            best_i = int(np.argmin(dists))
            if dists[best_i] <= tol:
                grid[(nc, nr)] = pts[best_i]
                used.add(best_i)
                q.append((nc, nr))

    return grid


def fit_warp_map(
    matched_grid: dict[tuple[int, int], np.ndarray],
    tapo_shape: tuple[int, int],
    *,
    out_width: int = 640,
    out_height: int = 360,
    cols: int = PATTERN_COLS,
    rows: int = PATTERN_ROWS,
    smoothing: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """(디스플레이 점 좌표 -> Tapo 점 좌표) 대응으로 역왜곡 맵(map_x, map_y)을 계산한다.

    Tapo가 디스플레이 픽셀 (x_d, y_d)를 Tapo 화면의 (x_t, y_t)에 찍는다면,
    디스플레이 (x_d, y_d)에 이상적인 원본 영상의 (x_t, y_t) 픽셀을 출력할 때
    Tapo 화면에는 왜곡이 상쇄된 반듯한 원본 영상이 맺힌다.
    """
    if len(matched_grid) < 20:
        raise ValueError(f"격자 매칭 점이 부족합니다({len(matched_grid)}개). 최소 20개 이상 필요합니다.")

    _, disp_pts_grid = make_dot_pattern(out_width, out_height, cols=cols, rows=rows)
    tapo_h, tapo_w = tapo_shape[:2]

    src_disp = []
    dst_ideal = []
    for (c, r), tapo_xy in matched_grid.items():
        src_disp.append(disp_pts_grid[r, c])
        # Tapo 픽셀 좌표를 출력 영상 크기(out_width x out_height) 좌표로 정규화
        u = (tapo_xy[0] / max(1.0, tapo_w - 1.0)) * (out_width - 1.0)
        v = (tapo_xy[1] / max(1.0, tapo_h - 1.0)) * (out_height - 1.0)
        dst_ideal.append((u, v))

    src_arr = np.asarray(src_disp, dtype=np.float64)
    dst_arr = np.asarray(dst_ideal, dtype=np.float64)

    rbf = RBFInterpolator(src_arr, dst_arr, kernel="thin_plate_spline", smoothing=smoothing)

    yy, xx = np.mgrid[0:out_height, 0:out_width]
    query = np.column_stack([xx.ravel().astype(np.float64), yy.ravel().astype(np.float64)])
    mapped = rbf(query).reshape(out_height, out_width, 2)
    map_x = mapped[:, :, 0].astype(np.float32)
    map_y = mapped[:, :, 1].astype(np.float32)
    return map_x, map_y


def draw_debug(image_bgr: np.ndarray, dots: list, matched_grid: dict) -> np.ndarray:
    """검출된 점과 매칭된 격자 좌표를 덧그린 확인용 이미지를 만든다."""
    vis = image_bgr.copy()
    for x, y, r in dots:
        cv2.circle(vis, (int(round(x)), int(round(y))), max(2, int(round(r))), (120, 120, 120), 1)
    for (c, r), xy in matched_grid.items():
        pt = (int(round(xy[0])), int(round(xy[1])))
        cv2.circle(vis, pt, 5, (0, 220, 0), -1)
        if (c + 1, r) in matched_grid:
            p2 = tuple(int(round(v)) for v in matched_grid[(c + 1, r)])
            cv2.line(vis, pt, p2, (0, 200, 255), 1, cv2.LINE_AA)
        if (c, r + 1) in matched_grid:
            p2 = tuple(int(round(v)) for v in matched_grid[(c, r + 1)])
            cv2.line(vis, pt, p2, (0, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(
        vis,
        f"matched={len(matched_grid)} / {PATTERN_COLS * PATTERN_ROWS} dots={len(dots)}",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return vis


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tapo 스냅샷 기반 디스플레이 역왜곡 캘리브레이션 도구")
    p.add_argument("--make-pattern", default=None, help="점 격자 패턴 PNG를 저장하고 종료")
    p.add_argument("--snapshot", default=None, help="Tapo 앱에서 캡처한 점 격자 사진 경로")
    p.add_argument("--out", default=str(default_warp_path()), help="저장할 보정 맵(.npz) 경로")
    p.add_argument("--width", type=int, default=640, help="보정 맵 가로 해상도 (운영모드 출력 기본 640)")
    p.add_argument("--height", type=int, default=360, help="보정 맵 세로 해상도 (운영모드 출력 기본 360)")
    p.add_argument("--smoothing", type=float, default=1.0, help="RBF 곡면 스무딩 (노이즈가 있으면 2~5)")
    p.add_argument("--debug", default=None, help="점 검출·격자 매칭 확인 이미지 저장 경로")
    p.add_argument("--preview-pattern", default=None, help="역왜곡을 적용한 점 격자 미리보기 저장 경로")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.make_pattern:
        pat, _ = make_dot_pattern(1280, 720)
        Path(args.make_pattern).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.make_pattern, pat)
        print(f"점 격자 패턴 저장: {args.make_pattern} (1280x720, {PATTERN_COLS}x{PATTERN_ROWS})")
        return

    if not args.snapshot:
        raise SystemExit("--make-pattern 또는 --snapshot 중 하나를 지정하세요.")

    snap = cv2.imread(args.snapshot)
    if snap is None:
        raise SystemExit(f"스냅샷을 읽을 수 없음: {args.snapshot}")

    dots = detect_dots(snap)
    matched = match_grid_bfs(dots)
    print(f"점 검출: {len(dots)}개, 격자 매칭: {len(matched)}/{PATTERN_COLS * PATTERN_ROWS}개")

    if args.debug:
        Path(args.debug).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.debug, draw_debug(snap, dots, matched))
        print(f"디버그 이미지 저장: {args.debug}")

    map_x, map_y = fit_warp_map(
        matched,
        snap.shape[:2],
        out_width=args.width,
        out_height=args.height,
        smoothing=args.smoothing,
    )
    saved = save_warp_map(
        args.out,
        map_x,
        map_y,
        meta={"matched_dots": len(matched), "tapo_w": snap.shape[1], "tapo_h": snap.shape[0]},
    )
    print(f"역왜곡 보정 맵 저장 완료: {saved} ({args.width}x{args.height})")

    if args.preview_pattern:
        pat, _ = make_dot_pattern(args.width, args.height)
        warped = cv2.remap(pat, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        Path(args.preview_pattern).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.preview_pattern, warped)
        print(f"역왜곡 패턴 미리보기 저장: {args.preview_pattern}")


if __name__ == "__main__":
    main()
