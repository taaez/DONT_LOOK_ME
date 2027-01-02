"""정비모드 LAN 웹 제어패널 (노트북 브라우저 조작 전용).

랜선이 연결된 정비모드에서만 dlm-panel.service로 실행되며, 랜선을 뽑아
운영모드로 전환되면 dlm-mode.sh가 자동으로 종료한다.
외부 인터넷/CDN 없이 Python 표준 라이브러리(http.server)만으로 동작한다.

접속 예 (랜선 연결된 노트북 브라우저):
    http://dontlookme.local:8080
    http://192.168.50.1:8080
    (또는 SSH 터널: ssh -N -L 8080:127.0.0.1:8080 dontlookme@<파이주소> 후 http://127.0.0.1:8080)

PC에서 로컬 테스트 실행:
    python deploy/dlm_web_panel.py --port 8080
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# 저장소 내부 실행과 /usr/local/lib/dlm 설치 실행 모두에서 src/와 tools/를 찾는다.
_APP_DIR = Path(os.environ.get("DLM_APP_DIR", "/home/dontlookme/DONT_LOOK_ME"))
for _p in (
    Path(__file__).resolve().parent.parent / "src",
    Path(__file__).resolve().parent.parent / "tools",
    _APP_DIR / "src",
    _APP_DIR / "tools",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - 최소 PC 환경에서 UI만 띄울 때 대비
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

from mask_style import (  # noqa: E402
    COLOR_PRESETS,
    DEFAULT_CONFIG,
    MOSAIC_MAX,
    MOSAIC_MIN,
    apply_mask,
    default_config_path,
    load_mask_config,
    save_mask_config,
)
from display_warp import (  # noqa: E402
    DisplayWarper,
    PATTERN_COLS,
    PATTERN_ROWS,
    default_warp_path,
    make_dot_pattern,
    save_warp_map,
)


def _build_preview_scene(width: int = 480, height: int = 270):
    """미리보기용 거실 배경+사람 샘플 이미지와 마스크(0/255)를 생성한다."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    wall_h = int(height * 0.68)
    img[:wall_h, :] = (210, 220, 228)
    img[wall_h:, :] = (90, 128, 168)
    cv2.rectangle(img, (0, wall_h - 4), (width, wall_h + 2), (175, 188, 198), -1)

    cv2.rectangle(img, (28, 28), (128, 124), (242, 224, 198), -1)
    cv2.rectangle(img, (28, 28), (128, 124), (242, 245, 248), 4)
    cv2.line(img, (78, 28), (78, 124), (242, 245, 248), 3)
    cv2.line(img, (28, 76), (128, 76), (242, 245, 248), 3)

    cv2.rectangle(img, (144, 128), (348, 192), (112, 124, 115), -1)
    cv2.rectangle(img, (156, 152), (336, 192), (128, 140, 130), -1)
    cv2.rectangle(img, (166, 136), (202, 164), (92, 156, 212), -1)

    cv2.rectangle(img, (406, 168), (442, 210), (68, 108, 184), -1)
    cv2.circle(img, (424, 150), 22, (74, 118, 64), -1)

    mask = np.zeros((height, width), dtype=np.uint8)
    cx, cy = width // 2, int(height * 0.56)

    cv2.line(img, (cx - 12, cy + 22), (cx - 18, cy + 88), (120, 76, 46), 18, cv2.LINE_AA)
    cv2.line(img, (cx + 12, cy + 22), (cx + 18, cy + 88), (120, 76, 46), 18, cv2.LINE_AA)
    cv2.line(mask, (cx - 12, cy + 22), (cx - 18, cy + 88), 255, 20)
    cv2.line(mask, (cx + 12, cy + 22), (cx + 18, cy + 88), 255, 20)

    cv2.rectangle(img, (cx - 25, cy - 30), (cx + 25, cy + 30), (78, 86, 216), -1)
    cv2.rectangle(mask, (cx - 26, cy - 31), (cx + 26, cy + 31), 255, -1)

    cv2.line(img, (cx - 23, cy - 18), (cx - 39, cy + 20), (68, 74, 198), 14, cv2.LINE_AA)
    cv2.line(img, (cx + 23, cy - 18), (cx + 48, cy - 48), (68, 74, 198), 14, cv2.LINE_AA)
    cv2.line(mask, (cx - 23, cy - 18), (cx - 39, cy + 20), 255, 16)
    cv2.line(mask, (cx + 23, cy - 18), (cx + 48, cy - 48), 255, 16)

    cv2.circle(img, (cx, cy - 55), 21, (155, 194, 240), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy - 59), (22, 17), 0, 180, 360, (24, 30, 38), -1, cv2.LINE_AA)
    cv2.circle(mask, (cx, cy - 55), 22, 255, -1)
    return img, mask


def _read_system_status() -> dict[str, str]:
    """라즈베리파이(또는 PC)의 온도·디스크·무선·호스트 상태를 읽기 전용으로 조회한다."""
    status = {
        "hostname": socket.gethostname(),
        "platform": platform.system(),
        "temp": "-",
        "disk": "-",
        "wireless": "확인 불가",
    }

    temp_path = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        raw = temp_path.read_text(encoding="utf-8").strip()
        status["temp"] = f"{int(raw) / 1000.0:.1f} °C"
    except OSError:
        status["temp"] = "N/A (PC)"

    try:
        usage = shutil.disk_usage("/")
        free_gb = usage.free / (1024 ** 3)
        total_gb = usage.total / (1024 ** 3)
        status["disk"] = f"{free_gb:.1f} / {total_gb:.0f} GB 여유"
    except OSError:
        pass

    if Path("/sys/class/net").is_dir():
        has_wifi = bool(list(Path("/sys/class/ieee80211").glob("*"))) if Path("/sys/class/ieee80211").is_dir() else False
        has_bt = bool(list(Path("/sys/class/bluetooth").glob("hci*"))) if Path("/sys/class/bluetooth").is_dir() else False
        if not has_wifi and not has_bt:
            status["wireless"] = "Wi-Fi·BT 차단됨"
        else:
            parts = []
            if has_wifi:
                parts.append("Wi-Fi 켜짐")
            if has_bt:
                parts.append("BT 켜짐")
            status["wireless"] = " · ".join(parts)
    else:
        status["wireless"] = "N/A (PC)"

    return status


def _run_pattern_window() -> None:
    """Pi 5인치 디스플레이(DISPLAY=:0)에 15x9 점 격자 보정 패턴을 전체화면으로 띄운다."""
    if cv2 is None:
        raise SystemExit("OpenCV가 설치되어 있지 않습니다.")
    pat, _ = make_dot_pattern(1280, 720)
    win = "DONT LOOK ME calibration pattern"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    stop = False

    def _on_sig(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    try:
        while not stop:
            cv2.imshow(win, pat)
            key = cv2.waitKey(100) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cv2.destroyAllWindows()


class PanelContext:
    """웹 요청 간 공유되는 설정·미리보기·5인치 패턴 프로세스 상태를 관리한다."""

    def __init__(self, config_path: Path, warp_path: Path) -> None:
        self.config_path = config_path
        self.warp_path = warp_path
        self.lock = threading.Lock()
        self.scene = _build_preview_scene() if cv2 is not None and np is not None else None
        self._pattern_proc: subprocess.Popen | None = None
        self.last_calib_debug_png: bytes | None = None
        self.last_calib_preview_png: bytes | None = None

    def get_config(self) -> dict[str, Any]:
        with self.lock:
            return load_mask_config(self.config_path)

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            cur = load_mask_config(self.config_path)
            cur.update(patch)
            save_mask_config(cur, self.config_path)
            return load_mask_config(self.config_path)

    def reset_config(self) -> dict[str, Any]:
        with self.lock:
            save_mask_config(dict(DEFAULT_CONFIG), self.config_path)
            return load_mask_config(self.config_path)

    def pattern_active(self) -> bool:
        with self.lock:
            if self._pattern_proc is None:
                return False
            if self._pattern_proc.poll() is not None:
                self._pattern_proc = None
                return False
            return True

    def set_pattern(self, show: bool) -> dict[str, Any]:
        with self.lock:
            if not show:
                self._stop_pattern_locked()
                return {"pattern_active": False, "message": "5인치 보정 패턴을 닫았습니다."}
            if self._pattern_proc is not None and self._pattern_proc.poll() is None:
                return {"pattern_active": True, "message": "이미 5인치 화면에 보정 패턴이 표시 중입니다."}
            if cv2 is None:
                return {"pattern_active": False, "error": "OpenCV가 없어 보정 패턴을 띄울 수 없습니다."}
            env = dict(os.environ)
            env.setdefault("DISPLAY", ":0")
            self._pattern_proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--show-pattern"],
                env=env,
            )
            return {"pattern_active": True, "message": "5인치 디스플레이에 15×9 점 격자 패턴을 띄웠습니다."}

    def _stop_pattern_locked(self) -> None:
        if self._pattern_proc is not None:
            if self._pattern_proc.poll() is None:
                self._pattern_proc.terminate()
                try:
                    self._pattern_proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._pattern_proc.kill()
            self._pattern_proc = None

    def close(self) -> None:
        with self.lock:
            self._stop_pattern_locked()

    def render_preview_png(self) -> bytes | None:
        if self.scene is None or cv2 is None:
            return None
        cfg = self.get_config()
        scene_bgr, scene_mask = self.scene
        dil = max(0, int(cfg["dilate"]) // 2)
        mask = scene_mask
        if dil > 0:
            k = 2 * dil + 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        rendered = apply_mask(
            scene_bgr,
            mask,
            mode=cfg["mode"],
            color=tuple(int(c) for c in cfg["color"]),
            outline=bool(cfg["outline"]),
            mosaic_block=int(cfg["mosaic_block"]),
        )
        if bool(cfg.get("warp_enabled", False)):
            warper = DisplayWarper(
                enabled=True,
                map_path=self.warp_path,
                strength=float(cfg.get("warp_strength", 0.35)),
            )
            rendered = warper.apply(rendered)
        ok, buf = cv2.imencode(".png", rendered)
        return buf.tobytes() if ok else None

    def calibrate_from_image_bytes(self, raw_bytes: bytes) -> dict[str, Any]:
        if cv2 is None or np is None:
            return {"ok": False, "error": "OpenCV/NumPy가 설치되지 않은 환경입니다."}
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        snap = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if snap is None:
            return {"ok": False, "error": "이미지 파일(JPG/PNG)을 해석할 수 없습니다."}

        from calibrate_tapo_warp import detect_dots, draw_debug, fit_warp_map, match_grid_bfs

        try:
            dots = detect_dots(snap)
            matched = match_grid_bfs(dots)
            map_x, map_y = fit_warp_map(matched, snap.shape[:2], out_width=640, out_height=360, smoothing=1.0)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

        with self.lock:
            save_warp_map(
                self.warp_path,
                map_x,
                map_y,
                meta={"matched_dots": len(matched), "tapo_w": snap.shape[1], "tapo_h": snap.shape[0]},
            )
            cur = load_mask_config(self.config_path)
            cur["warp_enabled"] = True
            save_mask_config(cur, self.config_path)

            dbg = draw_debug(snap, dots, matched)
            ok1, b1 = cv2.imencode(".png", dbg)
            self.last_calib_debug_png = b1.tobytes() if ok1 else None

            pat, _ = make_dot_pattern(640, 360)
            warped = cv2.remap(pat, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            ok2, b2 = cv2.imencode(".png", warped)
            self.last_calib_preview_png = b2.tobytes() if ok2 else None

        return {
            "ok": True,
            "detected_dots": len(dots),
            "matched_dots": len(matched),
            "total_dots": PATTERN_COLS * PATTERN_ROWS,
            "warp_path": str(self.warp_path),
        }

    def delete_warp_map(self) -> dict[str, Any]:
        with self.lock:
            removed = False
            if self.warp_path.is_file():
                self.warp_path.unlink()
                removed = True
            self.last_calib_debug_png = None
            self.last_calib_preview_png = None
            return {"ok": True, "removed": removed}

    def state_payload(self) -> dict[str, Any]:
        cfg = self.get_config()
        has_warp_map = self.warp_path.is_file()
        return {
            "config": cfg,
            "status": _read_system_status(),
            "has_warp_map": has_warp_map,
            "warp_path": str(self.warp_path),
            "config_path": str(self.config_path),
            "pattern_active": self.pattern_active(),
            "has_calib_debug": self.last_calib_debug_png is not None,
            "presets": [
                {"name": name, "bgr": list(bgr), "hex": hx}
                for name, bgr, hx in COLOR_PRESETS
            ],
            "limits": {"mosaic_min": MOSAIC_MIN, "mosaic_max": MOSAIC_MAX},
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>DONT LOOK ME 웹 제어패널</title>
<style>
  :root {
    --bg: #000000;
    --surface: #1c1c1e;
    --surface-2: #242426;
    --hairline: rgba(255, 255, 255, 0.08);
    --fg: #ffffff;
    --muted: #8e8e93;
    --blue: #3b9eff;
    --blue-soft: #0e2238;
    --blue-pill: #152940;
    --navy-card: #1d3563;
    --sand-card: #e3dcbd;
    --sand-fg: #1c1c1e;
    --danger: #ff453a;
    --danger-soft: #2c1416;
    --success: #30d158;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; -webkit-tap-highlight-color: transparent; }
  html, body {
    background: var(--bg);
    color: var(--fg);
    font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans CJK KR", system-ui, sans-serif;
    line-height: 1.45;
    min-height: 100vh;
    word-break: keep-all;
    -webkit-font-smoothing: antialiased;
  }

  .app {
    max-width: 920px;
    margin: 0 auto;
    padding: 18px 20px 108px;
  }

  /* ---- Top Bar (Tapo style) ---- */
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 16px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand h1 {
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.4px;
  }
  .status-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--blue-soft);
    color: var(--blue);
    font-size: 12px;
    font-weight: 700;
    padding: 5px 11px;
    border-radius: 999px;
  }
  .status-chip.offline {
    background: var(--danger-soft);
    color: #ff8a80;
  }
  .status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
  }
  .icon-btn {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: transparent;
    border: 1.5px solid rgba(255,255,255,0.22);
    color: var(--fg);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }
  .icon-btn:hover { background: var(--surface); border-color: rgba(255,255,255,0.45); }

  /* ---- Top Underline Tabs (Tapo style) ---- */
  .top-tabs {
    display: flex;
    align-items: center;
    gap: 26px;
    margin-bottom: 22px;
    border-bottom: 1px solid var(--hairline);
  }
  .top-tab {
    position: relative;
    background: none;
    border: none;
    color: var(--muted);
    font-size: 15px;
    font-weight: 700;
    padding: 10px 2px 12px;
    cursor: pointer;
    font-family: inherit;
    transition: color 0.15s;
  }
  .top-tab:hover { color: #d1d1d6; }
  .top-tab.active { color: var(--fg); }
  .top-tab.active::after {
    content: "";
    position: absolute;
    left: 0; right: 0; bottom: -1px;
    height: 3px;
    border-radius: 3px;
    background: var(--blue);
  }

  .section-label {
    font-size: 13px;
    font-weight: 600;
    color: var(--muted);
    margin: 20px 0 10px 2px;
  }
  .section-label:first-child { margin-top: 0; }

  /* ---- Grid & Cards ---- */
  .split-grid {
    display: grid;
    grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr);
    gap: 16px;
    align-items: start;
  }
  @media (max-width: 780px) {
    .split-grid { grid-template-columns: 1fr; }
  }

  .card {
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 20px;
    padding: 18px;
  }

  /* Preview Card */
  .preview-wrap {
    position: relative;
    background: #0c0c0e;
    border-radius: 16px;
    overflow: hidden;
    aspect-ratio: 16 / 9;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 1px solid var(--hairline);
  }
  .preview-wrap img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }
  .preview-badge {
    position: absolute;
    top: 10px;
    left: 10px;
    background: rgba(0, 0, 0, 0.72);
    backdrop-filter: blur(8px);
    color: var(--fg);
    font-size: 11px;
    font-weight: 700;
    padding: 5px 10px;
    border-radius: 999px;
    border: 1px solid rgba(255,255,255,0.1);
  }
  .preview-caption {
    margin-top: 12px;
    font-size: 12px;
    color: var(--muted);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  /* Illustrated Mode Cards (Tapo Smart Shortcut style) */
  .mode-cards {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }
  .mode-card {
    position: relative;
    background: var(--surface);
    border: 2px solid transparent;
    border-radius: 20px;
    overflow: hidden;
    text-align: left;
    cursor: pointer;
    font-family: inherit;
    color: var(--fg);
    transition: transform 0.12s ease, border-color 0.15s ease, box-shadow 0.15s ease;
  }
  .mode-card:hover { transform: translateY(-2px); }
  .mode-card.active {
    border-color: var(--blue);
    box-shadow: 0 0 0 3px rgba(59, 158, 255, 0.18);
  }
  .mode-art {
    height: 112px;
    display: flex;
    align-items: flex-end;
    justify-content: center;
    overflow: hidden;
    position: relative;
  }
  .mode-art.art-solid { background: linear-gradient(180deg, #16263f 0%, #1d3252 100%); }
  .mode-art.art-mosaic { background: linear-gradient(180deg, #ded7ba 0%, #cfc6a2 100%); }
  .mode-check {
    position: absolute;
    top: 10px;
    right: 10px;
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: var(--blue);
    color: #fff;
    display: none;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    font-weight: 800;
  }
  .mode-card.active .mode-check { display: flex; }
  .mode-body {
    padding: 14px 15px 16px;
  }
  .mode-body strong {
    display: block;
    font-size: 15px;
    font-weight: 800;
    margin-bottom: 4px;
  }
  .mode-body span {
    display: block;
    font-size: 12px;
    color: var(--muted);
    line-height: 1.4;
  }

  /* Grouped Settings List (iOS / Tapo style) */
  .list-card {
    background: var(--surface);
    border: 1px solid var(--hairline);
    border-radius: 20px;
    overflow: hidden;
  }
  .list-row {
    padding: 15px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
    border-bottom: 1px solid var(--hairline);
  }
  .list-row:last-child { border-bottom: none; }
  .row-meta { min-width: 110px; }
  .row-meta strong { display: block; font-size: 14px; font-weight: 700; }
  .row-meta span { display: block; font-size: 12px; color: var(--muted); margin-top: 2px; }

  /* Color Dots */
  .swatches {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .swatch {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: var(--surface-2);
    border: 1.5px solid var(--hairline);
    border-radius: 999px;
    padding: 6px 12px 6px 8px;
    color: #d1d1d6;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    font-family: inherit;
    transition: border-color 0.15s, background 0.15s;
  }
  .swatch .dot-c {
    width: 16px;
    height: 16px;
    border-radius: 50%;
    border: 1px solid rgba(255,255,255,0.25);
  }
  .swatch.active {
    border-color: var(--blue);
    background: var(--blue-soft);
    color: var(--fg);
  }

  /* iOS / Tapo Toggle Switch */
  .switch {
    position: relative;
    width: 50px;
    height: 30px;
    border-radius: 999px;
    background: #3a3a3c;
    border: none;
    cursor: pointer;
    transition: background 0.18s ease;
    flex-shrink: 0;
  }
  .switch::after {
    content: "";
    position: absolute;
    top: 3px;
    left: 3px;
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: #ffffff;
    box-shadow: 0 2px 6px rgba(0,0,0,0.35);
    transition: transform 0.18s ease;
  }
  .switch.on { background: var(--blue); }
  .switch.on::after { transform: translateX(20px); }

  /* Slider + Circular Stepper */
  .ctrl-line {
    display: flex;
    align-items: center;
    gap: 10px;
    flex: 1;
    min-width: 200px;
  }
  .round-btn {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: var(--surface-2);
    border: 1px solid var(--hairline);
    color: var(--fg);
    font-size: 16px;
    font-weight: 700;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .round-btn:hover { background: #323236; }
  .mono-val {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 14px;
    font-weight: 700;
    color: var(--blue);
    min-width: 54px;
    text-align: right;
  }
  input[type="range"] {
    -webkit-appearance: none;
    appearance: none;
    flex: 1;
    height: 5px;
    border-radius: 999px;
    background: #3a3a3c;
    outline: none;
    cursor: pointer;
  }
  input[type="range"]::-webkit-slider-thumb {
    -webkit-appearance: none;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: #ffffff;
    border: 2px solid var(--blue);
    box-shadow: 0 2px 6px rgba(0,0,0,0.4);
  }

  /* Tapo Pill Buttons (like "장치 추가") */
  .pill-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    background: var(--blue-soft);
    color: var(--blue);
    border: none;
    border-radius: 999px;
    padding: 12px 22px;
    font-size: 14px;
    font-weight: 700;
    cursor: pointer;
    font-family: inherit;
    transition: filter 0.15s, transform 0.1s;
  }
  .pill-btn:hover { filter: brightness(1.18); }
  .pill-btn:active { transform: scale(0.98); }
  .pill-btn.solid-blue { background: var(--blue); color: #ffffff; }
  .pill-btn.dark-pill { background: #1c1c1e; color: #ffffff; }
  .pill-btn.subtle { background: var(--surface-2); color: var(--fg); }
  .pill-btn.danger { background: var(--danger-soft); color: #ff8a80; }
  .pill-btn.danger.armed { background: var(--danger); color: #ffffff; }
  .pill-btn.warn.armed { background: #ff9f0a; color: #000000; }

  /* Feature Banners (Tapo Navy & Sand cards) */
  .banner-navy {
    background: linear-gradient(135deg, #1b3461 0%, #15284c 100%);
    border-radius: 22px;
    padding: 20px 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 14px;
  }
  .banner-navy h3 { font-size: 18px; font-weight: 800; margin-bottom: 4px; }
  .banner-navy p { font-size: 13px; color: rgba(255,255,255,0.72); }

  .banner-sand {
    background: var(--sand-card);
    color: var(--sand-fg);
    border-radius: 22px;
    padding: 20px 22px;
    margin-top: 14px;
  }
  .banner-sand h3 { font-size: 17px; font-weight: 800; margin-bottom: 4px; }
  .banner-sand p { font-size: 13px; color: rgba(28,28,30,0.72); margin-bottom: 14px; }
  .sand-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .file-label {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(28,28,30,0.1);
    color: var(--sand-fg);
    border-radius: 999px;
    padding: 10px 16px;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
  }
  .file-label input { display: none; }

  .calib-imgs {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: 12px;
  }
  .calib-imgs img {
    width: 100%;
    border-radius: 12px;
    border: 1px solid rgba(28,28,30,0.15);
  }

  /* Device Hero (like Tapo empty/device screen) */
  .hero-box {
    text-align: center;
    padding: 26px 16px 20px;
  }
  .hero-box h2 { font-size: 20px; font-weight: 800; margin: 14px 0 6px; }
  .hero-box p { font-size: 13px; color: var(--muted); max-width: 380px; margin: 0 auto 18px; }
  .hero-actions { display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; }

  /* Floating Bottom Pill Nav (signature Tapo iOS style) */
  .bottom-nav-wrap {
    position: fixed;
    left: 0; right: 0; bottom: 18px;
    display: flex;
    justify-content: center;
    pointer-events: none;
    z-index: 40;
  }
  .bottom-nav {
    pointer-events: auto;
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 6px;
    background: rgba(28, 28, 30, 0.88);
    backdrop-filter: blur(22px);
    -webkit-backdrop-filter: blur(22px);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 999px;
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.7);
  }
  .nav-item {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 3px;
    min-width: 82px;
    padding: 7px 16px;
    border-radius: 999px;
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 11px;
    font-weight: 700;
    cursor: pointer;
    font-family: inherit;
    transition: background 0.15s, color 0.15s;
  }
  .nav-item svg { width: 20px; height: 20px; }
  .nav-item.active {
    background: var(--blue-pill);
    color: var(--blue);
  }

  /* Toast */
  #toast {
    position: fixed;
    left: 50%;
    bottom: 92px;
    transform: translateX(-50%);
    background: rgba(28, 28, 30, 0.96);
    border: 1px solid rgba(59, 158, 255, 0.4);
    color: var(--fg);
    padding: 10px 20px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
    box-shadow: 0 10px 28px rgba(0,0,0,0.6);
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.18s;
    z-index: 50;
  }
  #toast.show { opacity: 1; }
  #toast.err { border-color: rgba(255, 69, 58, 0.6); color: #ff8a80; }

  .hidden { display: none !important; }
</style>
</head>
<body>
  <div class="app">
    <!-- 상단 바 -->
    <header class="topbar">
      <div class="brand">
        <h1>DONT LOOK ME</h1>
        <span id="conn-chip" class="status-chip">
          <span class="status-dot"></span>
          <span id="conn-text">연결 중...</span>
        </span>
      </div>
      <button class="icon-btn" title="기본값으로 복원" onclick="resetConfig()" aria-label="기본값 복원">
        <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>
        </svg>
      </button>
    </header>

    <!-- 상단 탭 -->
    <nav class="top-tabs" aria-label="제어 탭">
      <button class="top-tab active" data-tab="mask" onclick="switchTab('mask')">마스킹</button>
      <button class="top-tab" data-tab="warp" onclick="switchTab('warp')">왜곡 보정</button>
      <button class="top-tab" data-tab="device" onclick="switchTab('device')">장치 상태</button>
    </nav>

    <!-- ================= 탭 1: 마스킹 ================= -->
    <section id="tab-mask" class="tab-panel">
      <div class="split-grid">
        <div>
          <div class="section-label">표현 모드 선택</div>
          <div class="mode-cards">
            <!-- 불투명 채우기 카드 -->
            <button id="btn-solid" class="mode-card" onclick="setMode('solid')">
              <div class="mode-art art-solid">
                <span class="mode-check">✓</span>
                <svg viewBox="0 0 180 110" width="180" height="110" aria-hidden="true">
                  <rect x="18" y="18" width="46" height="54" rx="6" fill="#2b4b7a"/>
                  <circle cx="48" cy="34" r="7" fill="#f7e07e"/>
                  <rect x="0" y="92" width="180" height="18" fill="#101a2b"/>
                  <circle cx="110" cy="40" r="14" fill="#111318" stroke="#4fe0c0" stroke-width="2"/>
                  <path d="M84 94c0-18 11-30 26-30s26 12 26 30z" fill="#111318" stroke="#4fe0c0" stroke-width="2"/>
                </svg>
              </div>
              <div class="mode-body">
                <strong>불투명 채우기</strong>
                <span>얼굴·옷 색까지 완전히 가립니다</span>
              </div>
            </button>

            <!-- 모자이크 카드 -->
            <button id="btn-mosaic" class="mode-card" onclick="setMode('mosaic')">
              <div class="mode-art art-mosaic">
                <span class="mode-check">✓</span>
                <svg viewBox="0 0 180 110" width="180" height="110" aria-hidden="true">
                  <rect x="20" y="20" width="42" height="72" rx="4" fill="#f4efe0"/>
                  <rect x="0" y="92" width="180" height="18" fill="#bfb593"/>
                  <!-- 픽셀화된 사람 실루엣 -->
                  <rect x="98" y="24" width="12" height="12" fill="#3a332a"/>
                  <rect x="110" y="24" width="12" height="12" fill="#52463a"/>
                  <rect x="98" y="36" width="12" height="12" fill="#d9a57c"/>
                  <rect x="110" y="36" width="12" height="12" fill="#c7926b"/>
                  <rect x="86" y="48" width="12" height="12" fill="#c75d52"/>
                  <rect x="98" y="48" width="12" height="12" fill="#df6e62"/>
                  <rect x="110" y="48" width="12" height="12" fill="#b85046"/>
                  <rect x="122" y="48" width="12" height="12" fill="#d16458"/>
                  <rect x="92" y="60" width="12" height="12" fill="#df6e62"/>
                  <rect x="104" y="60" width="12" height="12" fill="#c75d52"/>
                  <rect x="116" y="60" width="12" height="12" fill="#b85046"/>
                  <rect x="92" y="72" width="12" height="20" fill="#3b5b85"/>
                  <rect x="116" y="72" width="12" height="20" fill="#2e496e"/>
                </svg>
              </div>
              <div class="mode-body">
                <strong>모자이크</strong>
                <span>사람 영역만 픽셀 블록으로 가립니다</span>
              </div>
            </button>
          </div>

          <div class="section-label">세부 설정</div>
          <div class="list-card">
            <!-- Solid 옵션 -->
            <div id="solid-color-row" class="list-row">
              <div class="row-meta">
                <strong>가림 색상</strong>
                <span>불투명 마스크 색상</span>
              </div>
              <div id="swatches" class="swatches"></div>
            </div>
            <div id="solid-outline-row" class="list-row">
              <div class="row-meta">
                <strong>윤곽선 강조</strong>
                <span>어두운 배경에서 움직임 파악</span>
              </div>
              <button id="btn-outline" class="switch" onclick="toggleOutline()" aria-label="윤곽선 강조"></button>
            </div>

            <!-- Mosaic 옵션 -->
            <div id="mosaic-block-row" class="list-row hidden">
              <div class="row-meta">
                <strong>블록 크기</strong>
                <span>클수록 강하게 가림</span>
              </div>
              <div class="ctrl-line">
                <button class="round-btn" onclick="stepMosaic(-4)">−</button>
                <input id="rng-block" type="range" min="16" max="48" step="2" oninput="setMosaic(this.value)" />
                <button class="round-btn" onclick="stepMosaic(4)">+</button>
                <span id="val-block" class="mono-val">22 px</span>
              </div>
            </div>

            <!-- 공통 Dilate -->
            <div class="list-row">
              <div class="row-meta">
                <strong>마스크 확장</strong>
                <span>경계 여유 픽셀 (dilate)</span>
              </div>
              <div class="ctrl-line">
                <button class="round-btn" onclick="stepDilate(-2)">−</button>
                <input id="rng-dilate" type="range" min="0" max="24" step="2" oninput="setDilate(this.value)" />
                <button class="round-btn" onclick="stepDilate(2)">+</button>
                <span id="val-dilate" class="mono-val">12 px</span>
              </div>
            </div>
          </div>
        </div>

        <!-- 우측: 실시간 미리보기 -->
        <div>
          <div class="section-label">실시간 효과 미리보기</div>
          <div class="card">
            <div class="preview-wrap">
              <span id="preview-badge" class="preview-badge">불투명 채우기</span>
              <img id="preview-img" alt="마스킹 효과 미리보기"
                onerror="this.style.display='none';document.getElementById('preview-fallback').classList.remove('hidden');"
                onload="this.style.display='block';document.getElementById('preview-fallback').classList.add('hidden');" />
              <div id="preview-fallback" class="hidden" style="color:#8e8e93;font-size:13px;padding:20px;text-align:center">
                실시간 미리보기는 라즈베리파이 환경에서 표시됩니다.
              </div>
            </div>
            <div class="preview-caption">
              <span>변경 즉시 자동 저장</span>
              <span>랜선 해제 시 운영모드 적용</span>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- ================= 탭 2: 왜곡 보정 ================= -->
    <section id="tab-warp" class="tab-panel hidden">
      <div class="banner-navy">
        <div>
          <h3>Tapo 화면 역왜곡 보정</h3>
          <p id="warp-badge">Tapo 광각 렌즈의 굴곡을 상쇄하도록 5인치 출력을 미리 보정합니다.</p>
        </div>
        <button id="btn-warp" class="switch" onclick="toggleWarp()" aria-label="왜곡 보정 켜기/끄기"></button>
      </div>

      <div class="split-grid">
        <div class="list-card">
          <div class="list-row">
            <div class="row-meta">
              <strong>핀쿠션 강도</strong>
              <span>보정맵 없을 때 즉시 조절</span>
            </div>
            <div class="ctrl-line">
              <button class="round-btn" onclick="stepWarp(-0.05)">−</button>
              <input id="rng-warp" type="range" min="0" max="0.85" step="0.01" oninput="setWarp(this.value)" />
              <button class="round-btn" onclick="stepWarp(0.05)">+</button>
              <span id="val-warp" class="mono-val">0.35</span>
            </div>
          </div>
          <div class="list-row">
            <div class="row-meta">
              <strong>정밀 보정맵 상태</strong>
              <span id="warp-map-note">저장된 보정맵 없음</span>
            </div>
            <button id="btn-del-map" class="pill-btn danger hidden" onclick="deleteWarpMap()">보정맵 삭제</button>
          </div>
        </div>

        <div class="card">
          <div class="preview-wrap">
            <span class="preview-badge">역왜곡 미리보기</span>
            <img id="preview-img-warp" alt="역왜곡 미리보기"
              onerror="this.style.display='none';" onload="this.style.display='block';" />
          </div>
        </div>
      </div>

      <div class="banner-sand">
        <h3>하우징 고정 후 1회 정밀 캘리브레이션</h3>
        <p>1) 5인치 디스플레이에 점 격자를 띄우고 → 2) Tapo 앱에서 스냅샷 1장을 찍어 올리면 자동으로 보정맵을 생성합니다.</p>
        <div class="sand-actions">
          <button id="btn-pattern" class="pill-btn dark-pill" onclick="togglePattern()">5인치 화면에 보정 패턴 띄우기</button>
          <label class="file-label">
            <span id="file-label-text">Tapo 스냅샷 선택</span>
            <input id="file-snap" type="file" accept="image/*" onchange="onFilePick(this)" />
          </label>
          <button class="pill-btn solid-blue" onclick="uploadSnapshot()">보정맵 자동 생성</button>
        </div>
        <div id="calib-result" style="margin-top:10px;font-size:12px;font-weight:700"></div>
        <div id="calib-imgs" class="calib-imgs hidden">
          <img id="img-calib-debug" alt="검출 디버그" />
          <img id="img-calib-preview" alt="역왜곡 패턴 미리보기" />
        </div>
      </div>
    </section>

    <!-- ================= 탭 3: 장치 상태 ================= -->
    <section id="tab-device" class="tab-panel hidden">
      <div class="hero-box">
        <svg viewBox="0 0 180 112" width="180" height="112" aria-hidden="true">
          <path d="M22 96C22 44 54 14 92 14c38 0 66 30 66 82z" fill="#233754"/>
          <rect x="44" y="42" width="92" height="54" rx="10" fill="#14161b" stroke="#3b9eff" stroke-width="2.5"/>
          <circle cx="90" cy="69" r="14" fill="#0e2238" stroke="#3b9eff" stroke-width="2.5"/>
          <circle cx="90" cy="69" r="5" fill="#3b9eff"/>
          <circle cx="144" cy="34" r="7" fill="#f7e07e"/>
        </svg>
        <h2>DONT LOOK ME 장치 관리</h2>
        <p>정비모드에서만 웹 제어패널이 열립니다. 랜선을 뽑으면 웹 서버가 즉시 종료되고 오프라인 운영모드로 전환됩니다.</p>
        <div class="hero-actions">
          <button class="pill-btn" onclick="resetConfig()">기본값 복원</button>
          <button id="btn-reboot" class="pill-btn subtle warn" onclick="confirmPower('reboot')">장치 재부팅</button>
          <button id="btn-poweroff" class="pill-btn danger" onclick="confirmPower('poweroff')">전원 끄기</button>
        </div>
      </div>

      <div class="section-label">실시간 시스템 상태</div>
      <div class="list-card">
        <div class="list-row">
          <div class="row-meta"><strong>호스트</strong></div>
          <span id="st-host" class="mono-val" style="color:var(--fg)">-</span>
        </div>
        <div class="list-row">
          <div class="row-meta"><strong>CPU 온도</strong></div>
          <span id="st-temp" class="mono-val" style="color:var(--fg)">-</span>
        </div>
        <div class="list-row">
          <div class="row-meta"><strong>저장 공간</strong></div>
          <span id="st-disk" class="mono-val" style="color:var(--fg)">-</span>
        </div>
        <div class="list-row">
          <div class="row-meta"><strong>무선 차단 상태</strong></div>
          <span id="st-wireless" class="mono-val" style="color:var(--success)">-</span>
        </div>
        <div class="list-row">
          <div class="row-meta"><strong>설정 파일 경로</strong></div>
          <span id="st-cfg" style="font-size:12px;color:var(--muted);font-family:ui-monospace,Consolas,monospace">-</span>
        </div>
      </div>
    </section>
  </div>

  <!-- 하단 플로팅 필 내비게이션 (Tapo 시그니처) -->
  <div class="bottom-nav-wrap">
    <nav class="bottom-nav" aria-label="하단 내비게이션">
      <button class="nav-item active" data-tab="mask" onclick="switchTab('mask')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
        </svg>
        <span>마스킹</span>
      </button>
      <button class="nav-item" data-tab="warp" onclick="switchTab('warp')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 10h18M9 5v14M15 5v14"/>
        </svg>
        <span>왜곡 보정</span>
      </button>
      <button class="nav-item" data-tab="device" onclick="switchTab('device')">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>
        </svg>
        <span>장치</span>
      </button>
    </nav>
  </div>

  <div id="toast"></div>

<script>
  let state = null;
  let armedPower = null;
  let powerTimer = null;
  let toastTimer = null;

  function switchTab(name) {
    document.querySelectorAll('.tab-panel').forEach(el => el.classList.add('hidden'));
    document.getElementById('tab-' + name).classList.remove('hidden');
    document.querySelectorAll('.top-tab, .nav-item').forEach(el => {
      el.classList.toggle('active', el.dataset.tab === name);
    });
  }

  function toast(msg, isErr = false) {
    const el = document.getElementById('toast');
    el.textContent = msg;
    el.className = 'show' + (isErr ? ' err' : '');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 2500);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    return data;
  }

  function refreshPreview() {
    const url = '/api/preview.png?t=' + Date.now();
    document.getElementById('preview-img').src = url;
    document.getElementById('preview-img-warp').src = url;
  }

  function onFilePick(input) {
    const lbl = document.getElementById('file-label-text');
    lbl.textContent = (input.files && input.files[0]) ? input.files[0].name : 'Tapo 스냅샷 선택';
  }

  function renderUI() {
    if (!state) return;
    const cfg = state.config;
    const isSolid = cfg.mode === 'solid';

    const chip = document.getElementById('conn-chip');
    chip.classList.remove('offline');
    document.getElementById('conn-text').textContent = '정비모드 연결됨';

    document.getElementById('preview-badge').textContent =
      (isSolid ? '불투명 채우기' : `모자이크 ${cfg.mosaic_block}px`) +
      (cfg.warp_enabled ? ' · 왜곡보정 ON' : '');

    document.getElementById('btn-solid').classList.toggle('active', isSolid);
    document.getElementById('btn-mosaic').classList.toggle('active', !isSolid);

    document.getElementById('solid-color-row').classList.toggle('hidden', !isSolid);
    document.getElementById('solid-outline-row').classList.toggle('hidden', !isSolid);
    document.getElementById('mosaic-block-row').classList.toggle('hidden', isSolid);

    const swWrap = document.getElementById('swatches');
    swWrap.innerHTML = '';
    const curC = cfg.color.join(',');
    state.presets.forEach(p => {
      const b = document.createElement('button');
      b.className = 'swatch' + (p.bgr.join(',') === curC ? ' active' : '');
      b.innerHTML = `<span class="dot-c" style="background:${p.hex}"></span>${p.name}`;
      b.onclick = () => patchConfig({ color: p.bgr });
      swWrap.appendChild(b);
    });

    document.getElementById('btn-outline').classList.toggle('on', !!cfg.outline);

    document.getElementById('val-block').textContent = cfg.mosaic_block + ' px';
    const rngBlock = document.getElementById('rng-block');
    rngBlock.min = state.limits.mosaic_min;
    rngBlock.max = state.limits.mosaic_max;
    rngBlock.value = cfg.mosaic_block;

    document.getElementById('val-dilate').textContent = cfg.dilate + ' px';
    document.getElementById('rng-dilate').value = cfg.dilate;

    document.getElementById('btn-warp').classList.toggle('on', !!cfg.warp_enabled);
    document.getElementById('warp-badge').textContent = state.has_warp_map
      ? '정밀 보정맵(.npz)이 적용 중입니다.'
      : '보정맵이 없어 방사형 핀쿠션 강도로 동작합니다.';
    document.getElementById('warp-map-note').textContent = state.has_warp_map
      ? '보정맵 적용 중 (' + state.warp_path + ')'
      : '저장된 보정맵 없음';
    document.getElementById('btn-del-map').classList.toggle('hidden', !state.has_warp_map);

    document.getElementById('val-warp').textContent = Number(cfg.warp_strength).toFixed(2);
    document.getElementById('rng-warp').value = cfg.warp_strength;

    const btnPat = document.getElementById('btn-pattern');
    btnPat.textContent = state.pattern_active ? '5인치 보정 패턴 닫기' : '5인치 화면에 보정 패턴 띄우기';

    document.getElementById('st-host').textContent = state.status.hostname + ' (' + state.status.platform + ')';
    document.getElementById('st-temp').textContent = state.status.temp;
    document.getElementById('st-disk').textContent = state.status.disk;
    document.getElementById('st-wireless').textContent = state.status.wireless;
    document.getElementById('st-cfg').textContent = state.config_path;
  }

  async function loadState(withPreview = false) {
    try {
      state = await api('/api/state');
      renderUI();
      if (withPreview) refreshPreview();
    } catch (e) {
      const chip = document.getElementById('conn-chip');
      chip.classList.add('offline');
      document.getElementById('conn-text').textContent = '연결 끊김 (운영모드)';
    }
  }

  async function patchConfig(patch, msg = '자동 저장되었습니다') {
    try {
      const res = await api('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
      state.config = res.config;
      renderUI();
      refreshPreview();
      toast(msg);
    } catch (e) {
      toast('저장 실패: ' + e.message, true);
    }
  }

  function setMode(m) { patchConfig({ mode: m }, m === 'solid' ? '불투명 채우기로 저장됨' : '모자이크로 저장됨'); }
  function toggleOutline() { patchConfig({ outline: !state.config.outline }); }
  function stepMosaic(d) {
    const v = Math.max(state.limits.mosaic_min, Math.min(state.limits.mosaic_max, state.config.mosaic_block + d));
    patchConfig({ mosaic_block: v });
  }
  function setMosaic(v) { patchConfig({ mosaic_block: parseInt(v, 10) }); }
  function stepDilate(d) {
    const v = Math.max(0, Math.min(24, state.config.dilate + d));
    patchConfig({ dilate: v });
  }
  function setDilate(v) { patchConfig({ dilate: parseInt(v, 10) }); }
  function toggleWarp() { patchConfig({ warp_enabled: !state.config.warp_enabled }); }
  function stepWarp(d) {
    const v = Math.max(0, Math.min(0.85, Math.round((Number(state.config.warp_strength) + d) * 100) / 100));
    patchConfig({ warp_strength: v, warp_enabled: v > 0 });
  }
  function setWarp(v) {
    const num = parseFloat(v);
    patchConfig({ warp_strength: num, warp_enabled: num > 0 });
  }

  async function togglePattern() {
    try {
      const res = await api('/api/pattern', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ show: !state.pattern_active }),
      });
      state.pattern_active = res.pattern_active;
      renderUI();
      toast(res.message || '완료');
    } catch (e) {
      toast('패턴 제어 실패: ' + e.message, true);
    }
  }

  async function uploadSnapshot() {
    const input = document.getElementById('file-snap');
    if (!input.files || !input.files[0]) {
      toast('먼저 Tapo 스냅샷 이미지를 선택해 주세요', true);
      return;
    }
    const resEl = document.getElementById('calib-result');
    resEl.textContent = '점 격자 검출 및 역왜곡 맵 계산 중...';
    try {
      const buf = await input.files[0].arrayBuffer();
      const res = await api('/api/calibrate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: buf,
      });
      resEl.textContent = `성공! 점 ${res.matched_dots}/${res.total_dots}개 매칭 → 보정맵 저장 및 ON 적용`;
      document.getElementById('calib-imgs').classList.remove('hidden');
      document.getElementById('img-calib-debug').src = '/api/calib_debug.png?t=' + Date.now();
      document.getElementById('img-calib-preview').src = '/api/calib_preview.png?t=' + Date.now();
      await loadState(true);
      toast('Tapo 역왜곡 보정맵 생성 완료!');
    } catch (e) {
      resEl.textContent = '실패: ' + e.message;
      toast('보정 실패: ' + e.message, true);
    }
  }

  async function deleteWarpMap() {
    try {
      await api('/api/warp/delete', { method: 'POST' });
      document.getElementById('calib-imgs').classList.add('hidden');
      document.getElementById('calib-result').textContent = '보정맵을 삭제했습니다.';
      await loadState(true);
      toast('보정맵 삭제 완료');
    } catch (e) {
      toast('삭제 실패: ' + e.message, true);
    }
  }

  async function resetConfig() {
    try {
      const res = await api('/api/reset', { method: 'POST' });
      state.config = res.config;
      renderUI();
      refreshPreview();
      toast('기본값으로 복원했습니다');
    } catch (e) {
      toast('복원 실패: ' + e.message, true);
    }
  }

  function disarmPower() {
    armedPower = null;
    clearTimeout(powerTimer);
    const rb = document.getElementById('btn-reboot');
    const po = document.getElementById('btn-poweroff');
    rb.textContent = '장치 재부팅'; rb.classList.remove('armed');
    po.textContent = '전원 끄기'; po.classList.remove('armed');
  }

  async function confirmPower(action) {
    if (armedPower === action) {
      disarmPower();
      try {
        const res = await api('/api/power', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action }),
        });
        toast(res.message);
      } catch (e) {
        toast('실행 실패: ' + e.message, true);
      }
      return;
    }
    disarmPower();
    armedPower = action;
    if (action === 'reboot') {
      const rb = document.getElementById('btn-reboot');
      rb.textContent = '한 번 더: 재부팅'; rb.classList.add('armed');
    } else {
      const po = document.getElementById('btn-poweroff');
      po.textContent = '한 번 더: 전원 끄기'; po.classList.add('armed');
    }
    powerTimer = setTimeout(disarmPower, 4000);
  }

  loadState(true);
  setInterval(() => loadState(false), 3000);
</script>
</body>
</html>
"""


class DualStackHTTPServer(ThreadingHTTPServer):
    """IPv4와 IPv6(링크-로컬 포함) 모두에서 접속할 수 있는 멀티스레드 HTTP 서버."""

    allow_reuse_address = True

    def __init__(self, server_address, handler_class, context: PanelContext):
        self.context = context
        host = server_address[0]
        if ":" in host:
            self.address_family = socket.AF_INET6
        super().__init__(server_address, handler_class)

    def server_bind(self):
        if self.address_family == socket.AF_INET6:
            try:
                self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            except OSError:
                pass
        super().server_bind()


CAPTIVE_PROBE_PATHS = {
    "/connecttest.txt",
    "/ncsi.txt",
    "/redirect",
    "/hotspot-detect.html",
    "/library/test/success.html",
    "/generate_204",
    "/gen_204",
    "/canonical.html",
    "/success.txt",
    "/check_network_status.txt",
    "/kindle-wifi/wifistub.html",
}

CAPTIVE_PROBE_HOSTS = {
    "www.msftconnecttest.com",
    "msftconnecttest.com",
    "www.msftncsi.com",
    "msftncsi.com",
    "captive.apple.com",
    "www.apple.com",
    "connectivitycheck.gstatic.com",
    "connectivitycheck.android.com",
    "clients3.google.com",
    "detectportal.firefox.com",
    "nmcheck.gnome.org",
    "networkcheck.kde.org",
}


def make_handler(ctx: PanelContext, portal_url: str = "http://192.168.50.1/"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_redirect(self, location: str) -> None:
            body = (
                f'<!DOCTYPE html><html><head><meta charset="utf-8">'
                f'<meta http-equiv="refresh" content="0;url={location}">'
                f'</head><body><a href="{location}">DONT LOOK ME 정비모드 제어패널 열기</a></body></html>'
            ).encode("utf-8")
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", location)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            self._send_bytes(status, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def _read_body(self, max_bytes: int = 20 * 1024 * 1024) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > max_bytes:
                raise ValueError("요청 크기가 허용 범위를 초과했습니다.")
            return self.rfile.read(length) if length > 0 else b""

        def _is_captive_probe(self, path: str) -> bool:
            if path.lower() in CAPTIVE_PROBE_PATHS:
                return True
            host = (self.headers.get("Host") or "").split(":", 1)[0].strip().lower()
            if host in CAPTIVE_PROBE_HOSTS:
                return True
            return False

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            # RFC 8910 Captive Portal API (Windows 11 / macOS / iOS / Android)
            if path == "/captive-portal-api" or "application/captive+json" in (self.headers.get("Accept") or "").lower():
                payload = json.dumps(
                    {"captive": True, "user-portal-url": portal_url},
                    ensure_ascii=False,
                ).encode("utf-8")
                self._send_bytes(HTTPStatus.OK, "application/captive+json; charset=utf-8", payload)
                return
            if self._is_captive_probe(path):
                self._send_redirect(portal_url)
                return
            if path in ("/", "/index.html"):
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
                return
            if path == "/api/state":
                self._send_json(HTTPStatus.OK, ctx.state_payload())
                return
            if path == "/api/preview.png":
                png = ctx.render_preview_png()
                if png is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "미리보기 생성 불가 (OpenCV 없음)"})
                    return
                self._send_bytes(HTTPStatus.OK, "image/png", png)
                return
            if path == "/api/calib_debug.png" and ctx.last_calib_debug_png:
                self._send_bytes(HTTPStatus.OK, "image/png", ctx.last_calib_debug_png)
                return
            if path == "/api/calib_preview.png" and ctx.last_calib_preview_png:
                self._send_bytes(HTTPStatus.OK, "image/png", ctx.last_calib_preview_png)
                return
            # 알 수 없는 GET 경로도 외부 호스트(캡티브 프로브)면 포털로 안내
            host = (self.headers.get("Host") or "").split(":", 1)[0].strip().lower()
            if host and host not in ("192.168.50.1", "127.0.0.1", "localhost", "dontlookme.local", "::1"):
                self._send_redirect(portal_url)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_body()
            except ValueError as exc:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
                return

            if path == "/api/config":
                try:
                    patch = json.loads(body.decode("utf-8")) if body else {}
                    if not isinstance(patch, dict):
                        raise ValueError("JSON 객체가 필요합니다.")
                    cfg = ctx.update_config(patch)
                    self._send_json(HTTPStatus.OK, {"ok": True, "config": cfg})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/reset":
                cfg = ctx.reset_config()
                self._send_json(HTTPStatus.OK, {"ok": True, "config": cfg})
                return

            if path == "/api/pattern":
                try:
                    data = json.loads(body.decode("utf-8")) if body else {}
                    res = ctx.set_pattern(bool(data.get("show", False)))
                    status = HTTPStatus.OK if "error" not in res else HTTPStatus.SERVICE_UNAVAILABLE
                    self._send_json(status, res)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/calibrate":
                res = ctx.calibrate_from_image_bytes(body)
                status = HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST
                self._send_json(status, res)
                return

            if path == "/api/warp/delete":
                self._send_json(HTTPStatus.OK, ctx.delete_warp_map())
                return

            if path == "/api/power":
                try:
                    data = json.loads(body.decode("utf-8")) if body else {}
                    action = data.get("action")
                    if action not in ("reboot", "poweroff"):
                        raise ValueError("action은 reboot 또는 poweroff여야 합니다.")
                    if platform.system() != "Linux":
                        self._send_json(HTTPStatus.OK, {"ok": True, "message": f"PC 테스트 모드: systemctl {action} 생략"})
                        return
                    subprocess.Popen(["systemctl", action])
                    msg = "재부팅을 시작합니다..." if action == "reboot" else "전원을 안전하게 끕니다..."
                    self._send_json(HTTPStatus.OK, {"ok": True, "message": msg})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    return Handler


def start_server(
    host: str = "::",
    port: int = 8080,
    *,
    config_path: Path | None = None,
    warp_path: Path | None = None,
    context: PanelContext | None = None,
    portal_url: str = "http://192.168.50.1/",
) -> DualStackHTTPServer:
    ctx = context or PanelContext(
        config_path=config_path or default_config_path(),
        warp_path=warp_path or default_warp_path(),
    )
    handler = make_handler(ctx, portal_url=portal_url)
    try:
        return DualStackHTTPServer((host, port), handler, ctx)
    except OSError:
        # IPv6 비활성 환경에서는 IPv4로 폴백한다.
        fallback_host = "127.0.0.1" if host in ("::1", "localhost") else "0.0.0.0"
        return DualStackHTTPServer((fallback_host, port), handler, ctx)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DONT LOOK ME 정비모드 LAN 웹 제어패널")
    p.add_argument("--host", default="::", help="바인드 주소 (기본: ::, IPv4+IPv6 듀얼스택)")
    p.add_argument("--local-only", action="store_true", help="127.0.0.1만 허용 (SSH 포트포워딩 전용)")
    p.add_argument("--port", type=int, default=8080, help="기본 웹 포트 (기본: 8080)")
    p.add_argument("--portal-port", type=int, default=0,
                   help="Captive Portal 겸용 추가 포트 (예: 80). 0이면 사용 안 함")
    p.add_argument("--portal-url", default="http://192.168.50.1/",
                   help="Captive Portal 리다이렉트 대상 URL (기본: http://192.168.50.1/)")
    p.add_argument("--config", default=None, help="설정 JSON 경로")
    p.add_argument("--warp-map", default=None, help="역왜곡 보정맵(.npz) 경로")
    p.add_argument("--show-pattern", action="store_true", help="내부용: 5인치 화면에 점 격자 보정 패턴 표시")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.show_pattern:
        _run_pattern_window()
        return

    host = "127.0.0.1" if args.local_only else args.host
    ctx = PanelContext(
        config_path=Path(args.config) if args.config else default_config_path(),
        warp_path=Path(args.warp_map) if args.warp_map else default_warp_path(),
    )
    servers: list[DualStackHTTPServer] = []
    primary = start_server(host=host, port=args.port, context=ctx, portal_url=args.portal_url)
    servers.append(primary)

    if args.portal_port and args.portal_port != args.port:
        try:
            portal_srv = start_server(host=host, port=args.portal_port, context=ctx, portal_url=args.portal_url)
            servers.append(portal_srv)
            threading.Thread(target=portal_srv.serve_forever, daemon=True).start()
        except OSError as exc:
            print(f"[경고] Captive Portal 포트 {args.portal_port} 바인드 실패: {exc}", flush=True)

    def _shutdown(*_):
        for srv in servers:
            threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    ports = ", ".join(str(s.server_address[1]) for s in servers)
    print(f"정비모드 웹 제어패널 시작 (포트: {ports}, 포털: {args.portal_url})", flush=True)
    try:
        primary.serve_forever()
    finally:
        for srv in servers:
            try:
                srv.server_close()
            except Exception:
                pass
        ctx.close()
        print("정비모드 웹 제어패널 종료", flush=True)


if __name__ == "__main__":
    main()
