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
<title>DONT LOOK ME 정비모드 제어패널</title>
<style>
  :root {
    --bg: #111318; --card: #1a1e26; --card2: #232834; --border: #2e3545;
    --fg: #f8fafc; --muted: #94a3b8;
    --amber: #ffb938; --amber-bg: #33220a;
    --teal: #4fe0c0; --teal-bg: #0b2a2c;
    --danger: #ef4444; --danger-bg: #451515;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg); color: var(--fg);
    font-family: "Malgun Gothic", "Noto Sans CJK KR", system-ui, -apple-system, sans-serif;
    line-height: 1.45; min-height: 100vh;
  }
  header {
    background: var(--amber-bg); border-bottom: 1px solid #593b0d;
    padding: 14px 24px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .badge { background: var(--amber); color: #1a1204; font-weight: 800; font-size: 13px; padding: 4px 10px; border-radius: 6px; }
  .brand h1 { font-size: 20px; font-weight: 800; letter-spacing: -0.3px; }
  .pill {
    display: inline-flex; align-items: center; gap: 8px;
    background: var(--card); border: 1px solid var(--border);
    padding: 6px 14px; border-radius: 999px; font-size: 13px; font-weight: 700;
  }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--teal); }
  .dot.offline { background: var(--danger); }

  main {
    max-width: 1180px; margin: 0 auto; padding: 20px;
    display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap: 18px;
  }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }

  .col { display: flex; flex-direction: column; gap: 16px; }
  .card {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; padding: 18px;
  }
  .card h2 { font-size: 15px; font-weight: 700; margin-bottom: 12px; display: flex; align-items: center; justify-content: space-between; }
  .sub { font-size: 12px; color: var(--muted); font-weight: 400; }

  .mode-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .mode-btn {
    background: var(--card2); color: var(--muted); border: 2px solid var(--border);
    border-radius: 10px; padding: 16px 12px; text-align: left; cursor: pointer; font-family: inherit;
    transition: all 0.12s ease;
  }
  .mode-btn:hover { border-color: #4b5563; }
  .mode-btn strong { display: block; font-size: 16px; margin-bottom: 4px; color: var(--fg); }
  .mode-btn span { font-size: 12px; }
  .mode-btn.active-solid { background: var(--teal-bg); border-color: var(--teal); color: var(--teal); }
  .mode-btn.active-solid strong { color: var(--teal); }
  .mode-btn.active-mosaic { background: var(--amber-bg); border-color: var(--amber); color: var(--amber); }
  .mode-btn.active-mosaic strong { color: var(--amber); }

  .row { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .row + .row { margin-top: 12px; }
  .label { font-size: 13px; color: var(--muted); min-width: 96px; }

  .swatches { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; flex: 1; }
  .swatch {
    border: 2px solid var(--border); border-radius: 8px; padding: 9px 6px;
    color: #fff; font-size: 12px; font-weight: 700; cursor: pointer; font-family: inherit;
  }
  .swatch.active { border-color: var(--teal); box-shadow: 0 0 0 2px rgba(79,224,192,0.28); }

  .btn {
    background: var(--card2); color: var(--fg); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 14px; font-size: 13px; font-weight: 700;
    cursor: pointer; font-family: inherit;
  }
  .btn:hover { background: #2c3342; }
  .btn.teal { background: var(--teal-bg); color: var(--teal); border-color: var(--teal); }
  .btn.amber { background: var(--amber-bg); color: var(--amber); border-color: var(--amber); }
  .btn.danger { background: var(--danger-bg); color: #fca5a5; border-color: #7f1d1d; }
  .btn.danger.armed { background: var(--danger); color: #fff; border-color: var(--danger); }
  .btn.amber.armed { background: var(--amber); color: #1a1204; }

  .stepper { display: inline-flex; align-items: center; gap: 8px; }
  .stepper .val { font-family: ui-monospace, Consolas, monospace; font-size: 15px; font-weight: 700; min-width: 58px; text-align: center; }
  input[type="range"] { accent-color: var(--teal); flex: 1; min-width: 110px; cursor: pointer; }

  .preview-box {
    background: #090b0f; border: 1px solid var(--border); border-radius: 10px;
    overflow: hidden; aspect-ratio: 16 / 9; display: flex; align-items: center; justify-content: center;
  }
  .preview-box img { width: 100%; height: 100%; object-fit: contain; display: block; }

  .stat-row { display: flex; justify-content: space-between; padding: 7px 0; border-bottom: 1px solid var(--border); font-size: 13px; }
  .stat-row:last-child { border-bottom: none; }
  .stat-row span:first-child { color: var(--muted); }
  .stat-row span:last-child { font-weight: 700; font-family: ui-monospace, Consolas, monospace; }

  .calib-box {
    margin-top: 12px; padding-top: 12px; border-top: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 10px;
  }
  .calib-imgs { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 4px; }
  .calib-imgs img { width: 100%; border-radius: 6px; border: 1px solid var(--border); }

  #toast {
    position: fixed; left: 50%; bottom: 18px; transform: translateX(-50%);
    background: var(--card); border: 1px solid var(--teal); color: var(--teal);
    padding: 9px 18px; border-radius: 999px; font-size: 13px; font-weight: 700;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45); opacity: 0; pointer-events: none; transition: opacity 0.2s;
  }
  #toast.show { opacity: 1; }
  #toast.err { border-color: var(--danger); color: #fca5a5; }
  .hidden { display: none !important; }
</style>
</head>
<body>
  <header>
    <div class="brand">
      <span class="badge">정비모드</span>
      <h1>DONT LOOK ME 웹 제어패널</h1>
    </div>
    <div class="pill">
      <span id="conn-dot" class="dot"></span>
      <span id="conn-text">연결 확인 중...</span>
    </div>
  </header>

  <main>
    <!-- 좌측: 설정 영역 -->
    <div class="col">
      <!-- 1. 마스킹 표현 모드 -->
      <section class="card">
        <h2>1. 마스킹 표현 모드 <span class="sub">변경 즉시 자동 저장</span></h2>
        <div class="mode-grid">
          <button id="btn-solid" class="mode-btn" onclick="setMode('solid')">
            <strong>불투명 채우기 (Solid)</strong>
            <span>외형·옷 색까지 완전 차단 (기본)</span>
          </button>
          <button id="btn-mosaic" class="mode-btn" onclick="setMode('mosaic')">
            <strong>모자이크 (Mosaic)</strong>
            <span>사람 영역만 블록 모자이크 처리</span>
          </button>
        </div>
      </section>

      <!-- 2. 선택 모드 세부 옵션 -->
      <section class="card">
        <h2 id="detail-title">2. 세부 옵션</h2>
        <div id="solid-opts">
          <div class="row">
            <span class="label">가림 색상</span>
            <div id="swatches" class="swatches"></div>
          </div>
          <div class="row">
            <span class="label">윤곽선 강조</span>
            <button id="btn-outline" class="btn" onclick="toggleOutline()">꺼짐 (OFF)</button>
            <span class="sub" style="flex:1">어두운 화면에서도 움직임 파악에 유리</span>
          </div>
        </div>
        <div id="mosaic-opts" class="hidden">
          <div class="row">
            <span class="label">블록 크기</span>
            <div class="stepper">
              <button class="btn" onclick="stepMosaic(-4)">−</button>
              <span id="val-block" class="val">22 px</span>
              <button class="btn" onclick="stepMosaic(4)">+</button>
            </div>
            <input id="rng-block" type="range" min="16" max="48" step="2" oninput="setMosaic(this.value)" />
          </div>
        </div>
      </section>

      <!-- 3. 가림 영역 & Tapo 화면 왜곡 보정 -->
      <section class="card">
        <h2>3. 가림 영역 · Tapo 화면 왜곡 보정</h2>
        <div class="row">
          <span class="label">마스크 확장</span>
          <div class="stepper">
            <button class="btn" onclick="stepDilate(-2)">−</button>
            <span id="val-dilate" class="val">12 px</span>
            <button class="btn" onclick="stepDilate(2)">+</button>
          </div>
          <input id="rng-dilate" type="range" min="0" max="24" step="2" oninput="setDilate(this.value)" />
        </div>

        <div class="calib-box">
          <div class="row">
            <span class="label">역왜곡 보정</span>
            <button id="btn-warp" class="btn" onclick="toggleWarp()">꺼짐 (OFF)</button>
            <span id="warp-badge" class="sub" style="flex:1"></span>
          </div>

          <div class="row" id="warp-strength-row">
            <span class="label">핀쿠션 강도</span>
            <div class="stepper">
              <button class="btn" onclick="stepWarp(-0.05)">−</button>
              <span id="val-warp" class="val">0.35</span>
              <button class="btn" onclick="stepWarp(0.05)">+</button>
            </div>
            <input id="rng-warp" type="range" min="0" max="0.85" step="0.01" oninput="setWarp(this.value)" />
          </div>

          <div class="row">
            <span class="label">하우징 보정</span>
            <button id="btn-pattern" class="btn teal" onclick="togglePattern()">5인치 화면에 보정 패턴 띄우기</button>
            <button id="btn-del-map" class="btn hidden" onclick="deleteWarpMap()">보정맵 삭제</button>
          </div>

          <div class="row">
            <span class="label">Tapo 스냅샷</span>
            <input id="file-snap" type="file" accept="image/*" style="font-size:12px; color:var(--muted); flex:1" />
            <button class="btn amber" onclick="uploadSnapshot()">보정맵 자동 생성</button>
          </div>
          <div id="calib-result" class="sub"></div>
          <div id="calib-imgs" class="calib-imgs hidden">
            <img id="img-calib-debug" alt="검출 디버그" />
            <img id="img-calib-preview" alt="역왜곡 미리보기" />
          </div>
        </div>
      </section>
    </div>

    <!-- 우측: 미리보기, 시스템 상태, 장치 제어 -->
    <div class="col">
      <section class="card">
        <h2>효과 미리보기 <span class="sub">운영모드 출력 시뮬레이션</span></h2>
        <div class="preview-box" id="preview-box">
          <img id="preview-img" alt="마스킹 효과 미리보기" onerror="this.style.display='none';document.getElementById('preview-fallback').classList.remove('hidden');" onload="this.style.display='block';document.getElementById('preview-fallback').classList.add('hidden');" />
          <div id="preview-fallback" class="sub hidden" style="padding:16px;text-align:center">실시간 OpenCV 미리보기는 Pi(.venv) 환경에서 표시됩니다.</div>
        </div>
        <p class="sub" style="margin-top:8px">랜선을 뽑으면 이 제어패널은 자동 종료되고, 위 설정으로 운영모드가 시작됩니다.</p>
      </section>

      <section class="card">
        <h2>시스템 상태</h2>
        <div class="stat-row"><span>호스트</span><span id="st-host">-</span></div>
        <div class="stat-row"><span>CPU 온도</span><span id="st-temp">-</span></div>
        <div class="stat-row"><span>저장 공간</span><span id="st-disk">-</span></div>
        <div class="stat-row"><span>무선 상태</span><span id="st-wireless">-</span></div>
        <div class="stat-row"><span>설정 파일</span><span id="st-cfg" style="font-size:11px">-</span></div>
      </section>

      <section class="card">
        <h2>장치 제어</h2>
        <div class="row">
          <button class="btn" onclick="resetConfig()">기본값 복원</button>
          <button id="btn-reboot" class="btn amber" onclick="confirmPower('reboot')">재부팅</button>
          <button id="btn-poweroff" class="btn danger" onclick="confirmPower('poweroff')">전원 끄기</button>
        </div>
      </section>
    </div>
  </main>

  <div id="toast"></div>

<script>
  let state = null;
  let armedPower = null;
  let powerTimer = null;
  let toastTimer = null;

  function toast(msg, isErr = false) {
    const el = document.getElementById('toast');
    el.textContent = msg;
    el.className = 'show' + (isErr ? ' err' : '');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 2600);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    return data;
  }

  function refreshPreview() {
    document.getElementById('preview-img').src = '/api/preview.png?t=' + Date.now();
  }

  function renderUI() {
    if (!state) return;
    const cfg = state.config;
    const isSolid = cfg.mode === 'solid';

    document.getElementById('conn-dot').className = 'dot';
    document.getElementById('conn-text').textContent =
      (isSolid ? '불투명 채우기' : `모자이크 ${cfg.mosaic_block}px`) +
      (cfg.warp_enabled ? ' · 왜곡보정 ON' : '');

    document.getElementById('btn-solid').className = 'mode-btn' + (isSolid ? ' active-solid' : '');
    document.getElementById('btn-mosaic').className = 'mode-btn' + (!isSolid ? ' active-mosaic' : '');
    document.getElementById('detail-title').textContent = isSolid ? '2. 불투명 채우기 옵션' : '2. 모자이크 옵션';
    document.getElementById('solid-opts').classList.toggle('hidden', !isSolid);
    document.getElementById('mosaic-opts').classList.toggle('hidden', isSolid);

    // 색상 프리셋
    const swWrap = document.getElementById('swatches');
    swWrap.innerHTML = '';
    const curC = cfg.color.join(',');
    state.presets.forEach(p => {
      const b = document.createElement('button');
      b.className = 'swatch' + (p.bgr.join(',') === curC ? ' active' : '');
      b.style.background = p.hex;
      b.textContent = p.name;
      b.onclick = () => patchConfig({ color: p.bgr });
      swWrap.appendChild(b);
    });

    const btnOut = document.getElementById('btn-outline');
    btnOut.textContent = cfg.outline ? '켜짐 (ON)' : '꺼짐 (OFF)';
    btnOut.className = 'btn' + (cfg.outline ? ' teal' : '');

    document.getElementById('val-block').textContent = cfg.mosaic_block + ' px';
    const rngBlock = document.getElementById('rng-block');
    rngBlock.min = state.limits.mosaic_min;
    rngBlock.max = state.limits.mosaic_max;
    rngBlock.value = cfg.mosaic_block;

    document.getElementById('val-dilate').textContent = cfg.dilate + ' px';
    document.getElementById('rng-dilate').value = cfg.dilate;

    const btnWarp = document.getElementById('btn-warp');
    btnWarp.textContent = cfg.warp_enabled ? '켜짐 (ON)' : '꺼짐 (OFF)';
    btnWarp.className = 'btn' + (cfg.warp_enabled ? ' teal' : '');
    document.getElementById('warp-badge').textContent = state.has_warp_map
      ? '캘리브레이션 보정맵(.npz) 우선 적용'
      : '보정맵 없음 · 방사형 핀쿠션 강도 사용';
    document.getElementById('btn-del-map').classList.toggle('hidden', !state.has_warp_map);

    document.getElementById('val-warp').textContent = Number(cfg.warp_strength).toFixed(2);
    document.getElementById('rng-warp').value = cfg.warp_strength;

    const btnPat = document.getElementById('btn-pattern');
    btnPat.textContent = state.pattern_active ? '5인치 보정 패턴 닫기' : '5인치 화면에 보정 패턴 띄우기';
    btnPat.className = 'btn ' + (state.pattern_active ? 'amber' : 'teal');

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
      document.getElementById('conn-dot').className = 'dot offline';
      document.getElementById('conn-text').textContent = '연결 끊김 (운영모드 전환됨)';
    }
  }

  async function patchConfig(patch, msg = '설정이 자동 저장되었습니다') {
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
    rb.textContent = '재부팅'; rb.classList.remove('armed');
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
