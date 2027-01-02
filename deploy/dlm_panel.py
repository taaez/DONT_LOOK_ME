"""정비모드 터치 제어패널 (1280x720 Waveshare 5인치 디스플레이 최적화).

랜선을 연결해 정비모드에 들어가면 마스킹 표현 모드(불투명 채우기 / 모자이크)와
세부 옵션을 터치로 바꾸고 즉시 저장한다. 저장된 설정은 랜선을 뽑아 운영모드로
전환될 때 운영 프로그램(src/person_mask_tracking.py)이 자동으로 읽어 적용한다.

PC에서 테스트 실행:
    python deploy/dlm_panel.py --windowed
"""
from __future__ import annotations

import argparse
import base64
import os
import platform
import shutil
import signal
import subprocess
import sys
import tkinter as tk
from tkinter import font as tkfont
from pathlib import Path

import cv2
import numpy as np

# 저장소 내부 실행과 /usr/local/lib/dlm 설치 실행 모두에서 src/mask_style.py를 찾는다.
_CANDIDATE_SRC = [
    Path(__file__).resolve().parent.parent / "src",
    Path(os.environ.get("DLM_APP_DIR", "/home/dontlookme/DONT_LOOK_ME")) / "src",
]
for _p in _CANDIDATE_SRC:
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from display_warp import DisplayWarper, default_warp_path, make_dot_pattern  # noqa: E402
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

# 색상 팔레트 (notice.html 정비모드 톤과 통일)
BG = "#14161b"
CARD = "#1e222a"
CARD_ALT = "#262b36"
BORDER = "#333a48"
FG = "#f8fafc"
MUTED = "#94a3b8"
AMBER = "#ffb938"
AMBER_DARK = "#33220a"
TEAL = "#4fe0c0"
TEAL_DARK = "#0b2a2c"
DANGER = "#ef4444"
DANGER_DARK = "#451515"

FONT_CANDIDATES = (
    "Noto Sans CJK KR",
    "Noto Sans KR",
    "NanumGothic",
    "Malgun Gothic",
    "UnDotum",
    "DejaVu Sans",
)


def _pick_font_family(root: tk.Tk) -> str:
    """시스템에 설치된 한글 지원 폰트를 우선순위대로 선택한다."""
    available = set(tkfont.families(root))
    for name in FONT_CANDIDATES:
        if name in available:
            return name
    return "TkDefaultFont"


def _build_preview_scene(width: int = 420, height: int = 236) -> tuple[np.ndarray, np.ndarray]:
    """실시간 효과 미리보기용 거실 배경+사람 샘플 이미지와 사람 마스크(0/255)를 생성한다."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # 벽면 & 바닥 (BGR)
    wall_h = int(height * 0.68)
    img[:wall_h, :] = (210, 220, 228)
    img[wall_h:, :] = (90, 128, 168)
    cv2.rectangle(img, (0, wall_h - 4), (width, wall_h + 2), (175, 188, 198), -1)

    # 창문
    cv2.rectangle(img, (24, 24), (112, 108), (242, 224, 198), -1)
    cv2.rectangle(img, (24, 24), (112, 108), (242, 245, 248), 4)
    cv2.line(img, (68, 24), (68, 108), (242, 245, 248), 3)
    cv2.line(img, (24, 66), (112, 66), (242, 245, 248), 3)

    # 소파
    cv2.rectangle(img, (125, 112), (305, 168), (112, 124, 115), -1)
    cv2.rectangle(img, (135, 134), (295, 168), (128, 140, 130), -1)
    cv2.rectangle(img, (145, 120), (176, 144), (92, 156, 212), -1)

    # 화분
    cv2.rectangle(img, (356, 148), (386, 184), (68, 108, 184), -1)
    cv2.circle(img, (371, 132), 20, (74, 118, 64), -1)

    # 사람 (컬러) + 동일 영역 마스크
    mask = np.zeros((height, width), dtype=np.uint8)
    cx, cy = width // 2, int(height * 0.56)

    # 다리 (청바지)
    cv2.line(img, (cx - 10, cy + 20), (cx - 16, cy + 76), (120, 76, 46), 16, cv2.LINE_AA)
    cv2.line(img, (cx + 10, cy + 20), (cx + 16, cy + 76), (120, 76, 46), 16, cv2.LINE_AA)
    cv2.line(mask, (cx - 10, cy + 20), (cx - 16, cy + 76), 255, 18)
    cv2.line(mask, (cx + 10, cy + 20), (cx + 16, cy + 76), 255, 18)

    # 상체 (코랄 스웨터)
    cv2.rectangle(img, (cx - 22, cy - 26), (cx + 22, cy + 26), (78, 86, 216), -1)
    cv2.rectangle(mask, (cx - 23, cy - 27), (cx + 23, cy + 27), 255, -1)

    # 왼팔 / 오른팔
    cv2.line(img, (cx - 20, cy - 16), (cx - 34, cy + 18), (68, 74, 198), 12, cv2.LINE_AA)
    cv2.line(img, (cx + 20, cy - 16), (cx + 42, cy - 42), (68, 74, 198), 12, cv2.LINE_AA)
    cv2.line(mask, (cx - 20, cy - 16), (cx - 34, cy + 18), 255, 14)
    cv2.line(mask, (cx + 20, cy - 16), (cx + 42, cy - 42), 255, 14)

    # 머리 + 머리카락
    cv2.circle(img, (cx, cy - 48), 18, (155, 194, 240), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy - 52), (19, 15), 0, 180, 360, (24, 30, 38), -1, cv2.LINE_AA)
    cv2.circle(mask, (cx, cy - 48), 19, 255, -1)

    return img, mask


def _read_system_status() -> dict[str, str]:
    """라즈베리파이(또는 PC)의 온도·디스크·무선 상태를 읽기 전용으로 조회한다."""
    status = {"temp": "-", "disk": "-", "wireless": "확인 불가"}

    # CPU 온도 (Linux thermal_zone0)
    temp_path = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        raw = temp_path.read_text(encoding="utf-8").strip()
        status["temp"] = f"{int(raw) / 1000.0:.1f} °C"
    except OSError:
        status["temp"] = "N/A (PC)"

    # 디스크 여유 공간
    try:
        usage = shutil.disk_usage("/")
        free_gb = usage.free / (1024 ** 3)
        total_gb = usage.total / (1024 ** 3)
        status["disk"] = f"{free_gb:.1f} / {total_gb:.0f} GB 여유"
    except OSError:
        pass

    # 무선 상태 (Linux sysfs 읽기 전용)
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


class ControlPanel:
    def __init__(self, root: tk.Tk, config_path: Path, fullscreen: bool) -> None:
        self.root = root
        self.font_family = _pick_font_family(root)
        self.config_path = config_path
        self.fullscreen = fullscreen
        self.cfg = load_mask_config(config_path)
        self.scene_bgr, self.scene_mask = _build_preview_scene()
        self._preview_photo: tk.PhotoImage | None = None
        self._pattern_win: tk.Toplevel | None = None
        self._pattern_photo: tk.PhotoImage | None = None
        self._pending_power: str | None = None
        self._power_reset_job: str | None = None

        self.root.title("DONT LOOK ME 정비모드 제어패널")
        self.root.configure(bg=BG)
        if fullscreen:
            self.root.attributes("-fullscreen", True)
        else:
            self.root.geometry("1280x720")
        self.root.bind("<Escape>", lambda _e: self.root.destroy())

        self._build_ui()
        self._refresh_ui()
        self._poll_status()

    def _font(self, size: int, weight: str = "normal") -> tuple[str, int, str]:
        return (self.font_family, size, weight)

    def _build_ui(self) -> None:
        # ---- 상단 헤더 ----
        header = tk.Frame(self.root, bg=AMBER_DARK, height=74, padx=28)
        header.pack(fill="x")
        header.pack_propagate(False)

        badge = tk.Label(
            header, text="정비모드", bg=AMBER, fg="#1a1204",
            font=self._font(14, "bold"), padx=14, pady=4,
        )
        badge.pack(side="left", pady=18)

        tk.Label(
            header, text="DONT LOOK ME 제어패널", bg=AMBER_DARK, fg=FG,
            font=self._font(22, "bold"), padx=16,
        ).pack(side="left")

        self.active_mode_pill = tk.Label(
            header, text="", bg=CARD, fg=TEAL,
            font=self._font(14, "bold"), padx=16, pady=6,
        )
        self.active_mode_pill.pack(side="right", pady=16)

        # ---- 본문 (좌 60% / 우 40%) ----
        body = tk.Frame(self.root, bg=BG, padx=24, pady=18)
        body.pack(fill="both", expand=True)
        body.grid_columnconfigure(0, weight=3, uniform="col")
        body.grid_columnconfigure(1, weight=2, uniform="col")
        body.grid_rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        right = tk.Frame(body, bg=BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(14, 0))

        # [좌측 1] 마스킹 표현 모드 선택
        mode_card = tk.Frame(left, bg=CARD, padx=20, pady=16, highlightbackground=BORDER, highlightthickness=1)
        mode_card.pack(fill="x", pady=(0, 14))

        tk.Label(
            mode_card, text="1. 마스킹 표현 모드 선택", bg=CARD, fg=FG,
            font=self._font(16, "bold"), anchor="w",
        ).pack(fill="x", pady=(0, 12))

        mode_row = tk.Frame(mode_card, bg=CARD)
        mode_row.pack(fill="x")
        mode_row.grid_columnconfigure(0, weight=1, uniform="mode")
        mode_row.grid_columnconfigure(1, weight=1, uniform="mode")

        self.btn_solid = tk.Button(
            mode_row,
            text="불투명 채우기\n외형 완전 차단 (기본)",
            font=self._font(15, "bold"),
            relief="flat", bd=0, pady=18, cursor="hand2",
            command=lambda: self._set_mode("solid"),
        )
        self.btn_solid.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self.btn_mosaic = tk.Button(
            mode_row,
            text="모자이크\n사람 영역만 블록 처리",
            font=self._font(15, "bold"),
            relief="flat", bd=0, pady=18, cursor="hand2",
            command=lambda: self._set_mode("mosaic"),
        )
        self.btn_mosaic.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        # [좌측 2] 모드별 세부 옵션
        self.detail_card = tk.Frame(left, bg=CARD, padx=20, pady=16, highlightbackground=BORDER, highlightthickness=1)
        self.detail_card.pack(fill="x", pady=(0, 14))

        self.detail_title = tk.Label(
            self.detail_card, text="2. 세부 옵션", bg=CARD, fg=FG,
            font=self._font(16, "bold"), anchor="w",
        )
        self.detail_title.pack(fill="x", pady=(0, 10))

        # Solid 세부 옵션 프레임
        self.solid_frame = tk.Frame(self.detail_card, bg=CARD)
        color_row = tk.Frame(self.solid_frame, bg=CARD)
        color_row.pack(fill="x", pady=(0, 10))
        tk.Label(color_row, text="가림 색상", bg=CARD, fg=MUTED, font=self._font(13), width=10, anchor="w").pack(side="left")
        self.color_buttons: list[tuple[tuple[int, int, int], tk.Button]] = []
        for name, bgr, hex_color in COLOR_PRESETS:
            btn = tk.Button(
                color_row, text=name, bg=hex_color, fg=FG,
                activebackground=hex_color, activeforeground=FG,
                font=self._font(12, "bold"), relief="flat", padx=12, pady=10, cursor="hand2",
                command=lambda c=bgr: self._set_color(c),
            )
            btn.pack(side="left", padx=4, expand=True, fill="x")
            self.color_buttons.append((bgr, btn))

        outline_row = tk.Frame(self.solid_frame, bg=CARD)
        outline_row.pack(fill="x")
        tk.Label(outline_row, text="윤곽선 강조", bg=CARD, fg=MUTED, font=self._font(13), width=10, anchor="w").pack(side="left")
        self.btn_outline = tk.Button(
            outline_row, text="", font=self._font(13, "bold"),
            relief="flat", padx=18, pady=8, cursor="hand2",
            command=self._toggle_outline,
        )
        self.btn_outline.pack(side="left", padx=4)
        tk.Label(
            outline_row, text="어두운 화면에서도 움직임 파악에 유리",
            bg=CARD, fg=MUTED, font=self._font(11), padx=10,
        ).pack(side="left")

        # Mosaic 세부 옵션 프레임
        self.mosaic_frame = tk.Frame(self.detail_card, bg=CARD)
        block_row = tk.Frame(self.mosaic_frame, bg=CARD)
        block_row.pack(fill="x", pady=6)
        tk.Label(block_row, text="블록 크기", bg=CARD, fg=MUTED, font=self._font(13), width=10, anchor="w").pack(side="left")
        tk.Button(
            block_row, text="−", bg=CARD_ALT, fg=FG, font=self._font(18, "bold"),
            relief="flat", width=4, pady=4, cursor="hand2",
            command=lambda: self._step_mosaic(-4),
        ).pack(side="left", padx=6)
        self.lbl_block = tk.Label(block_row, text="", bg=CARD, fg=AMBER, font=self._font(18, "bold"), width=7)
        self.lbl_block.pack(side="left")
        tk.Button(
            block_row, text="+", bg=CARD_ALT, fg=FG, font=self._font(18, "bold"),
            relief="flat", width=4, pady=4, cursor="hand2",
            command=lambda: self._step_mosaic(4),
        ).pack(side="left", padx=6)
        tk.Label(
            block_row, text=f"클수록 더 강하게 가림 ({MOSAIC_MIN}~{MOSAIC_MAX}px)",
            bg=CARD, fg=MUTED, font=self._font(11), padx=10,
        ).pack(side="left")

        # [좌측 3] 가림 영역 · Tapo 화면 왜곡 보정
        tune_card = tk.Frame(left, bg=CARD, padx=20, pady=16, highlightbackground=BORDER, highlightthickness=1)
        tune_card.pack(fill="x")

        tk.Label(
            tune_card, text="3. 가림 영역 · Tapo 화면 왜곡 보정", bg=CARD, fg=FG,
            font=self._font(16, "bold"), anchor="w",
        ).pack(fill="x", pady=(0, 10))

        tune_row = tk.Frame(tune_card, bg=CARD)
        tune_row.pack(fill="x")
        tune_row.grid_columnconfigure(0, weight=1, uniform="tune")
        tune_row.grid_columnconfigure(1, weight=1, uniform="tune")

        # 경계 확장 (dilate)
        dil_box = tk.Frame(tune_row, bg=CARD_ALT, padx=14, pady=10)
        dil_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        tk.Label(dil_box, text="마스크 확장 (dilate)", bg=CARD_ALT, fg=MUTED, font=self._font(12)).pack(anchor="w")
        dil_ctrl = tk.Frame(dil_box, bg=CARD_ALT)
        dil_ctrl.pack(fill="x", pady=(6, 0))
        tk.Button(
            dil_ctrl, text="−", bg=CARD, fg=FG, font=self._font(16, "bold"),
            relief="flat", width=3, cursor="hand2", command=lambda: self._step_dilate(-2),
        ).pack(side="left")
        self.lbl_dilate = tk.Label(dil_ctrl, text="", bg=CARD_ALT, fg=FG, font=self._font(16, "bold"))
        self.lbl_dilate.pack(side="left", expand=True)
        tk.Button(
            dil_ctrl, text="+", bg=CARD, fg=FG, font=self._font(16, "bold"),
            relief="flat", width=3, cursor="hand2", command=lambda: self._step_dilate(2),
        ).pack(side="right")

        # Tapo 화면 역왜곡 보정
        warp_box = tk.Frame(tune_row, bg=CARD_ALT, padx=14, pady=10)
        warp_box.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        warp_head = tk.Frame(warp_box, bg=CARD_ALT)
        warp_head.pack(fill="x")
        tk.Label(warp_head, text="화면 왜곡 보정", bg=CARD_ALT, fg=MUTED, font=self._font(12)).pack(side="left")
        self.btn_warp_toggle = tk.Button(
            warp_head, text="", font=self._font(11, "bold"),
            relief="flat", padx=10, pady=2, cursor="hand2", command=self._toggle_warp,
        )
        self.btn_warp_toggle.pack(side="right")

        warp_ctrl = tk.Frame(warp_box, bg=CARD_ALT)
        warp_ctrl.pack(fill="x", pady=(6, 0))
        self.btn_warp_minus = tk.Button(
            warp_ctrl, text="−", bg=CARD, fg=FG, font=self._font(16, "bold"),
            relief="flat", width=3, cursor="hand2", command=lambda: self._step_warp(-0.05),
        )
        self.btn_warp_minus.pack(side="left")
        self.lbl_warp = tk.Label(warp_ctrl, text="", bg=CARD_ALT, fg=FG, font=self._font(15, "bold"))
        self.lbl_warp.pack(side="left", expand=True)
        self.btn_warp_plus = tk.Button(
            warp_ctrl, text="+", bg=CARD, fg=FG, font=self._font(16, "bold"),
            relief="flat", width=3, cursor="hand2", command=lambda: self._step_warp(0.05),
        )
        self.btn_warp_plus.pack(side="right")

        # [우측 1] 실시간 미리보기
        preview_card = tk.Frame(right, bg=CARD, padx=18, pady=16, highlightbackground=BORDER, highlightthickness=1)
        preview_card.pack(fill="x", pady=(0, 14))

        tk.Label(
            preview_card, text="효과 미리보기", bg=CARD, fg=FG,
            font=self._font(16, "bold"), anchor="w",
        ).pack(fill="x", pady=(0, 10))

        self.preview_label = tk.Label(preview_card, bg="#0b0d11", bd=0)
        self.preview_label.pack(fill="x")

        # [우측 2] 시스템 상태
        status_card = tk.Frame(right, bg=CARD, padx=18, pady=14, highlightbackground=BORDER, highlightthickness=1)
        status_card.pack(fill="both", expand=True)

        tk.Label(
            status_card, text="시스템 상태", bg=CARD, fg=FG,
            font=self._font(15, "bold"), anchor="w",
        ).pack(fill="x", pady=(0, 8))

        self.status_labels: dict[str, tk.Label] = {}
        for key, title in (("temp", "CPU 온도"), ("disk", "저장 공간"), ("wireless", "무선 상태")):
            row = tk.Frame(status_card, bg=CARD)
            row.pack(fill="x", pady=4)
            tk.Label(row, text=title, bg=CARD, fg=MUTED, font=self._font(12), width=10, anchor="w").pack(side="left")
            lbl = tk.Label(row, text="-", bg=CARD, fg=FG, font=self._font(12, "bold"), anchor="e")
            lbl.pack(side="right")
            self.status_labels[key] = lbl

        # ---- 하단 바 ----
        footer = tk.Frame(self.root, bg=CARD, height=74, padx=24)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)

        self.save_label = tk.Label(
            footer, text="자동 저장됨 · 랜선을 뽑으면 운영모드에 바로 적용됩니다",
            bg=CARD, fg=TEAL, font=self._font(12, "bold"),
        )
        self.save_label.pack(side="left")

        btn_group = tk.Frame(footer, bg=CARD)
        btn_group.pack(side="right", pady=12)

        tk.Button(
            btn_group, text="보정 패턴", bg=TEAL_DARK, fg=TEAL, font=self._font(13, "bold"),
            relief="flat", padx=16, pady=10, cursor="hand2", command=self._show_pattern_overlay,
        ).pack(side="left", padx=5)

        tk.Button(
            btn_group, text="기본값", bg=CARD_ALT, fg=FG, font=self._font(13, "bold"),
            relief="flat", padx=16, pady=10, cursor="hand2", command=self._reset_defaults,
        ).pack(side="left", padx=5)

        tk.Button(
            btn_group, text="바탕화면", bg=CARD_ALT, fg=FG, font=self._font(13, "bold"),
            relief="flat", padx=18, pady=10, cursor="hand2", command=self.root.destroy,
        ).pack(side="left", padx=5)

        self.btn_reboot = tk.Button(
            btn_group, text="재부팅", bg=AMBER_DARK, fg=AMBER, font=self._font(13, "bold"),
            relief="flat", padx=18, pady=10, cursor="hand2", command=lambda: self._confirm_power("reboot"),
        )
        self.btn_reboot.pack(side="left", padx=5)

        self.btn_poweroff = tk.Button(
            btn_group, text="전원 끄기", bg=DANGER_DARK, fg="#fca5a5", font=self._font(13, "bold"),
            relief="flat", padx=18, pady=10, cursor="hand2", command=lambda: self._confirm_power("poweroff"),
        )
        self.btn_poweroff.pack(side="left", padx=5)

    # ---- 설정 변경 핸들러 ----
    def _save_and_refresh(self, note: str = "저장 완료 · 랜선을 뽑으면 운영모드에 적용됩니다") -> None:
        try:
            save_mask_config(self.cfg, self.config_path)
            self.save_label.configure(text=note, fg=TEAL)
        except OSError as exc:
            self.save_label.configure(text=f"저장 실패: {exc}", fg=DANGER)
        self._refresh_ui()

    def _set_mode(self, mode: str) -> None:
        self.cfg["mode"] = mode
        label = "불투명 채우기" if mode == "solid" else "모자이크"
        self._save_and_refresh(f"'{label}' 모드로 저장됨 · 랜선을 뽑으면 운영모드에 적용됩니다")

    def _set_color(self, bgr: tuple[int, int, int]) -> None:
        self.cfg["color"] = list(bgr)
        self._save_and_refresh()

    def _toggle_outline(self) -> None:
        self.cfg["outline"] = not self.cfg["outline"]
        self._save_and_refresh()

    def _step_mosaic(self, delta: int) -> None:
        self.cfg["mosaic_block"] = max(MOSAIC_MIN, min(MOSAIC_MAX, int(self.cfg["mosaic_block"]) + delta))
        self._save_and_refresh()

    def _step_dilate(self, delta: int) -> None:
        self.cfg["dilate"] = max(0, min(24, int(self.cfg["dilate"]) + delta))
        self._save_and_refresh()

    def _toggle_warp(self) -> None:
        self.cfg["warp_enabled"] = not bool(self.cfg.get("warp_enabled", False))
        state = "켜짐" if self.cfg["warp_enabled"] else "꺼짐"
        self._save_and_refresh(f"화면 왜곡 보정 {state} · 랜선을 뽑으면 운영모드에 적용됩니다")

    def _step_warp(self, delta: float) -> None:
        cur = float(self.cfg.get("warp_strength", 0.35))
        self.cfg["warp_strength"] = round(max(0.0, min(0.85, cur + delta)), 2)
        self.cfg["warp_enabled"] = self.cfg["warp_strength"] > 0.0
        self._save_and_refresh()

    def _show_pattern_overlay(self) -> None:
        """Tapo 캘리브레이션 스냅샷 촬영용 전체화면 점 격자 패턴을 띄운다 (터치하면 닫힘)."""
        if self._pattern_win is not None and self._pattern_win.winfo_exists():
            self._pattern_win.lift()
            return
        pat_bgr, _ = make_dot_pattern(1280, 720)
        ok, buf = cv2.imencode(".png", pat_bgr)
        if not ok:
            return
        win = tk.Toplevel(self.root)
        win.title("DONT LOOK ME 왜곡 보정 패턴")
        win.configure(bg="#f2f2f2")
        if self.fullscreen:
            win.attributes("-fullscreen", True)
        else:
            win.geometry("1280x720")
        self._pattern_photo = tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode("ascii"))
        lbl = tk.Label(win, image=self._pattern_photo, bg="#f2f2f2", bd=0, cursor="hand2")
        lbl.pack(fill="both", expand=True)

        def _close(_e=None):
            if win.winfo_exists():
                win.destroy()
            self._pattern_win = None

        lbl.bind("<Button-1>", _close)
        win.bind("<Escape>", _close)
        self._pattern_win = win

    def _reset_defaults(self) -> None:
        self.cfg = dict(DEFAULT_CONFIG)
        self._save_and_refresh("기본 설정으로 복원되었습니다")

    def _confirm_power(self, action: str) -> None:
        if self._pending_power == action:
            cmd = ["systemctl", action]
            if platform.system() != "Linux":
                self.save_label.configure(text=f"PC 테스트 모드: {' '.join(cmd)} 생략", fg=AMBER)
                self._reset_power_confirm()
                return
            subprocess.Popen(cmd)
            return

        self._reset_power_confirm()
        self._pending_power = action
        if action == "reboot":
            self.btn_reboot.configure(text="한 번 더: 재부팅", bg=AMBER, fg="#1a1204")
        else:
            self.btn_poweroff.configure(text="한 번 더: 종료", bg=DANGER, fg=FG)
        self._power_reset_job = self.root.after(4000, self._reset_power_confirm)

    def _reset_power_confirm(self) -> None:
        if self._power_reset_job:
            self.root.after_cancel(self._power_reset_job)
            self._power_reset_job = None
        self._pending_power = None
        self.btn_reboot.configure(text="재부팅", bg=AMBER_DARK, fg=AMBER)
        self.btn_poweroff.configure(text="전원 끄기", bg=DANGER_DARK, fg="#fca5a5")

    # ---- 화면 갱신 ----
    def _refresh_ui(self) -> None:
        mode = self.cfg["mode"]
        is_solid = mode == "solid"

        self.active_mode_pill.configure(
            text="현재 적용: 불투명 채우기" if is_solid else f"현재 적용: 모자이크 ({self.cfg['mosaic_block']}px)",
            fg=TEAL if is_solid else AMBER,
        )

        # 모드 카드 강조
        self.btn_solid.configure(
            bg=TEAL_DARK if is_solid else CARD_ALT,
            fg=TEAL if is_solid else MUTED,
            highlightthickness=2,
            highlightbackground=TEAL if is_solid else BORDER,
        )
        self.btn_mosaic.configure(
            bg=AMBER_DARK if not is_solid else CARD_ALT,
            fg=AMBER if not is_solid else MUTED,
            highlightthickness=2,
            highlightbackground=AMBER if not is_solid else BORDER,
        )

        # 세부 옵션 전환
        if is_solid:
            self.mosaic_frame.pack_forget()
            self.solid_frame.pack(fill="x")
            self.detail_title.configure(text="2. 불투명 채우기 옵션")
        else:
            self.solid_frame.pack_forget()
            self.mosaic_frame.pack(fill="x")
            self.detail_title.configure(text="2. 모자이크 옵션")

        # 색상 프리셋 선택 표시
        cur_color = tuple(int(c) for c in self.cfg["color"])
        for bgr, btn in self.color_buttons:
            selected = bgr == cur_color
            btn.configure(
                highlightthickness=3 if selected else 1,
                highlightbackground=TEAL if selected else BORDER,
            )

        # 윤곽선 토글
        if self.cfg["outline"]:
            self.btn_outline.configure(text="켜짐 (ON)", bg=TEAL_DARK, fg=TEAL)
        else:
            self.btn_outline.configure(text="꺼짐 (OFF)", bg=CARD_ALT, fg=MUTED)

        self.lbl_block.configure(text=f"{self.cfg['mosaic_block']} px")
        self.lbl_dilate.configure(text=f"{self.cfg['dilate']} px")

        warp_on = bool(self.cfg.get("warp_enabled", False))
        has_map = default_warp_path().is_file()
        if warp_on:
            self.btn_warp_toggle.configure(text="켜짐 (ON)", bg=TEAL_DARK, fg=TEAL)
        else:
            self.btn_warp_toggle.configure(text="꺼짐 (OFF)", bg=CARD, fg=MUTED)
        if has_map and warp_on:
            self.lbl_warp.configure(text="보정맵 사용", fg=TEAL)
        else:
            self.lbl_warp.configure(
                text=f"강도 {float(self.cfg.get('warp_strength', 0.35)):.2f}",
                fg=TEAL if warp_on else MUTED,
            )

        self._render_preview()

    def _render_preview(self) -> None:
        # dilate 미리보기 반영 (샘플 크기에 맞춰 절반 스케일 적용)
        dil = max(0, int(self.cfg["dilate"]) // 2)
        mask = self.scene_mask
        if dil > 0:
            k = 2 * dil + 1
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

        rendered = apply_mask(
            self.scene_bgr,
            mask,
            mode=self.cfg["mode"],
            color=tuple(int(c) for c in self.cfg["color"]),
            outline=bool(self.cfg["outline"]),
            mosaic_block=int(self.cfg["mosaic_block"]),
        )
        if bool(self.cfg.get("warp_enabled", False)):
            warper = DisplayWarper(
                enabled=True,
                strength=float(self.cfg.get("warp_strength", 0.35)),
            )
            rendered = warper.apply(rendered)
        ok, buf = cv2.imencode(".png", rendered)
        if ok:
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            self._preview_photo = tk.PhotoImage(data=b64)
            self.preview_label.configure(image=self._preview_photo)

    def _poll_status(self) -> None:
        status = _read_system_status()
        for key, lbl in self.status_labels.items():
            lbl.configure(text=status[key])
        self.root.after(2000, self._poll_status)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DONT LOOK ME 정비모드 터치 제어패널")
    p.add_argument("--config", default=None, help="설정 JSON 경로 (기본: DLM_MASK_CONFIG 또는 기본 경로)")
    p.add_argument("--windowed", action="store_true", help="전체화면 대신 1280x720 창으로 실행 (PC 테스트용)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config) if args.config else default_config_path()

    root = tk.Tk()

    def _handle_sigterm(*_):
        root.after(0, root.destroy)

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    ControlPanel(root, config_path=config_path, fullscreen=not args.windowed)
    root.mainloop()


if __name__ == "__main__":
    main()
