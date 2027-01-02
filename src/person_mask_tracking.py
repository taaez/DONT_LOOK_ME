"""카메라/영상에서 사람을 가리고, 놓친 프레임은 앞뒤 프레임과 예측 위치로 가린다.

규칙과 설정값 설명: docs/놓친프레임보간.md

    # 설치할 때 한 번, 방을 비우고 빈 방 사진을 찍는다
    python src/person_mask_tracking.py --source picamera --capture-background data/background.png
    # 실행
    python src/person_mask_tracking.py --source picamera --background data/background.png --fullscreen
"""
import argparse
from collections import deque
import csv
from pathlib import Path
import signal
import time

import cv2
import numpy as np

from camera import open_source
from display_warp import DisplayWarper
from gap_tracking import COVERED, DETECTED, HOLD, TRACKED, Frame, GapTracker, Person, render
from lan_mode import LanMode, add_lan_mode
from mask_smoothing import MaskSmoother
from mask_style import VALID_MODES, apply_mask, load_mask_config

PERSON_CLASS = 0
COLORS = {DETECTED: (0, 255, 0), TRACKED: (0, 200, 255), COVERED: (0, 128, 255), HOLD: (0, 0, 255)}


def keep_empty_masks_predictor(mask_threshold=0.5):
    """마스크가 빈 사람도 버리지 않는 YOLO 예측기.

    ultralytics는 박스는 찾았지만 마스크가 빈 검출을 결과에서 말없이 지운다.
    그러면 박스로 가릴 기회도 없으므로, 지우는 단계를 뺀 예측기를 쓴다.
    """
    from ultralytics.engine.results import Results
    from ultralytics.models.yolo.segment import SegmentationPredictor
    from ultralytics.utils import ops

    class Predictor(SegmentationPredictor):
        def construct_result(self, pred, img, orig_img, img_path, proto):
            masks = None
            if len(pred):
                pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
                masks = native_masks(proto, pred[:, 6:], pred[:, :4], orig_img.shape[:2], mask_threshold)
            return Results(orig_img, path=img_path, names=self.model.names,
                           boxes=pred[:, :6], masks=masks)

    return Predictor


def native_masks(protos, coeffs, boxes, shape, threshold=0.5):
    """ops.process_mask_native와 같되, 마스크 확률 기준을 바꿀 수 있다.

    ultralytics는 확률 0.5(로짓 0)를 기준으로 0/1 마스크를 만든다. 기준을 낮추면 경계의
    애매한 픽셀(손, 머리카락, 겹친 경계)까지 사람으로 칠한다. 상자 밖은 여전히 잘라낸다.
    """
    import math
    import torch
    from ultralytics.utils import ops
    if threshold == 0.5:
        return ops.process_mask_native(protos, coeffs, boxes, shape)
    c, mh, mw = protos.shape
    if coeffs.shape[0] == 0:
        return torch.zeros((0, *shape), dtype=torch.uint8, device=coeffs.device)
    logit = math.log(threshold / (1 - threshold))
    logits = (coeffs @ protos.float().view(c, -1)).view(-1, mh, mw)
    masks = ops.scale_masks(logits[None], shape)[0].gt_(logit).byte()
    return ops.crop_mask(masks, boxes)


class ByteTrack:
    """YOLO(ultralytics) 내장 ByteTrack.

    model.track()은 아직 확정되지 않은 사람을 결과에서 빼므로 쓰지 않는다.
    predict() 결과를 직접 넣고, 번호와 놓친 사람의 칼만 예측 위치만 꺼내 쓴다.
    """

    def __init__(self, high_conf, low_conf, track_buffer):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml
        cfg = YAML.load(check_yaml("bytetrack.yaml"))
        cfg.update(track_high_thresh=high_conf, new_track_thresh=high_conf,
                   track_low_thresh=low_conf, track_buffer=track_buffer)
        self.tracker = BYTETracker(IterableSimpleNamespace(**cfg))

    def update(self, boxes, shape):
        """(검출 순서 -> 번호, 놓친 번호 -> 예측 박스). boxes가 None이면 검출 0명으로 한 프레임 진행한다."""
        from ultralytics.engine.results import Boxes
        if boxes is None:
            boxes = Boxes(np.zeros((0, 6), np.float32), shape[:2])
        self.tracker.update(boxes)
        now = self.tracker.frame_id
        ids = {int(t.idx): int(t.track_id) for t in self.tracker.tracked_stracks if t.frame_id == now}
        lost = {}
        for t in self.tracker.lost_stracks:
            x, y, w, h = t.xywh
            w, h = max(w, 1), max(h, 1)     # 오래 예측하면 크기가 음수가 될 수 있다
            lost[int(t.track_id)] = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        return ids, lost


def detect_people(boxes, masks, shape, ids):
    """YOLO 결과(numpy)를 Person 목록으로 바꾼다. 마스크가 비어 있으면 박스 전체를 마스크로 쓴다."""
    if masks is not None and masks.shape[1:] != tuple(shape[:2]):
        raise ValueError(f"마스크 크기가 화면과 다름: {masks.shape[1:]} != {shape[:2]}")
    h, w = shape[:2]
    people = []
    for i, (box, score) in enumerate(zip(boxes.xyxy, boxes.conf)):
        mask = masks[i] > 0.5 if masks is not None else np.zeros((h, w), bool)
        if not mask.any():
            x1, y1 = np.floor(box[:2]).astype(int).clip(0)
            x2, y2 = np.ceil(box[2:]).astype(int)
            mask = np.zeros((h, w), bool)
            mask[y1:y2, x1:x2] = True
            if not mask.any():
                continue
        people.append(Person(mask, box, float(score), ids.get(i)))
    return people


class Source:
    """카메라가 실패해도 프로그램을 끝내지 않고 다시 여는 입력."""

    def __init__(self, args):
        self.args = args
        # 카메라와 스트림만 다시 연다. 영상 파일은 끝나면 끝이다.
        self.live = (args.source == "picamera" or args.source.isdigit() or "://" in args.source)
        self.cap = None
        self.failures = 0
        self.next_open = 0.0

    def open(self):
        self.close()
        try:
            cap = open_source(self.args.source, self.args.width, self.args.height, self.args.fps)
            if cap.isOpened():
                self.cap = cap
            else:
                cap.release()
        except Exception as exc:
            print(f"[카메라] 열기 실패: {exc}", flush=True)
        return self.cap is not None

    def read(self):
        """화면 또는 None. 카메라 실패가 max_gap번을 넘으면 닫고 다시 연다."""
        image = None
        if self.cap is not None:
            try:
                ok, frame = self.cap.read()
                image = frame if ok else None
            except Exception as exc:
                print(f"[카메라] 읽기 실패: {exc}", flush=True)
        if image is not None:
            if self.failures:
                print(f"[카메라] {self.failures}번 실패 뒤 복구됨", flush=True)
            self.failures = 0
            return image
        if not self.live:
            return None
        self.failures += 1
        if self.failures > self.args.max_gap and time.monotonic() >= self.next_open:
            print("[카메라] 다시 여는 중", flush=True)
            self.open()
            self.next_open = time.monotonic() + self.args.reopen_delay
        time.sleep(1 / max(self.args.fps, 1) if self.failures <= self.args.max_gap else 0.2)
        return None

    def close(self):
        cap, self.cap = self.cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception as exc:
                print(f"[카메라] 닫기 실패: {exc}", flush=True)


def capture_background(source, predict, path):
    """빈 방 사진을 찍는다. 여러 장의 중앙값을 써서 노이즈와 잠깐 지나간 것을 줄인다."""
    if not source.open():
        raise SystemExit("카메라를 열 수 없음")
    frames = []
    try:
        for i in range(90):         # 앞의 60장은 자동 노출/초점이 안정될 때까지 버린다
            image = source.read()
            if image is not None and i >= 60:
                frames.append(image)
    finally:
        source.close()
    if len(frames) < 10:
        raise SystemExit("화면을 충분히 받지 못해 저장하지 않음")
    for image in frames[::10]:
        if len(predict(image)[0]):
            raise SystemExit("사람이 보여서 저장하지 않음. 방을 비우고 다시 실행하세요.")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(path, np.median(frames, axis=0).astype(np.uint8)):
        raise SystemExit(f"저장 실패: {path}")
    print(f"빈 방 사진 저장: {path}  (사람이 없는지 직접 열어 확인하세요)")


def draw_rec(view, status):
    """오른쪽 아래에 원본 보관 상태(REC OK/WAIT/FAIL)를 표시한다."""
    text = f"REC {status}"
    color = {"OK": (0, 200, 0), "WAIT": (0, 200, 255)}.get(status, (0, 0, 255))
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    pos = (view.shape[1] - w - 10, view.shape[0] - 12)
    cv2.putText(view, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(view, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_lan_mode(p)
    p.add_argument("--source", default="0")
    p.add_argument("--weights", default=str(Path(__file__).resolve().parents[1] / "weights/yolov8n-seg.pt"))
    p.add_argument("--imgsz", type=int, nargs="+", default=[320], metavar="N",
                   help="YOLO 입력 크기. 하나면 정사각형, 둘이면 세로 가로 (예: 224 384). "
                        "NCNN 모델은 변환한 크기를 그대로 적어야 한다 (안 그러면 정사각형으로 돌아 느려짐)")
    p.add_argument("--conf", type=float, default=0.25, help="이 이상이면 무조건 가림")
    p.add_argument("--mask-threshold", type=float, default=0.5,
                   help="마스크 확률 기준. 낮추면 경계와 작은 조각(손, 얼굴)까지 더 칠함 (ultralytics 기본 0.5)")
    p.add_argument("--nms-iou", type=float, default=0.7,
                   help="겹친 상자 정리 기준 (ultralytics 기본 0.7). 0.9로 올려도 노출은 거의 같고 중복 검출만 늘었다")
    p.add_argument("--low-conf", type=float, default=0.1, help="이 이상이면 기존 사람과 이어질 때만 가림")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--max-gap", type=int, default=3, help="보간하려고 기다리는 최대 프레임 수")
    p.add_argument("--min-iou", type=float, default=0.15)
    p.add_argument("--max-distance", type=float, default=0.25, help="화면 대각선 대비 최대 이동 거리")
    p.add_argument("--same-overlap", type=float, default=0.5, help="가리던 자리와 이만큼 겹치면 같은 사람")
    p.add_argument("--track-buffer", type=int, default=22, help="ByteTrack이 놓친 번호를 기억하는 프레임 수")
    p.add_argument("--max-cover", type=float, default=1.5,
                   help="놓친 사람을 가리는 최대 시간(초). 짧으면 잔상이, 길면 노출이 줄어듦. 0이면 제한 없음")
    p.add_argument("--edge-cover", type=float, default=0.4, metavar="SEC",
                   help="화면 가장자리(위, 아래, 왼쪽, 오른쪽)로 점점 얇아지며 빠져나가는 모습이 보였던 사람을 가리는 최소 시간(초). "
                        "그 속도로 다 빠져나갔을 시간이 지나야 푼다. 얇게 서 있기만 한 사람은 --max-cover까지 가림. 음수면 끔")
    p.add_argument("--background", help="빈 방 사진 (선택). 빈 자리의 가림을 더 일찍 풂")
    p.add_argument("--capture-background", metavar="PATH", help="빈 방 사진을 찍어 저장하고 종료")
    p.add_argument("--cover-changes", action="store_true",
                   help="놓친 동안 마지막으로 잡힌 프레임과 달라진 곳도 가림 (노출은 줄고 과다 가림은 늘어남)")
    p.add_argument("--reopen-delay", type=float, default=3, help="카메라를 다시 여는 간격(초)")
    p.add_argument("--dilate", type=int, default=None,
                   help="마스크 경계를 넓히는 픽셀 (기본: 설정 파일, 없으면 18. docs/1229_트래킹_수정.md 참고)")
    p.add_argument("--mask-config", default=None,
                   help="정비모드 제어패널 설정 JSON (기본: DLM_MASK_CONFIG 또는 기본 경로)")
    p.add_argument("--mask-mode", choices=VALID_MODES, default=None, help="solid(단색) / mosaic(모자이크). 기본: 설정 파일")
    p.add_argument("--mosaic-block", type=int, default=None, help="모자이크 블록 크기(px). 기본: 설정 파일")
    p.add_argument("--mask-outline", action="store_true", default=None, help="단색일 때 외곽선 표시. 기본: 설정 파일")
    p.add_argument("--color", default=None, help="가림 색 B,G,R. 기본: 설정 파일 (40,40,40)")
    p.add_argument("--warp", action="store_true", default=None, help="Tapo 화면 역왜곡 보정 켜기 (기본: 설정 파일)")
    p.add_argument("--warp-map", default=None, help="역왜곡 보정 맵(.npz) 경로 (기본: DLM_WARP_MAP 또는 기본 경로)")
    p.add_argument("--warp-strength", type=float, default=None,
                   help="보정 맵이 없을 때 방사형 핀쿠션 강도 (0.0~0.85, 기본: 설정 파일)")
    p.add_argument("--hold-mask", type=float, default=0.0, metavar="SEC",
                   help="최근 SEC초의 가림 영역을 합쳐 칠함 (얼굴/손 깜빡임 방지). 0이면 끔")
    p.add_argument("--group-fill", action="store_true",
                   help="실험(비추천): 사람 마스크 2개 이상이 붙은 덩어리를 볼록 껍질로 채움. 겹친 사람이 한 덩어리로 보임")
    p.add_argument("--drop-frames", default="", help="시험용: 이 번호의 검출을 버림. 예: 2,4")
    p.add_argument("--vault", default=None, metavar="FOLDER",
                   help="원본을 1분 단위로 잠가서 보관할 폴더 (예: ~/vault). docs/원본보관_설정.md 참고")
    p.add_argument("--vault-keys", default=str(Path.home() / "vault_keys.txt"),
                   help="잠그는 열쇠(age1...)가 적힌 파일. 한 줄에 하나, 여러 개 가능")
    p.add_argument("--vault-hours", type=float, default=24, help="보관 시간. 지나면 자동 삭제")
    p.add_argument("--vault-segment", type=float, default=60, help="파일 하나의 길이(초)")
    p.add_argument("--vault-fps", type=float, default=None,
                   help="보관 영상의 FPS (기본: --fps와 같음). 낮추면 CPU와 용량이 준다")
    p.add_argument("--vault-tmp", default="/dev/shm/dontlookme",
                   help="잠그기 전 원본을 잠깐 두는 메모리 폴더")
    p.add_argument("--save")
    p.add_argument("--log")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--fullscreen", action="store_true")
    args = p.parse_args()
    cfg = load_mask_config(args.mask_config)
    args.dilate = cfg["dilate"] if args.dilate is None else args.dilate
    args.mask_mode = args.mask_mode or cfg["mode"]
    args.mosaic_block = cfg["mosaic_block"] if args.mosaic_block is None else args.mosaic_block
    args.mask_outline = cfg["outline"] if args.mask_outline is None else args.mask_outline
    # 명령줄에서 보정 관련 값을 하나라도 주면 켠다. 설정 파일 값으로 채우기 전에 판단해야 한다
    # (채운 뒤에 보면 warp_strength가 늘 있어서 설정이 꺼져 있어도 항상 켜진다).
    args.warp_enabled = (cfg["warp_enabled"] or args.warp is True
                         or args.warp_map is not None or args.warp_strength is not None)
    args.warp_strength = cfg["warp_strength"] if args.warp_strength is None else args.warp_strength
    try:
        args.color = tuple(int(c) for c in (args.color.split(",") if args.color else cfg["color"]))
    except ValueError:
        p.error("--color는 B,G,R 숫자 3개")
    if len(args.color) != 3 or args.mosaic_block < 4:
        p.error("설정값이 잘못됨")
    if (args.max_gap < 1 or args.dilate < 0 or args.hold_mask < 0 or not 0 < args.nms_iou <= 1 or not 0 < args.mask_threshold < 1
            or not 0 <= args.min_iou <= 1 or args.max_distance <= 0
            or not 0 < args.same_overlap <= 1 or not 0 < args.low_conf <= args.conf
            or args.track_buffer < args.max_gap or args.max_cover < 0):
        p.error("설정값이 잘못됨")
    if len(args.imgsz) > 2 or min(args.imgsz) < 32:
        p.error("--imgsz는 숫자 1개 또는 2개(세로 가로)")
    args.imgsz = args.imgsz[0] if len(args.imgsz) == 1 else tuple(args.imgsz)
    return args


def _stop(*_):
    raise KeyboardInterrupt


def main():
    # systemd가 끌 때(SIGTERM)도 finally를 거쳐 보관 중이던 원본을 잠그고 끝낸다.
    signal.signal(signal.SIGTERM, _stop)
    args = parse_args()
    lan = LanMode(args.lan_mode) if args.lan_mode else None
    drops = {int(x) for x in args.drop_frames.split(",") if x.strip()}

    from ultralytics import YOLO
    model = YOLO(args.weights, task="segment")
    predictor = keep_empty_masks_predictor(args.mask_threshold)

    def predict(image):
        """(박스, 마스크)를 numpy로. retina_masks=True라 마스크는 원본 화면 크기다."""
        result = model.predict(image, predictor=predictor, imgsz=args.imgsz, conf=args.low_conf, iou=args.nms_iou,
                               classes=[PERSON_CLASS], retina_masks=True, verbose=False)[0]
        return (result.boxes.cpu().numpy(),
                None if result.masks is None else result.masks.data.cpu().numpy())

    source = Source(args)
    if args.capture_background:
        capture_background(source, predict, args.capture_background)
        return
    background = None
    if args.background:
        background = cv2.imread(args.background)
        if background is None:
            raise SystemExit(f"빈 방 사진을 읽을 수 없음: {args.background}")

    if not source.open() and not source.live:
        raise SystemExit("영상을 열 수 없음")
    byte = ByteTrack(args.conf, args.low_conf, args.track_buffer)
    tracker = GapTracker(args.max_gap, args.min_iou, args.max_distance, args.same_overlap,
                         args.conf, args.max_cover, background, cover_changes=args.cover_changes,
                         edge_cover=args.edge_cover if args.edge_cover >= 0 else None)
    fps = (source.cap.get(cv2.CAP_PROP_FPS) if source.cap else 0) or args.fps or 15
    vault = None
    if args.vault:
        from vault import RawVault
        vault = RawVault(Path(args.vault).expanduser(), Path(args.vault_keys).expanduser(),
                         hours=args.vault_hours, segment=args.vault_segment,
                         fps=args.vault_fps or args.fps or 15, tmp=args.vault_tmp)
        if args.save:
            print("[주의] --save는 화면을 그대로 내보낸다. 실제 장치에서는 쓰지 않는다", flush=True)
    print(f"마스킹 설정: mode={args.mask_mode}, dilate={args.dilate}, color={args.color}, "
          f"outline={args.mask_outline}, mosaic_block={args.mosaic_block}", flush=True)
    warper = DisplayWarper(enabled=args.warp_enabled, map_path=args.warp_map, strength=args.warp_strength)
    if warper.active:
        print(f"화면 역왜곡 보정: {warper.description}", flush=True)

    def style(image, mask):
        return apply_mask(image, mask, mode=args.mask_mode, color=args.color,
                          outline=args.mask_outline, mosaic_block=args.mosaic_block)

    smoother = MaskSmoother(args.hold_mask, args.group_fill)
    recent, missed = deque(maxlen=8), deque(maxlen=16)
    writer = log = last_view = None
    number = 0
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        log = open(args.log, "w", newline="", encoding="utf-8")
        csv_out = csv.DictWriter(log, fieldnames=["frame", "state", "anchors", "inference_missed",
                                                  "captured_s", "output_delay_ms"])
        csv_out.writeheader()
    if args.fullscreen and not args.no_show:
        cv2.namedWindow("tracking", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("tracking", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def output(item):
        nonlocal writer, last_view
        recent.appendleft(f"#{item.number}:{item.state}")
        smoother.apply(item)
        view = render(item, args.dilate, last_view, (args.height, args.width, 3), style)
        color = COLORS[item.state]
        if item.state == HOLD:      # 멈춘 화면을 실시간으로 착각하지 않게 작은 표시를 띄운다
            cv2.circle(view, (view.shape[1] - 62, 14), 5, color, -1)
            cv2.putText(view, "HOLD", (view.shape[1] - 52, 19), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, color, 1, cv2.LINE_AA)
        else:
            last_view = view.copy()
        if not lan or lan.maintenance():
            panel = np.zeros((150, view.shape[1], 3), np.uint8)
            lines = [f"FRAME #{item.number}  {item.state}  anchors={item.anchors or '-'}",
                     "MISSED (newest first): " + ",".join(map(str, missed)),
                     "RECENT: " + " ".join(list(recent)[:4]),
                     " ".join(list(recent)[4:]),
                     "GREEN=detected YELLOW=tracked ORANGE=covered RED=hold"]
            for i, line in enumerate(lines):
                cv2.putText(panel, line, (8, 23 + 27 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, color, 1, cv2.LINE_AA)
            if not lan:
                view = np.vstack([panel, view])
            else:
                # 모드가 바뀌어도 녹화 화면 크기가 같게 유지한다.
                rows = min(len(panel), len(view))
                view[:rows] = panel[:rows]
                cv2.putText(view, "MAINTENANCE", (8, len(view) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        if vault:
            draw_rec(view, vault.status())
        if args.save:
            if writer is None:
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                size = (view.shape[1], view.shape[0])
                writer = (cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, size), size)
                if not writer[0].isOpened():
                    raise RuntimeError("녹화 파일을 열 수 없음")
            same_size = (view.shape[1], view.shape[0]) == writer[1]
            writer[0].write(view if same_size else cv2.resize(view, writer[1]))
        if log:
            csv_out.writerow(dict(frame=item.number, state=item.state, anchors=item.anchors,
                                  inference_missed=int(item.state != DETECTED),
                                  captured_s=item.time,
                                  output_delay_ms=round((time.monotonic() - item.captured_at) * 1000, 2)))
            log.flush()
        if not args.no_show:
            cv2.imshow("tracking", warper.apply(view))
            return cv2.waitKey(1) & 0xFF == ord("q")
        return False

    try:
        while True:
            image = source.read()
            if image is None and not source.live:
                break               # 영상 파일 끝
            number += 1
            captured_at = time.monotonic()
            if vault and image is not None:
                vault.push(image)   # 가리기 전 원본. 잠가서 보관하고, 저장이 밀려도 기다리지 않는다
            item = Frame(number, captured_at if source.live else (number - 1) / fps, image,
                         captured_at=captured_at)
            if image is not None:
                try:
                    boxes, masks = predict(image)
                    if number in drops:
                        boxes = None
                    ids, item.predictions = byte.update(boxes, image.shape)
                    if boxes is not None:
                        item.people = detect_people(boxes, masks, image.shape, ids)
                except Exception as exc:
                    print(f"#{number} 추론 오류: {exc}", flush=True)
                    item.error, item.people, item.predictions = True, [], {}
                    try:
                        _, item.predictions = byte.update(None, image.shape)  # 놓친 것과 똑같이 예측만 진행
                    except Exception as exc:
                        print(f"#{number} 트래커 오류: {exc}", flush=True)
            if not item.people:
                missed.appendleft(number)
            stop = False
            for ready in tracker.push(item):
                stop = output(ready) or stop
            if stop:
                break
    except KeyboardInterrupt:
        pass
    finally:
        for ready in tracker.flush():
            output(ready)
        source.close()
        if vault:
            vault.close()
        if writer:
            writer[0].release()
        if log:
            log.close()
        if not args.no_show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
