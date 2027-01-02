"""Masks of the 60 picked frames: single frame and full tracking, three input sizes, product margin."""
import json, os, runpy, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
G, DIL = HERE / "gt", 18


def one(size, mode):
    import cv2, numpy as np
    import run as base
    pick = set(json.loads((G / "frames.json").read_text())["frames"])
    out = G / f"{mode}_{size}"
    out.mkdir(exist_ok=True)
    hw = base.SIZES[size].split("x")
    sys.path.insert(0, str(HERE / "main/src"))
    if mode == "single":
        from ultralytics import YOLO
        from person_mask import person_union_mask
        m = YOLO(base.ncnn(size), task="segment")
        for i in sorted(pick):
            f = cv2.imread(str(G / f"f{i:04d}.png"))
            r = m.predict(f, imgsz=(int(hw[0]), int(hw[1])), conf=.25, classes=[0], device="cpu", verbose=False)[0]
            u = person_union_mask(f.shape, r, DIL)
            cv2.imwrite(str(out / f"{i:04d}.png"), np.zeros(f.shape[:2], np.uint8) if u is None else u)
        return
    import gap_tracking
    real = gap_tracking.render

    def render(item, dilate, last, shape, style):
        got = {}

        def keep(img, mask):
            got["m"] = mask
            return style(img, mask)
        view = real(item, dilate, last, shape, keep)
        if item.number - 1 in pick:
            m = got.get("m")
            if m is None:       # HOLD shows an older masked picture, nothing of this frame gets out
                m = np.full((360, 640), 255 if item.state == gap_tracking.HOLD else 0, np.uint8)
            cv2.imwrite(str(out / f"{item.number - 1:04d}.png"), (m > 0).astype(np.uint8) * 255)
        return view
    gap_tracking.render = render
    script = str(HERE / "main/src/person_mask_tracking.py")
    sys.argv = [script, "--source", str(G / "raw.mp4"), "--weights", base.ncnn(size), "--imgsz", *hw,
                "--width", "640", "--height", "360", "--dilate", str(DIL), "--lan-mode", "lo", "--no-show"]
    runpy.run_path(script, run_name="__main__")


if len(sys.argv) == 3:
    one(int(sys.argv[1]), sys.argv[2])
else:
    import run as base
    (G / "PRED_DONE").unlink(missing_ok=True)
    for size in (256, 320, 416):
        for mode in ("single", "track"):
            base.wait_quiet()
            print(time.strftime("%H:%M:%S"), size, mode, flush=True)
            r = subprocess.run([sys.executable, __file__, str(size), mode], env=base.ENV, capture_output=True, text=True, cwd=HERE)
            got = len(list((G / f"{mode}_{size}").glob("*.png")))
            if r.returncode or got != 60 or "오류" in r.stdout:
                raise SystemExit(f"실패 {size} {mode} {got}\n{r.stdout[-800:]}\n{r.stderr[-1500:]}")
    (G / "PRED_DONE").write_text("ok")
    print("끝", flush=True)
