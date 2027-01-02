"""Records 90 s with the Pi camera, takes a frame every 1.5 s, writes label.html. stdout stays free for the tar."""
import base64, json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "main/src"))
sys.path.insert(0, str(HERE))
import cv2
import run as base
os.umask(0o077)
G, FPS, SEC, COUNT = HERE / "gt", 30, 90, 60
STEP = FPS * SEC // COUNT
PICK = [STEP * i + STEP // 2 for i in range(COUNT)]      # fixed before anything is recorded
CUES = [(0, "빈 방. 카메라 앞에서 비켜 있기"), (8, "천천히 걷기, 서 있기, 앉기"), (28, "빠르게 움직이기, 팔 휘두르기"),
        (43, "화면 가장자리에 몸 일부만 걸치기"), (58, "가구나 문 뒤에 반쯤 가려지기"), (68, "멀리 서서 작게 나오기"),
        (78, "두 명 이상 겹치기 (혼자면 카메라 가까이 오기)")]


def say(*a):
    print(*a, file=sys.stderr, flush=True)


def main():
    base.say = say
    G.mkdir(exist_ok=True)
    if (G / "frames.json").exists():
        old = G.with_name(time.strftime("gt_old_%Y%m%d_%H%M%S"))
        G.rename(old)
        G.mkdir()
        say("이전 녹화는 Pi의", old.name, "폴더로 옮겼다")
    base.wait_quiet()
    from camera import open_source
    cap = open_source("picamera", 640, 360, FPS)
    video = cv2.VideoWriter(str(G / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 360))
    try:
        for s in range(15, 0, -1):
            if s in (15, 10, 5, 3, 2, 1):
                say(f"\a{s}초 뒤 녹화 시작")
            end = time.monotonic() + 1
            while time.monotonic() < end:
                cap.read()          # let exposure and focus settle
        say("\a===== 녹화 시작 =====")
        n, bad, left, t0, stamps = 0, 0, list(CUES), time.monotonic(), []
        while n < FPS * SEC:
            ok, frame = cap.read()
            if not ok:
                bad += 1
                if bad > 100:
                    raise SystemExit("카메라 영상을 받지 못했다")
                continue
            if left and n >= left[0][0] * FPS:
                say(f"\a[{left[0][0]:>2}초] {left.pop(0)[1]}")
            video.write(frame)
            stamps.append(cap.last_meta.get("SensorTimestamp"))
            n += 1
    finally:
        cap.release()
        video.release()
    took = time.monotonic() - t0
    say(f"\a===== 녹화 끝 ===== {n}장, {took:.0f}초")
    # Everything below reads the saved file, so that models and people judge the very same pixels.
    cap, images, i = cv2.VideoCapture(str(G / "raw.mp4")), [], 0
    want = set(PICK)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            cv2.imwrite(str(G / f"f{i:04d}.png"), f)
            images.append(base64.b64encode(cv2.imencode(".jpg", f, [1, 96])[1]).decode())
        i += 1
    if i != FPS * SEC or len(images) != COUNT:
        raise SystemExit(f"영상 장수가 맞지 않는다: {i}, {len(images)}")
    lost = sum(max(0, round((b - a) * FPS / 1e9) - 1) for a, b in zip(stamps, stamps[1:]) if a and b)
    (G / "frames.json").write_text(json.dumps(dict(frames=PICK, seconds=took, lost=lost, size=[640, 360])))
    page = (HERE / "label_template.html").read_text(encoding="utf-8")
    (G / "label.html").write_text(page.replace("/*DATA*/", "const IDX=%s,IMG=%s;" % (json.dumps(PICK), json.dumps(images))),
                                  encoding="utf-8")
    say("60장을 뽑았다. 노트북으로 옮기는 중")


main()
