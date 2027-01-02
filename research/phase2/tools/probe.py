"""One engine, one input: records the real tensor shape and thread count; optional perf counters."""
import ctypes, json, os, platform, struct, sys, time
from pathlib import Path


def counters():
    """User-space hardware counters of this process, opened before any worker thread exists.

    Needs no extra package and no change to kernel.perf_event_paranoid (level 2 allows own user code).
    """
    arm = platform.machine() == "aarch64"
    events = dict(cycles=(0, 0), instructions=(0, 1), cache_references=(0, 2), cache_misses=(0, 3))
    if arm:
        events.update(l2_refill=(4, 0x17), stall_backend=(4, 0x24))
    libc, fds, err = ctypes.CDLL(None, use_errno=True), {}, {}
    for name, (kind, config) in events.items():
        attr = ctypes.create_string_buffer(struct.pack("IIQQQQQ", kind, 64, config, 0, 0, 3, 2 | 32 | 64) + bytes(16), 64)
        fd = libc.syscall(241 if arm else 298, attr, 0, -1, -1, 8)
        if fd < 0:
            err[name] = os.strerror(ctypes.get_errno())
        else:
            fds[name] = fd
    return fds, err


def read_counters(fds):
    return {k: struct.unpack("QQQ", os.read(fd, 24)) for k, fd in fds.items()}


FDS, ERR = counters() if len(sys.argv) > 6 and sys.argv[6] == "1" else ({}, {})
import cv2
src, weights, size, frames, out, use_perf = sys.argv[1:7]
frames = int(frames)
size = [int(v) for v in size.split("x")]
size = size[0] if len(size) == 1 else tuple(size)
from ultralytics import YOLO
import torch
model = YOLO(weights, task="segment")
cap = cv2.VideoCapture(src)
def nxt():
    ok, f = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, f = cap.read()
    return f
kw = dict(imgsz=size, conf=0.25, classes=[0], verbose=False, device="cpu")
f = nxt()
model.predict(f, **kw)
shape = list(model.predictor.preprocess([f]).shape)
m = model.predictor.model
net = getattr(m, "net", None) or getattr(getattr(m, "backend", None), "net", None)
info = dict(weights=weights, tensor=shape, torch_threads=torch.get_num_threads(),
            ncnn_threads=net.opt.num_threads if net is not None else None,
            backend=type(getattr(m, "backend", m)).__name__, format=str(getattr(m, "format", "pt")),
            affinity=sorted(os.sched_getaffinity(0)), frames=frames, perf="not requested")
if frames:
    for _ in range(20):
        model.predict(nxt(), **kw)
    before = read_counters(FDS)
    inf, t0, c0 = [], time.perf_counter(), time.process_time()
    for _ in range(frames):
        inf.append(model.predict(nxt(), **kw)[0].speed["inference"])
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    after = read_counters(FDS)
    if use_perf == "1":
        ev = {}
        for k in after:
            v, en, run = (y - x for x, y in zip(before[k], after[k]))
            ev[k] = dict(per_frame=v / frames, running_pct=100 * run / en if en else 0)
        info.update(perf="ok" if ev else "NA", errors=ERR, events=ev)
    inf.sort()
    info.update(wall_s=wall, fps=frames / wall, cpu_ms_per_frame=cpu * 1e3 / frames,
                inf_ms=sum(inf) / frames, inf_p95=inf[int(.95 * (frames - 1))])
Path(out).write_text(json.dumps(info, indent=2))
