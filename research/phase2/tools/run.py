"""DON'T LOOK ME phase 2, stages A-D. Runs on the Pi, resumable. No images are written or sent.

Finished runs are kept in results/ and skipped on the next start.
"""
import csv, fcntl, hashlib, json, os, platform, shutil, signal, statistics as st, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
VIDEO = Path(os.environ.get("DLM_VIDEO", str(Path.home() / "research_30fps.mp4")))
FRAMES = int(os.environ.get("DLM_FRAMES", "2507"))
PROBE = int(os.environ.get("DLM_PROBE", "600"))
COOL = float(os.environ.get("DLM_COOL", "55"))
CPUS = sorted(os.sched_getaffinity(0))
PT = str(HERE / "seok/weights/yolov8n-seg.pt")
SIZES = {256: "160x256", 320: "192x320", 416: "256x416", 640: "384x640"}
ENV = dict(os.environ, LC_ALL="C.UTF-8", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MKL_NUM_THREADS="1", YOLO_AUTOINSTALL="False", PYTHONUNBUFFERED="1")
RUNNERS = ("person_mask.py", "person_mask_tracking.py", "record_raw.py")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def temp():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None


def sh(*a):
    try:
        return subprocess.check_output(a, text=True, stderr=subprocess.DEVNULL, timeout=8).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def cool():
    end = time.time() + 60
    while (temp() or 0) > COOL and time.time() < end:
        time.sleep(3)


def carrier():
    try:
        return Path("/sys/class/net/eth0/carrier").read_text().strip() == "1"
    except OSError:
        return False


def masking_on():
    import psutil
    return any(Path(v).name in RUNNERS for p in psutil.process_iter(["cmdline"]) for v in p.info["cmdline"] or [])


def wait_quiet():
    """Unplugging the cable starts the product service, which kills benchmark runs. Wait for maintenance mode."""
    told = False
    while masking_on() or ("DLM_FRAMES" not in os.environ and not carrier()):
        if not told:
            say("랜선이 빠졌거나 마스킹이 켜져 있다. 랜선을 다시 꽂으면 이어서 한다")
            told = True
        time.sleep(5)
    if told:
        time.sleep(10)


def cpu_table():
    import psutil
    t = {}
    for p in psutil.process_iter(["pid", "name", "cpu_times"]):
        c = p.info["cpu_times"]
        if c:
            t[p.info["pid"]] = (p.info["name"], c.user + c.system)
    return t


def ncnn(size):
    return str(HERE / f"models/v8n_{SIZES[size]}_ncnn_model")


def stop(p):
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        if p.poll() is not None:
            return
        try:
            os.killpg(p.pid, s)
            p.wait(12)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass


def full(engine, size, cores, rep, mode="base", tries=1):
    """The whole video through the team's runner, exactly as in phase 1."""
    import psutil
    name = f"{mode}_{engine}_s{size}_c{cores}_r{rep}"
    done = OUT / (name + ".json")
    if done.exists():
        d = json.loads(done.read_text())
        if d["status"] == "complete":
            say("이미 완료", name)
            return d
    wait_quiet()
    cool()
    log = OUT / (name + ".csv")
    log.unlink(missing_ok=True)
    app = HERE / ("main" if mode == "tracking" else "seok")
    weights = PT if engine == "pt" else ncnn(size)
    imgsz = [str(size)] if engine == "pt" else SIZES[size].split("x")
    cmd = ["taskset", "-c", ",".join(map(str, CPUS[:cores])), sys.executable]
    common = ["--source", str(VIDEO), "--weights", weights, "--imgsz", *imgsz, "--fps", "0",
              "--lan-mode", "--no-show", "--log", str(log)]
    if mode == "tracking":     # product defaults of main, nothing switched off
        cmd += ["src/person_mask_tracking.py", *common]
    else:                      # identical to phase 1
        cmd += ["src/person_mask.py", *common, "--conf", "0.25", "--dilate", "12",
                "--mask-mode", "solid", "--single", "--device", "cpu"]
    say("시작", name)
    d = dict(name=name, engine=engine, size=size, tensor=SIZES[size], cores=cores, repeat=rep, mode=mode,
             status="partial", started=time.time(), temp_start=temp())
    t0, rows, busy = time.monotonic(), [], cpu_table()
    with open(OUT / (name + ".txt"), "wb") as text:
        p = subprocess.Popen(cmd, cwd=app, env=ENV, stdout=text, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ps = psutil.Process(p.pid)
            while p.poll() is None:
                try:
                    c = ps.cpu_times()
                    flags = sh("vcgencmd", "get_throttled")
                    rows.append([round(time.monotonic() - t0, 2), ps.memory_info().rss, c.user + c.system,
                                 temp(), flags.split("=")[-1] if flags else None])
                except psutil.Error:
                    pass
                if time.monotonic() - t0 > 2400:
                    d["timeout"] = True
                    break
                try:
                    p.wait(1)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            stop(p)
    d.update(returncode=p.returncode, elapsed_s=time.monotonic() - t0, temp_end=temp())
    other = sorted(((v[1] - busy.get(k, (0, 0))[1], v[0]) for k, v in cpu_table().items() if k != p.pid), reverse=True)
    d["other_cpu_pct_of_core"] = [[n, round(100 * c / d["elapsed_s"], 1)] for c, n in other[:6] if c > 0]
    with open(OUT / (name + "_res.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "rss", "cpu_s", "temp_c", "throttled"])
        w.writerows(rows)
    frames = list(csv.DictReader(open(log, encoding="utf-8"))) if log.exists() else []
    d["frames"] = len(frames)
    ok = p.returncode == 0 and len(frames) == FRAMES and all(r.get("status", "ok") == "ok" for r in frames)
    if frames:
        d.update(rss_peak_mib=max((r[1] for r in rows), default=0) / 2**20,
                 cpu_ms_per_frame=(rows[-1][2] if rows else 0) * 1e3 / len(frames),
                 temp_max=max((r[3] for r in rows if r[3]), default=None),
                 throttled=sorted({r[4] for r in rows if r[4] not in (None, "0x0")}),
                 fps_process=len(frames) / d["elapsed_s"])   # phase 1 definition, includes model load
        if "work_ms" in frames[0]:
            def col(k):
                return sorted(float(r[k]) for r in frames if r.get(k) not in (None, ""))
            span = float(frames[-1]["t_s"]) - float(frames[0]["t_s"])
            d["fps"] = (len(frames) - 1) / span if span else None
            for k in ("pre_ms", "inf_ms", "post_ms", "predict_ms", "mask_ms", "work_ms"):
                v = col(k)
                if v:
                    d[k], d[k + "_p95"] = sum(v) / len(v), v[int(.95 * (len(v) - 1))]
            d["detect_pct"] = 100 * sum(int(r["n_person"] or 0) > 0 for r in frames) / len(frames)
            d["mask_frac_pct"] = 100 * sum(float(r["mask_frac"] or 0) for r in frames) / len(frames)
        else:
            d["fps"] = d["fps_process"]
            states = {}
            for r in frames:
                states[r.get("state")] = states.get(r.get("state"), 0) + 1
            d["states"] = states
    d["status"] = "complete" if ok else "failed"
    done.write_text(json.dumps(d, indent=2))
    say("  ->", d["status"], f"{d.get('fps') or 0:.2f} FPS, 추론 {d.get('inf_ms', 0):.1f} ms, 최고 {d.get('temp_max')}도")
    if not ok and tries < 3 and "[LAN] OPERATION" in (OUT / (name + ".txt")).read_text(errors="replace"):
        say("랜선이 빠져서 멈췄다. 이 측정만 처음부터 다시 한다")
        time.sleep(5)
        return full(engine, size, cores, rep, mode, tries + 1)
    if not ok:
        raise SystemExit(f"실패: {name}. results/{name}.txt 를 확인할 것")
    return d


def probe(engine, size, cores, tag, frames, perf):
    out = OUT / f"probe_{tag}.json"
    if out.exists():
        return json.loads(out.read_text())
    wait_quiet()
    if frames:
        cool()
    say("점검" if not frames else "병목 검사", tag)
    r = subprocess.run(["taskset", "-c", ",".join(map(str, CPUS[:cores])), sys.executable, str(HERE / "probe.py"),
                        str(VIDEO), PT if engine == "pt" else ncnn(size),
                        str(size) if engine == "pt" else SIZES[size], str(frames), str(out), str(int(perf))],
                       env=ENV, capture_output=True, text=True, timeout=1800)
    if r.returncode:
        raise SystemExit("엔진 점검 실패 " + tag + "\n" + r.stderr[-1500:])
    return json.loads(out.read_text())


def med(runs, k="fps"):
    v = [r[k] for r in runs if r.get(k) is not None]
    return st.median(v) if v else None


def main():
    import psutil
    signal.signal(signal.SIGTERM, signal.default_int_handler)   # stop the child too
    OUT.mkdir(exist_ok=True)
    (OUT / "DONE").unlink(missing_ok=True)
    lock = open(HERE / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("이미 실험이 돌고 있다")
    if not VIDEO.is_file():
        raise SystemExit(f"시험 영상이 없다: {VIDEO}")
    if len(CPUS) < 4 and "DLM_FRAMES" not in os.environ:
        raise SystemExit("CPU 코어 4개가 필요하다")
    import cv2
    n = int(cv2.VideoCapture(str(VIDEO)).get(cv2.CAP_PROP_FRAME_COUNT))
    if n != FRAMES:
        raise SystemExit(f"영상 프레임 수가 다르다: {n} (기대 {FRAMES})")
    wait_quiet()
    import importlib.metadata as md

    def ver(x):
        try:
            return md.version(x)
        except md.PackageNotFoundError:
            return None
    vers = {x: ver(x) for x in ("torch", "ultralytics", "ncnn", "numpy", "psutil")}
    if not vers["ncnn"]:
        raise SystemExit("Pi 가상환경에 ncnn 패키지가 없다")
    (OUT / "environment.json").write_text(json.dumps(dict(
        versions=vers, python=platform.python_version(), kernel=platform.release(), arch=platform.machine(),
        cpus=CPUS, perf=sh("perf", "--version"), paranoid=sh("cat", "/proc/sys/kernel/perf_event_paranoid"),
        governor=sh("cat", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        commits=(HERE / "commits.txt").read_text().split(), video_sha256=hashlib.sha256(VIDEO.read_bytes()).hexdigest(),
        weights_sha256=hashlib.sha256(Path(PT).read_bytes()).hexdigest()), indent=2))
    say("버전", vers)

    top = min(4, len(CPUS))
    half = max(1, top // 2)
    # Gate: both engines must see the same tensor, otherwise the comparison is void.
    for s in SIZES:
        a = probe("pt", s, top, f"shape_pt_{s}", 0, False)
        b = probe("ncnn", s, top, f"shape_ncnn_{s}", 0, False)
        if a["tensor"] != b["tensor"] or "NCNN" not in b["backend"].upper() + b["format"].upper():
            raise SystemExit(f"텐서 크기나 엔진이 다르다: {a} / {b}")
        say("텐서 일치", s, a["tensor"], "스레드 pt", a["torch_threads"], "ncnn", b["ncnn_threads"])

    say("[A] NCNN 입력 크기 4종")
    res = {s: [full("ncnn", s, top, 1)] for s in (320, 256, 416, 640)}
    ok = [s for s in SIZES if res[s][0]["fps"] >= 30]
    cand = max(ok) if ok else max(SIZES, key=lambda s: res[s][0]["fps"])
    order = sorted(SIZES)
    near = order[min(order.index(cand) + 1, 3)]
    keep = list(dict.fromkeys([320, cand, near]))
    say("후보", cand, "반복 대상", keep)
    for rep in (2, 3):
        for s in keep:
            res[s].append(full("ncnn", s, top, rep))
    say("[A] PyTorch 320 기준 다시 측정 (같은 코드, 같은 텐서)")
    pt = [full("pt", 320, top, r) for r in (1, 2, 3)]

    say("[B] 후보", cand, half, "코어")
    two = [full("ncnn", cand, half, r) for r in (1, 2, 3)]
    if top == 4 and cand != 320:   # extra check: does leaving one core free remove the stalls?
        full("ncnn", 320, 3, 1)
    # Same frames, same model: masks are the same, so speed decides.
    cores = half if med(two) >= 30 else top

    say("[C] CPU와 메모리 병목")
    for r in (1, 2, 3):
        for e in ("pt", "ncnn"):
            d = probe(e, 320, top, f"perf_{e}_r{r}", PROBE, True)
            say("  ", e, r, f"{d['fps']:.1f} FPS", "perf:", d["perf"])

    say("[D] 트래킹 켜고 전체 영상 (main 최신 코드)")
    d = full("ncnn", cand, cores, 1, "tracking")

    (OUT / "decision.json").write_text(json.dumps(dict(
        candidate=cand, tensor=SIZES[cand], cores=cores, repeated=keep,
        ncnn_fps={s: med(v) for s, v in res.items()}, pt320_fps=med(pt), two_core_fps=med(two),
        tracking_fps=d["fps"]), indent=2))
    (OUT / "DONE").write_text(time.strftime("%F %T"))
    say("모두 끝. 후보 입력", SIZES[cand], "코어", cores, "트래킹 켬", f"{d['fps']:.1f} FPS")


if __name__ == "__main__":
    main()
