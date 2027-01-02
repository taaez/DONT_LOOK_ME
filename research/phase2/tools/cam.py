"""Stage E: real camera, real display, tracking on. Writes numbers only."""
import csv, json, os, shlex, signal, statistics as st, subprocess, sys, time
from pathlib import Path
import run as base          # helpers from the earlier stages

OUT, say = base.OUT, base.say
MIN = float(os.environ.get("DLM_MIN", "20"))
CUES = [(0, "빈 방. 카메라 앞에서 비켜 있기"), (1, "천천히 걷기, 서 있기, 앉기"), (3, "빠르게 움직이기, 팔 휘두르기"),
        (4, "화면 가장자리에 몸 일부만 걸치기"), (5, "가구나 문 뒤에 반쯤 가려지기"), (6, "멀리 서서 작게 나오기"),
        (7, "두 명 이상 겹쳐 지나가기"), (8, "이제 평소처럼 지내면 된다. 가끔 앞을 지나다니기")]


def q(v, p):
    v = sorted(v)
    return round(v[int(p * (len(v) - 1))], 1) if v else None


def vault_args():
    """Keep raw-video protection exactly as the installed product has it."""
    try:
        for line in Path("/etc/default/dontlookme").read_text().splitlines():
            if line.startswith("DLM_VAULT="):
                return [os.path.expanduser(a) for a in shlex.split(shlex.split(line.split("=", 1)[1] or "''")[0])]
    except (OSError, IndexError, ValueError):
        pass
    return []


def camera(fps, minutes, cues, size=256, cores=2):
    import psutil
    name = f"E_s{size}_c{cores}_f{fps}"
    n = 1
    while (OUT / f"{name}_r{n}.json").exists():
        n += 1
    name += f"_r{n}"
    log, stamps, text = OUT / (name + ".csv"), OUT / (name + "_sensor.csv"), OUT / (name + ".txt")
    vault = vault_args()
    show = ["--no-show"] if os.environ.get("DLM_NOSHOW") else ["--fullscreen"]
    # "lo" is never a wired link, so the display shows the clean operation view while the cable stays in.
    cmd = ["taskset", "-c", ",".join(map(str, base.CPUS[:cores])), sys.executable, str(base.HERE / "cam_run.py"),
           str(base.HERE / "main"), str(stamps), "--source", "picamera", "--weights", base.ncnn(size),
           "--imgsz", *base.SIZES[size].split("x"), "--width", "640", "--height", "360", "--fps", str(fps),
           "--lan-mode", "lo", "--log", str(log), *show, *vault]
    say(f"시작 {name}, {minutes:g}분, 원본 보관 {'켬' if vault else '끔'}")
    rows, cable, t0 = [], True, time.monotonic()
    with open(text, "wb") as f:
        p = subprocess.Popen(cmd, cwd=base.HERE / "main", env=dict(base.ENV, DISPLAY=os.environ.get("DISPLAY", ":0")),
                             stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ps = psutil.Process(p.pid)
            began, left, last = None, list(cues), 0
            while p.poll() is None:
                now = time.monotonic()
                if began is None:
                    if log.exists() and log.stat().st_size > 200:
                        began = now
                        say("화면이 나오기 시작했다")
                    elif now - t0 > 90:
                        break
                else:
                    if now - began >= minutes * 60:
                        break
                    if left and now - began >= left[0][0] * 60:
                        say(f"[{left[0][0]}분] 할 일: {left.pop(0)[1]}")
                    if now - last >= 1:
                        last = now
                        c, flags = ps.cpu_times(), base.sh("vcgencmd", "get_throttled")
                        rows.append([round(now - began, 1), ps.memory_info().rss, c.user + c.system, base.temp(),
                                     flags.split("=")[-1] if flags else None, psutil.cpu_percent()])
                        if "DLM_MIN" not in os.environ and not base.carrier():
                            cable = False
                            break
                time.sleep(.2)
        finally:
            base.stop(p)
    if not cable:
        raise SystemExit("랜선이 빠져서 멈췄다. 다시 꽂고 처음부터 다시 할 것")
    if len(rows) < 5:
        raise SystemExit("카메라나 화면이 켜지지 않았다:\n" + text.read_text(errors="replace")[-1500:])
    with open(OUT / (name + "_res.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "rss", "cpu_s", "temp_c", "throttled", "system_pct"])
        w.writerows(rows)
    fr, se = list(csv.DictReader(open(log))), list(csv.DictReader(open(stamps)))
    sensor = {i: int(r["sensor_ts_ns"]) for i, r in enumerate(se, 1) if r["sensor_ts_ns"]}
    recv = {i: int(r["received_ns"]) for i, r in enumerate(se, 1)}
    skip = fps * 10           # settle time
    ids = [int(r["frame"]) for r in fr if int(r["frame"]) > skip and int(r["frame"]) in sensor]
    delay = {int(r["frame"]): float(r["output_delay_ms"]) for r in fr}
    lat = [(recv[i] - sensor[i]) / 1e6 + delay[i] for i in ids]
    seq = [sensor[i] for i in ids]
    if len(seq) < 30:
        raise SystemExit("카메라 영상을 받지 못했다:\n" + text.read_text(errors="replace")[-1500:])
    gaps = [b - a for a, b in zip(seq, seq[1:])]
    lost = sum(max(0, round(g * fps / 1e9) - 1) for g in gaps)
    span = (seq[-1] - seq[0]) / 1e9
    per_min = {}
    for s in seq:
        per_min[int((s - seq[0]) / 6e10)] = per_min.get(int((s - seq[0]) / 6e10), 0) + 1
    full = [round(c / 60, 1) for m, c in sorted(per_min.items()) if (m + 1) * 60 <= span]
    states = {}
    for r in fr:
        states[r["state"]] = states.get(r["state"], 0) + 1
    body = text.read_text(errors="replace")
    d = dict(name=name, status="complete", tensor=base.SIZES[size], cores=cores, fps_target=fps, minutes=round(span / 60, 2),
             frames=len(ids), fps=round((len(ids) - 1) / span, 2), fps_per_minute=full,
             camera_frames_lost=lost, lost_pct=round(100 * lost / (lost + len(ids)), 2),
             delay_ms=dict(p50=q(lat, .5), p95=q(lat, .95), p99=q(lat, .99), max=q(lat, 1)),
             longest_gap_ms=round(max(gaps) / 1e6, 1), states=states, errors=body.count("오류"),
             camera_failures=body.count("[카메라]"), temp_start=rows[0][3], temp_max=max((r[3] or 0) for r in rows),
             temp_last=rows[-1][3], throttled=sorted({r[4] for r in rows if r[4] not in (None, "0x0")}),
             rss_mib=[round(rows[0][1] / 2**20), round(rows[-1][1] / 2**20)],
             cpu_ms_per_frame=round((rows[-1][2] - rows[0][2]) * 1e3 / max(1, len(fr)), 1),
             system_cpu_pct=round(st.mean(r[5] for r in rows[1:]), 1), vault=bool(vault),
             settings=[x for x in body.splitlines() if "마스킹 설정" in x][:1])
    (OUT / (name + ".json")).write_text(json.dumps(d, ensure_ascii=False, indent=2))
    say(f"  -> {d['fps']} FPS, 빠진 카메라 프레임 {d['lost_pct']}%, 지연 P95 {d['delay_ms']['p95']}ms, 최고 {d['temp_max']}도")
    return d


def main():
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    (OUT / "DONE_E").unlink(missing_ok=True)
    base.wait_quiet()
    # The maintenance notice covers the display and redraws all the time. It is absent in operation mode
    # and comes back by itself at the next cable change.
    subprocess.run(["pkill", "-u", str(os.getuid()), "-f", "dlm_notice.py"])
    d = camera(30, MIN, CUES)
    if d["fps"] < 29 or d["lost_pct"] > 1:
        say("30 FPS를 유지하지 못했다. 비교용으로 15 FPS를 5분 더 잰다. 카메라 앞을 가끔 지나다니면 된다")
        base.cool()
        camera(15, min(5, MIN), [])
    (OUT / "DONE_E").write_text(time.strftime("%F %T"))
    say("모두 끝")


if __name__ == "__main__":
    main()
