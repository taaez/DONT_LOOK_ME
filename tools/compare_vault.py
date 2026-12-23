"""원본 보관(--vault)을 껐을 때와 켰을 때의 속도를 번갈아 재서 비교한다.

    python tools/compare_vault.py --seconds 120 -- --source picamera --imgsz 320 --single --no-show \\
        --vault-tmp /mnt/dlm/raw
'--' 뒤에는 person_mask.py에 줄 옵션을 적는다. --vault와 --log는 이 스크립트가 붙인다.
발열 때문에 뒤에 잰 쪽이 불리해지지 않도록 끔, 켬, 켬, 끔 순서로 잰다.
"""
import argparse
import csv
import signal
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def measure(opts, log: Path, seconds: float, warmup: float) -> dict:
    log.unlink(missing_ok=True)
    p = subprocess.Popen([sys.executable, str(ROOT / "src" / "person_mask.py"), *opts, "--log", str(log)])
    limit = time.time() + 120          # 모델을 읽는 시간은 측정에서 뺀다
    while not (log.exists() and log.stat().st_size > 2000) and p.poll() is None and time.time() < limit:
        time.sleep(0.5)
    end = time.time() + seconds + warmup
    while p.poll() is None and time.time() < end:
        time.sleep(0.5)
    if p.poll() is None:
        p.send_signal(signal.SIGTERM)
    p.wait(timeout=120)
    rows = [r for r in csv.DictReader(open(log, encoding="utf-8")) if r["status"] == "ok"]
    rows = [r for r in rows if float(r["t_s"]) >= warmup]
    if len(rows) < 10:
        raise SystemExit("측정된 프레임이 너무 적음. 위의 오류를 확인할 것")

    def col(k):
        return sorted(float(r[k]) for r in rows if r.get(k) not in (None, "", "None"))

    def p95(v):
        return v[int(len(v) * 0.95)] if v else None

    work, lat, temp, cpu = col("work_ms"), col("latency_ms"), col("cpu_temp"), col("cpu_pct")
    return {"FPS": (len(rows) - 1) / (float(rows[-1]["t_s"]) - float(rows[0]["t_s"])),
            "추론 중앙(ms)": st.median(col("inf_ms")),
            "처리 중앙(ms)": st.median(work), "처리 p95(ms)": p95(work), "처리 최대(ms)": work[-1],
            "지연 p95(ms)": p95(lat), "CPU(%)": st.mean(cpu) if cpu else None,
            "최고 온도": temp[-1] if temp else None}


def main() -> None:
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=120, help="한 번에 재는 시간")
    p.add_argument("--warmup", type=float, default=5, help="시작 직후 버리는 시간")
    p.add_argument("--vault", default=str(Path.home() / "vault"))
    a = p.parse_args(argv[:cut])
    opts = argv[cut + 1:]
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    got = {"끔": [], "켬": []}
    for i, name in enumerate(("끔", "켬", "켬", "끔")):
        print(f"\n##### {i + 1}/4 보관 {name}", flush=True)
        extra = ["--vault", a.vault] if name == "켬" else []
        got[name].append(measure([*opts, *extra], runs / f"vault_{i + 1}.csv", a.seconds, a.warmup))
    print(f"\n{'항목':<16}{'끔':>10}{'켬':>10}{'차이':>10}")
    for k in got["끔"][0]:
        v = [[r[k] for r in got[n] if r[k] is not None] for n in ("끔", "켬")]
        if all(v):
            x, y = st.mean(v[0]), st.mean(v[1])
            print(f"{k:<16}{x:>10.1f}{y:>10.1f}{y - x:>+10.1f}")


if __name__ == "__main__":
    main()
