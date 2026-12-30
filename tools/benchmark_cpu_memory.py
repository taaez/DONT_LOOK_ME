#!/usr/bin/env python3
"""Read-only research harness for DONT LOOK ME; no video output or network."""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import signal
import select
from datetime import datetime, timezone
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("read_ms", "predict_ms", "pre_ms", "inf_ms", "post_ms", "mask_ms",
           "out_ms", "work_ms", "sleep_ms", "latency_ms", "capture_age_ms", "camera_array_ms", "mask_copy_ms", "view_copy_ms")

def num(v):
    try:
        n = float(v)
        return n if float("-inf") < n < float("inf") else None
    except (ValueError, TypeError):
        return None

def percentile(v, p):
    if not v:
        return None
    v = sorted(v)
    x = (len(v)-1)*p
    i = int(x)
    return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(x-i)

def summarize(rows, warmup, seconds):
    chosen = [r for r in rows if (t := num(r.get("done_s", r.get("t_s")))) is not None
              and warmup <= t < warmup+seconds]
    good = [r for r in chosen if r.get("status") == "ok"]
    times = [num(r.get("done_s", r.get("t_s"))) for r in chosen]
    elapsed = max(times)-min(times) if len(times)>1 else 0
    out = {"window_rows":len(chosen),"ok_rows":len(good),
           "error_rows":len(chosen)-len(good),"observed_span_s":elapsed,
           "sample_fps":(len(chosen)-1)/elapsed if elapsed else None,
           "ok_fps_est": sum(r.get("status")=="ok" for r in chosen[1:])/elapsed if elapsed else None,
           "zero_detection_ok_rows":sum(num(r.get("n_person"))==0 for r in good),
           "coverage_complete":bool(times and max(times)>=warmup+seconds-1 and min(times)<=warmup+1)}
    duration = [d for r in good if (d := num(r.get("frame_dur_us"))) and d > 0]
    out["sensor_fps_from_duration"] = 1e6 * len(duration)/sum(duration) if duration else None
    out["ai_ok_fps"] = len(good)/seconds if out["coverage_complete"] else None
    out["display_fps"] = out["saved_fps"] = None
    if good and "mask_copy_bytes" in good[0]:
        out["maintenance_frames"] = sum(r["maintenance"] == "1" for r in good)
        for key in ("mask_copy", "view_copy", "camera_array"):
            sizes = [v for r in good if (v := num(r.get(key+"_bytes"))) is not None]
            out[key+"_count"] = sum(v>0 for v in sizes) if sizes else None
            out[key+"_bytes"] = sum(sizes) if sizes else None
    for key in METRICS:
        vals = [v for r in good if (v:=num(r.get(key))) is not None]
        out[key+"_n"] = len(vals)
        for label,p in [("p50",.5),("p95",.95),("p99",.99)]:
            out[key+"_"+label]=percentile(vals,p)
    return out

def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))

def read_number(path, scale=1):
    try: return float(Path(path).read_text().strip())/scale
    except (OSError,ValueError): return None

def proc_sample(pid, t):
    out={"elapsed_s":round(t,3),"rss_kib":None,"threads":None,"cpu_time_s":None,
         "temp_c":read_number("/sys/class/thermal/thermal_zone0/temp",1000),
         "available_kib":None}
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
        out["cpu_time_s"]=(int(fields[11])+int(fields[12]))/os.sysconf("SC_CLK_TCK")
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"): out["rss_kib"]=int(line.split()[1])
            if line.startswith("Threads:"): out["threads"]=int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"): out["available_kib"]=int(line.split()[1])
    except (OSError,ValueError,IndexError): pass
    return out

def perf_metrics(path):
    # perf -x ';': value;unit;event;run_time;percent_running;...
    counters={}
    for line in path.read_text(errors="replace").splitlines() if path.exists() else []:
        parts=line.strip().split(";")
        if len(parts)<5: continue
        key=parts[2].split(":")[0].strip()
        value=num(parts[0].strip())
        running=num(parts[4].strip().replace("%",""))
        counters[key]={"value":value,"running_pct":running}
    def ratio(a,b,scale=1):
        x,y=counters.get(a,{}),counters.get(b,{})
        if not all(v.get("value") is not None and v.get("running_pct") is not None
                   and v["running_pct"]>=90 for v in (x,y)) or not y["value"]:
            return None
        return x["value"]/y["value"]*scale
    return {"counters":counters,"ipc":ratio("instructions","cycles"),
            "cache_miss_pct":ratio("cache-misses","cache-references",100),
            "mpki":ratio("cache-misses","instructions",1000)}

def stop(p):
    if p.poll() is not None: return
    # Child is started in a separate session; avoid orphan workers.
    os.killpg(p.pid,signal.SIGINT)
    try: p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid,signal.SIGTERM)
        try: p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()

def model_digest(path):
    h=hashlib.sha256()
    for f in ([path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())):
        if path.is_dir(): h.update(str(f.relative_to(path)).encode()+b"\0")
        with f.open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def git_value(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def perf_switch(perf, command, ack, action, origin, manifest):
    if perf.poll() is not None:
        return False
    try:
        before = time.perf_counter()
        os.write(command, action.encode()+b"\n")
        if select.select([ack], [], [], 1)[0] and os.read(ack, 64).strip(b"\x00\n") == b"ack":
            manifest[action+"_bounds_s"] = [before-origin, time.perf_counter()-origin]
            return True
    except OSError:
        pass
    return False


def run_one(a, destination, size, cores, fps, repeat, group, model_sha):
    destination.mkdir(mode=0o700)
    frames=destination/"frames.csv"
    perf_file=destination/"perf.csv"
    cpu_ids=sorted(os.sched_getaffinity(0))[:cores]
    cmd=["taskset","-c",",".join(map(str,cpu_ids)),sys.executable,
         str(a.app_root/"src/person_mask.py"),"--source",a.source,"--weights",str(a.weights),
         "--imgsz",str(size),"--width",str(a.width),"--height",str(a.height),
         "--fps",str(fps),"--device","cpu","--single","--no-show","--lan-mode",
         "--mask-mode","solid","--conf",str(a.conf),"--dilate",str(a.dilate),
         "--log",str(frames)]
    # Pin affinity, not the internal thread count. No launch flags that enable storage/streaming.
    if a.variant != "baseline":
        cmd.extend(["--research", a.variant])
    if a.loop_video:
        cmd.append("--loop-video")
    env=os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = str(a.threads)
    manifest={"data_type":"measured_on_execution_host","size":size,"cores":cores,
              "cpu_ids":cpu_ids,"fps_cap":fps,"repeat":repeat,"perf_group":group,
              "warmup_s":a.warmup,"measurement_s":a.seconds,"model_sha256":model_sha,
              "source_type":"camera" if a.source=="picamera" else "local_file",
              "width":a.width,"height":a.height,"conf":a.conf,"dilate":a.dilate,
              "platform":platform.machine(),"kernel":platform.release(),"status":"partial"}
    manifest.update(loop_video=a.loop_video, variant=a.variant, thread_hint=a.threads, engine=a.engine,
                    git_commit=a.commit, source_sha256=a.source_sha,
                    started_utc=datetime.now(timezone.utc).isoformat())
    samples=[]; perf=None; proc=None; start=time.perf_counter()
    pipes=[]
    enabled = disabled = False
    try:
        import psutil
        psutil.cpu_percent(percpu=True)
    except ImportError:
        psutil = None
    # Capture no app stdout: model paths and other identifiers must not enter research logs.
    try:
        proc=subprocess.Popen(cmd,cwd=a.app_root,env=env,start_new_session=True,
                              stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        first_seen=None
        while proc.poll() is None:
            now=time.perf_counter()
            elapsed=now-start
            clock = frames.with_suffix(".clock")
            if first_seen is None and clock.exists():
                first_seen = read_number(clock)
                if first_seen is not None:
                    manifest["app_clock_origin_est_elapsed_s"] = first_seen-start
                    manifest["clock_source"] = "perf_counter"
            if first_seen is None and a.variant == "baseline" and frames.exists() and frames.stat().st_size>0:
                # CSV is buffered in the existing application. Estimate its
                # clock origin from the last available capture timestamp.
                seen_rows=read_csv(frames)
                timestamps=[num(r.get("t_s")) for r in seen_rows]
                timestamps=[t for t in timestamps if t is not None]
                if timestamps:
                    first_seen=now-max(timestamps)
                    manifest["app_clock_origin_est_elapsed_s"]=first_seen-start
            if first_seen is None and elapsed>a.startup_timeout:
                manifest["error"]="startup_timeout"; break
            if first_seen is not None:
                since=now-first_seen
                if perf is None and group!="none" and since>=a.warmup-3:
                    events=("{cycles,instructions},task-clock,context-switches,page-faults"
                            if group=="compute" else "{cache-references,cache-misses,instructions}")
                    manifest["perf_attach_elapsed_s"]=elapsed
                    if shutil.which("perf"):
                        cr, cw = os.pipe()
                        ar, aw = os.pipe()
                        pipes = [cw, ar]
                        perf=subprocess.Popen(["perf","stat","-x",";","-o",str(perf_file),
                                               "-D","-1","--control",f"fd:{cr},{aw}",
                                               "-e",events,"-p",str(proc.pid)],pass_fds=(cr,aw),
                                               env={**os.environ,"LC_ALL":"C"},start_new_session=True,stdout=subprocess.DEVNULL,
                                               stderr=subprocess.DEVNULL)
                        os.close(cr)
                        os.close(aw)
                    else: manifest["perf_unavailable"]="perf missing"; group="none"
                if perf and since >= a.warmup and not enabled:
                    enabled = perf_switch(perf,cw,ar,"enable",first_seen,manifest)
                    if not enabled:
                        manifest["perf_unavailable"]="enable failed"
                        stop(perf)
                        group="none"
                        perf=None
                if enabled and not disabled and since >= a.warmup+a.seconds:
                    disabled = perf_switch(perf,cw,ar,"disable",first_seen,manifest)
                    stop(perf)
                    break
                if since>=a.warmup+a.seconds: break
            if not samples or elapsed-samples[-1]["elapsed_s"]>=0.98:
                sample=proc_sample(proc.pid,elapsed)
                if psutil:
                    sample.update({f"cpu{i}_pct":v for i,v in enumerate(psutil.cpu_percent(percpu=True))})
                samples.append(sample)
            delay = .05 if first_seen is None else .5
            if first_seen is not None:
                edge = a.warmup if since < a.warmup else a.warmup+a.seconds
                delay = max(.001,min(delay,edge-since))
            time.sleep(delay)
        if proc.poll() is not None:
            manifest["app_exited_early"]=True
    finally:
        if perf:
            if perf.poll() is None:
                try: perf.wait(timeout=3)
                except subprocess.TimeoutExpired: stop(perf)
            manifest["perf_returncode"]=perf.returncode
        for fd in pipes: os.close(fd)
        if proc:
            stop(proc); manifest["app_returncode"]=proc.returncode
        rows=read_csv(frames)
        summary=summarize(rows,a.warmup,a.seconds)
        manifest.update(summary)
        manifest["status"]="complete" if summary["coverage_complete"] and summary["ok_rows"] and not summary["error_rows"] and not manifest.get("app_exited_early") and not manifest.get("error") and manifest.get("app_returncode")==0 else "partial"
        # Existing logger repeats system monitor values within a sampling interval.
        for row in rows:
            if row.get("done_s"):
                row["t_s"]=row["done_s"]
        for k in ("cpu_temp","cpu_mhz"):
            vals=[v for row in rows if (t:=num(row.get("t_s"))) is not None and a.warmup<=t<a.warmup+a.seconds and (v:=num(row.get(k))) is not None]
            manifest[k+"_min"]=min(vals) if vals else None
            manifest[k+"_max"]=max(vals) if vals else None
        flags=[int(v) for row in rows if (t:=num(row.get("t_s"))) is not None and a.warmup<=t<a.warmup+a.seconds and (v:=num(row.get("throttled"))) is not None]
        manifest["current_throttle_observed"]=any(v&0xF for v in flags) if flags else None
        boundaries = (("enable",a.warmup), ("disable",a.warmup+a.seconds))
        synced = disabled and all(0 <= manifest[k+"_bounds_s"][1]-target <= .05
                                  for k,target in boundaries)
        manifest["perf_synced"] = synced
        manifest["perf"] = (perf_metrics(perf_file) if synced and manifest.get("perf_returncode")==0
                            else {"counters":{},"ipc":None,"cache_miss_pct":None,"mpki":None})
        origin=manifest.get("app_clock_origin_est_elapsed_s")
        resources=[r for r in samples if origin is not None and
                   origin+a.warmup<=r["elapsed_s"]<origin+a.warmup+a.seconds]
        for key in ("rss_kib","temp_c"):
            vals=[r[key] for r in resources if r[key] is not None]
            manifest[key+"_max"]=max(vals) if vals else None
        delta=[]
        for x,y in zip(resources,resources[1:]):
            dt=y["elapsed_s"]-x["elapsed_s"]
            if dt>0 and x["cpu_time_s"] is not None and y["cpu_time_s"] is not None:
                delta.append(100*(y["cpu_time_s"]-x["cpu_time_s"])/dt)
        manifest["process_cpu_pct_mean"]=sum(delta)/len(delta) if delta else None
        with (destination/"resources.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(samples[0]) if samples else ["elapsed_s"])
            w.writeheader(); w.writerows(samples)
        (destination/"summary.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant",choices=["baseline","profile","reuse"],default="profile")
    p.add_argument("--loop-video",action="store_true")
    p.add_argument("--baseline-root",type=Path)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--source",default="picamera"); p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--sizes",nargs="+",type=int,default=[320,416,640])
    p.add_argument("--cores",nargs="+",type=int,default=[1,2,4])
    p.add_argument("--fps",nargs="+",type=int,default=[30])
    p.add_argument("--warmup",type=int,default=30); p.add_argument("--seconds",type=int,default=120)
    p.add_argument("--repeats",type=int,default=3); p.add_argument("--startup-timeout",type=int,default=180)
    p.add_argument("--width",type=int,default=640); p.add_argument("--height",type=int,default=480)
    p.add_argument("--conf",type=float,default=.25); p.add_argument("--dilate",type=int,default=12)
    p.add_argument("--perf",nargs="+",choices=["none","compute","cache"],default=["none"])
    p.add_argument("--controlled-scene",action="store_true",help="Only synthetic or consented input")
    a=p.parse_args()
    if not sys.platform.startswith("linux"): p.error("Linux required")
    if a.loop_video and (a.variant=="baseline" or a.source=="picamera"):
        p.error("loop only supported for research video")
    a.app_root=ROOT
    a.commit=git_value("rev-parse","HEAD")
    if not a.commit: a.commit="NA"
    if a.variant=="baseline":
        if not a.baseline_root or a.perf!=["none"]: p.error("baseline requires clean main worktree and no perf")
        a.app_root=a.baseline_root.resolve()
        a.commit=git_value("-C",str(a.app_root),"rev-parse","HEAD")
        if a.commit!="b9e58d9fed3f2224871f0df54dd09063f8f38d28" or git_value("-C",str(a.app_root),"status","--porcelain")!="":
            p.error("baseline must match clean pinned main")
    if a.perf!=["none"] and a.warmup<4: p.error("perf needs at least 4 seconds warmup")
    if a.threads<1: p.error("positive thread hint required")
    if not a.controlled_scene: p.error("controlled scene acknowledgement required")
    if a.source!="picamera" and (not Path(a.source).is_file() or "://" in a.source):
        p.error("only picamera or existing local file")
    a.weights=a.weights.resolve()
    if not a.weights.exists() or not shutil.which("taskset"): p.error("local model and taskset required")
    if min(a.sizes+a.cores+[a.seconds,a.repeats,a.width,a.height,a.startup_timeout])<=0 or a.warmup<0 or min(a.fps)<0:
        p.error("invalid nonpositive value")
    if not 0<=a.conf<=1 or a.dilate<0: p.error("invalid mask options")
    if max(a.cores)>len(os.sched_getaffinity(0)): p.error("not enough available cores")
    if a.source!="picamera":
        if Path(a.source).suffix.lower() not in (".mp4",".avi",".mov",".mkv",".webm"):
            p.error("expected local video file")
        a.source=str(Path(a.source).resolve())
        import cv2
        cap=cv2.VideoCapture(a.source)
        try:
            a.width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            a.height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if min(a.width,a.height)<=0: p.error("unreadable video")
        finally:
            cap.release()
    a.source_sha=None if a.source=="picamera" else model_digest(Path(a.source))
    if a.weights.is_dir() and list(a.weights.glob("*.param")) and list(a.weights.glob("*.bin")):
        a.engine="ncnn"
    elif a.weights.is_file() and a.weights.suffix==".pt":
        a.engine="pytorch"
    else: p.error("expected local PT or NCNN model")
    os.umask(0o077)
    a.out=a.out.resolve(); a.out.mkdir(parents=True,exist_ok=False)
    sha=model_digest(a.weights)
    for repeat in range(1,a.repeats+1):
        for size in a.sizes:
            for cores in a.cores:
                for fps in a.fps:
                    for group in a.perf:
                        name=f"s{size}_c{cores}_f{fps}_r{repeat}_{group}"
                        print(name,flush=True)
                        result=run_one(a,a.out/name,size,cores,fps,repeat,group,sha)
                        flat={k:v for k,v in result.items() if not isinstance(v,(dict,list))}
                        flat.update({k:v for k,v in result["perf"].items() if k!="counters"})
                        for event in ("instructions","cycles","cache-references","cache-misses"):
                            flat[event]=result["perf"]["counters"].get(event,{}).get("value")
                        with (a.out/name/"conditions.csv").open("x",newline="") as stream:
                            writer=csv.DictWriter(stream,fieldnames=list(flat))
                            writer.writeheader()
                            writer.writerow({k:"NA" if v is None else v for k,v in flat.items()})
                        if result["status"]!="complete": raise SystemExit(f"partial run: {name}")
                        print(result["status"],result["sample_fps"],flush=True)

if __name__=="__main__": main()
