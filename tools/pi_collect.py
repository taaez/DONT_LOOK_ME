"""Collect on the Pi using its existing environment. No images leave the Pi."""
import base64
import csv
import hashlib
import json
import os
import platform
import random
import shutil
import signal
import subprocess
import sys
import time
import zlib
from pathlib import Path

VIDEO=Path.home()/"research_30fps.mp4"
WEIGHTS=Path("weights/yolov8n-seg.pt")
settings=json.loads(globals().get("CONFIG","{}"))
EXPECTED=settings.get("expected")


def send(file):
    payload=base64.b64encode(zlib.compress(file.read_bytes())).decode()
    print("@data",file.name,payload,flush=True)


def record(name,data):
    f=OUT/(name+".json")
    f.write_text(json.dumps(data,indent=2))
    send(f)


def read(*args):
    try:
        return subprocess.check_output(args,stderr=subprocess.DEVNULL,timeout=8,text=True).strip()
    except (OSError,subprocess.SubprocessError):
        return None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def temp():
    try:
        return float(Path("/sys/class/thermal/thermal_zone0/temp").read_text())/1000
    except (OSError,ValueError):
        return None


def plan():
    jobs=[]
    rng=random.Random(42)
    for rep in range(1,6):
        batch=[(s,4,0,"base") for s in (256,320,416,640)]
        batch.extend((320,c,0,"base") for c in (1,2))
        batch.extend((320,4,f,"base") for f in (15,30))
        batch.append((320,4,0,"tracking"))
        rng.shuffle(batch)
        if rep==1:
            first=(320,4,0,"base")
            batch.remove(first)
            batch.insert(0,first)
        jobs.extend((*j,rep) for j in batch)
    return jobs


def arguments(size,cores,fps,mode,log):
    runner="person_mask_tracking" if mode=="tracking" else "person_mask"
    cmd=["taskset","-c",",".join(map(str,CPUS[:cores])),sys.executable,
         "src/"+runner+".py","--source",str(VIDEO),"--weights",str(WEIGHTS),
         "--imgsz",str(size),"--fps",str(fps),"--lan-mode","--no-show","--conf","0.25",
         "--dilate","12","--mask-mode","solid","--log",str(log)]
    return cmd+(["--max-gap","3"] if mode=="tracking" else ["--single","--device","cpu"])


def stop(p):
    if p.poll() is not None:
        return
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
        try:
            os.killpg(p.pid,sig)
            p.wait(timeout=12)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def measure(job):
    import psutil
    size,cores,fps,mode,rep=job
    name=f"{mode}_s{size}_c{cores}_f{fps}_r{rep}"
    log=OUT/(name+".csv")
    res=OUT/(name+"_resources.csv")
    perf=OUT/(name+"_perf.csv")
    cmd=arguments(size,cores,fps,mode,log)
    if mode in ("compute","cache"):
        events="{cycles,instructions},task-clock,context-switches,page-faults" if mode=="compute" else "{cache-references,cache-misses,instructions}"
        cmd=["perf","stat","-x",";","-e",events,"-o",str(perf),"--"]+cmd
    meta=dict(name=name,started=time.time(),initial_temp=temp(),cores=CPUS[:cores],
              size=size,fps_cap=fps,repeat=rep,mode=mode,status="partial",
              scope="process_start_to_exit_including_model_load",thread_hint=1)
    start=time.monotonic()
    p=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                       start_new_session=True,env=dict(os.environ,LC_ALL="C",OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",YOLO_AUTOINSTALL="False"))
    try:
        with res.open("x",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(["elapsed_s","rss_bytes","available_bytes","swap_used_bytes","threads",
                             "cpu_s","proc_pct","ctx_vol","ctx_invol","temp_c","cpu_mhz","throttled",
                             "system_pct"]+[f"core{i}_pct" for i in range(psutil.cpu_count())])
            psutil.cpu_percent()
            psutil.cpu_percent(percpu=True)
            proc=None
            while p.poll() is None:
                t=time.monotonic()-start
                if t>5400:
                    meta["timeout"]=True
                    break
                try:
                    initial=proc is None
                    if initial:
                        proc=psutil.Process(p.pid)
                    ctx=proc.num_ctx_switches()
                    cpu=proc.cpu_times()
                    usage=proc.cpu_percent()
                    system=psutil.cpu_percent()
                    per=psutil.cpu_percent(percpu=True)
                    clock=Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
                    mhz=float(clock.read_text())/1000 if clock.exists() else None
                    flags=read("vcgencmd","get_throttled")
                    writer.writerow([round(t,4),proc.memory_info().rss,psutil.virtual_memory().available,
                                     psutil.swap_memory().used,proc.num_threads(),cpu.user+cpu.system,
                                     None if initial else usage,ctx.voluntary,ctx.involuntary,temp(),mhz,
                                     flags.split("=")[-1] if flags else None,None if initial else system,
                                     *([None]*len(per) if initial else per)])
                    stream.flush()
                except (psutil.Error,OSError,ValueError):
                    meta["sample_error"]=True
                try:
                    p.wait(timeout=max(.01,1-(time.monotonic()-start-t)))
                except subprocess.TimeoutExpired:
                    pass
    finally:
        stop(p)
        meta.update(returncode=p.returncode,elapsed_s=time.monotonic()-start,final_temp=temp())
        if res.exists():
            send(res)
        if perf.exists():
            # perf comments can contain the launch command. Only transmit requested events.
            safe=OUT/(name+"_events.csv")
            safe.write_text("".join(line+"\n" for line in perf.read_text().splitlines()
                         if len(line.split(";"))>=5 and line.split(";")[2].split(":")[0] in
                         ("cycles","instructions","cache-references","cache-misses","task-clock","context-switches","page-faults")))
            send(safe)
        if log.exists():
            with log.open() as f:
                rows=list(csv.DictReader(f))
            meta["rows"]=len(rows)
            if rows and all(str(r.get("frame"))==str(i) for i,r in enumerate(rows,1)):
                send(log)
                if len(rows)==2507 and p.returncode==0 and not meta.get("timeout"):
                    meta["status"]="complete" if all(r.get("status","ok")=="ok" for r in rows) else "errors"
        record(name,meta)
    return meta["status"]=="complete"


def main():
    global OUT,CPUS
    signal.signal(signal.SIGHUP,signal.default_int_handler)
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    import fcntl
    import importlib.metadata as packages
    import psutil
    os.umask(0o077)
    lock=open(Path.home()/".dlm_collect.lock","a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    CPUS=sorted(os.sched_getaffinity(0))
    if not VIDEO.is_file() or digest(VIDEO)!=EXPECTED or not WEIGHTS.is_file():
        raise SystemExit("Check original video and local weights")
    if len(CPUS)<4 or not shutil.which("taskset") or shutil.disk_usage(Path.home()).free<500_000_000:
        raise SystemExit("Need 4 available cores, taskset and 500 MB free")
    OUT=Path.home()/("dlm_metrics_"+time.strftime("%Y%m%d_%H%M%S"))
    OUT.mkdir(mode=0o700)
    print("Pi directory:",OUT.name,flush=True)
    for proc in psutil.process_iter(["cmdline"]):
        if any(Path(v).name in ("person_mask.py","person_mask_tracking.py","record_raw.py")
               for v in (proc.info["cmdline"] or [])):
            raise SystemExit("Another camera or benchmark process is running. Wait for completion.")
    def version(package):
        try:
            return packages.version(package)
        except packages.PackageNotFoundError:
            return None
    gitstatus=read("git","status","--porcelain")
    tracking=Path("src/person_mask_tracking.py").exists()
    env=dict(commit=read("git","rev-parse","HEAD"),
           dirty=bool(gitstatus) if gitstatus is not None else None,
           branch=read("git","branch","--show-current"),kernel=platform.release(),
           arch=platform.machine(),python=platform.python_version(),cpu_ids=CPUS,
           model_sha256=digest(WEIGHTS),video_sha256=EXPECTED,ram=psutil.virtual_memory().total,
           perf=read("perf","--version"),tracking=tracking,
           ncnn_candidates=len(list(Path("weights").glob("*ncnn*"))),
           versions={x:version(x) for x in ("torch","ultralytics","psutil","numpy","ncnn")},
           runner_sha256=digest(Path("src/person_mask.py")))
    record("environment",env)
    prior=settings.get("prior",{})
    if prior and (env!=prior["environment"] or env["dirty"] is not False or not env["commit"]):
        raise SystemExit("Environment changed. Keep runs separate.")
    jobs=[j for j in plan() if j[3]!="tracking" or tracking]
    if shutil.which("perf"):
        jobs[1:1]=[(320,4,0,k,1) for k in ("compute","cache")]
    failed=[]
    for i,job in enumerate(jobs,1):
        size,cores,fps,mode,rep=job
        if f"{mode}_s{size}_c{cores}_f{fps}_r{rep}" in prior.get("done",[]):
            print("Already complete:",*job,flush=True)
            continue
        if job[3]=="tracking" and "tracking" in failed:
            continue
        print(f"[{i}/{len(jobs)}]",*job,flush=True)
        if not measure(job):
            failed.append(job[3])
            print("Incomplete:",*job,flush=True)
            if job[3]=="base":
                raise SystemExit("Incomplete base run. Stopped.")
    record("finished",dict(failures=failed))


if __name__=="__main__":
    main()
