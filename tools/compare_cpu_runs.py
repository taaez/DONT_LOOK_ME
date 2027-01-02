"""Compare identical local video frame IDs in two complete research runs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from benchmark_cpu_memory import read_csv, percentile


def compare(before, after):
    a,b = [json.loads((d/"summary.json").read_text()) for d in (before, after)]
    if (a["variant"], b["variant"]) != ("profile","reuse"):
        raise ValueError("expected profile then reuse")
    keys = ("loop_video","source_sha256","model_sha256","size","cpu_ids","fps_cap","thread_hint",
            "kernel","platform","engine","width","height","conf","dilate","git_commit",
            "warmup_s","measurement_s","perf_group","repeat")
    if not a.get("source_sha256") or any(a[k]!=b[k] for k in keys):
        raise ValueError("different inputs or settings")
    def window(d, m):
        if m["status"]!="complete" or m["perf_group"]!="none":
            raise ValueError("use complete non-perf runs")
        return {int(r["frame"]):r for r in read_csv(d/"frames.csv")
                if m["warmup_s"]<=float(r["done_s"])<m["warmup_s"]+m["measurement_s"]}
    x,y = window(before,a), window(after,b)
    ids = sorted(x.keys() & y.keys())
    if len(ids)<2 or any(z[i]["maintenance"]!="1" or z[i]["status"]!="ok"
                         for z in (x,y) for i in ids):
        raise ValueError("need matched frames in wired maintenance mode")
    if any(x[i][k]!=y[i][k] for i in ids for k in ("video_pass","source_frame","n_person","mask_frac","mask_copy_bytes")):
        raise ValueError("detection or shape mismatch")
    if not any(int(x[i]["n_person"]) for i in ids):
        raise ValueError("no detected person in matched frames")
    def stats(z):
        times = [float(z[i]["done_s"]) for i in ids]
        values = {"matched_frames":len(ids),"fps":(len(ids)-1)/(times[-1]-times[0])}
        for key in ("mask_ms","view_copy_ms","view_copy_bytes","out_ms","work_ms"):
            data = [float(z[i][key]) for i in ids]
            values[key+"_p50"] = median(data)
            values[key+"_p95"] = percentile(data,.95)
        return values
    old,new = stats(x),stats(y)
    return [(k,old[k],new[k],new[k]-old[k]) for k in old]


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("before","after","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    rows=compare(args.before,args.after)
    with args.out.open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["metric","profile","reuse","delta"])
        writer.writerows(rows)
