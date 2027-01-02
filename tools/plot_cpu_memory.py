#!/usr/bin/env python3
"""Aggregate complete benchmark runs by condition; graph optional matplotlib."""
import argparse,csv,json,statistics
from pathlib import Path
from collections import defaultdict

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("--plot",action="store_true")
    a=p.parse_args()
    groups=defaultdict(list)
    identity=None
    for f in sorted(a.root.glob("*/summary.json")):
        r=json.loads(f.read_text())
        if r.get("status")=="complete":
            current=[r.get(k) for k in ("variant","thread_hint","model_sha256","source_sha256","git_commit","width","height","conf","dilate","measurement_s","warmup_s")]
            if identity is not None and current!=identity:
                p.error("mixed experiment identities")
            identity=current
            groups[tuple(r[k] for k in ("size","cores","fps_cap","perf_group"))].append(r)
    fields=["size","cores","fps_cap","perf_group","n_runs","fps_median","fps_min","fps_max",
            "predict_p95_median","latency_p95_median","rss_max_kib_median","temp_max_c_median",
            "ipc_median","cache_miss_pct_median","mpki_median"]
    def median(rows,k):
        vals=[r[k] for r in rows if r.get(k) is not None]
        return statistics.median(vals) if vals else None
    result=[]
    for key,rows in sorted(groups.items()):
        fps=[r["ai_ok_fps"] for r in rows if r.get("ai_ok_fps") is not None]
        row=dict(zip(fields[:4],key))
        row.update(n_runs=len(rows),fps_median=statistics.median(fps) if fps else None,
                   fps_min=min(fps) if fps else None,fps_max=max(fps) if fps else None)
        for out,k in [("predict_p95_median","predict_ms_p95"),("latency_p95_median","latency_ms_p95"),
                      ("rss_max_kib_median","rss_kib_max"),("temp_max_c_median","temp_c_max")]:
            row[out]=median(rows,k)
        for k in ("ipc","cache_miss_pct","mpki"):
            row[k+"_median"]=median([r.get("perf",{}) for r in rows],k)
        result.append(row)
    with (a.root/"aggregate.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(result)
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for metric,label in [("fps_median","Processed FPS"),("predict_p95_median","Predict P95 (ms)"),
                             ("rss_max_kib_median","Peak RSS (KiB)"),("temp_max_c_median","Peak temperature (C)")]:
            fig,ax=plt.subplots(figsize=(8,5))
            series=defaultdict(list)
            for r in result:
                if r[metric] is not None: series[(r["size"],r["fps_cap"],r["perf_group"])].append((r["cores"],r[metric]))
            for (size,fps,group),pts in series.items():
                pts.sort();ax.plot(*zip(*pts),marker="o",label=f"{size}px, cap {fps}, {group}")
            ax.set(xlabel="CPU cores (affinity)",ylabel=label)
            if series: ax.legend()
            fig.tight_layout();fig.savefig(a.root/(metric+".png"));plt.close(fig)
    print(f"Complete conditions: {len(result)}")
if __name__=="__main__":main()
