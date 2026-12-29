"""Offline review for paired single-track OpenCV MP4s and Pi frame logs."""
import csv
import itertools
import json
import statistics as st
import struct
import sys
from pathlib import Path

from benchmark_cpu_memory import percentile


def video(path):
    data = path.read_bytes()
    def child(block, kind):
        pos = 0
        while pos + 8 <= len(block):
            size, name = struct.unpack_from(">I4s", block, pos)
            if size < 8 or pos+size > len(block):
                raise ValueError("expected standard 32-bit MP4 boxes")
            if name == kind:
                return block[pos+8:pos+size]
            pos += size
        raise ValueError(kind)
    track = child(child(data,b"moov"),b"trak")
    width,height = struct.unpack(">II", child(track,b"tkhd")[-8:])
    media = child(track,b"mdia")
    if child(media,b"hdlr")[8:12] != b"vide" or child(media,b"mdhd")[0]!=0:
        raise ValueError("expected OpenCV video track")
    scale,duration = struct.unpack_from(">II",child(media,b"mdhd"),12)
    table = child(child(media,b"minf"),b"stbl")
    entries,n,delta = struct.unpack_from(">III",child(table,b"stts"),4)
    if entries!=1 or n*delta!=duration or n!=struct.unpack_from(">I",child(table,b"stsz"),8)[0]:
        raise ValueError("inconsistent or variable frame timing")
    return dict(width=width>>16,height=height>>16,frames=n,fps=scale/delta,seconds=duration/scale)


def save(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(root,out,elapsed):
    out.mkdir(parents=True,exist_ok=True)
    logs=[]
    videos=[]
    for stem in ("research_30fps","masked_320"):
        meta=video(root/(stem+".mp4"))
        with (root/(stem+".csv")).open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        if [int(r["frame"]) for r in rows]!=list(range(1,meta["frames"]+1)):
            raise ValueError("frame alignment failed")
        videos.append(meta)
        logs.append(rows)
    raw,run=logs
    if videos[0]!=videos[1] or any(r["status"]!="ok" for r in run):
        raise ValueError("check input and failed frames")
    fps=meta["fps"]
    n=len(run)
    def values(rows,key):
        return [float(r[key]) for r in rows]
    def avg(rows,key):
        return st.mean(values(rows,key))
    def stats(v):
        return dict(mean=st.mean(v),p50=percentile(v,.5),p95=percentile(v,.95),
                    p99=percentile(v,.99),maximum=max(v))
    sensor=[int(r["sensor_ts_ns"]) for r in raw]
    gaps=[(b-a)/1e6 for a,b in zip(sensor,sensor[1:])]
    stages=[]
    for k in ("read_ms","pre_ms","inf_ms","post_ms","predict_ms","mask_ms","out_ms","work_ms"):
        stages.append(dict(metric=k,**{j:round(v,4) for j,v in stats(values(run,k)).items()}))
    save(out/"stages.csv",stages)
    groups=[]
    for label,subset in [("all",run),("detected",[r for r in run if int(r["n_person"])]),
                         ("zero",[r for r in run if not int(r["n_person"])])]:
        if subset:
            groups.append(dict(group=label,frames=len(subset),**{k:round(avg(subset,k),3)
                          for k in ("inf_ms","mask_ms","work_ms","out_ms")}))
    save(out/"groups.csv",groups)
    intervals=[]
    for zero,chunk in itertools.groupby(run,lambda r:int(r["n_person"])==0):
        if not zero:
            continue
        part=list(chunk)
        start=int(part[0]["frame"])-1
        end=start+len(part)
        intervals.append(dict(first=start+1,last=end,frames=len(part),start_s=round(start/fps,4),
                              end_exclusive_s=round(end/fps,4),internal=start>0 and end<n))
    if intervals:
        save(out/"review_intervals.csv",intervals)
    bins=[]
    for i in range(0,int(elapsed),10):
        subset=[r for r in run if i<=float(r["t_s"])<min(i+10,elapsed)]
        if subset:
            bins.append(dict(start_s=i,end_s=min(i+10,elapsed),frames=len(subset),
                             **{k:round(avg(subset,k),3) for k in
                                ("cpu_temp","cpu_mhz","cpu_pct","inf_ms","mask_ms","work_ms")}))
    save(out/"trend.csv",bins)
    result=dict(video=meta,elapsed_s=elapsed,throughput=n/elapsed,wall_ms=1000*elapsed/n,
                inference_pct_wall=avg(run,"inf_ms")*n/(10*elapsed),
                inference_over_budget=sum(v>1000/fps for v in values(run,"inf_ms")),
                sensor_fps=1000/st.mean(gaps),sensor_interval_ms=stats(gaps),
                write_ms=stats(values(raw,"write_ms")),cpu_pct=avg(run,"cpu_pct"),
                busy_core_pct=avg(run,"cpu_max_core"),peak_temp=max(values(run,"cpu_temp")),
                mhz=sorted(set(values(run,"cpu_mhz"))),flags=sorted(set(values(run,"throttled"))),
                detected_empty_mask=sum(int(r["n_person"])>0 and float(r["mask_frac"])==0 for r in run),
                internal_zero_runs=sum(a["internal"] for a in intervals),
                internal_zero_frames=sum(a["frames"] for a in intervals if a["internal"]))
    (out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 555" font-family="Malgun Gothic,sans-serif" fill="#19364b">',
         '<rect width="920" height="555" fill="#f6fafc"/>',
         '<text x="36" y="43" font-size="23" font-weight="bold">Pi 5  /  YOLOv8n-seg 320  ·  파일 처리 실측</text>',
         f'<text x="36" y="76">평균 {result["throughput"]:.2f} FPS     |     프레임당 {result["wall_ms"]:.2f} ms     |     {n:,} 프레임</text>']
    for j,(label,ms) in enumerate([("30 FPS 예산",1000/fps),("추론",avg(run,"inf_ms")),
                                   ("전체 경과",result["wall_ms"])]):
        y=103+j*41
        color=["#398877","#d56439","#214d71"][j]
        svg.append(f'<text x="36" y="{y+18}">{label}</text><rect x="160" y="{y}" width="{ms*5.4}" height="24" rx="4" fill="{color}"/><text x="{170+ms*5.4}" y="{y+18}">{ms:.2f} ms</text>')
    svg.append('<text x="36" y="266" font-weight="bold">CPU 온도 (°C)  ·  처리 경과 시간 기준, 10초 구간 평균</text>')
    for t in (45,50,55,60):
        y=412-(t-45)*8
        svg.append(f'<text x="37" y="{y+5}">{t}</text><path d="M75 {y}H875" stroke="#cedde4"/>')
    points=" ".join(f'{75+400*(b["start_s"]+b["end_s"])/elapsed},{412-8*(b["cpu_temp"]-45)}' for b in bins)
    svg.append(f'<polyline points="{points}" stroke="#20786f" stroke-width="3" fill="none"/><text x="75" y="433">0초</text><text x="875" text-anchor="end" y="433">{elapsed}초</text>')
    svg.append('<text x="36" y="469" font-weight="bold">영상 재생 시간  ·  남색은 사람 검출, 주황은 미검출 (노출 여부 미판정)</text><rect x="75" y="484" width="800" height="24" fill="#214d71"/>')
    for a in intervals:
        svg.append(f'<rect x="{75+800*(a["first"]-1)/n}" y="484" width="{800*a["frames"]/n}" height="24" fill="#ed9853"/>')
    svg.append(f'<text x="75" y="533">0초</text><text x="875" text-anchor="end" y="533">{n/fps:.2f}초</text></svg>')
    (out/"overview.svg").write_text("\n".join(svg),encoding="utf8")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]))
