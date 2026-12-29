#!/usr/bin/env python3
"""Synthetic byte copy microbenchmark. Not a hardware DRAM-bandwidth measurement."""
import argparse, csv, os, statistics, time
from pathlib import Path

def measure(size, repeats, seconds):
    source=bytearray(b"\x5a")*size
    target=bytearray(size)
    target[:]=source
    samples=[]
    for _ in range(repeats):
        n=0; start=time.perf_counter_ns()
        while time.perf_counter_ns()-start < seconds*1e9:
            target[:]=source
            n+=1
        elapsed=(time.perf_counter_ns()-start)/1e9
        assert target[0]==source[0] and target[-1]==source[-1]
        samples.append((n*size/elapsed/1e9, elapsed, n))
    return samples

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--kib",nargs="+",type=int,default=[32,256,1024,4096,16384,65536])
    p.add_argument("--seconds",type=float,default=.5);p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    if min(a.kib)<=0 or max(a.kib)>65536 or not 0<a.seconds<=10 or not 0<a.repeats<=100:
        p.error("invalid size, duration or repeats")
    os.umask(0o077);a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x",newline="") as f:
        w=csv.writer(f);w.writerow(["size_kib","repeat","payload_gb_s","elapsed_s","copies","data_type"])
        for kib in a.kib:
            for i,(rate,elapsed,n) in enumerate(measure(kib*1024,a.repeats,a.seconds),1):
                w.writerow([kib,i,rate,elapsed,n,"synthetic_measured"])
if __name__=="__main__": main()
