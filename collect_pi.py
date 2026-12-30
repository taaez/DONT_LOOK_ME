"""Run from Windows with the existing OpenSSH client."""
import base64
import csv
import hashlib
import json
import sys
from pathlib import Path
import re
import subprocess
import time
import zlib

ROOT=Path(__file__).resolve().parent


def receive(line,out):
    if not line.startswith(b"@data "):
        print(line.decode(errors="replace").strip(),flush=True)
        return
    _,name,body=line.strip().split(b" ",2)
    if not re.fullmatch(rb"[a-zA-Z0-9_]+\.(csv|json)",name):
        raise ValueError("unexpected name")
    data=zlib.decompress(base64.b64decode(body,validate=True))
    with (out/name.decode()).open("xb") as f:
        f.write(data)


def completed(folder):
    valid=[]
    for f in folder.glob("*_r*.json"):
        try:
            data=json.loads(f.read_text())
            if data["name"]!=f.stem or data["status"]!="complete" or data["returncode"]!=0:
                continue
            if data["rows"]!=2507 or data["mode"] not in ("tracking","base"):
                continue
            with f.with_suffix(".csv").open() as stream:
                frames=[int(r["frame"]) for r in csv.DictReader(stream)]
            with f.with_name(f.stem+"_resources.csv").open() as stream:
                sampled=next(csv.DictReader(stream),None)
            if frames==list(range(1,2508)) and sampled:
                valid.append(f.stem)
        except (OSError,ValueError,KeyError,TypeError):
            continue
    return sorted(valid)


def main():
    prior={}
    if len(sys.argv)>1:
        if len(sys.argv)!=3 or sys.argv[1]!="--resume" or not re.fullmatch(r"pi_[0-9]{8}_[0-9]{6}",sys.argv[2]):
            raise SystemExit("Use --resume pi_YYYYMMDD_HHMMSS")
        folder=ROOT/"runs"/sys.argv[2]
        prior=dict(environment=json.loads((folder/"environment.json").read_text()),done=completed(folder))
        print("Prior completed runs:",len(prior["done"]))
    video=Path.home()/"Downloads"/"research_30fps.mp4"
    expected=hashlib.sha256(video.read_bytes()).hexdigest()
    out=ROOT/"runs"/time.strftime("pi_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    if prior:
        (out/"resume.json").write_text(json.dumps(dict(previous=folder.name,done=prior["done"])))
    print("Local logs:",out,flush=True)
    cmd=["ssh","-F","none","-T","-o","ServerAliveInterval=30","-o","ConnectTimeout=10",
         "dontlookme@dontlookme.local","cd ~/DONT_LOOK_ME && .venv/bin/python -u -"]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        code=(ROOT/"tools/pi_collect.py").read_text(encoding="utf8")
        config=json.dumps(dict(prior=prior,expected=expected),ensure_ascii=True)
        p.stdin.write(("CONFIG="+repr(config)+"\n"+code).encode("utf8"))
        p.stdin.close()
        for line in p.stdout:
            receive(line,out)
        if p.wait()!=0 or not (out/"finished.json").exists():
            raise SystemExit("Collection incomplete. Keep existing logs.")
    print("Collection finished. See finished.json for unsupported or failed runs.")


if __name__=="__main__":
    main()
