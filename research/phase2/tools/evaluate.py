"""gt*.json + model masks -> scores. Usage: evaluate.py folder"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
D = Path(sys.argv[1])
gt = {}
for f in sorted(D.glob("gt*.json")):
    for k, v in json.loads(f.read_text(encoding="utf-8")).items():
        if k in gt and gt[k] != v:
            print("겹친 프레임", k, f.name)
        gt.setdefault(k, v)
want = json.loads((D / "frames.json").read_text())["frames"]
print("정답", len(gt), "/", len(want), " 사람 있음", sum(bool(v) for v in gt.values()))
G = {}
for k, polys in gt.items():
    im = Image.new("L", (640, 360))
    for p in polys:
        ImageDraw.Draw(im).polygon([tuple(q) for q in p], fill=1)
    G[int(k)] = np.array(im, bool)
for mode in ("single", "track"):
    for s in (256, 320, 416):
        miss = tot = over = back = 0
        bad = []
        for i, g in G.items():
            m = np.array(Image.open(D / f"{mode}_{s}" / f"{i:04d}.png")) > 0
            miss += (g & ~m).sum(); tot += g.sum(); over += (m & ~g).sum(); back += (~g).sum()
            if g.any():
                bad.append((float((g & ~m).sum() / g.sum()), i))
        n = len(bad)
        print(f"{mode:6} {s}: 미가림 {100*miss/max(tot,1):5.2f}%  1%초과 {sum(b>.01 for b,_ in bad)}/{n}  5%초과 {sum(b>.05 for b,_ in bad)}/{n}"
              f"  완전노출 {sum(b>.9 for b,_ in bad)}/{n}  과잉 {100*over/max(back,1):5.2f}%  최악 {[(i, round(100*b)) for b, i in sorted(bad)[::-1][:4]]}")
