"""Render synthetic payload rates without a plotting dependency."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys
from xml.sax.saxutils import escape


def plot(source, output, label):
    groups = defaultdict(list)
    with source.open(newline="") as f:
        for row in csv.DictReader(f):
            groups[int(row["size_kib"])].append(float(row["payload_gb_s"]))
    scale = 470/max(map(max,groups.values()))
    height = 130+len(groups)*48
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="780" height="{height}" font-family="sans-serif" fill="#162f49">',
             '<rect width="100%" height="100%" fill="#f5f8fa"/>',
             f'<text x="28" y="34" font-weight="bold" font-size="21">{escape(label)} · Synthetic bytearray copy</text>',
             '<text x="28" y="62">Payload GB/s   |   bars = median, lines = min–max</text>']
    for j,(size,values) in enumerate(sorted(groups.items())):
        y = 96+j*48
        m = median(values)
        lines.extend([f'<text x="28" y="{y+5}">{size:,} KiB</text>',
                      f'<rect x="150" y="{y-12}" width="{m*scale}" height="24" rx="4" fill="#39aba4"/>',
                      f'<path d="M{150+min(values)*scale} {y} H{150+max(values)*scale}" stroke="#162f49" stroke-width="3"/>',
                      f'<text x="650" y="{y+5}">{m:.2f}</text>'])
    lines.append('</svg>')
    with output.open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")


if __name__=="__main__":
    plot(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
