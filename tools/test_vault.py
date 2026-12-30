"""원본 보관(src/vault.py)이 제대로 동작하는지 자동으로 시험한다. 카메라와 모델은 필요 없다.

    python tools/test_vault.py                       # 약 1분
    python tools/test_vault.py --tmp /mnt/dlm/test   # Pi: 실제로 쓸 메모리 폴더에서 시험
연습용 열쇠를 만들어 임시 폴더에서만 시험하므로 실제 열쇠와 ~/vault는 건드리지 않는다.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import vault as V  # noqa: E402

ROOT = Path(tempfile.mkdtemp(prefix="vault_test_"))
TMP = None
AGE = shutil.which("age")


def sh(*a):
    return subprocess.run([str(x) for x in a], capture_output=True, text=True)


def make(name, keys="ok.txt", **o):
    o = {"segment": 2, "fps": 15, "min_free_gb": 0.05, "tmp_reserve_mb": 5, **o}
    return V.RawVault(ROOT / name, ROOT / keys, tmp=TMP, **o)


def feed(v, sec, fps=15):
    t, i, states = time.monotonic(), 0, []
    while time.monotonic() - t < sec:
        f = np.full((480, 640, 3), 60, np.uint8)
        cv2.putText(f, str(i), (200, 300), cv2.FONT_HERSHEY_SIMPLEX, 5, (255, 255, 255), 9)
        v.push(f)
        states.append(v.status())
        i += 1
        time.sleep(1 / fps)
    return states


def fake(folder, rec, ago_h=0):
    """촬영 누적 시간 rec초에 끝난 가짜 보관 파일. ago_h는 이름에 적힌 시계 시각(삭제와 무관)."""
    d = ROOT / folder
    d.mkdir(exist_ok=True)
    stem = datetime.fromtimestamp(time.time() - ago_h * 3600).strftime(V.NAME_FORMAT)
    f = d / f"{stem}_r{rec:09d}{V.SUFFIX}"
    f.write_text("x")
    return f


def raw_left():
    return [f for f in TMP.glob("*") if f.is_file()]


def opened(key, src):
    out = ROOT / "out.mp4"
    out.unlink(missing_ok=True)
    return sh("age", "-d", "-i", ROOT / key, "-o", out, src).returncode == 0


def t1():
    "저장되고, 처음엔 WAIT 이후 OK, 끝나면 메모리에 원본이 없음"
    v = make("a")
    st = feed(v, 5)
    v.close()
    assert st[0] == "WAIT" and st[-1] == "OK", st[-1]
    assert len(list((ROOT / "a").glob("*.age"))) >= 2 and not raw_left()


def t2():
    "주인 열쇠 두 개로 각각 열리고 재생됨"
    f = sorted((ROOT / "a").glob("*.age"))[0]
    for k in ("owner1.key", "owner2.key"):
        assert opened(k, f), k
        assert cv2.VideoCapture(str(ROOT / "out.mp4")).read()[0]


def t3():
    "다른 열쇠로는 안 열림"
    assert not opened("other.key", sorted((ROOT / "a").glob("*.age"))[0])


def t4():
    "한 글자라도 바뀐 파일은 안 열림"
    b = bytearray(sorted((ROOT / "a").glob("*.age"))[0].read_bytes())
    b[-50] ^= 1
    (ROOT / "bad.age").write_bytes(b)
    assert not opened("owner1.key", ROOT / "bad.age")


def t5():
    "그 뒤로 보관 시간(24시간)만큼 더 촬영한 파일만 지우고 다른 파일은 안 건드림"
    day = 24 * 3600
    old, new = fake("b", 1000), fake("b", 1000 + day - 600)
    last = fake("b", 1000 + day + 10)       # 지금까지 촬영한 누적 시간 = 이 파일 끝
    (ROOT / "b" / "memo.txt").write_text("x")
    v = make("b")
    feed(v, 3)
    v.close()
    assert not old.exists() and new.exists() and last.exists() and (ROOT / "b" / "memo.txt").exists()
    assert all(V.recorded_at(f) >= 1000 + day + 10 for f in (ROOT / "b").glob("*.age")
               if f not in (new, last))


def t6():
    "꺼져 있던 시간과 틀린 시계는 세지 않음 (이름의 시각이 며칠 전, 미래여도 촬영 시간으로만 판단)"
    past, future = fake("c", 500, ago_h=72), fake("c", 600, ago_h=-5)
    v = make("c")
    feed(v, 3)
    v.close()
    assert past.exists() and future.exists()
    assert v.recorded_base == 600 and v.recorded() >= 603


def t7():
    "저장 공간이 모자라면 오래된 것부터 지움"
    f = fake("d", 100)
    v = make("d", min_free_gb=1e6)
    feed(v, 3)
    v.close()
    assert not f.exists()


def t8():
    "여는 열쇠를 장치에 넣거나 열쇠가 없으면 FAIL"
    for k in ("owner1.key", "none.txt"):
        v = make("e", k)
        assert v.status() == "FAIL", k
        v.close()


def t12():
    "이 장치의 age로 잠글 수 없는 열쇠(예: 옛 age에 age1pq 열쇠)면 시작할 때 FAIL"
    (ROOT / "bad_keys.txt").write_text("age1pq1thisisnotarealkey\n")
    v = make("i", "bad_keys.txt")
    assert v.status() == "FAIL" and "잠글 수 없음" in v.problem, v.problem
    v.close()


def t9():
    "저장에 실패하면 FAIL이고 잠기지 않은 원본이 안 남음"
    v = make("f")
    shutil.rmtree(ROOT / "f")
    (ROOT / "f").write_text("")
    st = feed(v, 4)
    v.close()
    assert st[-1] == "FAIL" and not raw_left()


def t10():
    "저장 장치가 4초씩 막혀도 프레임이 안 빠짐"
    b = ROOT / "slow"
    b.mkdir()
    (b / "age").write_text(f'#!/bin/sh\nsleep 4\nexec {AGE} "$@"\n')
    (b / "age").chmod(0o755)
    path = os.environ["PATH"]
    os.environ["PATH"] = f"{b}:{path}"
    try:
        v = make("g", segment=5)
        feed(v, 11)
        v.close()
    finally:
        os.environ["PATH"] = path
    assert v.dropped == 0 and v.lost == 0, (v.dropped, v.lost)
    assert len(list((ROOT / "g").glob("*.age"))) >= 2


def t11():
    "비정상 종료로 남은 원본을 다시 켤 때 지움"
    (TMP / "left.mp4").write_text("raw")
    v = make("h")
    v.close()
    assert not raw_left()


def main() -> None:
    global TMP
    p = argparse.ArgumentParser()
    p.add_argument("--tmp", default="/dev/shm/dlm_test")
    TMP = Path(p.parse_args().tmp)
    if not AGE or not shutil.which("age-keygen"):
        raise SystemExit("age가 없음: sudo apt install age")
    if TMP.exists() and any(TMP.iterdir()):
        raise SystemExit(f"{TMP}가 비어 있지 않음. 실제로 쓰는 폴더 말고 시험용 폴더를 지정할 것")
    bad = 0
    try:
        for k in ("owner1", "owner2", "other"):
            # Pi와 같은 옛 형식 열쇠. 새 age(1.4~)는 -pq=false가 필요하고 옛 age에는 이 옵션이 없다
            if sh("age-keygen", "-pq=false", "-o", ROOT / f"{k}.key").returncode:
                sh("age-keygen", "-o", ROOT / f"{k}.key")
        (ROOT / "ok.txt").write_text("".join(sh("age-keygen", "-y", ROOT / f"{k}.key").stdout
                                             for k in ("owner1", "owner2")))
        for i, t in enumerate((t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12), 1):
            try:
                t()
                print(f"[통과] {i:2d}. {t.__doc__}", flush=True)
            except Exception:
                bad += 1
                print(f"[실패] {i:2d}. {t.__doc__}\n{traceback.format_exc()}", flush=True)
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"\n결과: 12개 중 {12 - bad}개 통과")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
