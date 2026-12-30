"""원본 영상을 1분 단위로 잠가서 보관한다 (age 공개키 암호화).

- 이 장치에는 잠그는 열쇠(공개키)만 둔다. 저장된 파일은 이 장치에서도 열 수 없다.
- 잠기지 않은 원본은 메모리(tmpfs)에만 잠깐 있고 SD카드에는 잠근 파일만 쓴다.
- 보관 시간은 "촬영한 시간"으로 센다. 장치가 꺼져 있던 시간은 세지 않는다.
  Pi는 인터넷이 없어 시계가 맞지 않고, 꺼져 있는 동안 멈춘다. 그래서 실제 시계 대신
  파일 이름에 그 파일까지 촬영한 누적 시간(_r초)을 적고, 그 뒤로 24시간을 더 찍으면 지운다.
  파일 이름 앞부분의 날짜와 시각은 사람이 찾기 위한 표시일 뿐 삭제에는 쓰지 않는다.
- 영상 만들기와 잠그기는 다른 스레드에서 한다. SD카드가 느려져도 프레임을 계속 받고,
  아직 못 잠근 1분짜리 파일은 메모리에서 기다린다.
- 저장이 실패해도 가림과 화면 출력은 계속된다. 상태는 status()로 알려 준다.
"""
import queue
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

NAME_FORMAT = "%Y%m%d_%H%M%S"
SUFFIX = ".mp4.age"
RECORDED = re.compile(r"_r(\d+)(?:_\d+)?\.mp4\.age$")


def recorded_at(path: Path) -> int:
    """파일이 끝날 때까지 촬영한 누적 시간(초). 이름에 없으면(예전 형식) 0 = 가장 오래된 것으로 본다."""
    m = RECORDED.search(path.name)
    return int(m.group(1)) if m else 0


def file_time(path: Path):
    """파일 이름에 적힌 촬영 시작 시각(초). 우리 파일이 아니면 None."""
    try:
        return datetime.strptime(path.name[:15], NAME_FORMAT).timestamp()
    except ValueError:
        return None


def check_keys(path) -> str:
    """잠그는 열쇠 파일이 쓸 수 있는 상태면 빈 문자열, 아니면 이유를 돌려준다."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as e:
        return f"열쇠 파일을 읽을 수 없음: {e}"
    if "AGE-SECRET-KEY" in text.upper():
        return "여는 열쇠(개인키)가 들어 있음. 이 장치에서 지우고 새 열쇠를 만들 것"
    if not any(line.strip().startswith("age1") for line in text.splitlines()):
        return "잠그는 열쇠(age1로 시작)가 없음"
    if shutil.which("age") is None:
        return "age가 설치되지 않음 (sudo apt install age)"
    # 이 장치의 age로 실제로 잠가 본다. 새 age(1.4~)의 기본 열쇠(age1pq...)는 옛 age(1.2)가 못 쓴다.
    try:
        r = subprocess.run(["age", "-R", str(path), "-o", "/dev/null"], input=b"test",
                           capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"age 시험 잠그기 실패: {e}"
    if r.returncode:
        hint = " (age-keygen -pq=false 로 만든 열쇠를 쓸 것)" if "age1pq" in text else ""
        return f"이 열쇠로 잠글 수 없음{hint}: {r.stderr.decode(errors='replace').strip()[:200]}"
    return ""


class RawVault:
    def __init__(self, folder, keys, hours=24.0, segment=60.0, fps=15,
                 tmp="/dev/shm/dontlookme", min_free_gb=3.0, tmp_reserve_mb=40):
        self.folder, self.keys, self.tmp = Path(folder), Path(keys), Path(tmp)
        self.keep_s, self.segment, self.fps = hours * 3600, segment, fps
        self.min_free = min_free_gb * 1024 ** 3
        self.tmp_reserve = tmp_reserve_mb * 1024 ** 2
        self.q = queue.Queue(maxsize=30)
        self.todo = queue.Queue()   # 다 만들어서 잠그기를 기다리는 파일
        self.dropped = 0            # 영상 만들기가 밀려 빠진 프레임
        self.lost = 0               # 메모리가 모자라 잠그지 못하고 버린 파일
        self.writer = self.part = self.prev = None
        self.seg_start = self.written = 0
        self.last_ok = time.monotonic()
        self.failed = False
        self.saved = 0           # 이번 실행에서 잠가 저장한 파일 수
        # 촬영 시간 시계: 지난번까지 촬영한 누적 시간 + 이번 실행에서 흐른 시간
        self.recorded_base = 0
        self.run_start = time.monotonic()
        self.problem = check_keys(self.keys)
        if self.problem:
            print(f"[보관] 원본을 저장하지 않음: {self.problem}")
        else:
            self._prepare()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.locker = threading.Thread(target=self._lock_loop, daemon=True)
        self.thread.start()
        self.locker.start()

    # ---- 메인 루프에서 부르는 것 ----
    def push(self, frame) -> None:
        """원본 프레임을 넘긴다. 저장이 밀려도 기다리지 않는다."""
        if self.problem:
            return
        try:
            self.q.put_nowait((time.monotonic(), time.time(), frame))
        except queue.Full:
            self.dropped += 1

    def healthy(self) -> bool:
        return (not self.problem and not self.failed and self.thread.is_alive()
                and self.locker.is_alive()
                and time.monotonic() - self.last_ok < self.segment * 2.5 + 10)

    def status(self) -> str:
        """OK: 잘 저장되는 중, WAIT: 아직 첫 파일을 저장하기 전, FAIL: 저장이 안 됨."""
        if not self.healthy():
            return "FAIL"
        return "OK" if self.saved else "WAIT"

    def close(self) -> None:
        """남은 프레임까지 잠그고 끝낸다."""
        self.q.put(None)
        self.thread.join(timeout=30)
        self.todo.put(None)
        self.locker.join(timeout=60)
        if self.dropped or self.lost:
            print(f"[보관] 빠진 프레임 {self.dropped}장, 버린 파일 {self.lost}개")

    # ---- 영상 만드는 스레드와 잠그는 스레드 ----
    def _prepare(self) -> None:
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            self.folder.chmod(0o700)
            self.tmp.mkdir(parents=True, exist_ok=True)
            self.tmp.chmod(0o700)
            for f in [*self.tmp.glob("*.mp4"), *self.folder.glob("*.part")]:
                f.unlink()   # 지난번에 비정상 종료로 남은 것
        except OSError as e:
            self.problem = f"폴더를 준비할 수 없음: {e}"
            print(f"[보관] 원본을 저장하지 않음: {self.problem}")
            return
        self.recorded_base = max(map(recorded_at, self.folder.glob("*" + SUFFIX)), default=0)
        self.run_start = time.monotonic()

    def recorded(self) -> int:
        """지금까지 촬영한 누적 시간(초). 프로그램이 켜져 있는 동안만 흐른다."""
        return self.recorded_base + int(time.monotonic() - self.run_start)

    def _run(self) -> None:
        while True:
            try:
                item = self.q.get(timeout=1.0)
            except queue.Empty:
                item = ()
            try:
                if item is None:
                    self._finish()
                    return
                if item:
                    self._add(*item)
                elif self.writer and time.monotonic() - self.seg_start > self.segment:
                    self._finish()
            except Exception as e:
                print(f"[보관] 저장 실패: {e}")
                self.failed = True
                self._discard()
                if item is None:
                    return

    def _add(self, mono, wall, frame) -> None:
        if self.writer and (mono - self.seg_start >= self.segment
                            or frame.shape != self.prev.shape):
            self._finish()
        if self.writer is None:
            stem = datetime.fromtimestamp(wall).strftime(NAME_FORMAT)
            self.part = self.tmp / f"{stem}.mp4"
            h, w = frame.shape[:2]
            self.writer = cv2.VideoWriter(str(self.part), cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps, (w, h))
            if not self.writer.isOpened():
                raise RuntimeError(f"영상 파일을 열 수 없음: {self.part}")
            self.seg_start, self.written, self.prev = mono, 0, frame
        # 처리 속도가 느려도 재생 길이가 실제 시간과 같도록 직전 프레임으로 빈 시간을 채운다
        target = int((mono - self.seg_start) * self.fps)
        while self.written < target:
            self.writer.write(self.prev)
            self.written += 1
        if self.written == target:
            self.writer.write(frame)
            self.written += 1
        self.prev = frame

    def _finish(self) -> None:
        """다 만든 1분 파일을 잠그는 스레드에 넘긴다. 여기서는 SD카드를 기다리지 않는다."""
        if self.writer is None:
            return
        self.writer.release()
        self.writer = None
        self.todo.put((self.part, self.recorded()))
        self.part = None
        # SD카드가 오래 막히면 메모리가 차기 전에 가장 오래 기다린 파일부터 버린다
        while shutil.disk_usage(self.tmp).free < self.tmp_reserve:
            try:
                old = self.todo.get_nowait()
            except queue.Empty:
                break
            old[0].unlink(missing_ok=True)
            self.lost += 1
            self.failed = True
            print("[보관] 저장 장치가 너무 느려 1분을 버림")

    def _lock_loop(self) -> None:
        while (job := self.todo.get()) is not None:
            part, rec = job
            try:
                self._lock(part, rec)
            except Exception as e:
                print(f"[보관] 저장 실패: {e}")
                self.failed = True
            finally:
                try:
                    part.unlink(missing_ok=True)   # 실패해도 잠기지 않은 원본은 남기지 않는다
                except OSError as e:
                    print(f"[보관] 임시 파일 삭제 실패: {e}")

    def _lock(self, part: Path, rec: int) -> None:
        stem = f"{part.stem}_r{rec:09d}"
        out = self.folder / (stem + SUFFIX)
        n = 1
        while out.exists():      # 같은 초에 두 파일이 끝난 경우
            out = self.folder / f"{stem}_{n}{SUFFIX}"
            n += 1
        half = out.with_name(out.name + ".part")
        self._cleanup()          # 자리를 먼저 만든다
        r = subprocess.run(["age", "-R", str(self.keys), "-o", str(half), str(part)],
                           capture_output=True, text=True, timeout=300)
        if r.returncode:
            half.unlink(missing_ok=True)
            raise RuntimeError(r.stderr.strip())
        half.rename(out)
        self.last_ok, self.failed = time.monotonic(), False
        self.saved += 1

    def _discard(self) -> None:
        """실패했을 때 잠기지 않은 원본을 남기지 않는다."""
        if self.writer:
            self.writer.release()
            self.writer = None
        if self.part:
            self.part.unlink(missing_ok=True)
            self.part = None

    def _cleanup(self) -> None:
        files = sorted((recorded_at(f), f.name, f) for f in self.folder.glob("*" + SUFFIX)
                       if file_time(f))
        limit = self.recorded() - self.keep_s
        while files and files[0][0] < limit:     # 그 파일 뒤로 보관 시간 넘게 더 촬영함
            files.pop(0)[2].unlink(missing_ok=True)
        while files and shutil.disk_usage(self.folder).free < self.min_free:
            print("[보관] 저장 공간 부족, 가장 오래된 파일 삭제")
            files.pop(0)[2].unlink(missing_ok=True)
