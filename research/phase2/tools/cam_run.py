"""Runs the team's tracking program unchanged and notes each frame's sensor time. No image is saved."""
import runpy, sys, time
from pathlib import Path
app, stamps = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, str(app / "src"))
import camera
out = open(stamps, "w", buffering=1)
out.write("sensor_ts_ns,received_ns\n")
read = camera.PiCamera.read


def noted(self):
    ok, frame = read(self)
    ts = self.last_meta.get("SensorTimestamp") if ok else None
    out.write(f"{ts or ''},{camera.now_ns()}\n")
    return ok, frame


camera.PiCamera.read = noted
script = str(app / "src/person_mask_tracking.py")
sys.argv = [script, *sys.argv[3:]]
runpy.run_path(script, run_name="__main__")
