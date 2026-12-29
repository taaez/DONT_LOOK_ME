"""Synthetic regression checks. No camera, network, weights, or saved frames."""
import contextlib
import io
import json
from compare_cpu_runs import compare
import os
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from benchmark_cpu_memory import summarize, read_csv, perf_switch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lan_mode import LanMode


class Pipeline(unittest.TestCase):
    def test_matched_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [Path(tmp)/name for name in ("profile","reuse")]
            for d in dirs:
                d.mkdir()
                m = dict(loop_video=False,variant=d.name,source_sha256="test",model_sha256="model",
                         size=320,cpu_ids=[0],fps_cap=15,thread_hint=1,kernel="test",
                         platform="test",engine="pytorch",width=8,height=6,conf=.25,
                         dilate=12,git_commit="test",warmup_s=1,measurement_s=3,
                         perf_group="none",repeat=1,status="complete")
                (d/"summary.json").write_text(json.dumps(m))
                (d/"frames.csv").write_text(
                    "video_pass,source_frame,frame,done_s,maintenance,status,n_person,mask_frac,mask_copy_bytes,"
                    "mask_ms,view_copy_ms,view_copy_bytes,out_ms,work_ms\n"+
                    "".join(f"1,{i},{i},{i},1,ok,1,.25,144,1,0,0,1,3\n" for i in range(5)))
            self.assertEqual(compare(*dirs)[0][1],3)
            m["source_sha256"]="other"
            (d/"summary.json").write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                compare(*dirs)

    def test_lan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = root / "eth0"
            dev.mkdir()
            lan = LanMode("eth0", root)
            self.assertFalse(lan.maintenance())
            (dev / "type").write_text("1")
            (dev / "carrier").write_text("1")
            self.assertTrue(lan.maintenance())
            (dev / "wireless").mkdir()
            self.assertFalse(lan.maintenance())

    def test_rates(self):
        rows = [dict(t_s=i/2, done_s=i/2+.1, status="ok", frame_dur_us=40000)
                for i in range(10)]
        r = summarize(rows, 1, 3)
        self.assertEqual(r["sensor_fps_from_duration"], 25)
        self.assertEqual(r["ai_ok_fps"], 2)
        self.assertIsNone(r["saved_fps"])

    @unittest.skipUnless(os.name=="posix", "POSIX perf control pipes")
    def test_ack(self):
        r,w = os.pipe()
        a,b = os.pipe()
        try:
            os.write(b,b"ack\n")
            m = {}
            self.assertTrue(perf_switch(Mock(**{"poll.return_value":None}),w,a,
                                        "enable",time.perf_counter(),m))
            self.assertEqual(os.read(r,64),b"enable\n")
        finally:
            for fd in (r,w,a,b):
                os.close(fd)

    def simulate(self, variant, fail=False, extra=()):
        cv = Mock()
        cv.cvtColor.return_value = np.zeros((2,2), np.uint8)
        views = []
        cv.putText.side_effect = lambda view,*args: views.append(view.copy())
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,
                {"cv2":cv, "ultralytics":Mock()}), contextlib.redirect_stdout(io.StringIO()):
            import person_mask as app
            frame = np.full((6,8,3), 177, np.uint8)
            union = np.zeros(frame.shape[:2], np.uint8)
            union[1:4,2:6] = 255
            cap = Mock(last_meta={})
            cap.read.side_effect = [(True,frame),(False,None)]
            if "--loop-video" in extra:
                cap.get.return_value = 1
                cap.read.side_effect = [(True,frame),(False,None),(True,frame),KeyboardInterrupt()]
                cv.absdiff.return_value = np.zeros((2,2), np.uint8)
            model = Mock()
            model.predict.side_effect = [None, RuntimeError() if fail else [SimpleNamespace(boxes=None)]]
            if "--loop-video" in extra:
                model.predict.side_effect = [None]+[[SimpleNamespace(boxes=None)]]*2
            log = Path(tmp)/"frames.csv"
            argv = ["app","--source",__file__,"--log",str(log),"--research",variant,
                    "--fps","0","--single","--no-show","--lan-mode","--color","40,40,40",
                    "--mask-mode","solid","--mask-config",str(Path(tmp)/"absent"),*extra]
            with patch.object(sys,"argv",argv), patch.object(signal,"signal"), patch.multiple(
                    app, open_source=Mock(return_value=cap), YOLO=Mock(return_value=model),
                    person_union_mask=Mock(return_value=union), LanMode=Mock(**{"return_value.maintenance.return_value":True}),
                    SysMonitor=Mock(**{"return_value.sample.return_value":{}})):
                app.main()
            self.assertTrue(np.all(frame==177))
            cv.imshow.assert_not_called()
            cv.VideoWriter.assert_not_called()
            self.assertTrue(np.all(views[0][union>0]==(0 if fail else 40)))
            self.assertTrue(np.all(views[0][union==0]==(0 if fail else 177)))
            if "--loop-video" in extra:
                rows=read_csv(log)
                self.assertEqual([(r["video_pass"],r["source_frame"]) for r in rows],[("1","1"),("2","1")])
            return views[0], read_csv(log)[0]

    def test_loop(self):
        self.simulate("profile",extra=["--loop-video"])

    def test_same_mask(self):
        a,x = self.simulate("profile")
        b,y = self.simulate("reuse")
        np.testing.assert_array_equal(a,b)
        self.assertEqual(x["mask_copy_bytes"],"144")
        self.assertEqual(x["view_copy_bytes"],"144")
        self.assertEqual(y["view_copy_bytes"],"0")

    def test_fail_closed(self):
        self.assertEqual(self.simulate("reuse",True)[1]["status"],"infer_error")

    def test_reject_sinks(self):
        for args in (["--stream","8000"],["--vault","x"],["--save","x"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.simulate("reuse",extra=args)


if __name__=="__main__":
    unittest.main()
