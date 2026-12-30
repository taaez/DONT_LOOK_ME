import tempfile,unittest
from pathlib import Path
from benchmark_cpu_memory import summarize,perf_metrics,percentile,proc_sample
from memory_copy_probe import measure

class TestResearch(unittest.TestCase):
    def test_warmup_and_error(self):
        rows=[{"t_s":str(i),"status":"ok" if i!=3 else "infer_error","predict_ms":"10","n_person":"0"} for i in range(7)]
        r=summarize(rows,2,4)
        self.assertEqual(r["window_rows"],4)
        self.assertEqual(r["ok_rows"],3)
        self.assertEqual(r["sample_fps"],1)
        self.assertAlmostEqual(r["ok_fps_est"],2/3)
        self.assertTrue(r["coverage_complete"])
    def test_empty(self):
        self.assertIsNone(summarize([],30,120)["sample_fps"])
    def test_percentiles(self):
        self.assertEqual(percentile([1,3],.5),2)
    def test_pmu(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"perf.csv";p.write_text("100;;cycles;1000;100\n200;;instructions;1000;100\n20;;cache-references;1000;100\n5;;cache-misses;1000;100\n")
            r=perf_metrics(p);self.assertEqual(r["ipc"],2);self.assertEqual(r["cache_miss_pct"],25)
            p.write_text("<not counted>;;cycles;0;0\n200;;instructions;1000;100\n")
            self.assertIsNone(perf_metrics(p)["ipc"])
    @unittest.skipUnless(Path("/proc/self/stat").exists(), "Linux procfs")
    def test_proc(self):
        import os
        self.assertGreater(proc_sample(os.getpid(),0)["rss_kib"],0)
    def test_copy(self):
        self.assertGreater(measure(1024,1,.01)[0][0],0)
if __name__=="__main__": unittest.main()
