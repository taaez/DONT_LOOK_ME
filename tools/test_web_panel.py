"""deploy/dlm_web_panel.py 정비모드 LAN 웹 제어패널 단위 테스트."""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "deploy"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import dlm_web_panel  # noqa: E402


class WebPanelTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg_path = Path(self.tmp.name) / "mask_config.json"
        self.warp_path = Path(self.tmp.name) / "warp_map.npz"
        self.server = dlm_web_panel.start_server(
            host="127.0.0.1",
            port=0,
            config_path=self.cfg_path,
            warp_path=self.warp_path,
        )
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.context.close()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()

    def _get_json(self, path: str) -> dict:
        with urlopen(self.base + path, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict | None = None) -> dict:
        body = json.dumps(payload or {}).encode("utf-8")
        req = Request(self.base + path, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def test_index_html_served(self):
        with urlopen(self.base + "/", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("DONT LOOK ME 웹 제어패널", html)
            self.assertIn("/api/config", html)

    def test_captive_portal_probes_and_rfc8910_api(self):
        import http.client

        # RFC 8910 Captive Portal API JSON
        api_res = self._get_json("/captive-portal-api")
        self.assertTrue(api_res["captive"])
        self.assertEqual(api_res["user-portal-url"], "http://192.168.50.1/")

        # Windows NCSI / Apple CNA 프로브 -> 302 리다이렉트
        for host, path in (
            ("www.msftconnecttest.com", "/connecttest.txt"),
            ("captive.apple.com", "/hotspot-detect.html"),
            ("connectivitycheck.gstatic.com", "/generate_204"),
        ):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            conn.request("GET", path, headers={"Host": host})
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 302)
            self.assertEqual(resp.getheader("Location"), "http://192.168.50.1/")
            conn.close()

    def test_state_config_update_and_reset(self):
        st = self._get_json("/api/state")
        self.assertEqual(st["config"]["mode"], "mosaic")
        self.assertFalse(st["has_warp_map"])

        # 모자이크 + 왜곡 보정 ON 저장
        res = self._post_json("/api/config", {"mode": "mosaic", "mosaic_block": 28, "warp_enabled": True, "warp_strength": 0.42})
        self.assertTrue(res["ok"])
        self.assertEqual(res["config"]["mode"], "mosaic")
        self.assertEqual(res["config"]["mosaic_block"], 28)
        self.assertTrue(res["config"]["warp_enabled"])
        self.assertAlmostEqual(res["config"]["warp_strength"], 0.42)

        # 파일에 영구 저장되었는지 확인
        saved = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["mode"], "mosaic")
        self.assertEqual(saved["mosaic_block"], 28)

        # 기본값 복원
        reset = self._post_json("/api/reset")
        self.assertEqual(reset["config"]["mode"], "mosaic")
        self.assertEqual(reset["config"]["mosaic_block"], 18)
        self.assertTrue(reset["config"]["warp_enabled"])
        self.assertEqual(reset["config"]["dilate"], 15)

    @unittest.skipIf(dlm_web_panel.cv2 is None, "OpenCV/NumPy 미설치 환경에서는 렌더링 테스트 생략")
    def test_preview_and_calibrate_endpoints(self):
        import cv2
        from display_warp import make_dot_pattern
        from test_display_warp import _simulate_tapo_barrel

        # 미리보기 PNG
        with urlopen(self.base + "/api/preview.png", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            data = resp.read()
            self.assertTrue(data.startswith(b"\x89PNG"))

        # 가상 Tapo 스냅샷 업로드 -> 보정맵 자동 생성
        pat, _ = make_dot_pattern(1280, 720)
        snap = _simulate_tapo_barrel(pat, k=0.28)
        ok, buf = cv2.imencode(".jpg", snap)
        self.assertTrue(ok)
        req = Request(
            self.base + "/api/calibrate",
            data=buf.tobytes(),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urlopen(req, timeout=15) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(res["ok"])
            self.assertGreaterEqual(res["matched_dots"], 80)
        self.assertTrue(self.warp_path.is_file())


if __name__ == "__main__":
    unittest.main()
