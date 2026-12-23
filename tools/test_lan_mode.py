import argparse
import http.client
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lan_mode import LanMode, interface, add_lan_mode


class ModeTests(unittest.TestCase):
    def test_link_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            mode = LanMode("eth0", root)
            self.assertFalse(mode.maintenance())
            mode.device.mkdir()
            (mode.device / "type").write_bytes(b"1")
            carrier = mode.device / "carrier"
            for value, expected in [(b"0", False), (b"1\n", True), (b"0", False),
                                    (b"1", True), (b"bad", False)]:
                carrier.write_bytes(value)
                self.assertEqual(mode.maintenance(), expected)
            carrier.write_bytes(b"1")
            (mode.device / "wireless").mkdir()
            self.assertFalse(mode.maintenance())

    def test_arguments(self):
        parser = argparse.ArgumentParser()
        add_lan_mode(parser)
        self.assertIsNone(parser.parse_args([]).lan_mode)
        self.assertEqual(parser.parse_args(["--lan-mode"]).lan_mode, "eth0")
        self.assertEqual(parser.parse_args(["--lan-mode", "end0"]).lan_mode, "end0")
        with self.assertRaises(argparse.ArgumentTypeError):
            interface("../eth0")

    def test_loopback_stream_disconnect(self):
        with patch.dict(sys.modules, {"cv2": Mock()}):
            from stream import MJPEGStreamer
        server = MJPEGStreamer(0, local_only=True)
        host, port = server.server.server_address
        self.assertEqual(host, "127.0.0.1")
        client = http.client.HTTPConnection(host, port, timeout=3)
        try:
            client.request("GET", "/stream.mjpg")
            response = client.getresponse()
            self.assertEqual(response.status, 200)
        finally:
            server.close()
        self.assertEqual(response.read(), b"")
        client.close()
        MJPEGStreamer(port, local_only=True).close()


if __name__ == "__main__":
    unittest.main()
