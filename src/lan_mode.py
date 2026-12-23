"""Wired maintenance mode for the Pi camera runners."""
import argparse
from pathlib import Path
import re


def interface(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,14}", value):
        raise argparse.ArgumentTypeError("Invalid network interface")
    return value


def add_lan_mode(parser):
    parser.add_argument("--lan-mode", nargs="?", const="eth0", type=interface,
                        metavar="IFACE", help="Masked display, diagnostics on wired link (default eth0)")


class LanMode:
    def __init__(self, iface, root=Path("/sys/class/net")):
        self.device = root / iface
        self.active = None

    def maintenance(self):
        try:
            linked = (not (self.device / "wireless").exists()
                      and (self.device / "type").read_bytes().strip() == b"1"
                      and (self.device / "carrier").read_bytes().strip() == b"1")
        except OSError:
            linked = False
        if linked != self.active:
            self.active = linked
            print("[LAN]", "MAINTENANCE" if linked else "OPERATION", flush=True)
        return linked
