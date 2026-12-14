"""Docker startup and authenticated liveness probe."""

import argparse
import os
import sys
from urllib.request import ProxyHandler, Request, build_opener


def health(key):
    req = Request(
        "http://127.0.0.1:28002/health",
        headers={"Authorization": f"Bearer {key}"} if key else {},
    )
    with build_opener(ProxyHandler({})).open(req, timeout=4) as response:
        if response.status != 200:
            raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["serve", "health"])
    args = parser.parse_args()
    key = os.getenv("VRMA_TO_TEXT_API_KEY", "").strip()
    internal = os.getenv("MOTION_INTERNAL") == "1"
    if internal and key:
        parser.error("Internal mode conflicts with API key")
    if not internal and not key:
        parser.error("Set VRMA_TO_TEXT_API_KEY")
    if args.action == "health":
        health(key)
        return

    from .weights import DEFAULT, ensure

    mode = os.getenv("VRMA_MODE", "m2t")
    device = os.getenv("VRMA_DEVICE", "cpu")
    offline = os.getenv("VRMA_OFFLINE", "0")
    if mode not in ("m2t", "m2dt", "both"):
        parser.error("VRMA_MODE must be m2t, m2dt or both")
    if device not in ("cpu", "cuda", "auto") or offline not in ("0", "1"):
        parser.error("Expected VRMA_DEVICE=cpu|cuda|auto and VRMA_OFFLINE=0|1")
    ensure(DEFAULT, "all" if mode == "both" else mode, check=offline == "1")
    os.execl(
        sys.executable,
        sys.executable,
        "-m",
        "vrma_to_text.server",
        "--host",
        "0.0.0.0",
        "--mode",
        mode,
        "--device",
        device,
    )


if __name__ == "__main__":
    main()
