import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .features import convert
from .model import Captioner
from .weights import DEFAULT, required


def main():
    p = argparse.ArgumentParser(description="Local VRMA to English motion caption")
    p.add_argument(
        "input", type=Path, help="binary VRMA or unnormalized HumanML3D .npy"
    )
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--models", type=Path, default=DEFAULT)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--json", action="store_true")
    p.add_argument("--features-out", type=Path, help="save raw 20 fps features (.npy)")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--detailed", action="store_true", help="generate an M2DT motion script"
    )
    modes.add_argument("--tokens-only", action="store_true")
    modes.add_argument("--features-only", action="store_true")
    a = p.parse_args()
    try:
        x = convert(a.input)
        if a.features_out:
            if a.features_out.suffix != ".npy":
                p.error("--features-out requires a .npy path")
            with a.features_out.open("xb") as f:
                np.save(f, x, allow_pickle=False)
        info = {"version": __version__, "fps": 20, "frames": len(x), "dimensions": 263}
        if a.features_only:
            print(json.dumps(info) if a.json else f"{len(x)} x 263 at 20 fps")
            return
        mode = "vq" if a.tokens_only else "m2dt" if a.detailed else "m2t"
        missing = next(
            (name for name, _ in required(mode) if not (a.models / name).is_file()),
            None,
        )
        if missing:
            p.error(
                f"Missing {missing}. Run python -m vrma_to_text.weights --mode {mode} --models {str(a.models)!r}"
            )
        captioner = Captioner(a.models, a.detailed, a.device, a.tokens_only)
        rows = captioner.run(x)
        if a.json:
            print(
                json.dumps(
                    dict(
                        info,
                        mode=mode,
                        device=captioner.device,
                        segments=rows,
                    )
                )
            )
        else:
            for row in rows:
                if len(rows) > 1:
                    print(f"[{row['start']:.2f}–{row['end']:.2f} s]")
                print(row["tokens"] if a.tokens_only else row["text"])
                if row.get("truncated"):
                    print("Warning: reached output length limit", file=sys.stderr)
    except Exception as e:
        p.exit(1, f"vrma-to-text: {type(e).__name__}: {e}\n")


if __name__ == "__main__":
    main()
