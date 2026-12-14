"""Fetch only inference artifacts. Validate before publishing each local file."""

import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

import requests

DEFAULT = Path(
    os.environ.get(
        "VRMA_TO_TEXT_MODELS", Path(__file__).resolve().parents[1] / "models"
    )
)
MANIFEST = json.loads(Path(__file__).with_name("weights.json").read_text())
VQ = "pretrained_vqvae/t2m.pth"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def required(mode):
    for name, sha in MANIFEST.items():
        if (
            name in (VQ, "mean.npy", "std.npy")
            or mode == "all"
            or name.startswith(mode + "/")
        ):
            yield name, sha


def ensure(root, mode, check=False, force=False):
    for name, sha in required(mode):
        path = root / name
        if path.is_file() and digest(path) == sha:
            print("OK", name)
            continue
        if check or (path.exists() and not force):
            raise ValueError(
                f"missing or mismatched {path} (download again with --force)"
            )
        print("Downloading", name, flush=True)
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            tmp = Path(d) / "weight"
            if name == VQ:
                import gdown

                archive = Path(d) / "mg.zip"
                gdown.download(
                    id="1tOw9wiu6jkzBy-bLe2iy47KAjE50DgjP", output=str(archive)
                )
                with zipfile.ZipFile(archive) as z:
                    if z.getinfo(VQ).file_size > 100_000_000:
                        raise ValueError("unexpected checkpoint size")
                    tmp.write_bytes(z.read(VQ))
            else:
                if "/" in name:
                    model, filename = name.split("/")
                    repo = f"wbz0505/{model}-ft-from-GSPretrained-base"
                else:
                    repo, filename = "vumichien/T2M-GPT", "meta/" + name
                with requests.get(
                    f"https://huggingface.co/{repo}/resolve/main/{filename}",
                    stream=True,
                    timeout=(20, 180),
                ) as r:
                    r.raise_for_status()
                    with tmp.open("wb") as out:
                        for data in r.iter_content(1024**2):
                            out.write(data)
            if digest(tmp) != sha:
                raise ValueError(f"SHA-256 mismatch for {name}")
            tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=DEFAULT)
    p.add_argument("--mode", choices=["m2t", "m2dt", "vq", "all"], default="all")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--force", action="store_true", help="replace mismatched files")
    args = p.parse_args()
    try:
        ensure(args.models, args.mode, args.check, args.force)
    except Exception as e:
        p.exit(1, f"Model setup failed: {e}\n")


if __name__ == "__main__":
    main()
