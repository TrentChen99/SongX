"""Fetch only separation weights and check their SHA-256 digests."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parent / "models"
DEM = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/"
MODELS = {
    "955717e8-8726e21a.th": (
        DEM + "955717e8-8726e21a.th",
        "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4",
    ),
    "5c90dfd2-34c22ccb.th": (
        DEM + "5c90dfd2-34c22ccb.th",
        "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd",
    ),
    "guitar.ckpt": (
        "https://huggingface.co/listra92/MyModels/resolve/main/misc/model_mel_band_roformer_ep_72_sdr_3.2232.ckpt",
        "b3c47bca33609ca1ba0bb2d2076410bfd1eb941b051b72afc1f3e24d12b17eef",
    ),
}


def valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def install(folder=DEST):
    folder.mkdir(exist_ok=True)
    for name, (url, digest) in MODELS.items():
        dst = folder / name
        if valid(dst, digest):
            print("Verified", name)
            continue
        if dst.exists():
            raise RuntimeError(
                f"Unexpected contents at {dst}. Move this file before retrying."
            )
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            candidate = Path(tmp) / name
            print("Downloading", name, flush=True)
            with (
                urllib.request.urlopen(url, timeout=90) as r,
                candidate.open("wb") as out,
            ):
                shutil.copyfileobj(r, out)
            if not valid(candidate, digest):
                raise RuntimeError(f"Checksum mismatch for {name}")
            candidate.replace(dst)
            print("Verified", name)


if __name__ == "__main__":
    install()
