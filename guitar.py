"""Local inference for the 44.1 kHz Lead/Rhythm Guitar Mel-Band RoFormer checkpoint."""

import argparse
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
SR = 44100
SIZE = 3 * SR
SHA = "b3c47bca33609ca1ba0bb2d2076410bfd1eb941b051b72afc1f3e24d12b17eef"


def norm(x, gamma):
    return F.normalize(x, dim=-1) * (x.size(-1) ** 0.5) * gamma


class Guitar:
    def __init__(self):
        torch.set_num_threads(6)
        path = Path(os.environ.get("SONGX_MODELS", ROOT / "models")) / "guitar.ckpt"
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
                raise ValueError("Unexpected model hash")
            f.seek(0)
            self.w = torch.load(f, weights_only=True, map_location="cpu")
        self.device = (
            "cuda" if torch.cuda.is_available() and not os.getenv("STEM_CPU") else "cpu"
        )
        print("Running on", self.device, flush=True)
        self.w = {k: v.to(self.device) for k, v in self.w.items()}
        # Slaney mel triangles, retaining only their nonzero support.
        step = np.log(6.4) / 27
        mel = np.linspace(0, 15 + np.log(SR / 2000) / step, 62)
        hz = np.where(mel < 15, mel * 200 / 3, 1000 * np.exp(step * (mel - 15)))
        bins = np.linspace(0, SR / 2, 1025)
        bands = (bins > hz[:-2, None]) & (bins < hz[2:, None])
        bands[0, 0] = bands[-1, -1] = True
        self.idx = torch.tensor(np.nonzero(np.repeat(bands, 2, axis=1))[1])
        self.widths = (bands.sum(1) * 4).tolist()
        assert all(
            self.w[f"band_split.to_features.{i}.0.gamma"].numel() == n
            for i, n in enumerate(self.widths)
        )
        self.count = self.idx.bincount()[:, None]
        self.window = torch.hann_window(2048, device=self.device)
        self.idx = self.idx.to(self.device)
        self.count = self.count.to(self.device)

    def block(self, x, p):
        d = self.w
        a = p + ".layers.0.0."
        b = p + ".layers.0.1.net."
        y = norm(x, d[a + "norm.gamma"])
        q, k, v = (
            F.linear(y, d[a + "to_qkv.weight"])
            .view(*y.shape[:2], 3, 8, 64)
            .permute(2, 0, 3, 1, 4)
        )
        angle = torch.outer(
            torch.arange(y.size(1), dtype=y.dtype, device=y.device),
            d[a + "rotary_embed.freqs"],
        )
        c, s = angle.cos(), angle.sin()

        def rotate(t):
            l, r = t[..., ::2], t[..., 1::2]
            return torch.stack((l * c - r * s, r * c + l * s), -1).flatten(-2)

        h = F.scaled_dot_product_attention(rotate(q), rotate(k), v).transpose(1, 2)
        gates = F.linear(y, d[a + "to_gates.weight"], d[a + "to_gates.bias"]).sigmoid()
        x = x + F.linear((h * gates[..., None]).flatten(-2), d[a + "to_out.0.weight"])
        y = F.gelu(
            F.linear(norm(x, d[b + "0.gamma"]), d[b + "1.weight"], d[b + "1.bias"])
        )
        return norm(
            x + F.linear(y, d[b + "4.weight"], d[b + "4.bias"]), d[p + ".norm.gamma"]
        )

    def chunk(self, wave):
        d = self.w
        spec = (
            torch.stft(wave, 2048, 441, window=self.window, return_complex=True)
            .transpose(0, 1)
            .flatten(0, 1)
        )
        selected = torch.view_as_real(spec[self.idx].T.contiguous()).flatten(1)
        features = []
        for i, band in enumerate(selected.split(self.widths, dim=1)):
            p = f"band_split.to_features.{i}."
            features.append(
                F.linear(
                    norm(band, d[p + "0.gamma"]), d[p + "1.weight"], d[p + "1.bias"]
                )
            )
        x = torch.stack(features, 0)
        for i in range(4):
            x = self.block(x, f"layers.{i}.0").transpose(0, 1)
            x = self.block(x, f"layers.{i}.1").transpose(0, 1)
        masks = []
        for i, y in enumerate(x):
            for j in (0, 2, 4):
                p = f"mask_estimators.0.to_freqs.{i}.0.{j}."
                y = F.linear(y, d[p + "weight"], d[p + "bias"])
                y = torch.tanh(y) if j < 4 else F.glu(y)
            masks.append(y)
        m = torch.view_as_complex(torch.cat(masks, 1).reshape(spec.size(1), -1, 2)).T
        z = spec * torch.zeros_like(spec).index_add_(0, self.idx, m) / self.count
        z[:2] = 0
        return torch.istft(
            z.reshape(1025, 2, -1).transpose(0, 1),
            2048,
            441,
            window=self.window,
            length=wave.size(1),
        )

    @torch.inference_mode()
    def split(self, data, overlap=4, swap=True, progress=None):
        if not np.isfinite(data).all():
            raise ValueError("Invalid samples")
        x = torch.from_numpy(data.T.copy()).float().expand(2, -1)
        hop = SIZE // overlap
        pad = SIZE // 2
        y = F.pad(
            x,
            (pad, pad + hop),
            mode="reflect" if x.size(1) > pad + hop else "replicate",
        )
        lead = torch.zeros_like(y)
        weight = torch.zeros(y.size(1))
        win = torch.hann_window(SIZE).clamp_min(1e-5)
        steps = range(0, x.size(1) + 1, hop)
        for i, pos in enumerate(steps):
            part = y[:, pos : pos + SIZE].to(self.device)
            out = self.chunk(part)
            if swap:
                out = (out + self.chunk(part.flip(0)).flip(0)) * 0.5
            lead[:, pos : pos + SIZE] += out.cpu() * win
            weight[pos : pos + SIZE] += win
            if progress:
                progress(i + 1, len(steps))
            elif i % 10 == 0:
                print(f"{i + 1}/{len(steps)} windows", flush=True)
        span = slice(pad, pad + x.size(1))
        result = lead[:, span] / weight[span]
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite output")
        return result.T.numpy(), (x - result).T.numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split an isolated guitar WAV into lead and residual rhythm."
    )
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--overlap", type=int, choices=[2, 3, 4, 6, 8], default=4)
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--seconds", type=float)
    args = parser.parse_args()
    if args.source is None:
        choices = sorted(
            (Path(os.environ.get("SONGX_LIBRARY", ROOT / "Tracks"))).glob(
                "*/guitar.wav"
            ),
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        )
        if not choices:
            parser.error("First split a song in SongX using 6 tracks.")
        for i, file in enumerate(choices, 1):
            print(f"{i}. {file.parent.name}")
        selection = input("Choose a guitar stem by number: ").strip()
        if not selection.isdigit() or not 1 <= int(selection) <= len(choices):
            parser.error("Choose one of the listed numbers.")
        args.source = choices[int(selection) - 1]
    start = time.monotonic()
    data, rate = sf.read(
        args.source,
        dtype="float32",
        always_2d=True,
        frames=int(SR * args.seconds) if args.seconds else -1,
    )
    if rate != SR or data.shape[1] > 2:
        raise ValueError("Use a 44100 Hz mono or stereo guitar stem")
    lead, rhythm = Guitar().split(data, args.overlap, not args.single)
    folder = args.source.parent
    original = folder / "song.json"
    title = (
        json.loads(original.read_text())["title"]
        if original.is_file()
        else args.source.stem
    )
    dest = Path(os.environ.get("SONGX_LIBRARY", ROOT / "Tracks")) / (
        "Guitars - " + uuid.uuid4().hex[:8]
    )
    dest.mkdir(parents=True)
    for name, w in [("lead", lead), ("rhythm", rhythm)]:
        sf.write(dest / (name + ".wav"), w, SR, subtype="FLOAT")
    meta = dict(
        id=dest.name,
        title=title + " (guitars)",
        tracks=["lead", "rhythm"],
        duration=len(data) / SR,
    )
    saved = [
        sf.read(dest / (name + ".wav"), dtype="float32")[0]
        for name in ("lead", "rhythm")
    ]
    err = float(np.max(np.abs(saved[0] + saved[1] - data)))
    if not err < 2e-6:
        raise RuntimeError("WAV reconstruction failed")
    print("Peak recombination error", err)
    meta.update(
        overlap=args.overlap, stereo_average=not args.single, source_folder=folder.name
    )
    (dest / "song.tmp").write_text(json.dumps(meta))
    (dest / "song.tmp").replace(dest / "song.json")
    print(dest, time.monotonic() - start)
