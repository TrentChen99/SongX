"""CREPE at 10 ms resolution, plus independent autocorrelation and attack features."""

import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, signal

root = Path(__file__).resolve().parent


def mono(path):
    y, r = sf.read(path, dtype="float32", always_2d=True)
    return signal.resample_poly(y.mean(1), 16000, r)


def analyse(path):

    import torch

    torch.set_num_threads(4)
    folder = Path(importlib.util.find_spec("torchcrepe").origin).parent
    # Load the model class alone, avoiding the optional torchaudio bindings.
    spec = importlib.util.spec_from_file_location("pitch_net", folder / "model.py")
    mod = importlib.util.module_from_spec(spec)
    previous = sys.modules.get("torchcrepe")
    sys.modules["torchcrepe"] = types.SimpleNamespace(PITCH_BINS=360)
    try:
        spec.loader.exec_module(mod)
    finally:
        if previous:
            sys.modules["torchcrepe"] = previous
        else:
            del sys.modules["torchcrepe"]
    device = (
        "cuda" if torch.cuda.is_available() and not os.getenv("STEM_CPU") else "cpu"
    )
    net = mod.Crepe("full")
    net.load_state_dict(
        torch.load(folder / "assets/full.pth", map_location="cpu", weights_only=True)
    )
    net.to(device).eval()
    x = mono(path)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 512), 1024)[::160]
    rms = frames.std(1)
    preds = []
    acfs = []
    spectra = []
    with torch.inference_mode():
        for i in range(0, len(frames), 128):
            w = frames[i : i + 128].copy()
            w -= w.mean(1, keepdims=True)
            w /= np.maximum(w.std(1, keepdims=True), 1e-7)
            preds.append(net(torch.from_numpy(w).to(device)).cpu().numpy())
            power = abs(fft.rfft(w, 2048)) ** 2
            a = fft.irfft(power)[:, :220]
            sq = np.pad(np.cumsum(w * w, axis=1), ((0, 0), (1, 0)))
            acfs.append(
                2
                * a
                / np.maximum(
                    sq[:, 1024 - np.arange(220)] + sq[:, -1:] - sq[:, :220], 1e-6
                )
            )
            spectra.append(abs(fft.rfft(w * np.hanning(1024).astype("f")))[:, :310])
            if i % 2560 == 0:
                print(device, i, len(frames), flush=True)
    return dict(
        pred=np.vstack(preds), acf=np.vstack(acfs), rms=rms, spec=np.vstack(spectra)
    )


if __name__ == "__main__":
    np.savez(sys.argv[2], **analyse(sys.argv[1]))
