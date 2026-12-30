"""Isolated worker. A job publishes only after verification by the server."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

root = Path(__file__).resolve().parent
models = Path(os.environ.get("SONGX_MODELS", root / "models")).resolve()


def report(n, s):
    print(json.dumps([int(n), s]), flush=True)


def run(folder, mode):
    report(2, "Checking audio")
    with sf.SoundFile(folder / "input") as f:
        if (
            f.channels > 2
            or not 0.25 <= f.frames / f.samplerate <= 600
            or not 8000 <= f.samplerate <= 192000
        ):
            raise ValueError(
                "Choose mono or stereo audio from 0.25 seconds to 10 minutes at 8â€“192 kHz."
            )
        rate = f.samplerate
        x = f.read(dtype="float32", always_2d=True)
    if not np.isfinite(x).all():
        raise ValueError("Invalid audio samples.")
    if rate != 44100:
        from scipy.signal import resample_poly

        x = resample_poly(x, 44100, rate, axis=0)
    report(4, "Loading separation model")
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from guitar import Guitar, torch

    torch.set_num_threads(min(os.cpu_count() or 2, 6))
    device = (
        "cuda" if torch.cuda.is_available() and not os.getenv("STEM_CPU") else "cpu"
    )
    key, digest = (
        ("955717e8", "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4")
        if mode == "4"
        else (
            "5c90dfd2",
            "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd",
        )
    )
    with (models / f"{key}-{digest[:8]}.th").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Model verification failed.")
    model = get_model(key, models).eval()
    mix = torch.from_numpy(x.T.copy()).expand(2, -1)
    mean = mix.mean()
    scale = mix.std().clamp_min(1e-7)
    auto = mode == "guitar"

    def tick(info):
        report(
            7 + (32 if auto else 86) * info["segment_offset"] / len(x),
            "Isolating guitars" if auto else "Separating instruments",
        )

    with torch.inference_mode():
        tracks = apply_model(
            model,
            ((mix - mean) / scale)[None],
            device=device,
            shifts=0,
            overlap=0.5 if auto else 0.25,
            callback=tick,
        )[0]
        tracks.mul_(scale).add_(mean / len(model.sources))
        if not torch.isfinite(tracks).all():
            raise ValueError("Invalid model output.")
        if auto:
            guitar = tracks[model.sources.index("guitar")].T.contiguous().numpy()
            del tracks, model
            if device == "cuda":
                torch.cuda.empty_cache()
            report(40, "Loading guitar model")

            def progress(i, n):
                report(42 + 54 * i / n, "Splitting lead and rhythm")

            lead, rhythm = Guitar().split(guitar, progress=progress)
            parts = {"lead": lead, "rhythm": rhythm, "backing": x - guitar}
        else:
            parts = {n: t.T.numpy() for n, t in zip(model.sources, tracks)}
        report(97, "Saving and checking WAVs")
        check = np.zeros((len(x), 2), dtype="float32")
        for name, w in parts.items():
            p = folder / (name + ".wav")
            sf.write(p, w, 44100, subtype="FLOAT")
            y, r = sf.read(p, dtype="float32", always_2d=True)
            if r != 44100 or y.shape != check.shape or not np.isfinite(y).all():
                raise ValueError("WAV verification failed.")
            check += y
        if auto and np.max(np.abs(check - x)) > 2e-6:
            raise ValueError("Mix verification failed.")
    (folder / "result.json").write_text(
        json.dumps(
            dict(tracks=list(parts), duration=len(x) / 44100, mode=mode, device=device)
        )
    )


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]), sys.argv[2])
    except sf.LibsndfileError:
        report(-1, "Cannot read this audio. Try a WAV, MP3 or FLAC file.")
        sys.exit(1)
    except ValueError as e:
        report(-1, str(e))
        sys.exit(1)
    except Exception as e:
        if "cuda" in str(e).lower() or "cufft" in str(e).lower():
            sys.exit(42)
        raise
