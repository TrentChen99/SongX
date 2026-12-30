"""Seeded calibration signals. No recordings or reference transcriptions needed."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from lead_tab import segment
from pitch_model import analyse


def fixture(seed=501):
    rng = np.random.default_rng(seed)
    rate = 16000
    wave, truth = [], []
    at = 0
    for mode in ("clean", "distortion", "octaves", "bleed"):
        for group in range(4):
            start = int(rng.integers(54, 73))
            for index, interval in enumerate(
                rng.choice(range(-5, 7), 8, replace=False)
            ):
                note = start + int(interval)
                duration = int(rng.choice([14, 18, 23, 35]))
                t = np.arange(duration * 160) / rate
                hz = 440 * 2 ** ((note - 69) / 12)
                phase = 2 * np.pi * hz * t + (
                    0 if mode == "clean" else 0.23 * np.sin(34 * t)
                )
                v = np.sin(phase) + 0.45 * np.sin(2 * phase) + 0.33 * np.sin(3 * phase)
                if mode == "octaves":
                    v += (2.8 if index % 2 else 0.3) * np.sin(2 * phase)
                if mode == "distortion":
                    v = np.tanh(4 * v)
                v *= (
                    np.minimum(1, 200 * t)
                    * np.minimum(1, 180 * (t[-1] - t))
                    * np.exp(-1.7 * t)
                )
                if mode == "bleed":
                    v += 0.39 * np.sin(2 * np.pi * 165 * t) + 0.34 * np.sin(
                        2 * np.pi * 220 * t
                    )
                wave.append(v * 0.17)
                truth.append((mode, at, note))
                at += duration
            wave.append(np.zeros(6400))
            at += 40
    return np.concatenate(wave), truth


def evaluate(found, truth):
    # One-to-one matching at the exact semitone and within 50 ms of onset.
    used = set()
    for mode in dict.fromkeys(v[0] for v in truth):
        target = [(t, n) for k, t, n in truth if k == mode]
        correct = 0
        for t, n in target:
            candidates = [
                (abs(e["a"] - t), i)
                for i, e in enumerate(found)
                if e["n"] == n and i not in used and abs(e["a"] - t) <= 5
            ]
            if candidates:
                used.add(min(candidates)[1])
                correct += 1
        print(mode, correct, "/", len(target))
    print("matched", len(used), "predicted", len(found), "expected", len(truth))
    return len(used)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument(
        "--cache", type=Path, help="Optional feature file for this exact seed"
    )
    args = parser.parse_args()
    x, truth = fixture(args.seed)
    if args.cache and args.cache.exists():
        features = np.load(args.cache)
        if int(features["seed"]) != args.seed:
            raise ValueError("Wrong fixture seed")
    else:
        with TemporaryDirectory() as folder:
            wav = Path(folder) / "fixture.wav"
            sf.write(wav, x, 16000)
            features = analyse(wav)
        if args.cache:
            np.savez(args.cache, seed=args.seed, **features)
    evaluate(segment(features)[0], truth)
