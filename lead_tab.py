"""Monophonic guitar transcription from a local lead stem, with a measured beat grid."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from pitch_model import analyse
from scipy import ndimage, signal

ROOT = Path(__file__).resolve().parent

TUNING = [64, 59, 55, 50, 45, 40]
AXIS = 69 + 12 * np.log2(10 / 440) + (1997.3794084376191 + np.arange(360) * 20) / 100


def ac_pitch(ac):
    # Independent time-domain normalized autocorrelation. Pick earliest strong peak.
    peaks = (ac[:, 1:-1] > ac[:, :-2]) & (ac[:, 1:-1] >= ac[:, 2:])
    peaks[:, :9] = False
    peaks &= ac[:, 1:-1] > 0.88 * np.max(ac[:, 10:], axis=1, keepdims=True)
    j = peaks.argmax(1) + 1
    a, b, c = [ac[np.arange(len(j)), j + k] for k in [-1, 0, 1]]
    lag = j + np.clip(0.5 * (a - c) / (a - 2 * b + c + 1e-10), -0.5, 0.5)
    return np.where(
        (b > 0.52) & peaks.any(1), 69 + 12 * np.log2(16000 / lag / 440), np.nan
    )


def measure(d):
    p = d["pred"]
    q = p.max(1)
    r = d["rms"]
    ix = p.argmax(1)
    local = p * (np.abs(np.arange(p.shape[1]) - ix[:, None]) <= 4)
    m = local @ AXIS / (local.sum(1) + 1e-10)
    ac = ac_pitch(d["acf"])
    spec = np.log1p(d["spec"] * 0.07)
    flux = np.maximum(0, spec[2:] - spec[:-2]).mean(1)
    flux = np.pad(flux, (1, 1))
    attack = flux / (0.035 + ndimage.median_filter(flux, 31))
    floor = max(0.00015, 0.018 * np.percentile(r, 90))
    live = (r > floor) & (q > 0.31) & (m > 39.45) & (m < 88.65)
    return m, q, r, ac, attack, live


def pitch_path(d, m, q, ac, attack, live):
    # Estimate support for candidate fundamentals including their upper partials.
    # Neighbouring bins overlap near the bottom of the neck, so use relative
    # support alongside CREPE, never as an independent pitch decision.
    spec = d["spec"]
    norm = spec / np.maximum(1e-6, spec.max(axis=1, keepdims=True))
    pitches = np.arange(40, 89)
    bins = 440 * 2 ** ((pitches - 69) / 12) * 1024 / 16000
    support = np.zeros((len(q), len(pitches)), dtype="f")
    for harmonic, weight in enumerate([1, 0.68, 0.46, 0.34, 0.25, 0.18], 1):
        k = bins * harmonic
        j = k.astype(int)
        valid = j + 1 < spec.shape[1]
        frac = k[valid] - j[valid]
        strength = (1 - frac) * norm[:, j[valid]] + frac * norm[:, j[valid] + 1]
        support[:, valid] += weight * strength
    support /= np.maximum(support.max(1, keepdims=True), 0.001)
    distance = abs(m[:, None] - pitches)
    acoustic = np.nan_to_num(np.exp(-0.5 * ((ac[:, None] - pitches) / 0.46) ** 2))
    neural = np.exp(-0.5 * (distance / 0.52) ** 2) * q[:, None]
    evidence = 2.05 * neural + 0.54 * acoustic + 1.85 * support
    # If CREPE locks onto a louder second partial, require both a distinct
    # lower fundamental and time-domain periodicity before preferring it.
    peaks = norm[:, np.rint(bins).astype(int)]
    lower = (acoustic > 0.74) & (peaks > 0.23) & (abs(m[:, None] - pitches - 12) < 0.55)
    odd_bins = np.rint(bins * 3).astype(int)
    odd = norm[:, np.minimum(odd_bins, norm.shape[1] - 1)]
    corrected = lower & (odd > 0.08) & (support > 0.78)
    evidence += corrected * 1.44
    # Keep competing harmonics alive in the search instead of rounding the
    # strongest bin independently. Rest may win when no pitch is convincing.
    cost = evidence.max(1, keepdims=True) - evidence
    cost[~live] = 1.35
    cost = np.column_stack(
        [cost, np.where(live, np.clip(evidence.max(1) - 1.22, -0.6, 2), 0)]
    )
    states = np.arange(50)
    interval = abs(states[:, None] - states)
    jump = 13 + 0.56 * np.minimum(interval, 7) + 2.2 * np.maximum(interval - 7, 0)
    jump[-1] = jump[:, -1] = 12.5
    np.fill_diagonal(jump, 0)
    back = np.empty_like(cost, dtype=np.int16)
    prev = np.zeros(50)
    for i, c in enumerate(cost):
        v = prev[:, None] + jump * (0.69 if attack[i] > 2.1 else 1)
        back[i] = np.argmin(v, axis=0)
        prev = c + v[back[i], states]
    path = np.zeros(len(q), int)
    k = np.argmin(prev)
    for i in reversed(range(len(q))):
        path[i] = k + 40
        k = back[i, k]
    return path, support


def segment(d, alt=None):
    m, q, r, ac, attack, live = measure(d)
    path, support = pitch_path(d, m, q, ac, attack, live)
    # Recover repeated picked notes when a new attack follows a level dip.
    edges = set([0, len(q), *(np.flatnonzero(np.diff(path)) + 1)])
    for i in signal.find_peaks(attack, height=2.45, distance=10)[0]:
        if (
            i < 10
            or i >= len(q) - 9
            or path[i] == 89
            or np.any(path[i - 8 : i + 9] != path[i])
        ):
            continue
        if (
            np.min(r[i - 4 : i + 1]) < 0.72 * np.max(r[i + 1 : i + 6])
            and q[i - 6 : i + 7].mean() > 0.49
        ):
            edges.add(i)
    edges = sorted(map(int, edges))
    events = []
    for a, b in zip(edges, edges[1:]):
        n = path[a]
        if n == 89 or b - a < 6:
            continue
        sl = slice(a, b)
        if live[sl].mean() < 0.42 or q[sl].mean() < 0.415:
            continue
        if (
            events
            and events[-1][2] == n
            and 0 < a - events[-1][1] <= 5
            and attack[a] < 2.2
        ):
            events[-1][1] = b
        else:
            events.append([a, b, int(n)])
    if alt is not None and len(alt["pred"]) != len(q):
        raise ValueError("Second stem must have the same duration")
    reference = measure(alt) if alt is not None else None
    notes = []
    for a, b, n in events:
        trim = min(3, (b - a) // 5)
        s = slice(a + trim, b - trim)
        acok = float(np.mean(abs(ac[s] - n) < 0.5))
        agree = (
            None
            if reference is None
            else float(np.mean((abs(reference[0][s] - n) < 0.5) & reference[5][s]))
        )
        conf = float(q[s].mean())
        unstable = np.mean(abs(m[s] - n) < 0.5) < 0.65
        flag = (
            conf < 0.64
            or acok < 0.6
            or (agree is not None and agree < 0.55)
            or unstable
            or b - a < 9
        )
        notes.append(
            dict(
                a=a,
                b=b,
                n=n,
                ac=round(acok, 3),
                repeat=None if agree is None else round(agree, 3),
                confidence=round(conf, 3),
                review=bool(flag),
            )
        )
    keep = []
    floor = max(0.00015, 0.018 * np.percentile(r, 90))
    for i, e in enumerate(notes):
        a, b, n = e["a"], e["b"], e["n"]
        evidence = support[a:b, n - 40].mean()
        stable = np.mean(abs(m[a:b] - n) < 0.55)
        corroborated = e["ac"] >= 0.56 or evidence >= 0.73
        if (
            e["repeat"] is not None
            and e["repeat"] < 0.2
            and r[a:b].mean() < floor * 2.2
        ):
            continue
        if stable < 0.38 and e["ac"] < 0.55:
            continue
        if not corroborated and (e["confidence"] < 0.66 or evidence < 0.5):
            continue
        if 0 < i < len(notes) - 1 and b - a <= 28:
            prior, u = notes[i - 1], notes[i + 1]
            close = (
                abs(prior["n"] - u["n"]) <= 4
                and a - prior["b"] < 15
                and u["a"] - b < 15
            )
            if close and abs(n - prior["n"]) >= 8:
                if evidence < 0.6 or (
                    evidence < 0.85 and (e["ac"] < 0.5 or e["confidence"] < 0.72)
                ):
                    continue
                e["review"] = True
        if keep and abs(keep[-1]["n"] - n) >= 11 and a - keep[-1]["b"] < 15:
            e["review"] = True
        keep.append(e)
    # A cluster of alternating octave jumps is not a playable lead line.
    # Abstain locally instead of giving the guitarist phantom notes.
    reject = set()
    for i in range(1, len(keep)):
        a, b = keep[i - 1 : i + 1]
        if b["a"] - a["a"] > 35 or abs(b["n"] - a["n"]) < 10:
            continue
        for k in (i - 1, i):
            e = keep[k]
            if (
                e["review"]
                and (
                    e["confidence"] < 0.71
                    or e["repeat"] is not None
                    and e["repeat"] < 0.7
                    or support[e["a"] : e["b"], e["n"] - 40].mean() < 0.86
                )
                and (
                    e["ac"] < 0.54
                    or e["confidence"] < 0.62
                    or (e["repeat"] is not None and e["repeat"] < 0.5)
                )
            ):
                reject.add(k)
    keep = [e for i, e in enumerate(keep) if i not in reject]
    return keep, (m, q, r, ac, attack, live)


def conservative(notes):
    # Keep isolated mild disagreements, but suppress repeated conflicts.
    result = []
    for i, e in enumerate(notes):
        neighbors = [
            v for v in notes[max(0, i - 4) : i + 5] if abs(v["a"] - e["a"]) <= 85
        ]
        risky = sum(v["review"] for v in neighbors)
        if e["review"] and (
            risky >= 3
            or e["ac"] < 0.32
            or e["confidence"] < 0.57
            or (e["repeat"] is not None and e["repeat"] < 0.45)
        ):
            continue
        result.append(e)
    return result


def finger(notes):
    # States are (string index, fret, hand position). A four-fret span is free.
    scores = {(0, 0, 6): 0}
    trace = []
    for i, e in enumerate(notes):
        choices = {}
        gap = (e["a"] - notes[i - 1]["b"]) if i else 100
        dt = (e["a"] - notes[i - 1]["a"]) if i else 100
        for string, t in enumerate(TUNING):
            f = e["n"] - t
            if not 0 <= f <= 24:
                continue
            for h in range(max(1, f - 3), min(21, f) + 1) if f else range(1, 22):
                base = (
                    0.088 * abs(f - 8)
                    + 0.12 * max(f - 16, 0)
                    + 0.38 * max(f - 21, 0)
                    + (1.2 + 0.18 * h) * (f == 0)
                    + 0.21 * string
                )

                def weight(old):
                    s, g, j = old
                    change = abs(h - j)
                    action = (
                        0.6 * abs(s - string)
                        + 0.55 * max(0, abs(s - string) - 1)
                        + 0.18 * abs(f - g) * (f * g > 0)
                    )
                    if i and notes[i - 1]["n"] == e["n"] and f != g:
                        action += 3
                    return scores[old] + min(1, max(0, 1 - gap / 45)) * (
                        action
                        + (0.75 + min(2, 15 / dt)) * change
                        + 0.42 * max(0, change - 2) ** 2
                    )

                key = min(scores, key=weight)
                choices[string, f, h] = weight(key) + base, key
        trace.append(choices)
        scores = {k: v[0] for k, v in choices.items()}
    key = min(scores, key=scores.get)
    for e, step in zip(reversed(notes), reversed(trace)):
        s, f, h = key
        e.update(string=s + 1, fret=f, hand=h)
        assert TUNING[s] + f == e["n"]
        key = step[key][1]
    for a, b in zip(notes, notes[1:]):
        if b["a"] - a["a"] < 25 and abs(a["hand"] - b["hand"]) > 3:
            b["shift"] = True
            b["review"] = True


def grid(notes, start, bpm):
    step = 60 / bpm / 8
    for i, e in enumerate(notes):
        e["tick"] = max(
            notes[i - 1]["tick"] + 1 if i else 0, round((e["a"] / 100 - start) / step)
        )
    for i, e in enumerate(notes):
        end = round((e["b"] / 100 - start) / step)
        nxt = notes[i + 1]["tick"] if i + 1 < len(notes) else end
        e["end"] = max(e["tick"] + 1, min(nxt, end if nxt - end > 1 else nxt))
    return step


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--bpm", type=float, required=True)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Omit suspect pitches in unstable phrases and mark gaps",
    )
    parser.add_argument("--title", default="Lead study")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (
        not math.isfinite(args.bpm)
        or not 20 <= args.bpm <= 400
        or not math.isfinite(args.start)
    ):
        parser.error("Use 20â€“400 BPM and a finite offset")
    d = np.load(args.features) if args.features else analyse(args.audio)
    if args.bpm <= 0 or args.start < 0:
        parser.error("Use a positive tempo and a nonnegative start")
    notes, features = segment(d, np.load(args.second) if args.second else None)
    notes = [n for n in notes if n["a"] / 100 >= args.start - 0.05]
    if args.strict:
        notes = conservative(notes)
    if not notes:
        raise ValueError("No stable lead pitch detected.")
    finger(notes)
    step = grid(notes, args.start, args.bpm)
    # Surface unresolved pitched frames separately from actual rests.
    live = features[-1].copy()
    for e in notes:
        live[max(0, e["a"] - 4) : e["b"] + 4] = False
    runs = np.diff(np.r_[0, ndimage.binary_closing(live, iterations=4), 0])
    gaps = [
        [int(a), int(b)]
        for a, b in zip(np.where(runs == 1)[0], np.where(runs == -1)[0])
        if b - a >= 7 and a / 100 >= args.start
    ]
    data = dict(
        gaps=gaps,
        notes=notes,
        title=args.title,
        start=args.start,
        bpm=args.bpm,
        step=step,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "notes.json").write_text(json.dumps(data, indent=1))
    print(
        len(notes),
        "notes",
        sum(e["review"] for e in notes),
        "review",
        sum("shift" in e for e in notes),
        "fast shifts",
    )
    print(
        "pitch check",
        np.mean([e["ac"] >= 0.6 for e in notes]),
        "first last",
        notes[0],
        notes[-1],
    )
    from tab_export import export

    export(data, args.audio, args.out)
