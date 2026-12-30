import base64
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import lameenc
import numpy as np
import soundfile as sf
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

root = Path(__file__).resolve().parent


def clock(s):
    return f"{int(s // 60)}:{s % 60:04.1f}"


def pdf(d, out):
    W, H = A4
    c = Canvas(str(out / "Lead TAB.pdf"), pagesize=A4)
    c.setTitle(d["title"] + " | Lead guitar study")
    navy = "#15293b"
    teal = "#006961"
    gray = "#506578"
    amber = "#ab5009"

    def text(x, y, t, size=9, color=navy, bold=False, center=False):
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        (c.drawCentredString if center else c.drawString)(x, H - y, str(t))

    def line(x, y, x2, y2, color="#a5b1b9", width=0.55):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.line(x, H - y, x2, H - y2)

    notes = d["notes"]
    bars = math.ceil(notes[-1]["end"] / 32)
    pages = math.ceil(bars / 12)
    for page in range(pages):
        text(
            32,
            30,
            "SONGX     /     LEAD GUITAR                                   TRANSCRIPTION DRAFT",
            8,
            teal,
            True,
        )
        text(526, 30, f"{page + 1} / {pages}", 9, gray, True)
        text(32, 60, d["title"][:42], 23, navy, True)
        text(
            32,
            80,
            f"Standard tuning   E A D G B e     /     24 frets     /     4/4     /     {d['bpm']:g} bpm     /     No capo",
            10,
        )
        text(32, 99, "Amber frets need review.", 9, amber, True)
        text(
            149,
            99,
            "Dots mark beats. Teal lines show sustain. Pink bands mark unresolved audio.",
            9,
            gray,
        )
        line(32, 112, 563, 112, navy, 1)
        for row in range(6):
            bar = page * 12 + row * 2
            if bar >= bars:
                break
            y = 153 + row * 111
            for i, name in enumerate("eBGDAE"):
                text(35, y + i * 10 + 3, name, 8, gray, True)
            for side in range(2):
                b = bar + side
                if b >= bars:
                    break
                x = 49 + side * 257
                lo = b * 32
                ev = [e for e in notes if lo <= e["tick"] < lo + 32]
                text(x, y - 20, f"{b + 1:02}", 10, teal, True)
                text(x + 23, y - 20, clock(d["start"] + lo * d["step"]), 9, gray)
                if any(e.get("shift") for e in ev):
                    text(x + 147, y - 20, "CHECK SHIFT", 7, amber, True)
                # Keep two-digit fret labels legible in fast runs.
                widths = np.full(32, 1.0)
                for a, z in zip(ev, ev[1:]):
                    if z["tick"] == a["tick"] + 1 and a["string"] == z["string"]:
                        widths[a["tick"] - lo] = 2.25
                pos = x + 8 + np.r_[0, widths.cumsum()] * 242 / widths.sum()
                for a, z in d.get("gaps", []):
                    start = max(0, (a / 100 - d["start"]) / d["step"] - lo)
                    end = min(32, (z / 100 - d["start"]) / d["step"] - lo)
                    if end <= start:
                        continue
                    left, right = np.interp([start, end], np.arange(33), pos)
                    c.setFillColor(HexColor("#ffdddd"))
                    c.rect(left, H - y - 55, right - left, 60, fill=1, stroke=0)
                for j in range(4):
                    xx = pos[j * 8]
                    line(xx, y - 3, xx, y + 54, "#d2dcde", 0.65)
                    c.setFillColor(HexColor("#587282"))
                    c.circle(xx, H - y + 7, 1.25, fill=1, stroke=0)
                for j in range(6):
                    line(x, y + 10 * j, x + 257, y + j * 10)
                for xx in [x, x + 257]:
                    line(xx, y, xx, y + 50, gray, 1)
                for e in notes:
                    if e["end"] <= lo or e["tick"] >= lo + 32:
                        continue
                    yy = y + (e["string"] - 1) * 10
                    xx = pos[max(0, e["tick"] - lo)] if e["tick"] >= lo else x
                    stop = pos[e["end"] - lo] if e["end"] < lo + 32 else x + 257
                    if stop - xx > 10:
                        line(xx, yy, stop - 2, yy, "#56a39a", 1.5)
                for e in ev:
                    yy = y + (e["string"] - 1) * 10
                    xx = pos[e["tick"] - lo]
                    w = 12 if e["fret"] > 9 else 7
                    c.setFillColor(HexColor("#fff1d9" if e["review"] else "#ffffff"))
                    c.roundRect(xx - w / 2, H - yy - 4.8, w, 9.6, 1.5, fill=1, stroke=0)
                    text(
                        xx,
                        yy + 3,
                        e["fret"],
                        8.6,
                        amber if e["review"] else navy,
                        True,
                        True,
                    )
        line(32, 791, 563, 791, navy)
        text(
            32,
            809,
            "Pitch targets only. Bends, slides, vibrato and exact picking remain unverified.",
            9,
            gray,
        )
        text(
            32,
            823,
            "Bar 1 starts at "
            + clock(d["start"])
            + ". String and fret choices are suggested fingerings.",
            8,
            gray,
        )
        c.showPage()
    c.save()


def xml(d, out):
    def add(p, k, v=None, **attr):
        el = ET.SubElement(p, k, attr)
        if v is not None:
            el.text = str(v)
        return el

    doc = ET.Element("score-partwise", version="4.0")
    add(
        doc,
        "movement-title",
        d["title"] + " â€” Lead study (unresolved passages rendered as rests)",
    )
    pl = add(doc, "part-list")
    sp = add(pl, "score-part", id="P1")
    add(sp, "part-name", "Lead guitar")
    part = add(doc, "part", id="P1")
    ns = d["notes"]
    bars = math.ceil(ns[-1]["end"] / 32)
    types = {32: "whole", 16: "half", 8: "quarter", 4: "eighth", 2: "16th", 1: "32nd"}
    for i in range(bars):
        m = add(part, "measure", number=str(i + 1))
        if not i:
            a = add(m, "attributes")
            add(a, "divisions", 8)
            t = add(a, "time")
            add(t, "beats", 4)
            add(t, "beat-type", 4)
            clef = add(a, "clef")
            add(clef, "sign", "TAB")
            add(clef, "line", 5)
            st = add(a, "staff-details")
            add(st, "staff-lines", 6)
            for j, (k, o) in enumerate(zip("EADGBE", [2, 2, 3, 3, 3, 4])):
                s = add(st, "staff-tuning", line=str(j + 1))
                add(s, "tuning-step", k)
                add(s, "tuning-octave", o)
            dr = add(m, "direction")
            add(
                add(dr, "direction-type"),
                "words",
                f"Source offset {clock(d['start'])}   /   {d['bpm']:g} bpm",
            )
            add(dr, "sound", tempo=str(d["bpm"]))
        tick = i * 32
        limit = tick + 32
        while tick < limit:
            e = next((v for v in ns if v["tick"] <= tick < v["end"]), None)
            end = min(
                limit,
                e["end"]
                if e
                else next((v["tick"] for v in ns if v["tick"] > tick), limit),
            )
            n = next(k for k in types if k <= end - tick and tick % k == 0)
            el = add(m, "note")
            if e:
                pitch = add(el, "pitch")
                s = "CCDDEFFGGAAB"[e["n"] % 12]
                add(pitch, "step", s)
                if e["n"] % 12 in [1, 3, 6, 8, 10]:
                    add(pitch, "alter", 1)
                add(pitch, "octave", e["n"] // 12 - 1)
            else:
                add(el, "rest")
            add(el, "duration", n)
            ties = []
            if e and tick > e["tick"]:
                ties.append("stop")
            if e and tick + n < e["end"]:
                ties.append("start")
            for how in ties:
                add(el, "tie", type=how)
            add(el, "type", types[n])
            if e:
                tags = add(el, "notations")
                for how in ties:
                    add(tags, "tied", type=how)
                tech = add(tags, "technical")
                add(tech, "string", e["string"])
                add(tech, "fret", e["fret"])
            tick += n
    ET.indent(doc)
    ET.ElementTree(doc).write(
        out / "Lead.musicxml", encoding="utf-8", xml_declaration=True
    )


def export(d, audio, out):
    pdf(d, out)
    xml(d, out)
    x, r = sf.read(audio, dtype="float32", always_2d=True)
    enc = lameenc.Encoder()
    enc.set_bit_rate(128)
    enc.set_in_sample_rate(r)
    enc.set_channels(1)
    enc.set_quality(2)
    mp3 = (
        enc.encode(np.int16(np.clip(x.mean(1), -1, 1) * 32766).tobytes()) + enc.flush()
    )
    # Audition only the notes measured in the supplied stem, on the written grid.
    tone = np.zeros(len(x), dtype="float32")
    for e in d["notes"]:
        a = round((d["start"] + e["tick"] * d["step"]) * r)
        b = min(len(x), round((d["start"] + e["end"] * d["step"]) * r))
        if b <= a:
            continue
        t = np.arange(b - a) / r
        angle = t * 2 * np.pi * 440 * 2 ** ((e["n"] - 69) / 12)
        env = (
            (1 - np.exp(-450 * t))
            * np.exp(-0.95 * t)
            * np.minimum(1, (len(t) / r - t) * 55)
        )
        tone[a:b] = env * (
            np.sin(angle) + 0.36 * np.sin(2 * angle) + 0.16 * np.sin(3 * angle)
        )
    syn = lameenc.Encoder()
    syn.set_bit_rate(128)
    syn.set_in_sample_rate(r)
    syn.set_channels(1)
    syn.set_quality(2)
    tab = syn.encode(np.int16(tone * 7600).tobytes()) + syn.flush()
    doc = (root / "tab_view.html").read_text(encoding="utf-8-sig")
    d = dict(
        d, title=d["title"].replace("AUDIO_HERE", "Audio").replace("TAB_HERE", "Tab")
    )
    doc = doc.replace("DATA_HERE", json.dumps(d).replace("<", "\\u003c")).replace(
        "AUDIO_HERE", base64.b64encode(mp3).decode()
    )
    doc = doc.replace("TAB_HERE", base64.b64encode(tab).decode(), 1)
    (out / "Listen and compare.html").write_text(doc, encoding="utf8")
