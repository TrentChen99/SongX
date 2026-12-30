import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from evaluate import evaluate
from get_models import valid
from lead_tab import TUNING, conservative, finger, grid, segment
from tab_export import xml


class TestSongX(unittest.TestCase):
    def test_silence(self):
        d = dict(
            pred=np.zeros((101, 360)),
            spec=np.zeros((101, 310)),
            rms=np.zeros(101),
            acf=np.zeros((101, 220)),
        )
        self.assertEqual(segment(d)[0], [])

    def test_collision_and_ties(self):
        notes = [
            dict(n=k, a=a, b=b)
            for k, a, b in [(40, 0, 5), (52, 6, 30), (72, 185, 347), (88, 350, 420)]
        ]
        finger(notes)
        grid(notes, 0, 120)
        for e in notes:
            self.assertEqual(TUNING[e["string"] - 1] + e["fret"], e["n"])
            self.assertTrue(0 <= e["fret"] <= 24)
        for e, u in zip(notes, notes[1:]):
            self.assertLessEqual(e["end"], u["tick"])
        with TemporaryDirectory() as d:
            xml(dict(notes=notes, start=0, bpm=120, title="Range check"), Path(d))
            root = ElementTree.parse(Path(d) / "Lead.musicxml")
            self.assertTrue(root.findall(".//tie"))
            for bar in root.findall(".//measure"):
                self.assertEqual(
                    sum(int(t.text) for t in bar.findall("note/duration")), 32
                )

    def test_reject_cluster(self):
        events = [
            dict(a=a, review=a != 0, ac=0.44, confidence=0.7, repeat=0.6)
            for a in (0, 15, 30, 60)
        ]
        self.assertEqual(conservative(events), events[:1])

    def test_rejected_digest(self):
        self.assertFalse(valid(Path(__file__), "0" * 64))

    def test_unique_match(self):
        self.assertEqual(
            evaluate([dict(a=2, n=63)], [("test", 0, 63), ("test", 5, 63)]), 1
        )

    def test_server(self):
        import app

        c = app.app.test_client()
        self.assertEqual(
            c.post("/split", data=b"abc", base_url=app.url).status_code, 403
        )
        self.assertEqual(
            c.get("/songs", base_url="http://wrong.example").status_code, 403
        )
        self.assertEqual(
            c.get("/audio/foo/song.json", base_url=app.url).status_code, 404
        )
        with c.get("/", base_url=app.url) as response:
            self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
