# SongX

SongX splits a song into **lead guitar, rhythm guitar and backing** on your computer. A separate experimental command turns an isolated lead into a six-string TAB draft, a MusicXML file and a listening page. The listening page lets you compare a synthesized performance of the written notes with the actual stem, slow it down and loop two bars.

This project is an early prototype. Its most useful input is a clean, single-note guitar line. Doubled guitars, chords, heavy effects and strong harmonics can confuse both stages.

## Set up

Use 64-bit Python 3.11 or newer. Windows is the primary development platform. From the repository root, create an environment and activate it. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For NVIDIA acceleration, install matching [PyTorch and torchaudio builds](https://pytorch.org/get-started/locally/) in the environment before installing the requirements. A CPU also works. Set `STEM_CPU=1` to force CPU processing. Allow several GB of disk space for dependencies and audio.

### Separate a song

```sh
python get_models.py
python app.py
```

The first command fetches the three separation checkpoints and checks their SHA-256 digests. Skip it if you already have a lead stem and only want transcription.

Open [SongX on this computer](http://127.0.0.1:48729/). Drop one MP3, WAV or FLAC onto the page. Keep the terminal open. Select **New split** to choose four or six conventional stems instead. The limit is 10 minutes and 300 MB per file. The server accepts one separation at a time.

Each result has its own folder in `Tracks/`. The lead model estimates the lead from Demucs' guitar output. Rhythm is the remaining guitar signal. Backing is the input minus the guitar estimate. A successful sum check verifies timing and sample integrity. It cannot detect instrument bleed.

Use `SONGX_LIBRARY` and `SONGX_MODELS` to point the app to existing absolute directories. The download script uses the repository's `models/` directory by default.

### Make a TAB draft

This part runs from the terminal. In the example below, replace the path, tempo and first bar time with values for your own recording. Use an empty output directory. Repeating the command in the same directory replaces generated files.

```sh
python lead_tab.py "Tracks/your-split/lead.wav" --bpm 100 --start 0 --title "Lead study" --out renders/study
```

The start offset is in seconds from the beginning of the input. The grid assumes a steady 4/4 pulse. For a more conservative pass, add `--strict` and choose a separate output folder. This removes uncertain clusters and can leave large gaps.

| File | How to use it |
| --- | --- |
| Listen and compare.html | Open offline in a browser. Switch between the stem and the written notes at the same point. |
| Lead TAB.pdf | Read suggested fret positions. Amber means check by ear. Pink shows unresolved audio. |
| Lead.musicxml | Edit the rhythmic TAB in a score editor. Gaps appear as rests. |
| notes.json | Inspect note times, fingerings and diagnostic scores. Frame indices use 10 ms units. |

For repeated experiments, `python pitch_model.py lead.wav lead.npz` saves the analysis. Add `--features lead.npz` to reuse it for that exact audio. An optional `--second alternate.npz` cross-checks another time-aligned separation of the same performance.

## How to interpret the results

The decoder combines CREPE predictions, time-domain periodicity and harmonic strength. A sequence search discourages short octave errors. A second search assigns a string, fret and hand position, penalizing large rapid shifts. All positions assume standard tuning, no capo and 24 frets. They are suggestions. The engine does not identify the performer's actual fingering, ornaments or continuous bends. Listen to the source before practicing any difficult passage.

## Tests

```sh
python -m unittest -v
python evaluate.py --seed 907
```

The evaluation synthesizes 128 isolated test events across four conditions. It counts a match once per expected note if the semitone is exact and the onset is within 50 ms. One development run matched 127 of 128 targets with 127 predicted notes. This narrow diagnostic says little about transcription quality on a real solo. It does not measure the quality of separation, duration, expression or fingering.

## Privacy and dependencies

After installation and model download, processing runs locally. The HTML comparison **embeds audio**. Treat it like the source recording. The repository uses an allowlist in `.gitignore` to avoid committing recordings, model weights, renders and local settings. Explicitly review new files before adding them.

SongX uses [Demucs](https://github.com/facebookresearch/demucs), [torchcrepe](https://github.com/maxrmorrison/torchcrepe) and a [lead/rhythm Mel-Band RoFormer checkpoint](https://huggingface.co/listra92/MyModels/tree/main/misc). See the [reference architecture](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/main/models/bs_roformer/mel_band_roformer.py). Model weights are not included in the repository. Review the respective upstream terms before use or redistribution.
