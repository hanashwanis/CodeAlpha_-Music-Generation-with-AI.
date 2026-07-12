"""
collect_data.py
----------------
Collects MIDI training data.

music21 ships with a bundled corpus of public-domain scores (including
433 Bach chorales) that works fully offline - no internet download or
external MIDI dataset needed. This script pulls a subset of those
chorales and saves them as .mid files in data/midi/, so you have an
actual folder of MIDI files to point the rest of the pipeline at
(and to include in your submission as the "collected dataset").

If you want to train on your OWN MIDI collection instead (e.g. jazz
MIDI files downloaded from a site like kern.humdrum.org or
freemidi.org), just drop your .mid files into data/midi/ and skip
this script entirely - preprocess.py only cares that .mid files exist
in that folder.
"""

import os
from music21 import corpus

OUTPUT_DIR = os.path.join("data", "midi")
NUM_PIECES = 40  # how many chorales to pull; raise/lower depending on how much you want to train on


def collect_bach_chorales(n=NUM_PIECES, out_dir=OUTPUT_DIR):
    os.makedirs(out_dir, exist_ok=True)

    paths = corpus.getComposer("bach")
    print(f"Found {len(paths)} Bach pieces in the bundled music21 corpus.")
    print(f"Exporting the first {n} as MIDI files to '{out_dir}/' ...")

    exported = 0
    for path in paths:
        if exported >= n:
            break
        try:
            score = corpus.parse(path)
            midi_name = os.path.splitext(os.path.basename(str(path)))[0] + ".mid"
            out_path = os.path.join(out_dir, midi_name)
            score.write("midi", fp=out_path)
            exported += 1
        except Exception as e:
            # A handful of corpus entries can fail to parse/export; skip and continue.
            print(f"  skipped {path} ({e})")

    print(f"Done. {exported} MIDI files saved to '{out_dir}/'.")


if __name__ == "__main__":
    collect_bach_chorales()
