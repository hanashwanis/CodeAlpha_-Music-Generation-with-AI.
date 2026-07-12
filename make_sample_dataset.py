"""
make_sample_dataset.py
-----------------------
OPTIONAL alternative to collect_data.py. Generates a handful of small,
algorithmically-composed MIDI files into data/demo_songs/ so the pipeline
can be sanity-checked in seconds without parsing any real corpus at all.

The actual project dataset (real classical MIDI data) is produced by
collect_data.py, which pulls Bach chorales from music21's bundled corpus.
Use this script only if you want an even faster smoke-test of
preprocess.py -> train.py -> generate.py before running on real data.
"""

import os
import random

from music21 import stream, note, chord, duration

OUTPUT_DIR = os.path.join("data", "demo_songs")

# A few simple scales/chord pools to compose from, so the demo files have at
# least some musical structure (rather than pure noise).
C_MAJOR_SCALE = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
A_MINOR_SCALE = ["A3", "B3", "C4", "D4", "E4", "F4", "G4", "A4"]
CHORDS = [["C4", "E4", "G4"], ["F4", "A4", "C5"], ["G4", "B4", "D5"], ["A3", "C4", "E4"]]


def make_piece(scale, seed, n_events=64):
    random.seed(seed)
    s = stream.Stream()
    for _ in range(n_events):
        choice = random.random()
        if choice < 0.7:
            pitch = random.choice(scale)
            n = note.Note(pitch)
            n.duration = duration.Duration(random.choice([0.25, 0.5, 1.0]))
            s.append(n)
        else:
            pitches = random.choice(CHORDS)
            c = chord.Chord(pitches)
            c.duration = duration.Duration(random.choice([0.5, 1.0]))
            s.append(c)
    return s


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    pieces = [
        ("demo_major_1.mid", C_MAJOR_SCALE, 1),
        ("demo_major_2.mid", C_MAJOR_SCALE, 2),
        ("demo_minor_1.mid", A_MINOR_SCALE, 3),
        ("demo_minor_2.mid", A_MINOR_SCALE, 4),
        ("demo_mixed_1.mid", C_MAJOR_SCALE + A_MINOR_SCALE, 5),
    ]

    for filename, scale, seed in pieces:
        piece = make_piece(scale, seed)
        path = os.path.join(OUTPUT_DIR, filename)
        piece.write("midi", fp=path)
        print(f"Wrote {path}")

    print(f"\nDone. {len(pieces)} demo MIDI files written to {OUTPUT_DIR}/")
    print("Replace these with a real MIDI dataset for meaningful training results.")


if __name__ == "__main__":
    main()
