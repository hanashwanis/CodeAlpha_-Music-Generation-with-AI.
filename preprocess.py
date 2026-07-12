"""
preprocess.py
--------------
Parses every MIDI file in data/midi_songs/ using music21, extracts a flat
sequence of notes and chords per file, builds a vocabulary, and converts the
sequences into fixed-length input/output training examples for the LSTM.

Output:
  model/notes.pkl        -> the raw extracted note/chord sequence (all songs concatenated)
  model/sequences.npz     -> network_input, network_output ready for Keras
  model/vocab.pkl          -> mapping between note names and integer ids
"""

import glob
import os
import pickle

import numpy as np
from music21 import converter, instrument, note, chord

MIDI_DIR = os.path.join("data", "midi")
MODEL_DIR = "model"
SEQUENCE_LENGTH = 25  # number of previous notes the model sees to predict the next one


def extract_notes_from_file(midi_path):
    """
    Parses a single MIDI file and returns a list of string-encoded notes/chords.
    A single note becomes its pitch name, e.g. "C4".
    A chord becomes its pitches joined by dots, e.g. "C4.E4.G4".

    Bach chorales have 4 independent voices (soprano/alto/tenor/bass) sounding
    together. chordify() collapses all voices into a single stream of chords
    representing the harmony at each moment in time, which is what we want to
    train on (rather than instrument-partitioning, which is unreliable once a
    piece has been round-tripped through MIDI export).
    """
    midi = converter.parse(midi_path)
    notes_to_parse = midi.chordify().flatten().notes

    extracted = []
    for element in notes_to_parse:
        if isinstance(element, note.Note):
            extracted.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            extracted.append(".".join(str(p) for p in element.pitches))
    return extracted


def build_note_corpus():
    midi_files = glob.glob(os.path.join(MIDI_DIR, "*.mid")) + glob.glob(os.path.join(MIDI_DIR, "*.midi"))
    if not midi_files:
        raise FileNotFoundError(
            f"No MIDI files found in {MIDI_DIR}/. "
            f"Run collect_data.py first (pulls Bach chorales from music21's bundled "
            f"corpus), or add your own MIDI dataset to this folder."
        )

    all_notes = []
    for path in sorted(midi_files):
        print(f"Parsing {path} ...")
        try:
            all_notes.extend(extract_notes_from_file(path))
        except Exception as e:
            print(f"  Skipped {path}: {e}")

    print(f"\nExtracted {len(all_notes)} notes/chords from {len(midi_files)} files.")
    return all_notes


def build_sequences(all_notes, sequence_length=SEQUENCE_LENGTH):
    vocab = sorted(set(all_notes))
    note_to_int = {n: i for i, n in enumerate(vocab)}

    network_input = []
    network_output = []

    for i in range(len(all_notes) - sequence_length):
        seq_in = all_notes[i:i + sequence_length]
        seq_out = all_notes[i + sequence_length]
        network_input.append([note_to_int[n] for n in seq_in])
        network_output.append(note_to_int[seq_out])

    n_patterns = len(network_input)
    n_vocab = len(vocab)

    # Reshape and normalize input for the LSTM: (samples, timesteps, features)
    X = np.reshape(network_input, (n_patterns, sequence_length, 1))
    X = X / float(n_vocab)

    # One-hot encode the output
    y = np.zeros((n_patterns, n_vocab), dtype=np.float32)
    for i, val in enumerate(network_output):
        y[i, val] = 1.0

    return X, y, vocab, note_to_int


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    all_notes = build_note_corpus()
    if len(all_notes) <= SEQUENCE_LENGTH:
        raise ValueError(
            f"Only {len(all_notes)} notes extracted, need more than SEQUENCE_LENGTH "
            f"({SEQUENCE_LENGTH}). Add more/longer MIDI files to {MIDI_DIR}/."
        )

    X, y, vocab, note_to_int = build_sequences(all_notes)

    with open(os.path.join(MODEL_DIR, "notes.pkl"), "wb") as f:
        pickle.dump(all_notes, f)

    with open(os.path.join(MODEL_DIR, "vocab.pkl"), "wb") as f:
        pickle.dump({"vocab": vocab, "note_to_int": note_to_int,
                     "sequence_length": SEQUENCE_LENGTH}, f)

    np.savez(os.path.join(MODEL_DIR, "sequences.npz"), X=X, y=y)

    print(f"\nVocabulary size: {len(vocab)}")
    print(f"Training sequences: {X.shape[0]}")
    print(f"Saved preprocessed data to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
