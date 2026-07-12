"""
generate.py
------------
Loads the trained model and generates a brand-new sequence of notes/chords
by repeatedly predicting "what comes next" and feeding predictions back in
as context. Converts the resulting sequence into a MIDI file using music21.
"""

import argparse
import os
import pickle
import random

import numpy as np
from music21 import stream, note, chord, instrument

from model import build_model

MODEL_DIR = "model"
OUTPUT_DIR = "output"


def load_trained_model():
    with open(os.path.join(MODEL_DIR, "vocab.pkl"), "rb") as f:
        vocab_data = pickle.load(f)

    vocab = vocab_data["vocab"]
    sequence_length = vocab_data["sequence_length"]
    n_vocab = len(vocab)

    model = build_model(sequence_length, n_vocab)
    weights_path = os.path.join(MODEL_DIR, "weights.weights.h5")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"No trained weights found at {weights_path}. Run train.py first."
        )
    model.load_weights(weights_path)

    return model, vocab_data


def generate_note_sequence(model, vocab_data, n_notes=100, temperature=1.0):
    vocab = vocab_data["vocab"]
    note_to_int = vocab_data["note_to_int"]
    int_to_note = {i: n for n, i in note_to_int.items()}
    sequence_length = vocab_data["sequence_length"]
    n_vocab = len(vocab)

    with open(os.path.join(MODEL_DIR, "notes.pkl"), "rb") as f:
        all_notes = pickle.load(f)

    # Start from a random seed sequence taken from the training data.
    start = random.randint(0, len(all_notes) - sequence_length - 1)
    seed = [note_to_int[n] for n in all_notes[start:start + sequence_length]]

    pattern = list(seed)
    generated = []

    for _ in range(n_notes):
        input_seq = np.reshape(pattern, (1, sequence_length, 1)) / float(n_vocab)
        prediction = model.predict(input_seq, verbose=0)[0]

        # Temperature-based sampling: >1.0 = more random/creative,
        # <1.0 = more conservative/repetitive, closer to the training data.
        prediction = np.log(prediction + 1e-9) / temperature
        prediction = np.exp(prediction) / np.sum(np.exp(prediction))
        next_index = np.random.choice(len(prediction), p=prediction)

        generated.append(int_to_note[next_index])
        pattern.append(next_index)
        pattern = pattern[1:]

    return generated


def notes_to_midi(generated_notes, output_path, step_duration=0.5):
    """Converts a list of note/chord strings back into a MIDI file."""
    output_stream = stream.Stream()
    output_stream.append(instrument.Piano())

    offset = 0.0
    for item in generated_notes:
        if "." in item:
            # Chord: dot-separated pitch class numbers/names
            chord_notes = []
            for pitch in item.split("."):
                n = note.Note(int(pitch)) if pitch.isdigit() else note.Note(pitch)
                chord_notes.append(n)
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_stream.append(new_chord)
        else:
            new_note = note.Note(item)
            new_note.offset = offset
            output_stream.append(new_note)
        offset += step_duration

    output_stream.write("midi", fp=output_path)


def main():
    parser = argparse.ArgumentParser(description="Generate new music from the trained model.")
    parser.add_argument("--notes", type=int, default=100, help="Number of notes/chords to generate.")
    parser.add_argument("--temperature", type=float, default=1.0,
                         help="Sampling temperature: higher = more random/creative, lower = safer.")
    parser.add_argument("--output", type=str, default="generated_music.mid",
                         help="Output MIDI filename (saved inside output/).")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model, vocab_data = load_trained_model()
    generated_notes = generate_note_sequence(
        model, vocab_data, n_notes=args.notes, temperature=args.temperature
    )

    output_path = os.path.join(OUTPUT_DIR, args.output)
    notes_to_midi(generated_notes, output_path)

    print(f"Generated {len(generated_notes)} notes/chords.")
    print(f"Saved MIDI file to {output_path}")
    print("\nTo convert to audio (WAV/MP3), see the 'Converting MIDI to Audio' "
          "section in README.md.")


if __name__ == "__main__":
    main()
