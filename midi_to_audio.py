"""
midi_to_audio.py
-----------------
Converts a generated .mid file into a playable .wav audio file using
FluidSynth and a General MIDI soundfont.

This is the final step of the pipeline: MIDI (symbolic) -> WAV (audio),
so the generated music can actually be listened to.
"""

import argparse
import os
import shutil
import subprocess
import sys

DEFAULT_SOUNDFONT_CANDIDATES = [
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/sounds/sf3/default-GM.sf3",
    "/usr/share/soundfonts/default.sf2",
]


def find_soundfont():
    for path in DEFAULT_SOUNDFONT_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


def convert(midi_path, wav_path, soundfont=None, sample_rate=44100):
    if shutil.which("fluidsynth") is None:
        print("FluidSynth is not installed.")
        print("Install it with:")
        print("  sudo apt-get install fluidsynth fluid-soundfont-gm   (Debian/Ubuntu)")
        print("  brew install fluidsynth                              (macOS)")
        sys.exit(1)

    soundfont = soundfont or find_soundfont()
    if not soundfont:
        print("No General MIDI soundfont (.sf2) found. Install one, e.g.:")
        print("  sudo apt-get install fluid-soundfont-gm")
        print("or pass a path with --soundfont /path/to/font.sf2")
        sys.exit(1)

    cmd = [
        "fluidsynth", "-ni", soundfont, midi_path,
        "-F", wav_path, "-r", str(sample_rate),
    ]
    print(f"Rendering {midi_path} -> {wav_path} using soundfont: {soundfont}")
    subprocess.run(cmd, check=True)
    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a MIDI file to WAV audio.")
    parser.add_argument("--midi", default="output/generated_music.mid", help="Path to the input .mid file.")
    parser.add_argument("--wav", default="output/generated_music.wav", help="Path to write the output .wav file.")
    parser.add_argument("--soundfont", default=None, help="Path to a .sf2 soundfont (auto-detected if omitted).")
    args = parser.parse_args()

    convert(args.midi, args.wav, args.soundfont)
