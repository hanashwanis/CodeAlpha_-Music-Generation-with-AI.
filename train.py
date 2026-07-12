"""
train.py
---------
Loads the preprocessed note sequences and trains the LSTM model to predict
the next note/chord given a sequence of previous ones. Saves the trained
weights to model/weights.weights.h5.
"""

import argparse
import os
import pickle

import numpy as np
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

from model import build_model

MODEL_DIR = "model"


def load_data():
    with open(os.path.join(MODEL_DIR, "vocab.pkl"), "rb") as f:
        vocab_data = pickle.load(f)

    data = np.load(os.path.join(MODEL_DIR, "sequences.npz"))
    X, y = data["X"], data["y"]

    return X, y, vocab_data


def main():
    parser = argparse.ArgumentParser(description="Train the LSTM music generation model.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size.")
    parser.add_argument("--resume", action="store_true",
                         help="Continue training from the existing checkpoint in model/weights.weights.h5, "
                              "instead of starting from randomly-initialized weights.")
    args = parser.parse_args()

    X, y, vocab_data = load_data()
    sequence_length = vocab_data["sequence_length"]
    n_vocab = len(vocab_data["vocab"])

    print(f"Training on {X.shape[0]} sequences | sequence_length={sequence_length} | vocab={n_vocab}")

    model = build_model(sequence_length, n_vocab)
    model.summary()

    checkpoint_path = os.path.join(MODEL_DIR, "weights.weights.h5")

    if args.resume:
        if os.path.exists(checkpoint_path):
            model.load_weights(checkpoint_path)
            print(f"Resumed from existing checkpoint: {checkpoint_path}")
        else:
            print("--resume was set but no checkpoint exists yet; starting fresh.")
    checkpoint = ModelCheckpoint(
        checkpoint_path, monitor="loss", save_best_only=True, save_weights_only=True, verbose=1
    )
    early_stop = EarlyStopping(monitor="loss", patience=10, restore_best_weights=True)

    model.fit(
        X, y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[checkpoint, early_stop],
    )

    # Ensure the final weights are saved even if EarlyStopping restored an
    # earlier epoch's weights that weren't the last checkpoint write.
    model.save_weights(checkpoint_path)
    print(f"\nTraining complete. Weights saved to {checkpoint_path}")


if __name__ == "__main__":
    main()
