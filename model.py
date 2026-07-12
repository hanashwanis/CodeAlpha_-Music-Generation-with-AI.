"""
model.py
---------
Defines the LSTM-based deep learning model used to learn patterns in the
note sequences and predict the next note/chord in a sequence.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Input


def build_model(sequence_length, n_vocab):
    """
    A stacked LSTM network:
      Input -> LSTM -> Dropout -> LSTM -> Dense -> Dropout -> Dense(softmax)

    The final Dense layer has one unit per unique note/chord in the
    vocabulary, with a softmax activation so the output can be read as a
    probability distribution over "what note comes next".
    """
    model = Sequential([
        Input(shape=(sequence_length, 1)),
        LSTM(256, return_sequences=True),
        Dropout(0.3),
        LSTM(256),
        BatchNormalization(),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(n_vocab, activation="softmax"),
    ])

    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model
