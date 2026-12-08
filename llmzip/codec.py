"""Compress and decompress text by letting a language model do the guessing.

Shannon (1951) measured the entropy of English by having people guess a text
one letter at a time: the better the guesser, the less there is left to say.
Here the guesser is an LLM. Before each token it lays out its probabilities
for what comes next, and the arithmetic coder spends -log2(p) bits on the
token that actually came. To decompress, an identical model makes identical
guesses, and the stored bits tell it which guess was right.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .arithmetic import Decoder, Encoder
from .model import LanguageModel

FREQUENCY_BITS = 32  # resolution of the integer probabilities given to the coder
TOP_GUESSES = 5


@dataclass
class Step:
    """What happened when one token went through the encoder."""

    token: int
    probability: float  # what the model gave the token that actually came
    rank: int  # 1 means it was the model's first guess
    bits_written: int  # total bits the encoder had emitted after this token
    guesses: list[tuple[int, float]]  # the model's top guesses, best first


def to_cdf(probabilities: np.ndarray) -> np.ndarray:
    """Turn probabilities into the integer cumulative table the coder needs.

    Every token keeps a count of at least 1, so even a token the model
    considers impossible can still be encoded (at a price).
    """
    counts = np.floor(probabilities * (1 << FREQUENCY_BITS)).astype(np.int64) + 1
    cdf = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=cdf[1:])
    return cdf


def compress(
    text: str, model: LanguageModel, progress: Callable[[int, int], None] | None = None
) -> tuple[bytes, list[Step]]:
    """Return the compressed bytes, plus a step-by-step record of how we got there."""
    tokens = model.encode(text)
    if model.end_of_text in tokens:
        raise ValueError("The text contains the model's end-of-text token.")
    tokens.append(model.end_of_text)  # tells the decoder where to stop

    encoder, steps = Encoder(), []
    model.reset()
    previous = model.end_of_text
    for token in tokens:
        probabilities = model.predict_next(previous)
        encoder.encode(token, to_cdf(probabilities))
        steps.append(_record(token, probabilities, encoder.bit_count))
        previous = token
        if progress:
            progress(len(steps), len(tokens))
    return encoder.finish(), steps


def decompress(
    data: bytes, model: LanguageModel, progress: Callable[[int], None] | None = None
) -> str:
    """Rebuild the text: same model, same guesses, the bits pick the winner."""
    decoder, tokens = Decoder(data), []
    model.reset()
    previous = model.end_of_text
    while True:
        probabilities = model.predict_next(previous)
        token = decoder.decode(to_cdf(probabilities))
        if token == model.end_of_text:
            return model.decode(tokens)
        tokens.append(token)
        previous = token
        if progress:
            progress(len(tokens))


def _record(token: int, probabilities: np.ndarray, bits_written: int) -> Step:
    best = np.argpartition(probabilities, -TOP_GUESSES)[-TOP_GUESSES:]
    best = best[np.argsort(-probabilities[best])]
    return Step(
        token=token,
        probability=float(probabilities[token]),
        rank=int((probabilities > probabilities[token]).sum()) + 1,
        bits_written=bits_written,
        guesses=[(int(t), float(probabilities[t])) for t in best],
    )
