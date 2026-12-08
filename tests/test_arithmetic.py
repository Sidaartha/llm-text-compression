"""The arithmetic coder must be lossless and close to Shannon's limit.

These tests use random distributions instead of a language model, so they run
in a moment and need no download.
"""

import numpy as np
import pytest

from llmzip.arithmetic import Decoder, Encoder
from llmzip.codec import to_cdf

VOCABULARY = 1000


def random_message(length: int, sharpness: float, seed: int = 0):
    """Random symbols, each drawn from its own random distribution."""
    rng = np.random.default_rng(seed)
    tables, symbols, ideal_bits = [], [], 0.0
    for _ in range(length):
        probabilities = rng.dirichlet(np.full(VOCABULARY, sharpness))
        symbol = int(rng.choice(VOCABULARY, p=probabilities))
        tables.append(to_cdf(probabilities))
        symbols.append(symbol)
        ideal_bits -= np.log2(probabilities[symbol])
    return tables, symbols, ideal_bits


def encode(tables, symbols) -> bytes:
    encoder = Encoder()
    for symbol, cdf in zip(symbols, tables):
        encoder.encode(symbol, cdf)
    return encoder.finish()


@pytest.mark.parametrize("sharpness", [0.001, 0.05, 1.0])
def test_round_trip(sharpness):
    tables, symbols, _ = random_message(500, sharpness)
    decoder = Decoder(encode(tables, symbols))
    assert [decoder.decode(cdf) for cdf in tables] == symbols


def test_size_is_close_to_the_entropy():
    tables, symbols, ideal_bits = random_message(2000, sharpness=0.05)
    actual_bits = 8 * len(encode(tables, symbols))
    assert ideal_bits <= actual_bits <= ideal_bits + 16


def test_impossible_symbols_can_still_be_encoded():
    certain = np.zeros(VOCABULARY)
    certain[7] = 1.0
    tables, symbols = [to_cdf(certain)] * 3, [7, 123, 7]
    decoder = Decoder(encode(tables, symbols))
    assert [decoder.decode(cdf) for cdf in tables] == symbols
