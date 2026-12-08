"""Integer arithmetic coding (Witten, Neal & Cleary, 1987).

An arithmetic coder writes a whole message as one binary fraction in [0, 1).
Every symbol narrows the current interval down to the slice that symbol owns,
and the slice is as wide as the symbol is probable. A symbol with probability
p therefore costs about -log2(p) bits, which is Shannon's limit: good guesses
are almost free and surprises are expensive.

A distribution is passed in as an integer cumulative-frequency table `cdf`,
where symbol `s` owns the slice `[cdf[s], cdf[s + 1])` out of `cdf[-1]`.
The encoder and the decoder must be shown the exact same tables in the same
order. That is the whole contract.
"""

import numpy as np

STATE_BITS = 64
FULL = (1 << STATE_BITS) - 1
HALF = 1 << (STATE_BITS - 1)
QUARTER = 1 << (STATE_BITS - 2)  # a table's total (cdf[-1]) must not exceed this


class _Coder:
    """The interval arithmetic shared by both directions."""

    def __init__(self):
        self.low, self.high = 0, FULL

    def _narrow(self, symbol: int, cdf: np.ndarray) -> None:
        """Shrink [low, high] to the slice `symbol` owns, then zoom back in."""
        span = self.high - self.low + 1
        total = int(cdf[-1])
        self.high = self.low + span * int(cdf[symbol + 1]) // total - 1
        self.low = self.low + span * int(cdf[symbol]) // total

        # Whenever the interval fits inside one half (or the middle half) of
        # the range, its leading bit is settled: drop it and double the rest.
        while True:
            if self.high < HALF:  # lower half: the next bit is 0
                offset = 0
            elif self.low >= HALF:  # upper half: the next bit is 1
                offset = HALF
            elif self.low >= QUARTER and self.high < 3 * QUARTER:
                offset = QUARTER  # straddling the midpoint: bit not known yet
            else:
                return
            self.low = 2 * (self.low - offset)
            self.high = 2 * (self.high - offset) + 1
            self._zoom(offset)

    def _zoom(self, offset: int) -> None:
        raise NotImplementedError


class Encoder(_Coder):
    def __init__(self):
        super().__init__()
        self._bits: list[int] = []
        self._pending = 0  # midpoint zooms waiting for the next settled bit

    @property
    def bit_count(self) -> int:
        """How many bits have been written so far."""
        return len(self._bits)

    def encode(self, symbol: int, cdf: np.ndarray) -> None:
        self._narrow(symbol, cdf)

    def finish(self) -> bytes:
        """Write just enough extra bits to land inside the final interval."""
        self._pending += 1
        self._emit(0 if self.low < QUARTER else 1)
        return np.packbits(self._bits).tobytes()

    def _zoom(self, offset: int) -> None:
        if offset == QUARTER:
            self._pending += 1
        else:
            self._emit(1 if offset else 0)

    def _emit(self, bit: int) -> None:
        # Each pending midpoint zoom resolves to the opposite of the bit that
        # finally settled.
        self._bits.append(bit)
        self._bits.extend([1 - bit] * self._pending)
        self._pending = 0


class Decoder(_Coder):
    def __init__(self, data: bytes):
        super().__init__()
        self._bits = iter(np.unpackbits(np.frombuffer(data, np.uint8)).tolist())
        self._code = 0  # the window of the bit stream we are looking at
        for _ in range(STATE_BITS):
            self._code = 2 * self._code + self._next_bit()

    def decode(self, cdf: np.ndarray) -> int:
        """Return the symbol whose slice contains the encoded point."""
        span = self.high - self.low + 1
        total = int(cdf[-1])
        target = ((self._code - self.low + 1) * total - 1) // span
        symbol = int(np.searchsorted(cdf, target, side="right")) - 1
        self._narrow(symbol, cdf)
        return symbol

    def _zoom(self, offset: int) -> None:
        self._code = 2 * (self._code - offset) + self._next_bit()

    def _next_bit(self) -> int:
        return next(self._bits, 0)  # past the end, the stream is all zeros
