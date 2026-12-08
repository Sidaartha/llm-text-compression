"""Build the HTML report: original text, compressed bits, decoded text."""

import bz2
import gzip
import json
import lzma
from importlib.resources import files

from .codec import Step
from .model import LanguageModel


def build_report(
    text: str, data: bytes, steps: list[Step], decoded: str, model: LanguageModel
) -> str:
    """Return a self-contained HTML page (no server, no external assets).

    `decoded` is what the decoder actually produced from `data`. The page
    shows it next to the original instead of taking the round trip on trust.
    """
    raw = text.encode("utf-8")
    pieces = [*model.split(text), ""]  # the last step is the end-of-text marker
    report = {
        "model": model.name,
        "lossless": decoded == text,
        "characters": len(text),
        "decoded": model.split(decoded),
        "decodedBytes": len(decoded.encode("utf-8")),
        "sizes": [
            {"name": "Original", "bytes": len(raw)},
            {"name": "gzip", "bytes": len(gzip.compress(raw, 9))},
            {"name": "bzip2", "bytes": len(bz2.compress(raw, 9))},
            {"name": "xz", "bytes": len(lzma.compress(raw, preset=9))},
            {"name": "LLM + arithmetic coding", "bytes": len(data)},
        ],
        "bits": "".join(f"{byte:08b}" for byte in data),
        "tokens": [
            {
                "text": piece,
                "p": step.probability,
                "rank": step.rank,
                "bitsWritten": step.bits_written,
                "guesses": [[model.decode([token]), p] for token, p in step.guesses],
            }
            for piece, step in zip(pieces, steps, strict=True)
        ],
    }
    template = files("llmzip").joinpath("report.html").read_text(encoding="utf-8")
    # "<" is escaped so that no text can close the <script> tag it is embedded in.
    return template.replace("__DATA__", json.dumps(report).replace("<", "\\u003c"))
