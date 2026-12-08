# llmzip

Lossless text compression where the compressor is a language model.

A local Qwen model guesses each token before seeing it, and an arithmetic
coder stores only how wrong the guesses were. The opening of *Alice in
Wonderland* goes from 1,329 bytes to 115, about six times smaller than gzip
manages, and decompresses back to the exact same bytes.

**[▶ Open the live demo](https://htmlpreview.github.io/?https://github.com/Sidaartha/llm-text-compression/blob/main/docs/index.html)** and
press play to watch the text turn into bits and back.

[![The report, paused halfway through decoding: original text, compressed bits, decoded text](docs/report.png)](https://htmlpreview.github.io/?https://github.com/Sidaartha/llm-text-compression/blob/main/docs/index.html)

## The idea

In 1951 Claude Shannon estimated the entropy of English with a game: show
someone a text one letter at a time and count how many guesses they need for
the next one. A good guesser is right first time, most of the time, so the
list of guess counts is mostly ones, and a list that boring is cheap to store.
Prediction and compression are the same problem.

An LLM is a very good guesser. Before every token it assigns a probability to
each of its ~150,000 possible next tokens. Arithmetic coding turns those
probabilities into bits: a token the model gave probability *p* costs about
−log₂ *p* bits. An obvious token (p = 0.99) costs 0.01 bits. A real surprise
(p = 0.00004) costs 15.

To decompress, the same model makes the same guesses, and the stored bits say
which guess was the right one.

## Try it

You need [uv](https://docs.astral.sh/uv/). The first run downloads
`Qwen/Qwen2.5-0.5B` (about 1 GB) from Hugging Face.

```bash
uv sync
```

Compress a text, check the round trip, and open the visual report:

```bash
uv run llmzip visualize samples/alice.txt
```

Or do the two halves by hand:

```bash
uv run llmzip compress samples/alice.txt
```

```bash
uv run llmzip decompress samples/alice.txt.llmz -o alice.restored.txt
```

```bash
cmp samples/alice.txt alice.restored.txt && echo identical
```

Any UTF-8 text file works, and `--model` takes any causal LM on Hugging Face.

## What the report shows

The page is the pipeline, left to right:

1. **Original text**, one span per token, shaded by how much it surprised the
   model. Hover a token to see what the model expected there instead.
2. **Compressed file**, every bit of it. Hovering a token lights up the bits
   the encoder wrote because of it. Predictable tokens write none.
3. **Decoded text**, which is what the decoder really produced from those bits
   alone, with a check that it matches the original byte for byte.

Press play to watch the text turn into bits and the bits turn back into text.
"Hide correct guesses" prints a dash wherever the model's first guess was
right, the way Shannon's paper did: what stays readable is what had to be
stored.

## Results

| Sample | Original | gzip | LLM + arithmetic coding | Ratio |
| --- | ---: | ---: | ---: | ---: |
| `samples/alice.txt` (a famous text the model has read) | 1,329 B | 689 B | 115 B | 11.6× |
| `samples/lighthouse.txt` (written for this repo) | 824 B | 486 B | 131 B | 6.3× |

Both numbers are real compression of text the coder had to get exactly right.
The gap between them is how much it helps to have seen the text before.

## How it works

| File | What it does |
| --- | --- |
| [`llmzip/arithmetic.py`](llmzip/arithmetic.py) | A 64-bit integer arithmetic coder (Witten, Neal & Cleary). No ML in here. |
| [`llmzip/model.py`](llmzip/model.py) | Wraps Qwen as "feed one token, get the next-token distribution". |
| [`llmzip/codec.py`](llmzip/codec.py) | `compress` and `decompress`: two short loops that mirror each other. |
| [`llmzip/report.py`](llmzip/report.py), [`report.html`](llmzip/report.html) | The visualisation, as one self-contained HTML page. |
| [`docs/index.html`](docs/index.html) | The report for `samples/alice.txt`, served as the live demo. |

The compressed file has no header. The end of the text is marked by encoding
the model's own `<|endoftext|>` token, so every bit in the file is a bit of
surprise.

## The catch

This is a demonstration, not a tool.

- **The model is the dictionary.** Both sides need the same 1 GB of weights to
  exchange a 115-byte file.
- **It is slow.** Roughly 15 tokens a second on an Apple M4, since each token
  is a full forward pass.
- **It is fragile.** The decoder must reproduce the encoder's probabilities
  bit for bit. That holds on one machine with pinned library versions (hence
  the committed `uv.lock`), but a different CPU or PyTorch build can round
  differently and derail the decode.

## Credits

- Inspired by 3Blue1Brown's
  [Compression is Intelligence](https://www.youtube.com/watch?v=qbsb9DpdZ6s) series.
- C. E. Shannon, *Prediction and Entropy of Printed English* (1951).
- Prior art that does this properly: Fabrice Bellard's
  [ts_zip](https://bellard.org/ts_zip/) and
  [llama-zip](https://github.com/AlexBuz/llama-zip).

MIT licensed.
