"""Command line: compress, decompress, visualize."""

import argparse
import gzip
import sys
import webbrowser
from pathlib import Path

from .codec import compress, decompress
from .model import DEFAULT_MODEL, LanguageModel
from .report import build_report


def main() -> None:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id (default: %(default)s)")

    parser = argparse.ArgumentParser(prog="llmzip", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("compress", parents=[shared], help="text file -> .llmz file")
    command.add_argument("input", type=Path)
    command.add_argument("-o", "--output", type=Path, help="default: <input>.llmz")

    command = commands.add_parser("decompress", parents=[shared], help=".llmz file -> text")
    command.add_argument("input", type=Path)
    command.add_argument("-o", "--output", type=Path, help="default: print to stdout")

    command = commands.add_parser("visualize", parents=[shared], help="compress a text file and open a visual report")
    command.add_argument("input", type=Path)
    command.add_argument("-o", "--output", type=Path, default=Path("report.html"))
    command.add_argument("--no-open", action="store_true", help="write the report without opening a browser")

    args = parser.parse_args()
    status(f"Loading {args.model} ...\n")
    model = LanguageModel(args.model)
    {"compress": run_compress, "decompress": run_decompress, "visualize": run_visualize}[args.command](args, model)


def run_compress(args: argparse.Namespace, model: LanguageModel) -> None:
    text = read_text(args.input)
    data, _ = compress(text, model, compressing)
    output = args.output or args.input.with_name(args.input.name + ".llmz")
    output.write_bytes(data)

    original = len(text.encode("utf-8"))
    status(
        f"\n{args.input}: {original:,} bytes\n"
        f"{output}: {len(data):,} bytes, {original / len(data):.1f}x smaller"
        f" (gzip: {len(gzip.compress(text.encode('utf-8'), 9)):,} bytes)\n"
    )


def run_decompress(args: argparse.Namespace, model: LanguageModel) -> None:
    text = decompress(args.input.read_bytes(), model, decompressing)
    status("\n")
    if args.output:
        args.output.write_bytes(text.encode("utf-8"))
    else:
        sys.stdout.write(text)


def run_visualize(args: argparse.Namespace, model: LanguageModel) -> None:
    text = read_text(args.input)
    data, steps = compress(text, model, compressing)
    status("\n")
    decoded = decompress(data, model, decompressing)  # from the bytes alone
    status("\n")

    args.output.write_text(build_report(text, data, steps, decoded, model), encoding="utf-8")
    verdict = "lossless" if decoded == text else "NOT lossless: the decoded text differs"
    status(f"Report written to {args.output} ({verdict})\n")
    if not args.no_open:
        webbrowser.open(args.output.resolve().as_uri())


def read_text(path: Path) -> str:
    # Decode the bytes ourselves: Path.read_text() would rewrite line endings.
    return path.read_bytes().decode("utf-8")


def status(message: str) -> None:
    """Progress goes to stderr, so stdout stays clean for decompressed text."""
    sys.stderr.write(message)
    sys.stderr.flush()


def compressing(done: int, total: int) -> None:
    status(f"\rCompressing: {done}/{total} tokens")


def decompressing(done: int) -> None:
    status(f"\rDecompressing: {done} tokens")


if __name__ == "__main__":
    main()
