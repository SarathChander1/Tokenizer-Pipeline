"""
scripts/train.py
~~~~~~~~~~~~~~~~
End-to-end training script.

Quick start (streams from HuggingFace, no disk download):
    python scripts/train.py \
        --num-merges 32000 \
        --max-documents 500000 \
        --output models/tokenizer.json

Train on a local text file instead:
    python scripts/train.py \
        --local-file data/corpus.txt \
        --num-merges 8000 \
        --output models/tokenizer_local.json

After training, verify the model:
    python scripts/train.py --verify models/tokenizer.json
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Allow running from the repo root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokenizer.tokenizer import Tokenizer
from tokenizer.dataset import build_document_stream, stream_text_file, DEFAULT_SOURCES
from tokenizer.normalize import Normalizer

logging.basicConfig(
    format="%(asctime)s %(levelname)-7s %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _verify(path: str) -> None:
    """Load a saved tokenizer and run round-trip checks."""
    logger.info("Loading tokenizer from %s …", path)
    tok = Tokenizer.load(path)
    logger.info("Loaded: %r", tok)

    normalizer = Normalizer()
    samples = [
        "Hello, world!",
        "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n-1)",
        "The sum ∑(i=1..n) i equals n(n+1)/2",
        "café résumé naïve",
        "x^2 + y^2 = z^2   (Pythagorean theorem)",
    ]

    print("\nRound-trip verification:")
    all_ok = True
    for s in samples:
        normed = normalizer(s)
        ids = tok.encode(s)
        recovered = tok.decode(ids, errors="strict")
        ok = recovered == normed
        status = "✓" if ok else "✗"
        print(f"  {status}  {repr(s)[:60]}")
        if not ok:
            print(f"       expected : {normed!r}")
            print(f"       got      : {recovered!r}")
            all_ok = False

    print(f"\n  Vocab size : {tok.vocab_size}")
    print(f"  Merges     : {len(tok.model.merges)}")
    if all_ok:
        print("  All round-trips PASSED ✓")
    else:
        print("  Some round-trips FAILED ✗")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a byte-level BPE tokenizer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Training options
    parser.add_argument("--num-merges", type=int, default=32_000,
                        help="Number of BPE merge rules to learn.")
    parser.add_argument("--min-frequency", type=int, default=2,
                        help="Stop merging below this pair frequency.")
    parser.add_argument("--max-documents", type=int, default=500_000,
                        help="Maximum documents to stream from HuggingFace.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for dataset mixing.")
    parser.add_argument("--output", type=str, default="tokenizer.json",
                        help="Path to save the trained model JSON.")
    parser.add_argument(
        "--representation",
        type=str,
        default="byte",
        choices=["byte", "bit"],
        help="Symbol representation used by the tokenizer pipeline.",
    )

    # Data source
    parser.add_argument("--local-file", type=str, default=None,
                        help="Train on a local text file instead of HuggingFace streams.")

    # Verification mode
    parser.add_argument("--verify", type=str, default=None, metavar="MODEL_PATH",
                        help="Skip training; load MODEL_PATH and run round-trip checks.")

    # Logging
    parser.add_argument("--log-every", type=int, default=1000,
                        help="Log merge progress every N steps.")
    parser.add_argument("--debug", action="store_true",
                        help="Set log level to DEBUG.")

    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    # --- Verify mode ---
    if args.verify:
        _verify(args.verify)
        return

    # --- Training mode ---
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.local_file:
        logger.info("Streaming from local file: %s", args.local_file)
        document_stream = stream_text_file(args.local_file)
    else:
        logger.info(
            "Streaming from HuggingFace (max_documents=%d, seed=%d)",
            args.max_documents, args.seed,
        )
        logger.info("Sources: %s", [s.name for s in DEFAULT_SOURCES])
        document_stream = build_document_stream(
            max_documents=args.max_documents,
            seed=args.seed,
        )

    logger.info(
        "Training BPE tokenizer (num_merges=%d, min_frequency=%d) …",
        args.num_merges, args.min_frequency,
    )
    t0 = time.perf_counter()

    tok = Tokenizer.train(
        document_stream,
        num_merges=args.num_merges,
        min_frequency=args.min_frequency,
        representation=args.representation,
        log_every=args.log_every,
    )

    elapsed = time.perf_counter() - t0
    logger.info("Training complete in %.1f s.", elapsed)
    logger.info("Final tokenizer: %r", tok)

    tok.save(output_path)
    logger.info("Saved to %s", output_path)

    # Quick sanity check after saving
    _verify(str(output_path))


if __name__ == "__main__":
    main()