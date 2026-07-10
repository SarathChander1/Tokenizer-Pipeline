"""
evaluate.py
~~~~~~~~~~~
Rigorous evaluation suite comparing your byte-level BPE tokenizer against official OpenAI models.

Metrics computed
----------------
1.  Fertility
        tokens_produced / whitespace_word_count
        Lower is better.
        High fertility = the tokenizer is splitting words into many fragments.

2.  Compression ratio
        total_characters / total_tokens
        Higher is better. More characters packed per token → shorter sequences.

3.  Sequence length ratio
        mean_ours / mean_reference
        How many tokens your tokenizer uses relative to the reference.
        1.0 = identical length.

4.  OOV (unknown) rate
        unk_tokens / total_tokens
        For a proper byte-level tokenizer this should always be 0.0.

5.  Token length distribution
        Mean, median, p5, p95 of token string lengths in each vocabulary.

6.  Per-domain performance
        All metrics broken down by text domain (news vs literature vs general).
"""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokenizer.tokenizer import Tokenizer
from tokenizer.dataset import build_document_stream

logging.basicConfig(
    format="%(asctime)s %(levelname)-7s %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metric dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TokenizerMetrics:
    """All computed metrics for one tokenizer on one corpus."""

    name: str
    vocab_size: int

    # Sequence-level
    total_documents: int = 0
    total_chars: int = 0
    total_tokens: int = 0
    total_words: int = 0   # whitespace-split word count

    # Derived
    fertility: float = 0.0
    compression_ratio: float = 0.0
    mean_seq_len: float = 0.0
    unk_rate: float = 0.0

    # Token length distribution (over vocab)
    token_len_mean: float = 0.0
    token_len_median: float = 0.0
    token_len_p5: float = 0.0
    token_len_p95: float = 0.0

    # Per-domain breakdown: {domain: (chars, tokens, words)}
    domain_stats: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)

    def compute_derived(self) -> None:
        if self.total_words > 0:
            self.fertility = self.total_tokens / self.total_words
        if self.total_tokens > 0:
            self.compression_ratio = self.total_chars / self.total_tokens


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _count_words(text: str) -> int:
    """Whitespace-split word count."""
    return len(text.split())


def _token_len_stats(vocab: Sequence[str]) -> Tuple[float, float, float, float]:
    """Return (mean, median, p5, p95) of token string lengths."""
    lengths = sorted(len(t) for t in vocab)
    if not lengths:
        return 0.0, 0.0, 0.0, 0.0
    n = len(lengths)
    mean = sum(lengths) / n
    median = statistics.median(lengths)
    p5 = lengths[max(0, int(0.05 * n))]
    p95 = lengths[min(n - 1, int(0.95 * n))]
    return mean, median, float(p5), float(p95)


def _tiktoken_len_stats(encoding: tiktoken.Encoding) -> Tuple[float, float, float, float]:
    """Return (mean, median, p5, p95) of decoded token string lengths for a tiktoken encoding."""
    lengths = []
    for token_id in range(encoding.n_vocab):
        try:
            token_bytes = encoding.decode_single_token_bytes(token_id)
            token_text = token_bytes.decode("utf-8", errors="replace")
            lengths.append(len(token_text))
        except Exception:
            continue
    if not lengths:
        return 0.0, 0.0, 0.0, 0.0
    lengths.sort()
    n = len(lengths)
    mean = sum(lengths) / n
    median = statistics.median(lengths)
    p5 = lengths[max(0, int(0.05 * n))]
    p95 = lengths[min(n - 1, int(0.95 * n))]
    return mean, median, float(p5), float(p95)


# ---------------------------------------------------------------------------
# Evaluation Engine
# ---------------------------------------------------------------------------

def evaluate_tokenizer(
    name: str,
    encode_fn,
    vocab_size: int,
    documents: List[Tuple[str, str]],   # list of (domain, normalized_text)
    unk_id: Optional[int] = None,
    len_stats: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> TokenizerMetrics:
    """
    Evaluate a tokenizer on a list of (domain, normalized_text) pairs.
    """
    metrics = TokenizerMetrics(name=name, vocab_size=vocab_size)
    seq_lengths: List[int] = []
    unk_count = 0

    for domain, text in documents:
        chars = len(text)
        words = _count_words(text)
        ids = encode_fn(text)
        tokens = len(ids)

        metrics.total_documents += 1
        metrics.total_chars += chars
        metrics.total_words += words
        metrics.total_tokens += tokens
        seq_lengths.append(tokens)

        if unk_id is not None:
            unk_count += ids.count(unk_id)

        # Domain accumulation
        if domain not in metrics.domain_stats:
            metrics.domain_stats[domain] = (0, 0, 0)
        dc, dt, dw = metrics.domain_stats[domain]
        metrics.domain_stats[domain] = (dc + chars, dt + tokens, dw + words)

    metrics.compute_derived()
    metrics.mean_seq_len = statistics.mean(seq_lengths) if seq_lengths else 0.0

    if metrics.total_tokens > 0:
        metrics.unk_rate = unk_count / metrics.total_tokens

    metrics.token_len_mean = len_stats[0]
    metrics.token_len_median = len_stats[1]
    metrics.token_len_p5 = len_stats[2]
    metrics.token_len_p95 = len_stats[3]

    return metrics


# ---------------------------------------------------------------------------
# Report Printer
# ---------------------------------------------------------------------------

def print_report(ours: TokenizerMetrics, references: List[TokenizerMetrics]) -> None:
    W = 100
    print("\n" + "═" * W)
    print("  RIGOROUS TOKENIZER EVALUATION REPORT")
    print("═" * W)

    # Column headers
    headers = f"  {'Metric':<30} {'Yours':>10}"
    for ref in references:
        headers += f" {ref.name:>22}"
    print(headers)
    print("  " + "─" * (W - 4))

    # Helper to print rows with deltas
    def print_row(label: str, attr: str, val_fmt: str, delta_fmt: str):
        our_val = getattr(ours, attr)
        row_str = f"  {label:<30} {our_val:>10{val_fmt}}"
        for ref in references:
            ref_val = getattr(ref, attr)
            delta = our_val - ref_val
            delta_str = f"({delta:>{delta_fmt}})"
            row_str += f" {ref_val:>10{val_fmt}} {delta_str:>10}"
        print(row_str)

    print_row("Fertility (tokens/word)", "fertility", ".4f", "+.4f")
    print_row("Compression (chars/tok)", "compression_ratio", ".4f", "+.4f")
    print_row("Mean sequence length", "mean_seq_len", ".1f", "+.1f")
    print_row("OOV rate", "unk_rate", ".4f", "+.4f")

    # Vocab size row
    vocab_row = f"  {'Vocab size':<30} {ours.vocab_size:>10,}"
    for ref in references:
        vocab_row += f" {ref.vocab_size:>10,} {'':>10}"
    print(vocab_row)

    # --- Token length distribution ----------------------------------------
    print(f"\n  Token length distribution (vocabulary)")
    headers_len = f"  {'':<30} {'Yours':>10}"
    for ref in references:
        headers_len += f" {ref.name:>22}"
    print(headers_len)
    print("  " + "─" * (W - 4))
    for label, attr in [
        ("Mean token length",    "token_len_mean"),
        ("Median token length",  "token_len_median"),
        ("P5  token length",     "token_len_p5"),
        ("P95 token length",     "token_len_p95"),
    ]:
        our_val = getattr(ours, attr)
        row_str = f"  {label:<30} {our_val:>10.2f}"
        for ref in references:
            ref_val = getattr(ref, attr)
            row_str += f" {ref_val:>10.2f} {'':>10}"
        print(row_str)

    # --- Per-domain breakdown ---------------------------------------------
    print(f"\n  Per-domain fertility  (tokens / word)")
    headers_dom = f"  {'Domain':<20} {'Yours':>10}"
    for ref in references:
        headers_dom += f" {ref.name:>22}"
    print(headers_dom)
    print("  " + "─" * (W - 4))
    for domain in sorted(ours.domain_stats):
        oc, ot, ow = ours.domain_stats.get(domain, (1, 0, 1))
        our_f = ot / ow if ow else 0.0
        row_str = f"  {domain:<20} {our_f:>10.3f}"
        for ref in references:
            rc, rt, rw = ref.domain_stats.get(domain, (1, 0, 1))
            ref_f = rt / rw if rw else 0.0
            delta = our_f - ref_f
            delta_str = f"({delta:>+6.3f})"
            row_str += f" {ref_f:>10.3f} {delta_str:>10}"
        print(row_str)

    print("═" * W + "\n")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rigorously evaluate your BPE tokenizer vs. OpenAI models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--num-merges",  type=int, default=8_000,
                        help="BPE merges to learn (if training a new model).")
    parser.add_argument("--train-docs",  type=int, default=50_000,
                        help="Documents to train on.")
    parser.add_argument("--eval-docs",   type=int, default=2_000,
                        help="Held-out documents to evaluate on.")
    parser.add_argument("--load-model",  type=str, default=None,
                        help="Skip training, load a saved model from this path.")
    parser.add_argument("--save-model",  type=str, default=None,
                        help="Save the trained model to this path after training.")
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Step 1: Stream and Split training/eval datasets sequentially
    # ------------------------------------------------------------------
    # Drawing all needed documents from a single stream ensures no overlap.
    total_docs = args.train_docs + args.eval_docs
    logger.info("Streaming dataset to split into %d train / %d eval documents...", args.train_docs, args.eval_docs)
    
    stream = build_document_stream(max_documents=total_docs, seed=42, shuffle_buffer=5_000)
    
    train_texts = []
    for _ in range(args.train_docs):
        try:
            train_texts.append(next(stream))
        except StopIteration:
            break
            
    eval_texts = []
    for _ in range(args.eval_docs):
        try:
            eval_texts.append(next(stream))
        except StopIteration:
            break

    logger.info("Constructed disjoint datasets: %d train docs, %d eval docs", len(train_texts), len(eval_texts))

    # Add domain label heuristics to eval documents
    eval_docs = []
    for text in eval_texts:
        if len(text) < 400 and any(w in text[:80] for w in ["Reuters", "AP -", "(AP)", "AFP", "BBC"]):
            domain = "news"
        elif len(text) > 800:
            domain = "literature"
        else:
            domain = "general"
        eval_docs.append((domain, text))

    # ------------------------------------------------------------------
    # Step 2: Get or Train your tokenizer
    # ------------------------------------------------------------------
    if args.load_model:
        logger.info("Loading tokenizer from %s", args.load_model)
        our_tok = Tokenizer.load(args.load_model)
    else:
        logger.info("Training tokenizer on %d documents...", len(train_texts))
        t0 = time.perf_counter()
        our_tok = Tokenizer.train(
            train_texts,
            num_merges=args.num_merges,
            min_frequency=args.min_frequency,
            log_every=500,
        )
        logger.info("Training done in %.1fs — %r", time.perf_counter() - t0, our_tok)

        if args.save_model:
            Path(args.save_model).parent.mkdir(parents=True, exist_ok=True)
            our_tok.save(args.save_model)
            logger.info("Saved to %s", args.save_model)

    # ------------------------------------------------------------------
    # Step 3: Load official reference tokenizers from tiktoken
    # ------------------------------------------------------------------
    logger.info("Loading reference tokenizers from tiktoken...")
    gpt2_enc = tiktoken.get_encoding("gpt2")
    cl100k_enc = tiktoken.get_encoding("cl100k_base")
    o200k_enc = tiktoken.get_encoding("o200k_base")

    # Pre-normalize the evaluation corpus using our tokenizer's normalizer
    # so both tokenizers receive the EXACT SAME string of characters and spaces.
    logger.info("Equalizing preprocessing / normalization for evaluation corpus...")
    normalized_eval_docs = []
    for domain, raw_text in eval_docs:
        norm_text = our_tok.normalizer(raw_text)
        normalized_eval_docs.append((domain, norm_text))

    # ------------------------------------------------------------------
    # Step 4: Run comparison evaluations
    # ------------------------------------------------------------------
    logger.info("Evaluating our tokenizer...")
    our_len_stats = _token_len_stats(list(our_tok.token_to_id.keys()))
    our_metrics = evaluate_tokenizer(
        name="Ours",
        encode_fn=our_tok.encode,
        vocab_size=our_tok.vocab_size,
        documents=normalized_eval_docs,
        unk_id=our_tok.model.unk_id,
        len_stats=our_len_stats,
    )

    logger.info("Evaluating official GPT-2 tokenizer...")
    gpt2_len_stats = _tiktoken_len_stats(gpt2_enc)
    gpt2_metrics = evaluate_tokenizer(
        name="GPT-2 (tiktoken)",
        encode_fn=gpt2_enc.encode_ordinary,
        vocab_size=gpt2_enc.n_vocab,
        documents=normalized_eval_docs,
        unk_id=None,
        len_stats=gpt2_len_stats,
    )

    logger.info("Evaluating official cl100k_base (GPT-4) tokenizer...")
    cl100k_len_stats = _tiktoken_len_stats(cl100k_enc)
    cl100k_metrics = evaluate_tokenizer(
        name="cl100k_base",
        encode_fn=cl100k_enc.encode_ordinary,
        vocab_size=cl100k_enc.n_vocab,
        documents=normalized_eval_docs,
        unk_id=None,
        len_stats=cl100k_len_stats,
    )

    logger.info("Evaluating official o200k_base (GPT-4o) tokenizer...")
    o200k_len_stats = _tiktoken_len_stats(o200k_enc)
    o200k_metrics = evaluate_tokenizer(
        name="o200k_base",
        encode_fn=o200k_enc.encode_ordinary,
        vocab_size=o200k_enc.n_vocab,
        documents=normalized_eval_docs,
        unk_id=None,
        len_stats=o200k_len_stats,
    )

    # ------------------------------------------------------------------
    # Step 5: Print Report
    # ------------------------------------------------------------------
    print_report(
        ours=our_metrics,
        references=[gpt2_metrics, cl100k_metrics, o200k_metrics],
    )

    # ------------------------------------------------------------------
    # Step 6: Print qualitative examples
    # ------------------------------------------------------------------
    print("  EXAMPLE TOKENIZATIONS (yours vs GPT-2 vs cl100k_base vs o200k_base)\n")
    examples = [
        "The quick brown fox jumps over the lazy dog.",
        "Reuters - Oil prices rose sharply amid supply concerns.",
        "She had never seen such extraordinary circumstances before.",
        "It was the best of times, it was the worst of times.",
        "The defendant's attorney argued the case was circumstantial.",
    ]
    for raw_text in examples:
        # Pre-normalize so they run on identical normalized input
        text = our_tok.normalizer(raw_text)
        
        our_toks = our_tok.tokenize(text)
        gpt2_toks = [gpt2_enc.decode([tid]) for tid in gpt2_enc.encode_ordinary(text)]
        cl100k_toks = [cl100k_enc.decode([tid]) for tid in cl100k_enc.encode_ordinary(text)]
        o200k_toks = [o200k_enc.decode([tid]) for tid in o200k_enc.encode_ordinary(text)]
        
        print(f"  Input        : {text}")
        print(f"  Yours        : {our_toks}  ({len(our_toks)} tokens)")
        print(f"  GPT-2        : {gpt2_toks}  ({len(gpt2_toks)} tokens)")
        print(f"  cl100k_base  : {cl100k_toks}  ({len(cl100k_toks)} tokens)")
        print(f"  o200k_base   : {o200k_toks}  ({len(o200k_toks)} tokens)")
        print()


if __name__ == "__main__":
    main()