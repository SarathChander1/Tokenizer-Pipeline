from __future__ import annotations

"""
compare_gpt2.py
~~~~~~~~~~~~~~~
Focused head-to-head evaluation: BluBridge BPE  vs  GPT-2 (tiktoken).

Works OFFLINE -- loads the pre-trained model from models/tok.json and
evaluates on a rich built-in corpus covering news, literature, technical
prose, and the project's own dataset.txt.

Run:
    python -m tokenizer.compare_gpt2
    python -m tokenizer.compare_gpt2 --model-path models/tok.json

Metrics: fertility, compression, OOV rate, throughput, per-domain breakdown.
"""

import os
import sys
from pathlib import Path

# On Windows the default console encoding (cp1252) cannot represent the
# byte-symbol characters used internally by byte-level BPE tokenizers (e.g. Ġ).
# Re-launch with PYTHONUTF8=1 if not already set so all output is UTF-8.
if os.name == "nt" and not os.environ.get("PYTHONUTF8"):
    import subprocess
    _env = {**os.environ, "PYTHONUTF8": "1"}
    _extra = sys.argv[1:]
    _result = subprocess.run(
        [sys.executable, "-m", "tokenizer.compare_gpt2"] + _extra,
        env=_env,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    sys.exit(_result.returncode)

import argparse
import statistics
import time
from typing import Dict, List, Optional, Tuple


import tiktoken

# Allow running as `python tokenizer/compare_gpt2.py` OR `python -m tokenizer.compare_gpt2`
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

from tokenizer.tokenizer import Tokenizer

# ---------------------------------------------------------------------------
# Built-in evaluation corpus
# Spans news headlines, literary prose, technical writing, and casual text.
# ---------------------------------------------------------------------------

_CORPUS: List[Tuple[str, str]] = [
    # NEWS
    ("news", "Federal Reserve officials signaled that interest rate cuts are unlikely in the near term, citing persistent inflation concerns and a resilient labor market that continues to defy expectations of a slowdown."),
    ("news", "Tech giant Apple unveiled its latest line of MacBook Pro laptops, featuring a next-generation silicon chip that promises significant performance improvements and extended battery life compared to its predecessors."),
    ("news", "Scientists at the European Space Agency confirmed the detection of water ice deposits near the lunar south pole, a discovery that could dramatically reduce the cost of future crewed Moon missions."),
    ("news", "The United Nations Security Council held an emergency session following escalating tensions in the Middle East, with member nations divided on the appropriate diplomatic and humanitarian response."),
    ("news", "Global oil prices surged to a six-month high after OPEC+ announced unexpected production cuts, rattling energy markets and raising fears of renewed inflationary pressures in developed economies."),
    ("news", "Reuters — A magnitude 6.7 earthquake struck the coastal region of Chile on Friday, triggering tsunami warnings along the Pacific coast before they were lifted several hours later with no major damage reported."),
    ("news", "The World Health Organization declared the outbreak of a new respiratory virus a public health emergency of international concern, urging nations to strengthen surveillance and prepare healthcare systems."),
    ("news", "Shares of Nvidia climbed 8% in premarket trading after the chip maker posted quarterly earnings that surpassed Wall Street estimates, driven by surging demand for AI infrastructure hardware."),
    ("news", "EU regulators formally charged Microsoft with antitrust violations related to the bundling of Teams with Office 365, a case that could result in fines running into the billions of euros."),
    ("news", "AP — The Senate passed a bipartisan infrastructure bill allocating $1.2 trillion to repair roads, bridges, broadband networks and the electrical grid over the next decade."),

    # LITERATURE
    ("literature", "It was a bright cold day in April, and the clocks were striking thirteen. Winston Smith, his chin nuzzled into his breast in an effort to escape the vile wind, slipped quickly through the glass doors of Victory Mansions."),
    ("literature", "Call me Ishmael. Some years ago—never mind how long precisely—having little or no money in my purse, and nothing particular to interest me on shore, I thought I would sail about a little and see the watery part of the world."),
    ("literature", "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity."),
    ("literature", "All happy families are alike; each unhappy family is unhappy in its own way. Everything was in confusion in the Oblonskys' house. The wife had discovered that the husband was carrying on an intrigue with a French girl."),
    ("literature", "The sky above the port was the color of television, tuned to a dead channel. All this happened, more or less. The war parts, anyway, are pretty much true."),
    ("literature", "The man in black fled across the desert, and the gunslinger followed. The desert was the apotheosis of all deserts, huge, standing to the sky for what looked like eternity in all directions."),
    ("literature", "Mrs. Dalloway said she would buy the flowers herself. For Lucy had her work cut out for her. The hall door would be open; Rooks would be plunging in the morning air."),
    ("literature", "Whether I shall turn out to be the hero of my own life, or whether that station will be held by anybody else, these pages must show. To begin my life with the beginning of my life, I record that I was born."),
    ("literature", "Happy families are all alike; every unhappy family is unhappy in its own way. She had never seen such extraordinary circumstances before in her life, and yet she remained remarkably composed throughout the ordeal."),
    ("literature", "The defendant's attorney argued strenuously that the case was purely circumstantial and that the prosecution had failed to establish a sufficient chain of custody for the critical forensic evidence."),

    # TECHNICAL PROSE
    ("technical", "Transformer models use self-attention mechanisms to compute contextual representations of input tokens, allowing them to capture long-range dependencies more efficiently than recurrent architectures like LSTMs and GRUs."),
    ("technical", "Byte-pair encoding (BPE) is a data compression technique adapted for subword tokenization. Starting from individual bytes, it iteratively merges the most frequent adjacent symbol pair until a target vocabulary size is reached."),
    ("technical", "The tokenizer's fertility metric measures the average number of tokens produced per whitespace-delimited word. A fertility close to 1.0 indicates the tokenizer rarely splits words, which is generally desirable for morphologically simple languages."),
    ("technical", "In distributed systems, the CAP theorem states that a distributed data store can guarantee at most two of the following three properties: Consistency, Availability, and Partition Tolerance simultaneously."),
    ("technical", "Gradient descent optimization updates model parameters by computing the gradient of the loss function with respect to each parameter and moving in the direction of steepest descent, scaled by the learning rate."),
    ("technical", "The asymptotic complexity of the naive BPE training algorithm is O(V x L x N) where V is vocabulary size, L is average word length, and N is the number of unique word types in the training corpus."),
    ("technical", "The attention mechanism computes a weighted sum of value vectors, where the weights are derived from the compatibility between query and key vectors, typically normalized via a softmax over scaled dot products."),
    ("technical", "To ensure lossless round-trip encoding, a byte-level tokenizer maps every possible byte value (0x00-0xFF) to a unique printable Unicode character before applying BPE merges, guaranteeing full byte coverage."),
    ("technical", "Quantization reduces model inference latency by representing floating-point weights as lower-precision integers (INT8, INT4). Post-training quantization achieves this without retraining, at the cost of slight accuracy degradation."),
    ("technical", "The learning rate scheduler applies a warmup phase for the first n_warmup steps, during which the learning rate increases linearly from zero to its peak value, before decaying according to a cosine annealing schedule."),

    # MIXED / CONVERSATIONAL
    ("mixed", "The quick brown fox jumps over the lazy dog. This pangram is often used to test typefaces and keyboard layouts because it contains every letter of the English alphabet at least once."),
    ("mixed", "Can you recommend a good Python library for tokenization? I have been experimenting with SentencePiece and tiktoken, but I'm curious about building my own BPE implementation from scratch."),
    ("mixed", "It's hard to overstate how transformative the iPhone has been — not just as a product, but as a cultural artifact that fundamentally reshaped human behavior around communication, navigation, and information access."),
    ("mixed", "She had never — not once in thirty-seven years of marriage — seen her husband so genuinely, inexplicably, completely lost for words as he was in that particular, peculiar, unforgettable moment."),
    ("mixed", "The cafe served exceptional espresso; the barista, a retired professor of philosophy, seemed to view each shot as a small, temporary triumph against the inevitable entropy of the universe."),
    ("mixed", "I don't know what you've heard, but I'll tell you this: working with distributed systems at scale teaches you humility faster than any other discipline in software engineering."),
    ("mixed", "The function tokenize(text) accepts any Unicode string and returns a list of subword pieces, preserving whitespace information through the space-prefix convention used by GPT-2 and its successors."),
    ("mixed", "Vaccination programs have prevented an estimated 4 to 5 million deaths per year globally. Despite this, vaccine hesitancy remains a significant public-health challenge in many high-income countries."),
    ("mixed", "She whispered, 'It's all right,' but her hands were shaking and her voice betrayed the fear she had tried so desperately to suppress since the moment she first heard the news that afternoon."),
    ("mixed", "The 2023 Rugby World Cup final drew 87,000 spectators to the Stade de France and an estimated 100 million television viewers worldwide, making it one of the most-watched rugby events in history."),
]


def _load_dataset_txt(path: Path) -> List[Tuple[str, str]]:
    """Load and return (domain, sentence) pairs from dataset.txt."""
    if not path.exists():
        return []
    docs = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        line = line.strip()
        if len(line) >= 40:
            docs.append(("local_dataset", line))
    return docs


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _word_count(text: str) -> int:
    return len(text.split())


def _bpe_vocab_len_stats(token_to_id: Dict[str, int]) -> Tuple[float, float, float, float]:
    lengths = sorted(len(t) for t in token_to_id.keys())
    if not lengths:
        return 0.0, 0.0, 0.0, 0.0
    n = len(lengths)
    return (
        sum(lengths) / n,
        statistics.median(lengths),
        float(lengths[max(0, int(0.05 * n))]),
        float(lengths[min(n - 1, int(0.95 * n))]),
    )


def _tiktoken_vocab_len_stats(enc: tiktoken.Encoding) -> Tuple[float, float, float, float]:
    lengths = []
    for tid in range(enc.n_vocab):
        try:
            lengths.append(len(enc.decode_single_token_bytes(tid).decode("utf-8", errors="replace")))
        except Exception:
            continue
    if not lengths:
        return 0.0, 0.0, 0.0, 0.0
    lengths.sort()
    n = len(lengths)
    return (
        sum(lengths) / n,
        statistics.median(lengths),
        float(lengths[max(0, int(0.05 * n))]),
        float(lengths[min(n - 1, int(0.95 * n))]),
    )


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def _evaluate(
    name: str,
    encode_fn,
    corpus: List[Tuple[str, str]],
    unk_id: Optional[int] = None,
) -> Dict:
    """Return a metrics dict for one tokenizer over the corpus."""
    total_chars = 0
    total_tokens = 0
    total_words = 0
    unk_count = 0
    seq_lengths: List[int] = []
    domain_data: Dict[str, Tuple[int, int, int]] = {}
    total_encode_time = 0.0

    for domain, text in corpus:
        words = _word_count(text)
        chars = len(text)
        t0 = time.perf_counter()
        ids = encode_fn(text)
        total_encode_time += time.perf_counter() - t0
        n_toks = len(ids)

        total_chars += chars
        total_tokens += n_toks
        total_words += words
        seq_lengths.append(n_toks)

        if unk_id is not None:
            unk_count += ids.count(unk_id)

        dc, dt, dw = domain_data.get(domain, (0, 0, 0))
        domain_data[domain] = (dc + chars, dt + n_toks, dw + words)

    return {
        "name": name,
        "total_docs": len(corpus),
        "total_chars": total_chars,
        "total_tokens": total_tokens,
        "total_words": total_words,
        "fertility": total_tokens / total_words if total_words else 0.0,
        "compression": total_chars / total_tokens if total_tokens else 0.0,
        "mean_seq_len": statistics.mean(seq_lengths) if seq_lengths else 0.0,
        "median_seq_len": statistics.median(seq_lengths) if seq_lengths else 0.0,
        "unk_rate": unk_count / total_tokens if total_tokens else 0.0,
        "throughput_chars_per_sec": total_chars / total_encode_time if total_encode_time > 0 else 0.0,
        "domain_data": domain_data,
    }


# ---------------------------------------------------------------------------
# Rich text report
# ---------------------------------------------------------------------------

_W = 98


def _bar(value: float, max_value: float, width: int = 20) -> str:
    filled = int(round(value / max_value * width)) if max_value > 0 else 0
    return "+" * filled + "-" * (width - filled)


def _delta_str(our: float, ref: float, lower_is_better: bool = True) -> str:
    diff = our - ref
    if lower_is_better:
        symbol = "BETTER" if diff < -0.001 else ("WORSE" if diff > 0.001 else "TIED ")
    else:
        symbol = "BETTER" if diff > 0.001 else ("WORSE" if diff < -0.001 else "TIED ")
    sign = "+" if diff >= 0 else ""
    return f"{symbol}  {sign}{diff:.4f}"


def print_report(
    ours: Dict,
    gpt2: Dict,
    ours_vocab_stats: Tuple,
    gpt2_vocab_stats: Tuple,
    ours_vocab_size: int,
    gpt2_vocab_size: int,
    examples: List[Tuple[str, List[str], List[str]]],
    verbose: bool = False,
) -> None:

    sep_char = "="
    def sep(ch=None):
        print((ch or sep_char) * _W)

    def row(label: str, our_val: str, gpt2_val: str, delta: str = ""):
        print(f"  {label:<34} {our_val:>14}  {gpt2_val:>14}  {delta}")

    sep()
    print(f"  {'BLUBRIGE BPE  vs  GPT-2 (tiktoken) -- TOKENIZER EVALUATION REPORT':^{_W-4}}")
    sep()
    print(f"  {'Metric':<34} {'BluBridge BPE':>14}  {'GPT-2 tiktoken':>14}  {'Result & Delta (Ours-GPT2)'}")
    print("  " + "-" * (_W - 4))

    m = ours
    r = gpt2

    row("Vocabulary size",
        f"{ours_vocab_size:,}",
        f"{gpt2_vocab_size:,}")

    row("Fertility  [lower=better]",
        f"{m['fertility']:.4f}",
        f"{r['fertility']:.4f}",
        _delta_str(m['fertility'], r['fertility'], lower_is_better=True))

    row("Compression chars/tok  [higher=better]",
        f"{m['compression']:.4f}",
        f"{r['compression']:.4f}",
        _delta_str(m['compression'], r['compression'], lower_is_better=False))

    row("Mean sequence length  [lower=better]",
        f"{m['mean_seq_len']:.2f}",
        f"{r['mean_seq_len']:.2f}",
        _delta_str(m['mean_seq_len'], r['mean_seq_len'], lower_is_better=True))

    row("Median sequence length  [lower=better]",
        f"{m['median_seq_len']:.2f}",
        f"{r['median_seq_len']:.2f}",
        _delta_str(m['median_seq_len'], r['median_seq_len'], lower_is_better=True))

    row("OOV rate  [lower=better, 0=perfect]",
        f"{m['unk_rate']:.6f}",
        f"{r['unk_rate']:.6f}",
        _delta_str(m['unk_rate'], r['unk_rate'], lower_is_better=True))

    row("Throughput Mchars/s  [higher=better]",
        f"{m['throughput_chars_per_sec']/1e6:.3f}",
        f"{r['throughput_chars_per_sec']/1e6:.3f}",
        _delta_str(
            m['throughput_chars_per_sec']/1e6,
            r['throughput_chars_per_sec']/1e6,
            lower_is_better=False))

    ratio = m['mean_seq_len'] / r['mean_seq_len'] if r['mean_seq_len'] else 0.0
    verdict = "shorter" if ratio < 0.999 else ("longer" if ratio > 1.001 else "same length")
    row("Sequence length ratio (Ours/GPT-2)",
        f"{ratio:.4f}x",
        "1.0000x",
        f"Ours is {verdict}")

    # Token-length distribution
    print()
    print(f"  Token-length distribution (across full vocabulary)")
    print("  " + "-" * (_W - 4))
    stat_labels = ["Mean token length", "Median token length", "P5  token length", "P95 token length"]
    for label, ov, rv in zip(stat_labels, ours_vocab_stats, gpt2_vocab_stats):
        row(label, f"{ov:.3f}", f"{rv:.3f}",
            _delta_str(ov, rv, lower_is_better=False))

    # Per-domain fertility
    print()
    print(f"  Per-domain fertility [tokens / word, lower=better]")
    print(f"  {'Domain':<20} {'BluBridge':>10}  {'GPT-2':>10}  {'Delta':>8}  Bar (Ours vs GPT-2)")
    print("  " + "-" * (_W - 4))

    for domain in sorted(m["domain_data"].keys()):
        _, ot, ow = m["domain_data"].get(domain, (0, 0, 1))
        _, rt, rw = r["domain_data"].get(domain, (0, 0, 1))
        our_f = ot / ow if ow else 0.0
        ref_f = rt / rw if rw else 0.0
        delta = our_f - ref_f
        sign = "+" if delta >= 0 else ""
        bar = _bar(our_f, max(our_f, ref_f, 2.5), width=16)
        print(f"  {domain:<20} {our_f:>10.3f}  {ref_f:>10.3f}  {sign}{delta:>7.3f}  {bar}")

    # Qualitative examples
    print()
    sep("-")
    print(f"  EXAMPLE TOKENIZATIONS  (BluBridge vs GPT-2 tiktoken)")
    sep("-")
    for raw_text, our_toks, gpt2_toks in examples:
        # Render Ġ (GPT-2 space-prefix byte symbol) as readable "_" for display
        def _render(toks):
            return [t.replace('\u0120', '_').replace('\u010a', '\\n') for t in toks]
        our_display = _render(our_toks)
        gpt2_display = _render(gpt2_toks)
        print(f"\n  Input      : {raw_text}")
        print(f"  BluBridge  : {our_display}")
        print(f"               [{len(our_toks)} tokens]")
        print(f"  GPT-2      : {gpt2_display}")
        print(f"               [{len(gpt2_toks)} tokens]")

    # Summary verdict
    print()
    sep()
    print(f"  SUMMARY")
    print("  " + "-" * (_W - 4))
    wins = 0
    losses = 0
    comparisons = [
        ("Fertility", m['fertility'], r['fertility'], True),
        ("Compression ratio", m['compression'], r['compression'], False),
        ("Mean sequence length", m['mean_seq_len'], r['mean_seq_len'], True),
        ("OOV rate", m['unk_rate'], r['unk_rate'], True),
        ("Throughput", m['throughput_chars_per_sec'], r['throughput_chars_per_sec'], False),
    ]
    for metric, our_v, ref_v, lower_better in comparisons:
        if lower_better:
            win = our_v < ref_v - 1e-6
            loss = our_v > ref_v + 1e-6
        else:
            win = our_v > ref_v + 1e-6
            loss = our_v < ref_v - 1e-6
        status = "BETTER" if win else ("WORSE " if loss else "TIED  ")
        print(f"  {metric:<34} {status}")
        wins += win
        losses += loss

    print()
    total = len(comparisons)
    print(f"  BluBridge wins {wins}/{total} metrics vs GPT-2 tiktoken")
    print(f"  Losses: {losses}/{total}    Ties: {total - wins - losses}/{total}")
    print(f"  Vocab: BluBridge {ours_vocab_size:,} tokens vs GPT-2 {gpt2_vocab_size:,} tokens")
    sep()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare BluBridge BPE vs GPT-2 (tiktoken) on a shared corpus.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-path", default="models/tok.json",
        help="Path to the trained BluBridge tokenizer JSON (relative to project root).",
    )
    parser.add_argument(
        "--dataset", default="dataset.txt",
        help="Optional local dataset.txt to include in evaluation.",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Show extended output.",
    )
    args = parser.parse_args()

    model_path = Path(args.model_path)
    if not model_path.is_absolute():
        model_path = _ROOT / model_path

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = _ROOT / dataset_path

    # Load models
    print(f"\n  Loading BluBridge tokenizer from:  {model_path}")
    if not model_path.exists():
        print(f"  ERROR: Model not found at {model_path}")
        print("  Train a model first:  python -m tokenizer.train")
        sys.exit(1)

    our_tok = Tokenizer.load(str(model_path))
    print(f"  Loaded.  vocab_size={our_tok.vocab_size:,}  merges={len(our_tok.model.merges):,}")

    print("  Loading GPT-2 from tiktoken...")
    gpt2_enc = tiktoken.get_encoding("gpt2")
    print(f"  Loaded.  n_vocab={gpt2_enc.n_vocab:,}")

    # Build corpus
    corpus = list(_CORPUS)
    extra = _load_dataset_txt(dataset_path)
    if extra:
        corpus.extend(extra)
        print(f"  Added {len(extra)} lines from {dataset_path.name}")

    # Pre-normalize using our normalizer — both tokenizers get identical text
    normalized_corpus = [(d, our_tok.normalizer(t)) for d, t in corpus]
    print(f"  Corpus ready: {len(normalized_corpus)} documents\n")

    # Evaluate
    print("  Evaluating BluBridge BPE...", flush=True)
    our_metrics = _evaluate(
        "BluBridge BPE",
        our_tok.encode,
        normalized_corpus,
        unk_id=our_tok.model.unk_id,
    )

    print("  Evaluating GPT-2 (tiktoken)...", flush=True)
    gpt2_metrics = _evaluate(
        "GPT-2 (tiktoken)",
        gpt2_enc.encode_ordinary,
        normalized_corpus,
        unk_id=None,
    )

    # Vocab length stats
    our_vocab_stats = _bpe_vocab_len_stats(our_tok.token_to_id)
    gpt2_vocab_stats = _tiktoken_vocab_len_stats(gpt2_enc)

    # Qualitative examples
    example_sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "Reuters — Oil prices rose sharply amid supply concerns.",
        "She had never seen such extraordinary circumstances before.",
        "It was the best of times, it was the worst of times.",
        "Byte-pair encoding iteratively merges the most frequent adjacent token pair.",
        "The defendant's attorney argued the case was entirely circumstantial.",
        "Transformers use self-attention to model long-range dependencies efficiently.",
    ]
    examples = []
    for raw in example_sentences:
        text = our_tok.normalizer(raw)
        our_toks = our_tok.tokenize(text)
        gpt2_toks = [gpt2_enc.decode([tid]) for tid in gpt2_enc.encode_ordinary(text)]
        examples.append((text, our_toks, gpt2_toks))

    # Print report
    print_report(
        ours=our_metrics,
        gpt2=gpt2_metrics,
        ours_vocab_stats=our_vocab_stats,
        gpt2_vocab_stats=gpt2_vocab_stats,
        ours_vocab_size=our_tok.vocab_size,
        gpt2_vocab_size=gpt2_enc.n_vocab,
        examples=examples,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
