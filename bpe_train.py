"""
bpe_train.py
~~~~~~~~~~~~
Byte-level BPE training with incremental pair-statistics updates.

Key improvements over the original
------------------------------------
1. No </w> marker.  
   Word boundaries are implicit in the Ġ-prefixed byte symbols.

2. Incremental pair-statistics updates (O(affected_words × L_avg) per step).
   The original recomputed all pair stats from scratch each iteration —
   O(V × L) per step — which makes 32 k merges on real data impractical.
   Here we maintain a reverse index (pair → set of affected word keys) and
   patch only the changed entries after each merge.

3. All 256 base byte tokens are seeded unconditionally.
   This guarantees the tokenizer can encode ANY byte sequence, not just
   bytes that happen to appear in the training corpus.

4. Special tokens get the lowest IDs (0, 1, 2, ...) and are never merged.

Data structures
---------------
  vocab       : dict[tuple[str, ...], int]
                  Maps a word (tuple of byte-symbol chars) → frequency.
                  Keys are the *mutable* training representation.

  pair_stats  : Counter[tuple[str, str]]
                  pair → total weighted frequency across all vocab entries.

  pair_index  : dict[tuple[str, str], set[tuple[str, ...]]]
                  pair → set of word-tuples that currently contain that pair.
                  Used to find affected words in O(1) after a merge.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Mapping, Sequence, Set, Tuple

from .byte_utils import BYTE_ENCODER, BYTE_DECODER, symbols_to_text
from .bit_utils import bit_symbol_inventory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"

DEFAULT_SPECIAL_TOKENS: Tuple[str, ...] = (PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN)

# All 256 byte symbols that must always be in the base vocabulary
_ALL_BYTE_SYMBOLS: Tuple[str, ...] = tuple(BYTE_ENCODER[b] for b in range(256))


# ---------------------------------------------------------------------------
# Vocabulary construction helpers
# ---------------------------------------------------------------------------

def build_word_vocab(pre_tokenized_docs: Iterable[List[str]]) -> Dict[Tuple[str, ...], int]:
    """
    Count word frequencies from an iterable of pre-tokenized documents.

    Each document is a list of byte-symbol strings (output of pretokenize.py).
    Each string is split into individual byte-symbol *characters* to form
    the initial word tuple.

    Example
    -------
    pre_tokenized_doc = ["Hello", "Ġworld"]
    word_vocab entry : ("H","e","l","l","o") → freq
                       ("Ġ","w","o","r","l","d") → freq
    """
    vocab: Counter[Tuple[str, ...]] = Counter()
    for doc_tokens in pre_tokenized_docs:
        for token in doc_tokens:
            if token:
                # Each character in the byte-symbol string is one symbol
                vocab[tuple(token)] += 1
    return dict(vocab)


# ---------------------------------------------------------------------------
# Pair statistics — initial build
# ---------------------------------------------------------------------------

def _compute_pair_stats(
    vocab: Dict[Tuple[str, ...], int],
) -> Tuple[Counter[Tuple[str, str]], Dict[Tuple[str, str], Set[Tuple[str, ...]]]]:
    """
    Build pair_stats and pair_index from scratch.

    Returns
    -------
    pair_stats  : Counter mapping (sym_a, sym_b) → total frequency
    pair_index  : dict mapping (sym_a, sym_b) → set of word tuples containing it
    """
    pair_stats: Counter[Tuple[str, str]] = Counter()
    pair_index: Dict[Tuple[str, str], Set[Tuple[str, ...]]] = defaultdict(set)

    for word, freq in vocab.items():
        if len(word) < 2:
            continue
        for a, b in zip(word, word[1:]):
            pair_stats[(a, b)] += freq
            pair_index[(a, b)].add(word)

    return pair_stats, pair_index


# ---------------------------------------------------------------------------
# Incremental merge step
# ---------------------------------------------------------------------------

def _apply_merge(
    best_pair: Tuple[str, str],
    vocab: Dict[Tuple[str, ...], int],
    pair_stats: Counter[Tuple[str, str]],
    pair_index: Dict[Tuple[str, str], Set[Tuple[str, ...]]],
) -> None:
    """
    Merge *best_pair* across the vocabulary IN PLACE.

    Algorithm
    ---------
    For each word that contains best_pair (found via pair_index):
      1. Build the new merged word tuple.
      2. Subtract old bigram counts from pair_stats / pair_index.
      3. Add new bigram counts.
      4. Replace the old word key in vocab.

    This is O(|affected_words| × avg_word_length) — typically << O(|vocab|).
    """
    a, b = best_pair
    merged = a + b
    affected_words = list(pair_index.get(best_pair, set()))

    for old_word in affected_words:
        freq = vocab.get(old_word)
        if freq is None:
            continue  # already replaced in a previous iteration of this loop

        # --- Build new word -------------------------------------------------
        new_word_list: List[str] = []
        i = 0
        while i < len(old_word):
            if i < len(old_word) - 1 and old_word[i] == a and old_word[i + 1] == b:
                new_word_list.append(merged)
                i += 2
            else:
                new_word_list.append(old_word[i])
                i += 1
        new_word = tuple(new_word_list)

        # --- Update vocab ---------------------------------------------------
        del vocab[old_word]
        vocab[new_word] = vocab.get(new_word, 0) + freq

        # --- Patch pair_stats and pair_index (subtract old bigrams) ---------
        for x, y in zip(old_word, old_word[1:]):
            pair_stats[(x, y)] -= freq
            if pair_stats[(x, y)] <= 0:
                del pair_stats[(x, y)]
            pair_index[(x, y)].discard(old_word)
            if not pair_index[(x, y)]:
                del pair_index[(x, y)]

        # --- Patch pair_stats and pair_index (add new bigrams) --------------
        for x, y in zip(new_word, new_word[1:]):
            pair_stats[(x, y)] += freq
            pair_index[(x, y)].add(new_word)

    # Remove the merged pair itself from the index (it no longer exists)
    pair_index.pop(best_pair, None)
    pair_stats.pop(best_pair, None)


# ---------------------------------------------------------------------------
# Vocabulary ID assignment
# ---------------------------------------------------------------------------

def build_token_to_id(
    learned_tokens: Iterable[str],
    special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    *,
    control_tokens: Sequence[str] = (),
    base_symbols: Sequence[str] | None = None,
) -> Dict[str, int]:
    """
    Build a deterministic token → id mapping.

    ID assignment order
    -------------------
    0..N-1   : special tokens (in order given)
    N..N+255 : all 256 base byte symbols (guarantees full byte coverage)
    N+256..  : learned merge tokens, sorted by descending frequency then
               lexicographic order for reproducibility

    The 256-byte guarantee means the tokenizer can ALWAYS encode any input —
    even byte values absent from the training corpus fall back to their
    single-byte token.
    """
    token_to_id: Dict[str, int] = {}

    # 1. Special tokens
    for tok in special_tokens:
        if tok not in token_to_id:
            token_to_id[tok] = len(token_to_id)

    for tok in control_tokens:
        if tok not in token_to_id:
            token_to_id[tok] = len(token_to_id)

    # 2. Base symbols for the active representation (unconditional)
    for sym in base_symbols or _ALL_BYTE_SYMBOLS:
        if sym not in token_to_id:
            token_to_id[sym] = len(token_to_id)

    # 3. Learned merge tokens
    for tok in learned_tokens:
        if tok not in token_to_id:
            token_to_id[tok] = len(token_to_id)

    return token_to_id


# ---------------------------------------------------------------------------
# Model dataclass
# ---------------------------------------------------------------------------

@dataclass
class ByteLevelBPEModel:
    """
    Trained byte-level BPE model.

    Attributes
    ----------
    merges      : Ordered list of merge rules (applied in this order).
    merge_ranks : Dict mapping pair → rank (index in merges list).
    token_to_id : Full vocabulary mapping token_string → integer id.
    special_tokens : Tuple of special token strings.
    """

    merges: List[Tuple[str, str]]
    merge_ranks: Dict[Tuple[str, str], int]
    token_to_id: Dict[str, int]
    special_tokens: Tuple[str, ...] = field(default=DEFAULT_SPECIAL_TOKENS)
    control_tokens: Tuple[str, ...] = field(default=())
    representation: str = "byte"

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def id_to_token(self) -> Dict[int, str]:
        return {idx: tok for tok, idx in self.token_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS_TOKEN]

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def encode_token(self, byte_symbol_str: str) -> List[str]:
        """
        Apply BPE merges to a single byte-symbol string.

        Input is the output of pretokenize._to_byte_symbols() — a string
        where each character represents one byte.  Returns a list of BPE
        subword pieces.
        """
        if not byte_symbol_str:
            return []

        symbols: List[str] = list(byte_symbol_str)

        while len(symbols) > 1:
            # Find the highest-priority (lowest rank) mergeable pair
            best_rank: int | None = None
            best_idx: int = -1
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_idx = i

            if best_idx == -1:
                break  # no more mergeable pairs

            # Apply the merge at best_idx
            symbols[best_idx] = symbols[best_idx] + symbols[best_idx + 1]
            del symbols[best_idx + 1]

        return symbols

    def encode(self, pre_tokens: List[str]) -> List[str]:
        """Encode a list of byte-symbol pre-tokens to BPE pieces."""
        pieces: List[str] = []
        for tok in pre_tokens:
            pieces.extend(self.encode_token(tok))
        return pieces

    def tokens_to_ids(self, tokens: List[str]) -> List[int]:
        unk = self.unk_id
        return [self.token_to_id.get(t, unk) for t in tokens]

    def encode_to_ids(self, pre_tokens: List[str]) -> List[int]:
        return self.tokens_to_ids(self.encode(pre_tokens))


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def train_bpe(
    pre_tokenized_docs: Iterable[List[str]],
    *,
    num_merges: int = 32000,
    min_frequency: int = 2,
    special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
    control_tokens: Sequence[str] = (),
    base_symbols: Sequence[str] | None = None,
    representation: str = "byte",
    log_every: int = 1000,
) -> ByteLevelBPEModel:
    """
    Train byte-level BPE and return a ``ByteLevelBPEModel``.

    Parameters
    ----------
    pre_tokenized_docs:
        Iterable of documents, each already split into byte-symbol strings
        by ``pretokenize.pre_tokenize()``.
    num_merges:
        Maximum number of merge rules to learn.
    min_frequency:
        Stop merging when the best pair appears fewer than this many times.
    special_tokens:
        Special tokens prepended to the vocabulary with the lowest IDs.
    log_every:
        Log progress every N merges.

    Returns
    -------
    A fully trained ByteLevelBPEModel ready for encoding and decoding.
    """
    logger.info("Building word vocabulary from corpus...")
    vocab = build_word_vocab(pre_tokenized_docs)
    logger.info("Unique word types in vocab: %d", len(vocab))

    logger.info("Computing initial pair statistics...")
    pair_stats, pair_index = _compute_pair_stats(vocab)

    merges: List[Tuple[str, str]] = []

    for step in range(num_merges):
        if not pair_stats:
            logger.info("No more pairs to merge at step %d.", step)
            break

        # Best pair = highest frequency; ties broken lexicographically
        best_pair, best_freq = max(
            pair_stats.items(), key=lambda kv: (kv[1], kv[0])
        )

        if best_freq < min_frequency:
            logger.info(
                "Best frequency %d < min_frequency %d at step %d. Stopping.",
                best_freq, min_frequency, step,
            )
            break

        if step % log_every == 0:
            logger.info(
                "Step %5d | merging %r + %r (freq=%d) | vocab_types=%d",
                step, best_pair[0], best_pair[1], best_freq, len(vocab),
            )

        _apply_merge(best_pair, vocab, pair_stats, pair_index)
        merges.append(best_pair)

    logger.info("Training complete. %d merges learned.", len(merges))

    # --- Build final token → id mapping ------------------------------------
    # Collect tokens in two passes for a clean ordering:
    #   Pass 1: all tokens that appear in the post-merge word vocab (by descending
    #           frequency so common tokens get lower IDs after the byte-seed block)
    #   Pass 2: any merge result tokens not seen in the corpus (edge case)

    # Count token frequencies across the final vocab
    from collections import Counter as _Counter
    token_counts: _Counter[str] = _Counter()
    for word, freq in vocab.items():
        for sym in word:
            token_counts[sym] += freq

    # Sort by descending frequency, then lexicographic for ties
    freq_sorted: List[str] = [
        tok for tok, _ in sorted(token_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    # Also include any merge-result tokens not already present (can happen if a
    # merged symbol was further merged and disappears from the leaf-level vocab)
    merge_results: List[str] = [a + b for a, b in merges]
    seen_tokens: set[str] = set(freq_sorted)
    extra_merge_tokens: List[str] = [t for t in merge_results if t not in seen_tokens]

    unique_learned: List[str] = freq_sorted + extra_merge_tokens

    token_to_id = build_token_to_id(
        unique_learned,
        special_tokens=special_tokens,
        control_tokens=control_tokens,
        base_symbols=base_symbols,
    )
    merge_ranks = {pair: rank for rank, pair in enumerate(merges)}

    return ByteLevelBPEModel(
        merges=merges,
        merge_ranks=merge_ranks,
        token_to_id=token_to_id,
        special_tokens=tuple(special_tokens),
        control_tokens=tuple(control_tokens),
        representation=representation,
    )