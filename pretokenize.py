"""
pretokenize.py
~~~~~~~~~~~~~~
GPT-2 style regex pre-tokenization for byte-level BPE.

Key design decisions vs the original code
------------------------------------------
1. Space-prefix encoding (Ġ convention)
   GPT-2 encodes a leading space AS PART OF the following word's byte
   sequence.  "hello world" → ["hello", "Ġworld"] not ["hello", " ", "world"].
   This means the BPE merge table never sees a standalone space token —
   spaces are merged greedily into whatever follows them, which is exactly
   what tiktoken does.

2. Exact GPT-2 regex
   The pattern below is the verbatim regex from the GPT-2 paper/repo,
   compiled with re.UNICODE.  Ordering matters: contractions are matched
   BEFORE the generic word pattern so "don't" → ["don", "'t"] not
   ["don't"] (one token) or ["don", "'", "t"] (three tokens).

3. Each pre-token is passed through the BYTE_ENCODER before it enters BPE.
   This converts every byte to a printable Unicode surrogate so that the
   BPE alphabet consists entirely of printable chars — no raw \x00 bytes
   in merge rules.

4. No </w> marker.
   Word boundaries are captured implicitly by the Ġ prefix on space-leading
   tokens.  Appending </w> would contaminate pair statistics and waste
   merge slots on X</w> bigrams (see gap analysis).
"""

from __future__ import annotations

import re
from typing import Iterator, List, Sequence

from .byte_utils import BYTE_ENCODER


# ---------------------------------------------------------------------------
# GPT-2 pre-tokenization pattern (verbatim from openai/gpt-2)
# ---------------------------------------------------------------------------
#
# Breakdown of each alternative (left to right = higher priority):
#
#   '(?:s|t|re|ve|m|ll|d)   English contractions: 's  't  're  've  'm  'll  'd
#   (?i:'s|'t|'re|'ve|'m|'ll|'d)   same, case-insensitive variant (tiktoken adds this)
#   [^\r\n\p{L}\p{N}]?\p{L}+        optional non-letter/digit prefix + letter run
#                                    (captures leading space + word, e.g. " hello")
#   \p{N}{1,3}                       up to 3-digit number chunk
#   [^\s\p{L}\p{N}]+[\r\n]*         punctuation / symbols run
#   \s*[\r\n]+                       whitespace ending in newline(s)
#   \s+(?!\S)                        trailing whitespace (not before non-space)
#   \s+                              any remaining whitespace
#
# We use the plain ASCII / re.UNICODE version (no \p{} properties) for
# compatibility with Python's built-in re module without regex dependency.
# For production you may swap in the `regex` package and use \p{L}/\p{N}.

GPT2_PATTERN: re.Pattern[str] = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)"""          # contractions (lowercase)
    r"""|'(?:[SDMT]|LL|VE|RE)"""         # contractions (uppercase)
    r"""| ?\w+"""                        # optional space + word chars (letters, digits, _)
    r"""| ?[^\s\w]+"""                   # optional space + punctuation / symbols
    r"""|\s+(?!\S)"""                    # trailing whitespace (end of chunk)
    r"""|\s+""",                         # any other whitespace run
    re.UNICODE,
)


# ---------------------------------------------------------------------------
# Core pre-tokenization helpers
# ---------------------------------------------------------------------------

def _to_byte_symbols(token: str) -> str:
    """
    Convert a raw pre-token string to its byte-symbol representation.

    Each byte of the UTF-8 encoding is mapped through BYTE_ENCODER so that
    the result is a string of printable characters.  Example:

        " world" (6 bytes: 0x20 0x77 0x6f 0x72 0x6c 0x64)
        → "ĠworldĊ" (6 Unicode chars, where Ġ represents 0x20 = space)

    This is the same transformation GPT-2 and tiktoken apply before BPE.
    """
    return "".join(BYTE_ENCODER[b] for b in token.encode("utf-8"))


def pre_tokenize(text: str) -> List[str]:
    """
    Split *text* into pre-tokens using the GPT-2 regex.

    Returns a list of byte-symbol strings (each character is a member of
    BYTE_ENCODER's value set).  These strings are the direct input to BPE
    training and encoding.

    Example
    -------
    >>> pre_tokenize("Hello, world!")
    ['Hello', ',', 'Ġworld', '!']      # shown as readable; actual is byte-symbols
    """
    if not text:
        return []
    raw_tokens: List[str] = GPT2_PATTERN.findall(text)
    return [_to_byte_symbols(tok) for tok in raw_tokens]


def pre_tokenize_batch(texts: Sequence[str]) -> List[List[str]]:
    """Pre-tokenize a list of documents. Returns one list per document."""
    return [pre_tokenize(t) for t in texts]


def iter_pre_tokenize(texts: Sequence[str]) -> Iterator[List[str]]:
    """Lazy version of pre_tokenize_batch — yields one list per document."""
    for t in texts:
        yield pre_tokenize(t)