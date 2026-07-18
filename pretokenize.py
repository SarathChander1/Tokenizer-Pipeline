"""
pretokenize.py
~~~~~~~~~~~~~~
GPT-2 style regex pre-tokenization for byte-level BPE.

This module keeps the preprocessing pipeline aligned between training and
inference:

  normalized text -> regex pre-tokens -> UTF-8 bytes -> printable byte symbols

Key design decisions
--------------------
1. Space-prefix encoding (Ġ convention)
    GPT-2 treats a leading space as part of the following token's byte
    sequence.  "hello world" becomes ["hello", "Ġworld"] rather than
    ["hello", " ", "world"].  The merge table therefore learns space-prefixed
    chunks instead of standalone space tokens.

2. GPT-2 regex, with a safe fallback
    When the third-party ``regex`` package is available, we use the standard
    GPT-2 pattern with Unicode properties.  If it is not installed, we fall
    back to a close approximation that still works with Python's built-in
    ``re`` module.

3. Byte-symbol conversion
    Each pre-token is encoded to UTF-8 and every byte is mapped to a printable
    Unicode surrogate before BPE sees it.  That keeps the BPE alphabet fully
    reversible and human-readable.

4. No </w> marker
    Word boundaries are captured implicitly by the space-prefix convention.
    Adding an explicit end-of-word marker would make the training vocabulary
    noisier and waste merge capacity.
"""

from __future__ import annotations

from typing import Iterator, List, Sequence

try:  # Prefer the GPT-2-compatible regex engine when present.
    import regex as _re
except ImportError:  # pragma: no cover - fallback for minimal environments
    import re as _re

from .byte_utils import BYTE_ENCODER
from .bit_utils import text_to_bit_symbols


# ---------------------------------------------------------------------------
# GPT-2 pre-tokenization pattern
# ---------------------------------------------------------------------------
#
# Breakdown of each alternative (left to right = higher priority):
#
#   's|'t|'re|'ve|'m|'ll|'d        English contractions
#   ?\p{L}+                        optional space + letter run
#   ?\p{N}+                        optional space + number run
#   ?[^\s\p{L}\p{N}]+             optional space + punctuation / symbols
#   \s+(?!\S)                      trailing whitespace (not before non-space)
#   \s+                             any remaining whitespace
#
# The ``regex`` engine understands \p{L}/\p{N}.  If it is unavailable we
# use a close fallback that relies on ``\w`` and ``\W``.

if _re.__name__ == "regex":
    GPT2_PATTERN = _re.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
        _re.UNICODE,
    )
else:
    GPT2_PATTERN = _re.compile(
        r"""'(?:[sdmt]|ll|ve|re)| ?\w+| ?[^\s\w]+|\s+(?!\S)|\s+""",
        _re.UNICODE,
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
        → "Ġworld" (6 Unicode chars, where Ġ represents 0x20 = space)

    This is the same transformation GPT-2 and tiktoken apply before BPE.
    """
    return "".join(BYTE_ENCODER[b] for b in token.encode("utf-8"))


def pre_tokenize(text: str, *, representation: str = "byte") -> List[str]:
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

    if representation == "byte":
        return [_to_byte_symbols(tok) for tok in raw_tokens]

    if representation == "bit":
        return ["".join(text_to_bit_symbols(tok)) for tok in raw_tokens]

    raise ValueError("representation must be either 'byte' or 'bit'")


def pre_tokenize_batch(texts: Sequence[str], *, representation: str = "byte") -> List[List[str]]:
    """Pre-tokenize a list of documents. Returns one list per document."""
    return [pre_tokenize(t, representation=representation) for t in texts]


def iter_pre_tokenize(texts: Sequence[str], *, representation: str = "byte") -> Iterator[List[str]]:
    """Lazy version of pre_tokenize_batch — yields one list per document."""
    for t in texts:
        yield pre_tokenize(t, representation=representation)