"""
decode.py
~~~~~~~~~
Decoding layer for byte-level BPE — converts token ids back to text.

Why decoding is non-trivial for byte-level BPE
------------------------------------------------
Each BPE token is a *string of byte-symbols* (characters in BYTE_ENCODER's
value set).  To recover the original text you must:

  1. Look up each id in id_to_token  →  byte-symbol string
  2. Concatenate all byte-symbol strings into one long symbol sequence
  3. Map each symbol through BYTE_DECODER  →  raw byte
  4. Decode the raw bytes as UTF-8

The concatenation step is critical: a single UTF-8 codepoint (e.g. "é",
2 bytes) might be split across two BPE tokens.  You MUST join all tokens
first and then decode as bytes — decoding each token individually will
produce garbled output for multi-byte characters.

Round-trip guarantee
---------------------
For any input text t:
    ids = encode(normalize(t))        # encode pipeline
    recovered = decode(ids)           # this module
    assert recovered == normalize(t)  # should hold for all well-formed UTF-8

The decode() function in this module adds a ``errors`` parameter:
  "strict"  — raise on bad UTF-8 (use for round-trip tests)
  "replace" — substitute U+FFFD (use for display)
  "ignore"  — drop bad bytes (use for lossy downstream processing)
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

from .byte_utils import BYTE_DECODER, symbols_to_text
from .bit_utils import symbols_to_text as bit_symbols_to_text
from .bpe_train import ByteLevelBPEModel


# ---------------------------------------------------------------------------
# Core decode functions
# ---------------------------------------------------------------------------

def ids_to_tokens(ids: Sequence[int], id_to_token: Dict[int, str]) -> List[str]:
    """Map integer ids back to token strings, skipping unknown ids."""
    result: List[str] = []
    for i in ids:
        tok = id_to_token.get(i)
        if tok is not None:
            result.append(tok)
    return result


def tokens_to_text(tokens: Sequence[str], errors: str = "replace") -> str:
    """
    Convert a sequence of BPE token strings back to a Unicode string.

    Parameters
    ----------
    tokens:
        Each token is a byte-symbol string (characters from BYTE_ENCODER).
        Special tokens (e.g. <pad>, <unk>) are silently skipped because
        their characters are not in BYTE_DECODER.
    errors:
        UTF-8 decode error handler: "strict", "replace", or "ignore".
    """
    # Concatenate all token strings, skipping special tokens whose characters
    # are not in BYTE_DECODER (e.g. '<', 'p', 'a', 'd', '>' would be
    # decoded as literal ASCII — we skip the whole special token instead)
    symbol_parts: List[str] = []
    for tok in tokens:
        # A special token contains '<' which maps to itself in BYTE_DECODER
        # (0x3C = 60 = '<').  We detect special tokens by the leading '<'.
        if tok.startswith("<") and tok.endswith(">"):
            continue
        symbol_parts.append(tok)

    combined = "".join(symbol_parts)

    # Map each symbol character → byte value, then decode UTF-8
    raw_bytes = bytes(BYTE_DECODER[ch] for ch in combined if ch in BYTE_DECODER)
    return raw_bytes.decode("utf-8", errors=errors)


def decode(
    ids: Sequence[int],
    model: ByteLevelBPEModel,
    *,
    skip_special_tokens: bool = True,
    errors: str = "replace",
) -> str:
    """
    Decode a sequence of token ids back to a Unicode string.

    Parameters
    ----------
    ids:
        Integer token ids produced by ``ByteLevelBPEModel.encode_to_ids()``.
    model:
        The trained model (provides id_to_token mapping).
    skip_special_tokens:
        If True (default), <pad>, <unk>, <bos>, <eos> are omitted from output.
    errors:
        UTF-8 error handler ("strict" for round-trip tests, "replace" for display).

    Returns
    -------
    Decoded Unicode string.
    """
    id_to_token = model.id_to_token
    tokens = ids_to_tokens(ids, id_to_token)

    if skip_special_tokens:
        special = set(model.special_tokens)
        tokens = [t for t in tokens if t not in special]

    if model.representation == "bit":
        symbols: List[str] = list("".join(tokens))
        return bit_symbols_to_text(symbols, errors=errors)

    return tokens_to_text(tokens, errors=errors)


# ---------------------------------------------------------------------------
# Attach decode() as a method on ByteLevelBPEModel at import time
# ---------------------------------------------------------------------------
# This is cleaner than monkey-patching: we provide a module-level function
# AND a bound method so callers can do either:
#   decode(ids, model)        # functional style
#   model.decode(ids)         # OO style

def _model_decode(
    self: ByteLevelBPEModel,
    ids: Sequence[int],
    *,
    skip_special_tokens: bool = True,
    errors: str = "replace",
) -> str:
    return decode(ids, self, skip_special_tokens=skip_special_tokens, errors=errors)


ByteLevelBPEModel.decode = _model_decode  # type: ignore[attr-defined]