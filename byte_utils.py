"""
byte_utils.py
~~~~~~~~~~~~~
GPT-2 byte ↔ Unicode symbol tables, shared by pretokenize and bpe_train.

Why this mapping exists
-----------------------
BPE operates on strings.  Raw bytes (0x00–0xFF) include many non-printable
values that are hard to inspect, log, and embed in merge rule files.  GPT-2
maps all 256 byte values to printable Unicode code points so that every
token in the vocabulary is human-readable.

The mapping is a bijection:
  * Bytes 33–126 (visible ASCII) and 161–172, 174–255 (Latin-1 printable)
    map to themselves.
  * The remaining 68 bytes (including NUL, space, DEL, C1 controls) map
    to Unicode code points starting at U+0100.

The most visible side effect: ASCII space (0x20) maps to Ġ (U+0120).
This is the "Ġ prefix" convention you see in GPT-2 vocabulary dumps.

References
----------
  https://github.com/openai/gpt-2/blob/master/src/encoder.py  (bytes_to_unicode)
"""

from __future__ import annotations

from typing import Dict


def _build_byte_encoder() -> Dict[int, str]:
    """Return the GPT-2 byte → Unicode-char map (256 entries, bijective)."""
    # Bytes that already have a visible, non-control Unicode glyph
    passthrough: list[int] = (
        list(range(ord("!"), ord("~") + 1))     # 33–126  visible ASCII
        + list(range(ord("¡"), ord("¬") + 1))   # 161–172 Latin-1 printable
        + list(range(ord("®"), 256))             # 174–255 Latin-1 printable cont.
    )
    chars = passthrough.copy()

    # Map the 68 remaining bytes to U+0100 onward
    offset = 0
    for byte in range(256):
        if byte not in passthrough:
            passthrough.append(byte)
            chars.append(256 + offset)
            offset += 1

    return {byte: chr(ch) for byte, ch in zip(passthrough, chars)}


#: byte value (int) → printable Unicode character (str, len==1)
BYTE_ENCODER: Dict[int, str] = _build_byte_encoder()

#: printable Unicode character (str, len==1) → byte value (int)
BYTE_DECODER: Dict[str, int] = {ch: byte for byte, ch in BYTE_ENCODER.items()}


def bytes_to_symbols(raw: bytes) -> str:
    """Convert a raw byte string to its byte-symbol representation."""
    return "".join(BYTE_ENCODER[b] for b in raw)


def symbols_to_bytes(symbols: str) -> bytes:
    """
    Convert a byte-symbol string back to raw bytes.

    Raises KeyError if *symbols* contains characters not in BYTE_DECODER.
    """
    return bytes(BYTE_DECODER[ch] for ch in symbols)


def symbols_to_text(symbols: str, errors: str = "replace") -> str:
    """
    Decode a byte-symbol string back to a Unicode string.

    Parameters
    ----------
    symbols:
        String whose characters all belong to BYTE_DECODER's key set.
    errors:
        Error handler passed to bytes.decode().  "replace" (default) is safe
        for display; use "strict" when verifying round-trips.
    """
    raw = symbols_to_bytes(symbols)
    return raw.decode("utf-8", errors=errors)