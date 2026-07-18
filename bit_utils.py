"""
bit_utils.py
~~~~~~~~~~~~
Bit-level UTF-8 re-encoding helpers for the experimental tokenizer variant.

This module implements a lossless stream representation inspired by the
"Bit-level BPE: Below the byte boundary" paper.

Design goals
------------
* Keep the transformation reversible.
* Compress repeated UTF-8 prefixes for 3-byte characters.
* Preserve a fallback path for non-3-byte UTF-8 so the encoder can handle
  arbitrary Unicode text.
* Represent every symbol as a single Unicode character so the existing BPE
  training code can operate on it unchanged.

Stream format
-------------
* 3-byte UTF-8 characters are encoded as:
    [prefix token] [9-bit symbol] [9-bit symbol]
  The prefix token is emitted only when the 6-bit prefix changes.

* All other UTF-8 character lengths are encoded as:
    [raw-length marker] [raw-byte-symbol] ...

The decoder reconstructs UTF-8 bytes by reading the prefix state and the raw
length markers.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence


# ---------------------------------------------------------------------------
# Symbol tables
# ---------------------------------------------------------------------------

_BASE = 0xE000
_BIT_SYMBOLS: Dict[int, str] = {value: chr(_BASE + value) for value in range(512)}
_BIT_DECODER: Dict[str, int] = {symbol: value for value, symbol in _BIT_SYMBOLS.items()}

# Prefix tokens for the 6-bit UTF-8 high-byte prefixes used by the paper's
# CJK-focused experiments.  UTF-8 3-byte sequences begin with 0xE0..0xEF,
# whose top six bits occupy the range 56..59.
_PREFIX_BASE = 0xE200
PREFIX_VALUES: Dict[int, str] = {value: chr(_PREFIX_BASE + (value - 56)) for value in range(56, 60)}
PREFIX_DECODER: Dict[str, int] = {symbol: value for value, symbol in PREFIX_VALUES.items()}

# Raw fallback markers for 1-, 2-, 3- (non-CJK), and 4-byte UTF-8 sequences.
_RAW_BASE = 0xE210
RAW_MARKERS: Dict[int, str] = {length: chr(_RAW_BASE + (length - 1)) for length in range(1, 5)}
RAW_DECODER: Dict[str, int] = {symbol: length for length, symbol in RAW_MARKERS.items()}


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------

def _three_byte_to_symbols(raw: bytes, current_prefix: int | None) -> tuple[List[str], int]:
    """Encode a 3-byte UTF-8 sequence into 6/9/9-bit symbols."""
    prefix_value = raw[0] >> 2
    output: List[str] = []

    if prefix_value != current_prefix:
        prefix_symbol = PREFIX_VALUES.get(prefix_value)
        if prefix_symbol is None:
            raise ValueError(f"Unsupported UTF-8 prefix value: {prefix_value}")
        output.append(prefix_symbol)
        current_prefix = prefix_value

    packed_a = ((raw[0] & 0x03) << 7) | (raw[1] >> 1)
    packed_b = ((raw[1] & 0x01) << 8) | raw[2]
    output.append(_BIT_SYMBOLS[packed_a])
    output.append(_BIT_SYMBOLS[packed_b])
    return output, current_prefix


def _raw_bytes_to_symbols(raw: bytes) -> List[str]:
    """Encode a non-3-byte UTF-8 sequence using a raw-byte fallback."""
    marker = RAW_MARKERS[len(raw)]
    return [marker, *(_BIT_SYMBOLS[b] for b in raw)]


def text_to_bit_symbols(text: str) -> List[str]:
    """Convert text into a lossless stream of bit-level symbols."""
    output: List[str] = []
    current_prefix: int | None = None

    for char in text:
        raw = char.encode("utf-8")
        if len(raw) == 3 and 0xE0 <= raw[0] <= 0xEF:
            symbols, current_prefix = _three_byte_to_symbols(raw, current_prefix)
            output.extend(symbols)
        else:
            current_prefix = None
            output.extend(_raw_bytes_to_symbols(raw))

    return output


# ---------------------------------------------------------------------------
# Decoding helpers
# ---------------------------------------------------------------------------

def symbols_to_text(symbols: Sequence[str], errors: str = "strict") -> str:
    """Decode a stream of bit-level symbols back into Unicode text."""
    raw_bytes = bytearray()
    index = 0
    current_prefix: int | None = None

    while index < len(symbols):
        symbol = symbols[index]

        if symbol in PREFIX_DECODER:
            current_prefix = PREFIX_DECODER[symbol]
            index += 1
            continue

        if symbol in RAW_DECODER:
            length = RAW_DECODER[symbol]
            if index + length >= len(symbols):
                raise ValueError("Truncated raw-byte fallback sequence")
            for offset in range(1, length + 1):
                raw_bytes.append(_BIT_DECODER[symbols[index + offset]])
            index += length + 1
            current_prefix = None
            continue

        if current_prefix is None:
            raise ValueError(
                "Bit-level stream is missing a prefix token before packed symbols"
            )

        if index + 1 >= len(symbols):
            raise ValueError("Truncated packed 9-bit symbol pair")

        packed_a = _BIT_DECODER[symbol]
        packed_b = _BIT_DECODER[symbols[index + 1]]

        byte_one = (current_prefix << 2) | (packed_a >> 7)
        byte_two = ((packed_a & 0x7F) << 1) | (packed_b >> 8)
        byte_three = packed_b & 0xFF

        raw_bytes.extend([byte_one, byte_two, byte_three])
        index += 2

    return raw_bytes.decode("utf-8", errors=errors)


def bit_symbol_inventory() -> List[str]:
    """Return the full symbol inventory required by the bit-level variant."""
    return [
        *(_BIT_SYMBOLS[value] for value in range(512)),
        *PREFIX_VALUES.values(),
        *RAW_MARKERS.values(),
    ]
