"""
normalize.py
~~~~~~~~~~~~
Unicode normalization for byte-level BPE.

Design contract
---------------
* NFC / NFKC / NFD / NFKD are all supported; default is NFC.
* Control characters (C0, C1, soft-hyphen, zero-width chars, BOM) are stripped.
* Optionally collapse whitespace, lowercase, or strip combining accents.
* The normalizer is STATELESS — call normalize() directly or instantiate
  Normalizer for repeated use with the same settings.

Why NFC (not NFKC)?
  NFKC is lossy: "ﬁ" (ligature) → "fi", "²" → "2".
  For a general-purpose tokenizer that must round-trip math and code we
  default to NFC which only canonicalises composition order without changing
  the visual meaning of characters. Pass unicode_form="NFKC" if you want
  GPT-2-compatible aggressive normalization.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import ClassVar


# ---------------------------------------------------------------------------
# Character class patterns
# ---------------------------------------------------------------------------

# C0 controls (0x00–0x1F) EXCEPT tab (0x09), LF (0x0A), CR (0x0D)
# C1 controls (0x7F–0x9F)
# Zero-width / BOM characters that silently corrupt tokenization
_CONTROL_RE: re.Pattern[str] = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"   # C0 (excl. \t \n \r) + C1
    r"\u200b-\u200d"                             # zero-width space / joiner / non-joiner
    r"\u2028\u2029"                              # line/paragraph separator
    r"\ufeff"                                    # BOM
    r"\uFFFD]"                                   # replacement character
)

# Runs of horizontal whitespace (not newlines — preserve paragraph structure)
_HSPACE_RE: re.Pattern[str] = re.compile(r"[^\S\r\n]+")

# Multiple consecutive blank lines → single blank line
_BLANK_LINES_RE: re.Pattern[str] = re.compile(r"\n{3,}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

VALID_UNICODE_FORMS = frozenset({"NFC", "NFKC", "NFD", "NFKD"})


@dataclass
class Normalizer:
    """
    Configurable text normalizer.

    Parameters
    ----------
    unicode_form:
        Unicode normalization form.  "NFC" (default) is safe for all text.
        "NFKC" matches GPT-2 but is lossy for subscripts / ligatures.
    lowercase:
        Fold to lowercase.  Off by default — casing carries semantic signal
        for code and proper nouns.
    remove_accents:
        Strip combining diacritics after NFD decomposition.  Useful for
        multilingual recall tasks; off by default.
    collapse_whitespace:
        Collapse runs of horizontal whitespace to a single space and
        compress 3+ blank lines to 2. Keeps newlines intact so code
        indentation and paragraph breaks survive.
    strip_control_chars:
        Remove invisible control / zero-width characters.  Almost always
        desirable; on by default.
    """

    unicode_form: str = "NFC"
    lowercase: bool = False
    remove_accents: bool = False
    collapse_whitespace: bool = True
    strip_control_chars: bool = True

    # Class-level constant — not a field
    _VALID_FORMS: ClassVar[frozenset[str]] = VALID_UNICODE_FORMS

    def __post_init__(self) -> None:
        if self.unicode_form not in self._VALID_FORMS:
            raise ValueError(
                f"unicode_form must be one of {sorted(self._VALID_FORMS)}, "
                f"got {self.unicode_form!r}"
            )

    # ------------------------------------------------------------------
    # Core method
    # ------------------------------------------------------------------

    def normalize(self, text: str) -> str:
        """Return a normalized copy of *text*."""
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text).__name__}")
        if not text:
            return text

        # 1. Unicode normalization (always first — may change byte boundaries)
        text = unicodedata.normalize(self.unicode_form, text)

        # 2. Strip combining accents (requires prior NFD-style decomposition)
        if self.remove_accents:
            # Re-decompose even if the form is NFC so we can strip marks
            decomposed = unicodedata.normalize("NFD", text)
            text = "".join(
                ch for ch in decomposed
                if unicodedata.category(ch) != "Mn"  # Mn = non-spacing mark
            )
            # Re-compose after stripping
            text = unicodedata.normalize("NFC", text)

        # 3. Strip invisible control characters
        if self.strip_control_chars:
            text = _CONTROL_RE.sub("", text)

        # 4. Lowercase
        if self.lowercase:
            text = text.lower()

        # 5. Whitespace normalisation
        if self.collapse_whitespace:
            text = _HSPACE_RE.sub(" ", text)
            text = _BLANK_LINES_RE.sub("\n\n", text)
            text = text.strip()

        return text

    def __call__(self, text: str) -> str:
        return self.normalize(text)


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

# Default normalizer instance — suitable for English + code + math
_DEFAULT = Normalizer(
    unicode_form="NFC",
    lowercase=False,
    remove_accents=False,
    collapse_whitespace=True,
    strip_control_chars=True,
)


def normalize(
    text: str,
    *,
    unicode_form: str = "NFC",
    lowercase: bool = False,
    remove_accents: bool = False,
    collapse_whitespace: bool = True,
    strip_control_chars: bool = True,
) -> str:
    """
    Normalize *text* with the given options.

    For repeated calls with the same settings, prefer instantiating a
    ``Normalizer`` object — it avoids re-checking arguments each call.
    """
    if (
        unicode_form == "NFC"
        and not lowercase
        and not remove_accents
        and collapse_whitespace
        and strip_control_chars
    ):
        # Fast path: reuse the shared default instance
        return _DEFAULT.normalize(text)

    return Normalizer(
        unicode_form=unicode_form,
        lowercase=lowercase,
        remove_accents=remove_accents,
        collapse_whitespace=collapse_whitespace,
        strip_control_chars=strip_control_chars,
    ).normalize(text)