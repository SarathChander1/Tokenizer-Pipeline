"""
tokenizer.py
~~~~~~~~~~~~
High-level Tokenizer class that wires the full pipeline:

    raw text
        ↓  normalize.py      (Unicode NFC, strip control chars)
        ↓  pretokenize.py    (GPT-2 regex → byte-symbol strings)
        ↓  bpe_train.py      (BPE merge rules → subword pieces)
        ↓  decode.py         (ids → byte symbols → UTF-8 text)

Typical usage
-------------
    from tokenizer.tokenizer import Tokenizer

    # Train
    tok = Tokenizer.train(document_stream, num_merges=32_000)
    tok.save("my_tokenizer.json")

    # Load and use
    tok = Tokenizer.load("my_tokenizer.json")
    ids  = tok.encode("Hello, world!")
    text = tok.decode(ids)
    assert text == "Hello, world!"
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from .normalize import Normalizer
from .pretokenize import pre_tokenize
from .bpe_train import ByteLevelBPEModel, train_bpe, DEFAULT_SPECIAL_TOKENS
from .decode import decode as _decode
from .bit_utils import bit_symbol_inventory, PREFIX_VALUES, RAW_MARKERS
from .serialize import save_model, load_model


class Tokenizer:
    """
    Full byte-level BPE tokenizer.

    Parameters
    ----------
    model:
        Trained ``ByteLevelBPEModel``.
    normalizer:
        ``Normalizer`` instance used before pre-tokenization.
        Defaults to NFC + control-char stripping + whitespace collapsing.
    """

    def __init__(
        self,
        model: ByteLevelBPEModel,
        normalizer: Optional[Normalizer] = None,
    ) -> None:
        self.model = model
        self.normalizer = normalizer or Normalizer()

    @property
    def representation(self) -> str:
        return self.model.representation

    def _pretokenize(self, text: str) -> List[str]:
        """Normalize *text* and convert it to byte-symbol pre-tokens."""
        return pre_tokenize(self.normalizer(text), representation=self.representation)

    # ------------------------------------------------------------------
    # Vocabulary properties
    # ------------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return self.model.vocab_size

    @property
    def token_to_id(self) -> Dict[str, int]:
        return self.model.token_to_id

    # ------------------------------------------------------------------
    # Core encode / decode
    # ------------------------------------------------------------------

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
    ) -> List[int]:
        """
        Encode *text* to a list of integer token ids.

        Parameters
        ----------
        text:
            Raw input string (any Unicode).
        add_special_tokens:
            If True, prepend BOS id and append EOS id.

        Returns
        -------
        List of integer token ids.
        """
        # 1. Normalize + pre-tokenize using the same path as training
        pre_tokens = self._pretokenize(text)

        # 2. BPE encode → subword piece strings
        pieces = self.model.encode(pre_tokens)

        # 3. Map pieces → integer ids
        ids = self.model.tokens_to_ids(pieces)

        # 5. Optionally wrap with special tokens
        if add_special_tokens:
            ids = [self.model.bos_id] + ids + [self.model.eos_id]

        return ids

    def decode(
        self,
        ids: Sequence[int],
        *,
        skip_special_tokens: bool = True,
        errors: str = "replace",
    ) -> str:
        """
        Decode a list of token ids back to a Unicode string.

        Parameters
        ----------
        ids:
            Integer ids from ``encode()``.
        skip_special_tokens:
            Drop <pad>, <unk>, <bos>, <eos> tokens. Default True.
        errors:
            UTF-8 decode error handler: "strict", "replace", or "ignore".
            Use "strict" in round-trip tests to catch bugs early.
        """
        return _decode(
            ids,
            self.model,
            skip_special_tokens=skip_special_tokens,
            errors=errors,
        )

    def encode_batch(self, texts: Sequence[str]) -> List[List[int]]:
        """Encode a list of strings. Returns one id list per input."""
        return [self.encode(t) for t in texts]

    def decode_batch(self, batch: Sequence[Sequence[int]]) -> List[str]:
        """Decode a list of id sequences. Returns one string per input."""
        return [self.decode(ids) for ids in batch]

    # ------------------------------------------------------------------
    # Token-level helpers
    # ------------------------------------------------------------------

    def tokenize(self, text: str) -> List[str]:
        """Return subword piece strings (not ids) for *text*."""
        return self.model.encode(self._pretokenize(text))

    def convert_tokens_to_ids(self, tokens: List[str]) -> List[int]:
        return self.model.tokens_to_ids(tokens)

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> List[str]:
        id_to_token = self.model.id_to_token
        return [id_to_token.get(i, self.model.token_to_id.get("<unk>", "")) for i in ids]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Union[str, Path]) -> None:
        """Save the trained model to *path* as JSON."""
        save_model(self.model, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Tokenizer":
        """Load a tokenizer previously saved with :meth:`save`."""
        model = load_model(path)
        return cls(model)

    # ------------------------------------------------------------------
    # Training factory
    # ------------------------------------------------------------------

    @classmethod
    def train(
        cls,
        document_stream: Iterable[str],
        *,
        num_merges: int = 32_000,
        min_frequency: int = 2,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        normalizer: Optional[Normalizer] = None,
        representation: str = "byte",
        log_every: int = 1000,
    ) -> "Tokenizer":
        """
        Train a tokenizer from a stream of raw text documents.

        Parameters
        ----------
        document_stream:
            Iterable of raw text strings (e.g. from ``dataset.build_document_stream()``).
        num_merges:
            Number of BPE merge rules to learn.  32 k gives GPT-2 comparable
            vocabulary size when combined with 256 base byte tokens + specials.
        min_frequency:
            Stop when the best pair appears fewer than this many times.
        special_tokens:
            Prepended to the vocabulary with the lowest ids.
        normalizer:
            Optional custom normalizer. Defaults to standard NFC normalizer.
        log_every:
            Log merge progress every N steps.

        Returns
        -------
        Trained ``Tokenizer`` instance.
        """
        _normalizer = normalizer or Normalizer()
        base_symbols = None
        _special_tokens = tuple(special_tokens)
        _control_tokens: Tuple[str, ...] = ()

        if representation == "bit":
            base_symbols = bit_symbol_inventory()
            _control_tokens = tuple(PREFIX_VALUES.values()) + tuple(RAW_MARKERS.values())

        def _pipeline() -> Iterator[List[str]]:
            for doc in document_stream:
                normed = _normalizer(doc)
                if normed:
                    yield pre_tokenize(normed, representation=representation)

        model = train_bpe(
            _pipeline(),
            num_merges=num_merges,
            min_frequency=min_frequency,
            special_tokens=_special_tokens,
            control_tokens=_control_tokens,
            base_symbols=base_symbols,
            representation=representation,
            log_every=log_every,
        )
        return cls(model, normalizer=_normalizer)

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Tokenizer(vocab_size={self.vocab_size}, "
            f"merges={len(self.model.merges)})"
        )