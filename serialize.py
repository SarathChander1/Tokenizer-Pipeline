"""
serialize.py
~~~~~~~~~~~~
Save and load a trained ByteLevelBPEModel to/from JSON.

File format
-----------
{
  "version": "1.0",
  "special_tokens": ["<pad>", "<unk>", "<bos>", "<eos>"],
  "merges": [["Ġ", "the"], ["e", "r"], ...],       // ordered list of pairs
  "token_to_id": {"<pad>": 0, "<unk>": 1, ...}    // full vocabulary
}

The merge list is the canonical source of truth for merge_ranks — ranks are
reconstructed as the list index on load, so no separate rank dict is stored.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple, Union

from .bpe_train import ByteLevelBPEModel, DEFAULT_SPECIAL_TOKENS

_FORMAT_VERSION = "1.0"


def save_model(model: ByteLevelBPEModel, path: Union[str, Path]) -> None:
    """
    Serialise a trained model to *path* as UTF-8 JSON.

    Parameters
    ----------
    model:
        Trained ``ByteLevelBPEModel`` instance.
    path:
        Destination file path.  Parent directories must already exist.
    """
    payload = {
        "version": _FORMAT_VERSION,
        "special_tokens": list(model.special_tokens),
        "control_tokens": list(model.control_tokens),
        "merges": [list(pair) for pair in model.merges],
        "token_to_id": model.token_to_id,
        "representation": model.representation,
    }
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_model(path: Union[str, Path]) -> ByteLevelBPEModel:
    """
    Load a model previously saved with :func:`save_model`.

    Parameters
    ----------
    path:
        Path to a JSON model file.

    Returns
    -------
    ByteLevelBPEModel with merges, merge_ranks, and token_to_id populated.
    """
    payload: Dict = json.loads(Path(path).read_text(encoding="utf-8"))

    version = payload.get("version", "unknown")
    if version != _FORMAT_VERSION:
        import warnings
        warnings.warn(
            f"Model file version {version!r} != expected {_FORMAT_VERSION!r}. "
            "Loading anyway — fields may be missing.",
            UserWarning,
            stacklevel=2,
        )

    merges: List[Tuple[str, str]] = [tuple(pair) for pair in payload["merges"]]  # type: ignore
    merge_ranks = {pair: rank for rank, pair in enumerate(merges)}
    token_to_id = {str(k): int(v) for k, v in payload["token_to_id"].items()}
    special_tokens = tuple(payload.get("special_tokens", list(DEFAULT_SPECIAL_TOKENS)))
    control_tokens = tuple(payload.get("control_tokens", ()))
    representation = str(payload.get("representation", "byte"))

    return ByteLevelBPEModel(
        merges=merges,
        merge_ranks=merge_ranks,
        token_to_id=token_to_id,
        special_tokens=special_tokens,
        control_tokens=control_tokens,
        representation=representation,
    )