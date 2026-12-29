"""Curated and expanded visual vocabularies with disk-cached text embeddings.

Supports three vocabulary tiers for embedding-based (CLIP / SigLIP 2) tag clouds:

- ``small``      – Built-in ~350 hand-curated everyday photography concepts
                   (:data:`takeout_rater.scoring.scorers.clip_vocab.CLIP_VOCAB_TERMS`).
- ``ram``        – ~4,585 curated visual tags from the Recognize Anything Model
                   (RAM), downloaded once into ``<app_dir>/cache/vocab/``.
- ``openimages`` – ~9,600+ human-readable visual classes from Google Open Images
                   V7, downloaded once into ``<app_dir>/cache/vocab/``.

Text embedding matrices for large vocabularies are cached on disk as float16
``.npy`` files keyed by ``(vocab, model_key, terms_sha8)`` so encoding runs once
per backbone and subsequent loads take only a few milliseconds.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from takeout_rater.config import get_model_cache_dir
from takeout_rater.scoring.scorers.clip_vocab import CLIP_VOCAB_TERMS

if TYPE_CHECKING:
    import numpy as np

_log = logging.getLogger(__name__)
_LOCK = threading.Lock()

VOCAB_LABELS: dict[str, str] = {
    "small": "Small (built-in ~350 terms)",
    "ram": "RAM (~4,500 visual tags)",
    "openimages": "OpenImages V7 (~9,600 classes)",
}

_RAM_URLS: tuple[str, ...] = (
    "https://raw.githubusercontent.com/xinyu1205/recognize-anything/main/ram/data/ram_tag_list.txt",
    "https://huggingface.co/spaces/xinyu1205/recognize-anything/raw/main/ram_tag_list.txt",
)

_OPENIMAGES_URLS: tuple[str, ...] = (
    "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv",
    "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv",
)


def _vocab_cache_dir() -> Path:
    d = get_model_cache_dir("vocab")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _vocab_txt_path(vocab: str) -> Path:
    return _vocab_cache_dir() / f"{vocab}_terms.txt"


def _download_first(urls: tuple[str, ...], timeout: float = 30.0) -> bytes:
    last_exc: Exception | None = None
    for url in urls:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "takeout-rater/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
                data = resp.read()
                if data:
                    return data
        except Exception as exc:  # noqa: BLE001
            _log.warning("Failed downloading vocabulary from %s: %s", url, exc)
            last_exc = exc
    raise RuntimeError(f"Could not download vocabulary list: {last_exc}")


def _parse_ram_bytes(raw: bytes) -> list[str]:
    seen: set[str] = set()
    terms: list[str] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        term = line.strip()
        if not term:
            continue
        low = term.lower()
        if low not in seen:
            seen.add(low)
            terms.append(term)
    return terms


def _parse_openimages_csv_bytes(raw: bytes) -> list[str]:
    seen: set[str] = set()
    terms: list[str] = []
    reader = csv.reader(io.StringIO(raw.decode("utf-8", errors="replace")))
    for row in reader:
        if len(row) < 2:
            continue
        mid, display = row[0].strip(), row[1].strip()
        # Skip CSV header row if present
        if mid.lower() in ("labelname", "mid") or display.lower() == "displayname":
            continue
        if not display or len(display) > 80:
            continue
        low = display.lower()
        if low not in seen:
            seen.add(low)
            terms.append(low)
    return terms


def load_vocab_terms(vocab: str, *, allow_download: bool = True) -> list[str]:
    """Return the term list for *vocab* (``small`` | ``ram`` | ``openimages``).

    Downloads and caches ``ram`` / ``openimages`` on first use when
    *allow_download* is True.  Returns an empty list if not cached yet and
    *allow_download* is False.
    """
    if vocab == "small":
        return list(CLIP_VOCAB_TERMS)
    if vocab not in ("ram", "openimages"):
        return list(CLIP_VOCAB_TERMS)

    path = _vocab_txt_path(vocab)
    if path.is_file():
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            return lines

    if not allow_download:
        return []

    with _LOCK:
        if path.is_file():
            lines = [
                ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()
            ]
            if lines:
                return lines

        _log.info("Downloading '%s' visual vocabulary to %s ...", vocab, path)
        if vocab == "ram":
            raw = _download_first(_RAM_URLS)
            terms = _parse_ram_bytes(raw)
        else:
            raw = _download_first(_OPENIMAGES_URLS)
            terms = _parse_openimages_csv_bytes(raw)

        if not terms:
            raise RuntimeError(f"Downloaded '{vocab}' vocabulary was empty.")

        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(terms) + "\n", encoding="utf-8")
        tmp.replace(path)
        _log.info("Saved %d terms for vocabulary '%s'.", len(terms), vocab)
        return terms


def _terms_fingerprint(terms: list[str]) -> str:
    h = hashlib.sha256()
    for t in terms:
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:12]


def _matrix_cache_path(vocab: str, model_key: str, fingerprint: str) -> Path:
    safe_model = "".join(c if c.isalnum() or c in "-_" else "_" for c in model_key)
    return _vocab_cache_dir() / f"emb_{vocab}_{safe_model}_{fingerprint}.npy"


def get_vocab_matrix(
    vocab: str,
    model_key: str,
    encode_fn: Callable[[list[str], str], np.ndarray | None],
    *,
    use_disk_cache: bool = True,
) -> tuple[np.ndarray, list[str]] | None:
    """Load or encode the L2-normalised text embedding matrix for *vocab* & *model_key*."""
    import numpy as np

    terms = load_vocab_terms(vocab, allow_download=True)
    if not terms:
        return None

    fp = _terms_fingerprint(terms)
    cache_path = _matrix_cache_path(vocab, model_key, fp)

    if use_disk_cache and cache_path.is_file():
        try:
            arr = np.load(cache_path)
            if arr.ndim == 2 and arr.shape[0] == len(terms):
                return arr.astype(np.float32, copy=False), terms
        except Exception as exc:  # noqa: BLE001
            _log.warning("Ignoring corrupt vocab embedding cache %s: %s", cache_path, exc)

    matrix = encode_fn(terms, model_key)
    if matrix is None:
        return None

    if use_disk_cache and vocab != "small":
        try:
            tmp = cache_path.with_suffix(".tmp.npy")
            np.save(tmp, matrix.astype(np.float16))
            tmp.replace(cache_path)
            _log.info("Cached %d text embeddings at %s", len(terms), cache_path.name)
        except Exception as exc:  # noqa: BLE001
            _log.warning("Could not write vocab embedding cache %s: %s", cache_path, exc)

    return matrix, terms


def get_vocab_status() -> dict[str, dict[str, object]]:
    """Return lightweight status info for each built-in/expanded vocabulary."""
    cache_dir = _vocab_cache_dir()
    out: dict[str, dict[str, object]] = {}
    for key in ("small", "ram", "openimages"):
        terms = load_vocab_terms(key, allow_download=False)
        downloaded = key == "small" or len(terms) > 0
        cached_models: list[str] = []
        if downloaded and key != "small":
            fp = _terms_fingerprint(terms)
            for p in cache_dir.glob(f"emb_{key}_*_{fp}.npy"):
                stem = p.stem  # emb_{key}_{safe_model}_{fp}
                prefix = f"emb_{key}_"
                suffix = f"_{fp}"
                if stem.startswith(prefix) and stem.endswith(suffix):
                    cached_models.append(stem[len(prefix) : -len(suffix)])
        out[key] = {
            "label": VOCAB_LABELS[key],
            "downloaded": downloaded,
            "term_count": len(terms),
            "cached_models": sorted(cached_models),
        }
    return out
