"""Run smart album suggestion against a library database and store the result."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from takeout_rater.db import smart_album_queries as sq
from takeout_rater.smart_albums.suggest import DEFAULT_PARAMS, SuggestParams, suggest_albums

_log = logging.getLogger(__name__)

# Prompt template for the text side; "a photo of …" matches CLIP's training
# captions better than a bare word and gives cleaner names.
_PROMPT = "a photo of {}"
_COVER_POOL = 20  # cover = best aesthetic score among the N most typical photos
_KEPT_OVERLAP = 0.5  # Jaccard above which a suggestion duplicates a kept album
_SIGLIP2_DUP_TERM_SIM = 0.92  # SigLIP 2 text embeddings sit in a slightly tighter cone

TextEncoder = Callable[[list[str]], np.ndarray]

_text_cache: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}
_text_cache_lock = threading.Lock()


class SuggestionCancelled(Exception):
    """Raised when a run is cancelled before anything was written."""


def _encode_batch_for_model(
    terms: list[str],
    model_key: str,
    *,
    use_prompt_template: bool = True,
) -> np.ndarray:
    """Encode *terms* with CLIP ViT-L/14 or SigLIP 2 into L2-normalised float32 rows."""
    import torch

    from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

    if model_key == SIGLIP2_MODEL_KEY:
        from takeout_rater.scoring.scorers.siglip2_backbone import get_siglip2_model

        model, _preprocess, tokenizer, device = get_siglip2_model()
    else:
        from takeout_rater.scoring.scorers.clip_backbone import get_clip_model

        model, _preprocess, tokenizer, device = get_clip_model()

    vecs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(terms), 64):
            chunk = terms[start : start + 64]
            batch = [_PROMPT.format(t) for t in chunk] if use_prompt_template else chunk
            feats = model.encode_text(tokenizer(batch).to(device)).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            vecs.append(feats.cpu().numpy())
    return np.vstack(vecs).astype(np.float32)


def encode_clip_texts(terms: list[str]) -> np.ndarray:
    """Encode *terms* with the CLIP ViT-L/14 text encoder (cached per term list).

    Returns:
        ``(len(terms), 768)`` float32 matrix of unit vectors.
    """
    from takeout_rater.db.queries import CLIP_L14_MODEL_KEY

    return encode_texts_for_model(terms, CLIP_L14_MODEL_KEY)


def encode_texts_for_model(terms: list[str], model_key: str) -> np.ndarray:
    """Encode *terms* with *model_key* (CLIP or SigLIP 2), cached in memory."""
    key = (model_key, tuple(terms))
    with _text_cache_lock:
        if key in _text_cache:
            return _text_cache[key]

    matrix = _encode_batch_for_model(terms, model_key, use_prompt_template=True)
    with _text_cache_lock:
        _text_cache[key] = matrix
    return matrix


def vocabulary(conn: sqlite3.Connection) -> tuple[list[str], set[str]]:
    """Built-in clip_vocab terms plus the user's own CLIP tags (deduplicated).

    Returns:
        ``(terms, lead_terms)``: all terms, and those that may lead an album
        name (subjects from the vocabulary plus every user tag).
    """
    from takeout_rater.db.queries import list_clip_user_tags
    from takeout_rater.scoring.scorers.clip_vocab import (
        CLIP_VOCAB_SUBJECT_TERMS,
        CLIP_VOCAB_TERMS,
    )

    terms = list(CLIP_VOCAB_TERMS)
    lead = set(CLIP_VOCAB_SUBJECT_TERMS)
    seen = set(terms)
    for tag in list_clip_user_tags(conn):
        lead.add(tag)
        if tag not in seen:
            seen.add(tag)
            terms.append(tag)
    return terms, lead


def _resolve_model(conn: sqlite3.Connection, requested: str) -> tuple[str, str]:
    """Return ``(short_name, model_key)`` for ``"auto"`` | ``"siglip2"`` | ``"clip"``."""
    from takeout_rater.db.queries import CLIP_L14_MODEL_KEY
    from takeout_rater.embeddings.search_backbones import SIGLIP2_MODEL_KEY

    req = (requested or "auto").strip().lower()
    if req == "clip":
        return "clip", CLIP_L14_MODEL_KEY
    if req == "siglip2":
        return "siglip2", SIGLIP2_MODEL_KEY

    # Auto: prefer SigLIP 2 when SigLIP 2 embeddings are stored in the library.
    stats = sq.smart_album_stats(conn)
    if stats["n_siglip2_embedded"] > 0:
        return "siglip2", SIGLIP2_MODEL_KEY
    return "clip", CLIP_L14_MODEL_KEY


def _encode_vocabulary(
    conn: sqlite3.Connection,
    vocab_name: str,
    model_key: str,
    encode_texts: TextEncoder | None,
) -> tuple[list[str], set[str], np.ndarray]:
    """Load and encode the selected naming vocabulary (plus user custom tags)."""
    from takeout_rater.db.queries import list_clip_user_tags

    vname = (vocab_name or "small").strip().lower()
    if vname not in ("small", "ram", "openimages", "harvested"):
        vname = "small"

    if vname == "small":
        terms, lead_terms = vocabulary(conn)
        encoder = encode_texts or (lambda ts: encode_texts_for_model(ts, model_key))
        return terms, lead_terms, encoder(terms)

    if vname == "harvested":
        from takeout_rater.scoring.scorers.clip_vocab import (
            CLIP_VOCAB_SUBJECT_TERMS,
            CLIP_VOCAB_TERMS,
        )
        from takeout_rater.tagging.harvest import harvest_library_terms

        base_and_harv, _ = harvest_library_terms(conn)
        terms = list(base_and_harv)
        seen = set(terms)
        # Subjects + newly harvested library concepts + user tags can lead an album name
        lead_terms = set(CLIP_VOCAB_SUBJECT_TERMS) | set(base_and_harv[len(CLIP_VOCAB_TERMS) :])
        for tag in list_clip_user_tags(conn):
            lead_terms.add(tag)
            if tag not in seen:
                seen.add(tag)
                terms.append(tag)
        encoder = encode_texts or (lambda ts: encode_texts_for_model(ts, model_key))
        return terms, lead_terms, encoder(terms)

    # Large downloaded vocabularies ("ram" / "openimages"): share disk-cached embeddings
    # with Tag Clouds so encoding ~4.5k–9.6k terms happens only once per backbone.
    from takeout_rater.tagging.vocabularies import get_vocab_matrix, load_vocab_terms

    user_tags = list_clip_user_tags(conn)
    if encode_texts is not None:
        base_terms = load_vocab_terms(vname, allow_download=True)
        terms = list(base_terms)
        seen = set(terms)
        for tag in user_tags:
            if tag not in seen:
                seen.add(tag)
                terms.append(tag)
        return terms, set(user_tags), encode_texts(terms)

    def _encode_bare(ts: list[str], mk: str) -> np.ndarray | None:
        return _encode_batch_for_model(ts, mk, use_prompt_template=False)

    res = get_vocab_matrix(vname, model_key, _encode_bare, use_disk_cache=True)
    if res is None:
        raise RuntimeError(f"Could not load or encode vocabulary '{vname}'.")
    base_mat, base_terms = res
    terms = list(base_terms)
    seen = set(terms)
    novel_user = [t for t in user_tags if t not in seen]
    if novel_user:
        user_mat = _encode_batch_for_model(novel_user, model_key, use_prompt_template=False)
        mat = np.vstack([base_mat, user_mat]).astype(np.float32)
        terms.extend(novel_user)
    else:
        mat = base_mat
    return terms, set(user_tags), mat


def _jaccard(a: set[int], b: set[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def run_suggestions(
    conn: sqlite3.Connection,
    params: SuggestParams = DEFAULT_PARAMS,
    *,
    encode_texts: TextEncoder | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Cluster the library's embeddings (SigLIP 2 or CLIP) and replace suggestions.

    Albums the user kept are left alone, and a new suggestion that mostly
    repeats a kept album is dropped.

    Args:
        encode_texts: Text encoder (defaults to the model-matching text encoder);
            injectable for tests.
        on_progress: Called with ``(message, step, n_steps)`` between stages.
        should_cancel: Polled between stages; when it returns ``True`` the run
            stops with :class:`SuggestionCancelled` before writing anything.

    Returns:
        A summary dict (counts, model/vocab used, and timing).
    """
    from takeout_rater.db.event_queries import load_aesthetic_scores

    n_steps = 4

    def _step(message: str, step: int) -> None:
        if should_cancel is not None and should_cancel():
            raise SuggestionCancelled()
        if on_progress is not None:
            on_progress(message, step, n_steps)

    t0 = time.monotonic()
    short_model, model_key = _resolve_model(conn, params.embedding_model)
    model_label = "SigLIP 2" if short_model == "siglip2" else "CLIP"

    _step(f"Loading {model_label} embeddings…", 0)
    asset_ids, mat = sq.load_embeddings(conn, model_key=model_key)
    if not asset_ids:
        raise ValueError(
            f"No {model_label} embeddings yet. Compute them on the Jobs page (Rescan / Embed) "
            "first, then suggest albums."
        )

    _step(f"Encoding {params.vocab} vocabulary ({model_label})…", 1)
    terms, lead_terms, vocab_mat = _encode_vocabulary(conn, params.vocab, model_key, encode_texts)

    _step(f"Clustering {len(asset_ids):,} photos ({model_label})…", 2)
    dup_sim = _SIGLIP2_DUP_TERM_SIM if short_model == "siglip2" else 0.9
    suggestions = suggest_albums(
        asset_ids,
        mat,
        vocab_mat,
        terms,
        params,
        lead_terms=lead_terms,
        duplicate_term_sim=dup_sim,
    )

    _step("Saving albums…", 3)
    kept = sq.load_kept_members(conn)
    scores = load_aesthetic_scores(conn)
    albums: list[dict[str, Any]] = []
    n_duplicates = 0
    for s in suggestions:
        members = set(s.asset_ids)
        if any(_jaccard(members, k) >= _KEPT_OVERLAP for k in kept):
            n_duplicates += 1
            continue
        pool = s.asset_ids[:_COVER_POOL]
        cover = max(pool, key=lambda a: scores.get(a, float("-inf"))) if scores else pool[0]
        albums.append(
            {
                "name": s.name,
                "terms": s.terms,
                "asset_ids": s.asset_ids,
                "similarities": s.similarities,
                "cohesion": s.cohesion,
                "cover_asset_id": cover,
            }
        )
    if should_cancel is not None and should_cancel():
        raise SuggestionCancelled()
    sq.replace_suggestions(conn, albums)

    return {
        "n_photos": len(asset_ids),
        "n_albums": len(albums),
        "n_skipped_duplicates": n_duplicates,
        "n_terms": len(terms),
        "embedding_model": short_model,
        "vocab": params.vocab,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
