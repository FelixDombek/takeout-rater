"""Library-harvested vocabulary & per-photo open-vocabulary caption/prompt keywords.

Powers two tag-cloud modes:

- **Mode 2 (``harvested``)**: Scans all stored Florence-2 captions and parsed
  PNGInfo/EXIF generation prompts in the active library, harvests the most
  frequent descriptive visual concepts/phrases, and merges them with the base
  curated vocabulary so CLIP / SigLIP 2 tag clouds adapt to whatever themes
  exist in the user's own collection.
- **Mode 4 (``caption``)**: Extracts clean open-vocabulary keywords & short
  phrases directly from a single photo's Florence-2 caption and/or AI
  generation prompt (no fixed word list, zero GPU cost).
"""

from __future__ import annotations

import re
import sqlite3
from collections import Counter
from typing import Any

from takeout_rater.db.queries import list_harvestable_corpus_rows
from takeout_rater.indexing.metadata import (
    deserialize_pnginfo,
    enrich_pnginfo_entries,
    extract_sd_params_from_exif,
)
from takeout_rater.scoring.scorers.clip_vocab import CLIP_VOCAB_TERMS

# Common English stopwords + caption framing filler + AI prompt quality boilerplate
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "into",
        "onto",
        "over",
        "under",
        "near",
        "next",
        "beside",
        "between",
        "through",
        "around",
        "above",
        "below",
        "behind",
        "front",
        "side",
        "top",
        "bottom",
        "left",
        "right",
        "middle",
        "center",
        "background",
        "foreground",
        "image",
        "photo",
        "photograph",
        "picture",
        "shot",
        "view",
        "scene",
        "shows",
        "showing",
        "depicting",
        "featuring",
        "seen",
        "visible",
        "looking",
        "appears",
        "appears to",
        "has",
        "have",
        "had",
        "can",
        "some",
        "many",
        "several",
        "few",
        "very",
        "quite",
        "more",
        "most",
        "other",
        "another",
        "each",
        "every",
        "both",
        "all",
        "any",
        "such",
        "just",
        "only",
        "also",
        "like",
        "about",
        "while",
        "where",
        "when",
        "which",
        "who",
        "whom",
        "whose",
        "what",
        "their",
        "them",
        "they",
        "her",
        "his",
        "him",
        "she",
        "he",
        "we",
        "you",
        "your",
        "our",
        "my",
        "one",
        "two",
        "three",
        "four",
        "five",
        "small",
        "large",
        "big",
        "little",
        "long",
        "short",
        "made",
        "out",
        "up",
        "down",
        "off",
        "away",
        "back",
        "way",
    }
)

_BOILERPLATE_PHRASES: frozenset[str] = frozenset(
    {
        "masterpiece",
        "best quality",
        "high quality",
        "highest quality",
        "ultra detailed",
        "highly detailed",
        "extremely detailed",
        "intricate details",
        "high detail",
        "high resolution",
        "absurdres",
        "highres",
        "8k",
        "4k",
        "uhd",
        "hdr",
        "raw photo",
        "photorealistic",
        "hyperrealistic",
        "ultra realistic",
        "realistic",
        "sharp focus",
        "depth of field",
        "professional",
        "trending on artstation",
        "award winning",
        "detailed",
        "intricate",
        "beautiful",
        "stunning",
        "gorgeous",
        "amazing",
        "cinematic",
        "lora",
        "score_9",
        "score_8_up",
        "score_7_up",
        "source_anime",
    }
)

_LORA_RE = re.compile(r"<[^>]+>")
_WEIGHT_PAREN_RE = re.compile(r"[\(\[\{]+([^()\[\]{}:]+?)(?::[0-9.]+)?[\)\]\}]+")
_CLEAN_TOKEN_RE = re.compile(r"[^a-z0-9'\-\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_LEADING_FILLER_RE = re.compile(
    r"^(?:a|an|the|in|on|at|of|with|by|from|and|or|to|for|wearing|holding|standing|sitting|"
    r"surrounded by|featuring|depicting|showing|there is|there are|this is|an image of|"
    r"a photo of|a photograph of|a picture of|a close-up of|a view of|a shot of)\s+",
    re.IGNORECASE,
)


def _clean_prompt_text(text: str) -> str:
    """Strip LoRA tags, SD emphasis weights, and stray brackets."""
    s = _LORA_RE.sub(" ", text)
    # Unwrap nested emphasis like ((red rose:1.2))
    for _ in range(3):
        nxt = _WEIGHT_PAREN_RE.sub(r" \1 ", s)
        if nxt == s:
            break
        s = nxt
    return s


def _normalize_phrase(raw: str) -> str | None:
    """Normalise a candidate phrase or return ``None`` if it is noise."""
    s = _CLEAN_TOKEN_RE.sub(" ", raw.lower())
    s = _MULTI_SPACE_RE.sub(" ", s).strip(" '-")
    if not s:
        return None
    # Strip repeated leading filler words
    for _ in range(3):
        nxt = _LEADING_FILLER_RE.sub("", s).strip(" '-")
        if nxt == s:
            break
        s = nxt
    if not s or len(s) < 2 or len(s) > 48:
        return None
    if s in _STOPWORDS or s in _BOILERPLATE_PHRASES:
        return None
    words = s.split()
    if len(words) > 4:
        return None
    # Reject pure numbers / hex hashes / resolution strings like 1024x1024
    if all(w.isdigit() or re.fullmatch(r"\d+x\d+|\d+mm|\d+k|[0-9a-f]{7,}", w) for w in words):
        return None
    # Must contain at least one substantive non-stopword word of >= 3 chars
    if not any(len(w) >= 3 and w not in _STOPWORDS and not w.isdigit() for w in words):
        return None
    # Trim trailing stopwords
    while words and words[-1] in _STOPWORDS:
        words.pop()
    if not words:
        return None
    out = " ".join(words)
    if out in _STOPWORDS or out in _BOILERPLATE_PHRASES:
        return None
    return out


def _extract_phrases_from_prompt(prompt: str) -> list[str]:
    """Split an AI generation prompt (comma/semicolon/newline separated) into clean phrases."""
    cleaned = _clean_prompt_text(prompt)
    parts = re.split(r"[,;\n|]+", cleaned)
    found: list[str] = []
    seen: set[str] = set()
    for part in parts:
        # Also split very long clauses on prepositions/conjunctions
        subparts = (
            re.split(r"\b(?:with|in|on|under|behind|wearing|holding|featuring|and)\b", part)
            if len(part.split()) > 5
            else [part]
        )
        for sub in subparts:
            phrase = _normalize_phrase(sub)
            if phrase and phrase not in seen:
                seen.add(phrase)
                found.append(phrase)
            # Also yield key single nouns/adjectives from multi-word clauses for broader matching
            if phrase and " " in phrase:
                for tok in phrase.split():
                    if (
                        len(tok) >= 4
                        and tok not in _STOPWORDS
                        and tok not in _BOILERPLATE_PHRASES
                        and not tok.isdigit()
                        and tok not in seen
                    ):
                        seen.add(tok)
                        found.append(tok)
    return found


def _extract_phrases_from_caption(caption: str) -> list[str]:
    """Extract descriptive visual phrases and key content words from a prose caption."""
    clauses = re.split(r"[.,;:\n]+", caption)
    found: list[str] = []
    seen: set[str] = set()
    for clause in clauses:
        # Break natural-language sentences at prepositions/conjunctions to isolate noun phrases
        chunks = re.split(
            r"\b(?:in|on|at|with|by|from|into|onto|over|under|near|behind|beside|"
            r"wearing|holding|standing|sitting|surrounded|featuring|depicting|showing|"
            r"and|or|while|where|that|which|who|as|of|to|for)\b",
            clause,
            flags=re.IGNORECASE,
        )
        for chunk in chunks:
            phrase = _normalize_phrase(chunk)
            if phrase and phrase not in seen:
                seen.add(phrase)
                found.append(phrase)
            if phrase and " " in phrase:
                for tok in phrase.split():
                    if (
                        len(tok) >= 4
                        and tok not in _STOPWORDS
                        and tok not in _BOILERPLATE_PHRASES
                        and not tok.isdigit()
                        and tok not in seen
                    ):
                        seen.add(tok)
                        found.append(tok)
    return found


def _extract_prompt_strings_from_metadata(
    pnginfo_entries: list[dict[str, Any]] | None,
    exif_parsed_params: list[dict[str, Any]] | None,
) -> list[str]:
    prompts: list[str] = []
    for entry in pnginfo_entries or []:
        for row in entry.get("parsed_params") or []:
            if row.get("key") == "Prompt" and row.get("value"):
                prompts.append(str(row["value"]))
    for entry in exif_parsed_params or []:
        for row in entry.get("rows") or []:
            if row.get("key") == "Prompt" and row.get("value"):
                prompts.append(str(row["value"]))
    return prompts


def extract_photo_keywords(
    caption_text: str | None,
    pnginfo_entries: list[dict[str, Any]] | None,
    exif_parsed_params: list[dict[str, Any]] | None,
    *,
    top_k: int = 30,
) -> list[dict[str, Any]]:
    """Extract open-vocabulary tags directly from a photo's caption and/or AI prompt.

    Returns a list of ``{"word": str, "score": float, "source": str, "user_tag": False}``
    dicts ranked by prominence (earlier multi-word phrases and prompt terms score higher).
    """
    scored: dict[str, tuple[float, str]] = {}

    prompts = _extract_prompt_strings_from_metadata(pnginfo_entries, exif_parsed_params)
    for prompt in prompts:
        phrases = _extract_phrases_from_prompt(prompt)
        n = max(1, len(phrases))
        for idx, term in enumerate(phrases):
            # Earlier terms in SD prompts are usually the main subject
            base = 1.0 - 0.45 * (idx / n)
            bonus = 0.08 if " " in term else 0.0
            val = round(min(1.0, base + bonus), 4)
            prev = scored.get(term)
            if prev is None or val > prev[0]:
                scored[term] = (val, "prompt")

    if caption_text and caption_text.strip():
        phrases = _extract_phrases_from_caption(caption_text)
        n = max(1, len(phrases))
        for idx, term in enumerate(phrases):
            base = 0.96 - 0.45 * (idx / n)
            bonus = 0.08 if " " in term else 0.0
            val = round(min(1.0, base + bonus), 4)
            prev = scored.get(term)
            if prev is None:
                scored[term] = (val, "caption")
            elif prev[1] == "prompt":
                # Mentioned in both prompt and caption → boost!
                scored[term] = (round(min(1.0, max(prev[0], val) + 0.06), 4), "both")
            elif val > prev[0]:
                scored[term] = (val, "caption")

    ranked = sorted(scored.items(), key=lambda kv: (-kv[1][0], kv[0]))[:top_k]
    return [
        {
            "word": word,
            "score": score,
            "source": src,
            "user_tag": False,
        }
        for word, (score, src) in ranked
    ]


def harvest_library_terms(
    conn: sqlite3.Connection,
    *,
    max_harvested: int = 2500,
    min_doc_freq: int = 2,
) -> tuple[list[str], int]:
    """Harvest the most frequent descriptive concepts from captions & prompts in *conn*.

    Returns ``(combined_terms, harvested_count)`` where ``combined_terms``
    merges the built-in ``CLIP_VOCAB_TERMS`` with up to *max_harvested* novel
    concepts harvested from the library's stored captions and AI prompts.
    """
    rows = list_harvestable_corpus_rows(conn)
    doc_freq: Counter[str] = Counter()

    for caption, pnginfo_json, exif_json in rows:
        doc_terms: set[str] = set()
        if caption:
            doc_terms.update(_extract_phrases_from_caption(caption))
        if pnginfo_json:
            entries = enrich_pnginfo_entries(deserialize_pnginfo(pnginfo_json))
            for prompt in _extract_prompt_strings_from_metadata(entries, None):
                doc_terms.update(_extract_phrases_from_prompt(prompt))
        if exif_json:
            exif_parsed = extract_sd_params_from_exif(exif_json)
            for prompt in _extract_prompt_strings_from_metadata(None, exif_parsed):
                doc_terms.update(_extract_phrases_from_prompt(prompt))
        for t in doc_terms:
            doc_freq[t] += 1

    # Fall back to min_doc_freq=1 on small libraries so harvesting still produces terms
    effective_min = min_doc_freq if len(rows) >= 10 else 1

    base_terms = list(CLIP_VOCAB_TERMS)
    seen_lower = {t.lower() for t in base_terms}

    harvested: list[str] = []
    for term, count in doc_freq.most_common():
        if count < effective_min:
            break
        if term.lower() in seen_lower:
            continue
        seen_lower.add(term.lower())
        harvested.append(term)
        if len(harvested) >= max_harvested:
            break

    return base_terms + harvested, len(harvested)
