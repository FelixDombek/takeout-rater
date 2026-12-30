"""Build a collapsible Category → Scorer → Variant → Metric tree for the detail sidebar."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from takeout_rater.scoring.scorers.base import MetricSpec, ScorerSpec, VariantSpec
from takeout_rater.scoring.scorers.registry import list_specs

# Ordered top-level categories mapping scorer_id → category.
SCORE_CATEGORIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "aesthetics",
        "Aesthetics & AI Quality",
        ("aesthetic", "aesthetic_v25", "nima", "pickscore", "hpsv2", "imagereward"),
    ),
    (
        "technical",
        "Technical Quality",
        ("simple", "brisque", "clip_iqa", "pyiqa"),
    ),
    (
        "safety",
        "Safety (NSFW)",
        ("nsfw",),
    ),
    (
        "style_faces",
        "Style & Faces",
        ("cafe_style", "face_quality"),
    ),
    (
        "library",
        "Library & Taste",
        ("personal_taste", "semantic_outlier"),
    ),
)

# Descriptive/non-evaluative metrics whose mini-bar should stay calm neutral blue
# rather than implying "good" vs "bad".
_NEUTRAL_METRICS: frozenset[tuple[str, str]] = frozenset(
    {
        ("cafe_style", "real_life"),
        ("cafe_style", "anime"),
        ("cafe_style", "manga_like"),
        ("cafe_style", "3d"),
        ("cafe_style", "other"),
        ("face_quality", "face_count"),
        ("simple", "brightness"),
        ("simple", "contrast"),
        ("semantic_outlier", "knn_similarity"),
        ("personal_taste", "taste_z"),
    }
)

# Preferred variant IDs when picking a representative collapsed summary for multi-variant scorers.
_PREFERRED_SUMMARY_VARIANTS: tuple[str, ...] = ("siglip2", "siglip2_so400m", "freepik_eva02")


def _format_value(value: float) -> str:
    return f"{value:.2f}"


def _metric_bar(
    scorer_id: str,
    metric_key: str,
    value: float,
    metric_spec: MetricSpec | None,
) -> tuple[float | None, str]:
    """Return ``(bar_pct_0_to_100 | None, tone)`` for a leaf metric."""
    if metric_spec is None or metric_spec.min_value is None or metric_spec.max_value is None:
        return None, "neutral"
    span = metric_spec.max_value - metric_spec.min_value
    if span <= 0:
        return None, "neutral"
    pct = max(0.0, min(100.0, (value - metric_spec.min_value) / span * 100.0))

    if (scorer_id, metric_key) in _NEUTRAL_METRICS:
        return round(pct, 1), "neutral"

    goodness = pct if metric_spec.higher_is_better else (100.0 - pct)
    if scorer_id == "nsfw":
        # Raw probability: <0.25 safe (good), 0.25..0.60 moderate (mid), >=0.60 high (warn)
        if pct >= 60.0:
            tone = "warn"
        elif pct >= 25.0:
            tone = "mid"
        else:
            tone = "good"
        return round(pct, 1), tone

    if goodness >= 65.0:
        tone = "good"
    elif goodness >= 35.0:
        tone = "mid"
    else:
        tone = "warn"
    return round(pct, 1), tone


def _metric_tooltip(
    scorer_id: str,
    variant_id: str,
    metric_key: str,
    metric_spec: MetricSpec | None,
) -> str:
    raw_id = f"{scorer_id}:{variant_id}:{metric_key}"
    if metric_spec is None:
        return raw_id
    parts = [raw_id]
    if metric_spec.min_value is not None and metric_spec.max_value is not None:
        direction = "higher is better" if metric_spec.higher_is_better else "lower is better"
        lo = f"{metric_spec.min_value:g}"
        hi = f"{metric_spec.max_value:g}"
        parts.append(f"Range {lo}–{hi} ({direction})")
    if metric_spec.description:
        parts.append(metric_spec.description)
    return "\n".join(parts)


def _build_metric_leaf(
    scorer_id: str,
    variant_id: str,
    metric_key: str,
    value: float,
    metric_spec: MetricSpec | None,
    *,
    label_override: str | None = None,
) -> dict[str, Any]:
    bar_pct, bar_tone = _metric_bar(scorer_id, metric_key, value, metric_spec)
    return {
        "key": f"metric:{scorer_id}:{variant_id}:{metric_key}",
        "kind": "metric",
        "label": label_override or (metric_spec.display_name if metric_spec else metric_key),
        "tooltip": _metric_tooltip(scorer_id, variant_id, metric_key, metric_spec),
        "value": value,
        "value_text": _format_value(value),
        "bar_pct": bar_pct,
        "bar_tone": bar_tone,
        "metric_key": metric_key,
        "children": [],
    }


def _pick_variant_summary(
    scorer_id: str,
    variant_spec: VariantSpec | None,
    metric_leaves: list[dict[str, Any]],
) -> tuple[str | None, str | None, float | None, str | None]:
    """Return ``(summary_text, summary_tone, raw_value, summary_tooltip)`` for a variant."""
    if not metric_leaves:
        return None, None, None, None

    if scorer_id == "cafe_style":
        top = max(metric_leaves, key=lambda m: float(m["value"]))
        return (
            f"{top['label']} {top['value_text']}",
            "neutral",
            float(top["value"]),
            f"Top style class: {top['label']} ({top['value_text']})",
        )

    by_key = {m["metric_key"]: m for m in metric_leaves}
    chosen: dict[str, Any] | None = None
    if scorer_id == "face_quality" and "face_quality" in by_key:
        chosen = by_key["face_quality"]
    elif (
        variant_spec is not None
        and variant_spec.primary_metric_key
        and variant_spec.primary_metric_key in by_key
    ):
        chosen = by_key[variant_spec.primary_metric_key]
    else:
        chosen = metric_leaves[0]

    return (
        chosen["value_text"],
        chosen["bar_tone"],
        float(chosen["value"]),
        f"Summary ({chosen['label']}): {chosen['value_text']}",
    )


def _build_scorer_nodes(
    scorer_id: str,
    spec: ScorerSpec | None,
    by_variant: dict[str, dict[str, float]],
    *,
    flatten_single_scorer_cat: bool = False,
) -> tuple[list[dict[str, Any]], tuple[str | None, str | None, float | None]]:
    """Build the node(s) for one scored scorer and its representative summary."""
    spec_variants: dict[str, VariantSpec] = {v.variant_id: v for v in spec.variants} if spec else {}
    ordered_vids: list[str] = (
        [v.variant_id for v in spec.variants if v.variant_id in by_variant] if spec else []
    )
    for vid in sorted(by_variant):
        if vid not in ordered_vids:
            ordered_vids.append(vid)

    scorer_label = spec.display_name if spec else scorer_id
    single_variant_in_spec = spec is not None and len(spec.variants) == 1

    variant_nodes: list[dict[str, Any]] = []
    variant_summaries: list[tuple[str, str | None, str | None, float | None]] = []

    for vid in ordered_vids:
        v_spec = spec_variants.get(vid)
        v_scores = by_variant[vid]
        m_specs: dict[str, MetricSpec] = {m.key: m for m in v_spec.metrics} if v_spec else {}
        ordered_mkeys: list[str] = (
            [m.key for m in v_spec.metrics if m.key in v_scores] if v_spec else []
        )
        for mk in sorted(v_scores):
            if mk not in ordered_mkeys:
                ordered_mkeys.append(mk)

        leaves = [
            _build_metric_leaf(scorer_id, vid, mk, v_scores[mk], m_specs.get(mk))
            for mk in ordered_mkeys
        ]
        v_label = v_spec.display_name if v_spec else vid
        v_tooltip_parts = [f"{scorer_id}:{vid}"]
        if v_spec and v_spec.description:
            v_tooltip_parts.append(v_spec.description)
        v_tooltip = "\n".join(v_tooltip_parts)

        if len(leaves) == 1:
            # Flatten Variant -> single Metric into one leaf.
            leaf = dict(leaves[0])
            leaf["label"] = (
                scorer_label if (single_variant_in_spec and len(ordered_vids) == 1) else v_label
            )
            variant_nodes.append(leaf)
            variant_summaries.append(
                (vid, leaf["value_text"], leaf["bar_tone"], float(leaf["value"]))
            )
        else:
            s_text, s_tone, s_val, s_tip = _pick_variant_summary(scorer_id, v_spec, leaves)
            variant_nodes.append(
                {
                    "key": f"variant:{scorer_id}:{vid}",
                    "kind": "variant",
                    "label": v_label,
                    "tooltip": v_tooltip if not s_tip else f"{v_tooltip}\n{s_tip}",
                    "default_open": False,
                    "summary_text": s_text,
                    "summary_tone": s_tone,
                    "children": leaves,
                }
            )
            variant_summaries.append((vid, s_text, s_tone, s_val))

    # Pick scorer-level representative summary for collapsed state.
    scorer_summary: tuple[str | None, str | None, float | None] = (None, None, None)
    if variant_summaries:
        if scorer_id == "nsfw":
            best = max(
                variant_summaries,
                key=lambda item: item[3] if item[3] is not None else -1.0,
            )
            scorer_summary = (best[1], best[2], best[3])
        else:
            by_vid_sum = {item[0]: item for item in variant_summaries}
            chosen_sum = None
            for pref in _PREFERRED_SUMMARY_VARIANTS:
                if pref in by_vid_sum:
                    chosen_sum = by_vid_sum[pref]
                    break
            if chosen_sum is None and spec and spec.default_variant_id in by_vid_sum:
                chosen_sum = by_vid_sum[spec.default_variant_id]
            if chosen_sum is None:
                chosen_sum = variant_summaries[0]
            scorer_summary = (chosen_sum[1], chosen_sum[2], chosen_sum[3])

    # Single-scorer category (e.g. Safety (NSFW)): promote variant nodes directly
    # under the category to avoid a redundant Safety -> NSFW Detector wrapper.
    if flatten_single_scorer_cat:
        return variant_nodes, scorer_summary

    # Only 1 scored variant: flatten redundant Scorer -> Variant nesting.
    if len(variant_nodes) == 1:
        only = variant_nodes[0]
        if not only["children"]:
            # Leaf: already labeled cleanly for single-variant scorers; qualify multi-variant scorers.
            if not single_variant_in_spec:
                only = dict(only)
                only["label"] = f"{scorer_label} · {only['label']}"
            return [only], scorer_summary

        # Branch with multiple metrics: promote metrics directly under the scorer node.
        promoted_label = (
            scorer_label if single_variant_in_spec else f"{scorer_label} ({only['label']})"
        )
        tooltip_parts = [scorer_id]
        if spec and spec.description:
            tooltip_parts.append(spec.description)
        return (
            [
                {
                    "key": f"scorer:{scorer_id}",
                    "kind": "scorer",
                    "label": promoted_label,
                    "tooltip": "\n".join(tooltip_parts),
                    "default_open": False,
                    "summary_text": only["summary_text"],
                    "summary_tone": only["summary_tone"],
                    "children": only["children"],
                }
            ],
            scorer_summary,
        )

    # Multiple scored variants: wrap under the scorer branch.
    tooltip_parts = [scorer_id]
    if spec and spec.description:
        tooltip_parts.append(spec.description)
    return (
        [
            {
                "key": f"scorer:{scorer_id}",
                "kind": "scorer",
                "label": scorer_label,
                "tooltip": "\n".join(tooltip_parts),
                "default_open": False,
                "summary_text": scorer_summary[0],
                "summary_tone": scorer_summary[1],
                "children": variant_nodes,
            }
        ],
        scorer_summary,
    )


def build_score_tree(
    scores: Sequence[dict[str, Any]],
    specs: Sequence[ScorerSpec] | None = None,
) -> dict[str, Any]:
    """Group flat asset score rows into a collapsible tree plus an ``unscored`` section.

    Returns a dict with:
    - ``categories``: list of top-level scored category nodes (each ``default_open=True``)
    - ``unscored``: optional dimmed collapsible node listing missing scorers/variants
      (``default_open=False``), or ``None`` when every registered variant is scored
    - ``has_scores``: bool
    - ``total_metrics``: int (number of raw score rows)
    """
    active_specs = list(specs) if specs is not None else list_specs()
    spec_by_id: dict[str, ScorerSpec] = {s.scorer_id: s for s in active_specs}

    # Group raw rows: scorer_id -> variant_id -> metric_key -> float
    grouped: dict[str, dict[str, dict[str, float]]] = {}
    for row in scores:
        sid = str(row["scorer_id"])
        vid = str(row["variant_id"])
        mk = str(row["metric_key"])
        val = float(row["value"])
        grouped.setdefault(sid, {}).setdefault(vid, {})[mk] = val

    categories: list[dict[str, Any]] = []
    assigned_scorers: set[str] = set()

    for cat_id, cat_label, scorer_ids in SCORE_CATEGORIES:
        assigned_scorers.update(scorer_ids)
        cat_children: list[dict[str, Any]] = []
        cat_summary: tuple[str | None, str | None] = (None, None)
        flatten_single = len(scorer_ids) == 1

        for sid in scorer_ids:
            if sid not in grouped:
                continue
            nodes, s_summary = _build_scorer_nodes(
                sid,
                spec_by_id.get(sid),
                grouped[sid],
                flatten_single_scorer_cat=flatten_single,
            )
            cat_children.extend(nodes)
            if cat_id == "safety" and s_summary[0] is not None:
                cat_summary = (s_summary[0], s_summary[1])

        if not cat_children:
            continue

        if cat_summary[0] is None:
            n_items = len(cat_children)
            cat_summary = (f"{n_items} scored", "neutral")

        categories.append(
            {
                "key": f"cat:{cat_id}",
                "kind": "category",
                "label": cat_label,
                "tooltip": f"{cat_label} ({len(cat_children)} item{'s' if len(cat_children) != 1 else ''})",
                "default_open": True,
                "summary_text": cat_summary[0],
                "summary_tone": cat_summary[1],
                "children": cat_children,
            }
        )

    # Any unregistered/legacy scorer IDs still present in DB go under "Other".
    extra_scorers = sorted(sid for sid in grouped if sid not in assigned_scorers)
    if extra_scorers:
        other_children: list[dict[str, Any]] = []
        for sid in extra_scorers:
            nodes, _ = _build_scorer_nodes(sid, spec_by_id.get(sid), grouped[sid])
            other_children.extend(nodes)
        categories.append(
            {
                "key": "cat:other",
                "kind": "category",
                "label": "Other",
                "tooltip": "Unregistered or legacy scores stored in database",
                "default_open": True,
                "summary_text": f"{len(other_children)} scored",
                "summary_tone": "neutral",
                "children": other_children,
            }
        )

    # Build dimmed Unscored section at the bottom for missing registered scorers/variants.
    unscored_items: list[dict[str, Any]] = []
    for spec in active_specs:
        scored_vids = set(grouped.get(spec.scorer_id, {}).keys())
        if not scored_vids:
            n_var = len(spec.variants)
            meta = f"{n_var} variants" if n_var > 1 else ""
            tip_parts = [spec.scorer_id]
            if spec.description:
                tip_parts.append(spec.description)
            unscored_items.append(
                {
                    "key": f"unscored:{spec.scorer_id}",
                    "kind": "unscored_item",
                    "label": spec.display_name,
                    "meta": meta,
                    "tooltip": "\n".join(tip_parts),
                    "value_text": "—",
                    "children": [],
                }
            )
        else:
            for v in spec.variants:
                if v.variant_id not in scored_vids:
                    tip_parts = [f"{spec.scorer_id}:{v.variant_id}"]
                    if v.description:
                        tip_parts.append(v.description)
                    unscored_items.append(
                        {
                            "key": f"unscored:{spec.scorer_id}:{v.variant_id}",
                            "kind": "unscored_item",
                            "label": f"{spec.display_name} · {v.display_name}",
                            "meta": "",
                            "tooltip": "\n".join(tip_parts),
                            "value_text": "—",
                            "children": [],
                        }
                    )

    unscored_node: dict[str, Any] | None = None
    if unscored_items:
        unscored_node = {
            "key": "cat:unscored",
            "kind": "unscored",
            "label": "Unscored",
            "tooltip": f"{len(unscored_items)} scorer(s)/variant(s) not yet computed for this photo",
            "default_open": False,
            "summary_text": str(len(unscored_items)),
            "summary_tone": "neutral",
            "children": unscored_items,
        }

    return {
        "categories": categories,
        "unscored": unscored_node,
        "has_scores": bool(scores),
        "total_metrics": len(scores),
    }
